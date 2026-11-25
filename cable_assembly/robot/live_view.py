"""LIVE VIEW -- the robot's state, streamed for a viewer to mirror while a task runs on it.

    python -m cable_assembly.apps.bnc_pickup --cell iiwa14_bench     # the cell has live_view on
    cd sim && ./run.sh python scripts/live_view_gl.py                # the iiwa 14, live (OpenGL, light)
    cd sim && ./run.sh python scripts/live_view.py                   # ... or in Isaac Sim (2 GiB of GPU)

A daemon thread samples the arm's joints, the gripper's position and the task's phase `rate_hz`
times a second, and sends each sample as one UDP datagram to `host:port`. Nothing answers and
nothing waits: with no viewer listening the datagrams are dropped, so a viewer can be started,
closed and restarted at any point of a run without the task noticing.

IT READS ONLY WHAT IS ALREADY IN MEMORY, so it cannot slow or disturb the control:
  * the joints are arm.q() -- for the iiwa a lock-free read of the FRI driver's shared-memory
    state (backends/fri_driver.py), never a message to the controller;
  * the gripper is the position the TASK last read over Modbus (Robotiq2F85.last_counts). The
    serial bus belongs to the task's thread; a second reader on it would garble both. The task
    polls it every 20 ms while the fingers move, so the motion still shows;
  * the phase is the last one the task announced (Arm.set_speed_scale).

THE DATAGRAM, one JSON object (version 1):
    v        1
    seq      sample counter; a restarted task starts again at 0
    t        sender wall time, s (time.time())
    robot    the model's NAME: iiwa14 | ur10e
    joints   the model's JOINT_NAMES
    q        measured joints, rad, in that order
    gripper  Robotiq counts, 0 open .. 255 closed, as last read; null when unknown
    phase    the task's current phase; '' before the first
    dry_run  true when the arm is the kinematic simulator
    held     the part in the hand (Robot.hold), or null: {name, mesh (a PLY's path), scale (to m),
             T_tool0 (its CAD frame in tool0, 4x4)} -- the viewer reads the mesh and draws it on tool0
    wrench   the TARED contact wrench arm.wrench() [fx, fy, fz (N), tx, ty, tz (N m)]: base_link axes, the moment
             about the flange -- tared whenever the task tares (Arm.zero_ft); null when it cannot be read
    wrench_tool  the same in tool0's axes (R_base_tool0^T applied to force and moment); null likewise
             (the viewer's "Wrench (tared)" window plots them; the user, 2026-11-23)

CONFIG (a `live_view:` block; configs/cells/iiwa14_bench.yaml turns it on):
    enabled      false
    host         127.0.0.1    where the viewer runs -- another PC's address works too
    port         6008
    rate_hz      60
    frames       false        also send every frame the camera captures (needs camera.enable_depth)
    frames_port  6009
    preview_hz   10           with frames: the camera's newest image this often, between captures too
                              (CameraPreview; the viewer's camera window only), 0 = off

THE CAMERA'S FRAMES (FrameSender), for the viewer's camera layer: each frame the task captures,
colour + depth + the camera pose at capture, at half resolution, over TCP -- a frame is ~1 MB, too
big for a datagram. The camera hands it over in the task's thread (a strided copy, ~1 ms); a
thread of its own sends it. It keeps only the newest: a frame the viewer has not taken by the next
capture is dropped, not queued. With no viewer listening, a refused connect costs nothing, and is
not retried for FRAMES_RETRY_S.

A FRAME on the wire: 4 bytes (big-endian) of header length, the header (JSON), the RGB bytes
(h, w, 3 uint8), the depth bytes (h, w uint16, `depth_unit` m each, 0 = no reading). The header:
    v 1, kind "rgbd", seq, t (sender wall time), robot, phase, w, h,
    K (3x3, for this resolution), T_base_cam, T_base_tool0, T_tool0_fingertip (4x4 or null),
    depth_unit, rgb_bytes, depth_bytes

A PREVIEW (FrameSender.send_preview, CameraPreview) -- the camera's newest colour image, between the
task's captures too, for the viewer's camera window only: kind "preview", phase, w, h, jpeg_bytes, then
that many bytes of JPEG (every FRAME_STRIDE-th pixel). Latest-only: a newer replaces one not yet sent.

A NAMED IMAGE (FrameSender.send_image) -- a picture the task drew, for a viewer window of that name (the
behavior tree, the in-hand CAD fit while it searches): kind "image", name, w, h, jpeg_bytes, then the JPEG.
Latest-only per name.

AN OVERLAY (FrameSender.send_overlay) -- something the task worked out, for the viewer to draw: the
header alone, kind "overlay", with `name` (a newer one of the same name replaces it), `text` (lines
for the viewer's panel) and `items`, each one of
    {"type": "points", "points": [[x, y, z], ...], "color": [r, g, b], "radius": m}
    {"type": "line",   "points": [[x, y, z], ...], "color": [r, g, b]}          (a polyline)
    {"type": "pose",   "T": 4x4, "length": m}                                   (RGB axes)
    {"type": "mesh",   "mesh": a mesh file's path, "scale": to m, "T": 4x4, "color": [r, g, b]}
                                                  (a CAD part at a pose; the viewer reads the file)
in the base frame, m. Unlike frames, overlays queue (up to 64) rather than replace each other.
The overlay "behavior_tree" (behaviors/board.py) has no items: its `bt` field is the run's tree, mode and
autonomy state, drawn by the viewer's collapsible "Behavior tree" window (sim/.../bt_window.py).
"""

import collections
import json
import socket
import struct
import threading
import time

import numpy as np

from .. import log as urlog

log = urlog.get('live-view')

DEFAULT_PORT = 6008
FRAMES_PORT = 6009
# Every FRAME_STRIDE-th pixel each way: 640x360 from the camera's 1280x720, ~1.2 MB a frame. The
# viewer keeps one point per 2 mm, which this still out-samples on the bench.
FRAME_STRIDE = 2
# After a refused or failed connect, frames are dropped for this long before the next try.
FRAMES_RETRY_S = 2.0


class LivePublisher:
    """Streams `arm` (and `gripper`, if any) to a viewer from a daemon thread until close()."""

    def __init__(self, arm, gripper=None, host='127.0.0.1', port=DEFAULT_PORT, rate_hz=60.0):
        self.arm = arm
        self.gripper = gripper               # Robot.register_gripper swaps it
        self.held = None                     # the part in the hand (Robot.hold), or None
        # Resolved once: a name looked up on every send would put DNS in the loop.
        self.address = socket.getaddrinfo(host, int(port), socket.AF_INET, socket.SOCK_DGRAM)[0][4]
        self.period = 1.0 / max(float(rate_hz), 1.0)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._seq = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='live-view', daemon=True)
        self._thread.start()

    def sample(self):
        """One datagram's content (see the module docstring)."""
        g = getattr(self.gripper, 'last_counts', None) if self.gripper is not None else None
        return {
            'v': 1, 'seq': self._seq, 't': time.time(),
            'robot': self.arm.model.NAME, 'joints': list(self.arm.joint_names),
            'q': [float(x) for x in self.arm.q()],
            'gripper': None if g is None else int(g),
            'phase': getattr(self.arm, 'phase', ''), 'dry_run': bool(self.arm.dry_run),
            'held': self.held,
            **self._wrench(),
        }

    def _wrench(self):
        """{'wrench', 'wrench_tool'}: the arm's tared wrench (base axes) and in tool0's axes, or None each. The iiwa's is
        its FRI driver's shared-memory torques through the Jacobian -- a read, as the trial recorder's 100 Hz one."""
        try:
            w = np.asarray(self.arm.wrench(), dtype=float)
            if w.shape != (6,) or not np.all(np.isfinite(w)):
                return {'wrench': None, 'wrench_tool': None}
        except Exception:                    # noqa: BLE001 -- no wrench on this arm / not yet
            return {'wrench': None, 'wrench_tool': None}
        try:
            R = np.asarray(self.arm.fk(self.arm.q()), dtype=float)[:3, :3]
            wt = np.r_[R.T @ w[:3], R.T @ w[3:]]
            tool = [round(float(x), 4) for x in wt]
        except Exception:                    # noqa: BLE001
            tool = None
        return {'wrench': [round(float(x), 4) for x in w], 'wrench_tool': tool}

    def _send(self):
        """Sample and send once. Raises if the state cannot be read; a lost datagram is silent."""
        msg = json.dumps(self.sample()).encode()
        self._seq += 1
        try:
            self._sock.sendto(msg, self.address)
        except OSError:                      # a full buffer, no route: the viewer's loss only
            pass

    def _run(self):
        failing = False
        next_t = time.monotonic()
        while not self._stop.is_set():
            try:
                self._send()
                failing = False
            except Exception as exc:         # noqa: BLE001 -- e.g. the arm mid-teardown
                if not failing:
                    log.debug('live view: no sample (%s)', exc)
                failing = True
            next_t += self.period
            delay = next_t - time.monotonic()
            if delay < 0.0:                  # fell behind (a stalled process): don't burst
                next_t, delay = time.monotonic(), 0.0
            self._stop.wait(delay)

    def close(self):
        """Stop streaming, after one last sample: the viewer is left showing where the arm ended
        (a dry run's instant moves can finish between two samples). Idempotent; call it before
        the arm disconnects."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._thread.join(timeout=1.0)
        try:
            self._send()
        except Exception:                    # noqa: BLE001 -- the arm already gone
            pass
        self._sock.close()


def start(cfg, arm, gripper=None):
    """A running LivePublisher if the config's live_view.enabled, else None."""
    c = cfg.get_path('live_view', {}) or {}
    if not c.get('enabled', False):
        return None
    host, port = str(c.get('host', '127.0.0.1')), int(c.get('port', DEFAULT_PORT))
    pub = LivePublisher(arm, gripper, host, port, float(c.get('rate_hz', 60.0)))
    log.info('Live view: streaming the robot state to udp://%s:%d at %.0f Hz. To watch it: '
             'cd sim && ./run.sh python scripts/live_view_gl.py', host, port, 1.0 / pub.period)
    return pub


class FrameSender:
    """Sends each frame the camera captures to the viewer (see the module docstring). Register it
    as a camera listener: `camera.listeners.append(sender)`."""

    def __init__(self, robot_name, T_tool0_cam, T_tool0_tip=None, host='127.0.0.1', port=FRAMES_PORT,
                 arm=None, stride=FRAME_STRIDE):
        self.robot_name, self.arm, self.stride = robot_name, arm, int(stride)
        self.T_cam_tool0 = np.linalg.inv(np.asarray(T_tool0_cam, dtype=float))
        self.T_tool0_tip = None if T_tool0_tip is None else np.asarray(T_tool0_tip, dtype=float)
        self.address = (host, int(port))
        self._seq = 0
        self._pending = None                 # the newest frame not yet sent
        self._preview = None                 # the newest preview not yet sent (CameraPreview)
        self._overlays = collections.deque(maxlen=64)
        self._images = {}                    # name -> the newest named image not yet sent
        self._lock = threading.Lock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._sock = None
        self._next_try = 0.0
        self._warned = False
        self._thread = threading.Thread(target=self._run, name='live-frames', daemon=True)
        self._thread.start()

    def __call__(self, frame):
        """The camera listener: in the task's thread, so only a strided copy and a hand-over."""
        if frame.depth is None or frame.T_base_cam is None:
            if not self._warned:
                self._warned = True
                log.warning('live view: the camera frames carry no %s, so none are sent%s.',
                            'depth' if frame.depth is None else 'pose',
                            ' (set camera.enable_depth)' if frame.depth is None else '')
            return
        s = self.stride
        rgb = np.ascontiguousarray(frame.color[::s, ::s, ::-1])          # BGR -> RGB
        depth = np.clip(np.rint(frame.depth[::s, ::s] * 1000.0), 0, 65535).astype(np.uint16)
        K = np.array(frame.K, dtype=float)
        K[:2] /= s                                 # every s-th pixel from 0: fx, fy, cx, cy / s
        T_base_cam = np.asarray(frame.T_base_cam, dtype=float)
        header = {
            'v': 1, 'kind': 'rgbd', 'seq': self._seq, 't': time.time(), 'robot': self.robot_name,
            'phase': getattr(self.arm, 'phase', '') or '', 'w': rgb.shape[1], 'h': rgb.shape[0],
            'K': K.tolist(), 'T_base_cam': T_base_cam.tolist(),
            'T_base_tool0': (T_base_cam @ self.T_cam_tool0).tolist(),
            'T_tool0_fingertip': None if self.T_tool0_tip is None else self.T_tool0_tip.tolist(),
            'depth_unit': 0.001, 'rgb_bytes': rgb.nbytes, 'depth_bytes': depth.nbytes,
        }
        self._seq += 1
        with self._lock:
            self._pending = (header, rgb, depth)
        self._wake.set()

    def send_preview(self, color_bgr, phase=''):
        """Queue the camera's newest colour image as a PREVIEW (CameraPreview): every `stride`-th pixel,
        JPEG, latest-only -- for the viewer's camera window, not its camera layer. Encoded here, in the
        caller's thread."""
        import cv2
        s = self.stride
        ok, jpg = cv2.imencode('.jpg', np.ascontiguousarray(color_bgr[::s, ::s]), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return
        header = {'v': 1, 'kind': 'preview', 't': time.time(), 'phase': str(phase or ''),
                  'w': int(color_bgr.shape[1] // s), 'h': int(color_bgr.shape[0] // s), 'jpeg_bytes': int(jpg.nbytes)}
        with self._lock:
            self._preview = (header, jpg.tobytes())
        self._wake.set()

    def send_image(self, name, bgr, max_w=1100):
        """Queue a named image for the viewer's window of that name (JPEG, latest-only per name). Encoded
        here, in the caller's thread; scaled down to `max_w` px wide."""
        import cv2
        img = np.ascontiguousarray(bgr)
        if img.shape[1] > max_w:
            img = cv2.resize(img, (max_w, int(round(img.shape[0] * max_w / img.shape[1]))), interpolation=cv2.INTER_AREA)
        ok, jpg = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return
        header = {'v': 1, 'kind': 'image', 'name': str(name), 't': time.time(), 'w': int(img.shape[1]),
                  'h': int(img.shape[0]), 'jpeg_bytes': int(jpg.nbytes)}
        with self._lock:
            self._images[str(name)] = (header, jpg.tobytes())
        self._wake.set()

    def send_overlay(self, name, items, text=(), **extra):
        """Queue an overlay for the viewer (see the module docstring); returns at once. `extra` fields ride
        along in the header (the board's `bt`: its tree and state, for the viewer's behavior-tree window)."""
        header = {'v': 1, 'kind': 'overlay', 'name': str(name), 't': time.time(),
                  'text': [str(t) for t in text], 'items': items, **extra}
        with self._lock:
            self._overlays.append((header, None, None))
        self._wake.set()

    def _run(self):
        while not self._stop.is_set():
            self._wake.wait(0.5)
            self._wake.clear()
            with self._lock:
                item, self._pending = self._pending, None
                preview, self._preview = self._preview, None
                queued = list(self._overlays)
                self._overlays.clear()
                images, self._images = list(self._images.values()), {}
            for overlay in queued:
                self._send(*overlay)
            for header, jpg in images:
                self._send(header, None, None, raw=jpg)
            if item is not None:
                self._send(*item)
            if preview is not None:
                self._send(preview[0], None, None, raw=preview[1])

    def _send(self, header, rgb, depth, raw=None):
        if self._sock is None:
            if time.monotonic() < self._next_try:
                return                               # no viewer a moment ago: drop this one
            try:
                self._sock = socket.create_connection(self.address, timeout=0.5)
                self._sock.settimeout(2.0)
            except OSError:
                self._next_try = time.monotonic() + FRAMES_RETRY_S
                return
        h = json.dumps(header).encode()
        payload = raw if raw is not None else (b'' if rgb is None else rgb.tobytes() + depth.tobytes())
        try:
            self._sock.sendall(struct.pack('>I', len(h)) + h + payload)
        except OSError:                              # the viewer went away mid-frame
            self._sock.close()
            self._sock = None
            self._next_try = time.monotonic() + FRAMES_RETRY_S

    def close(self):
        """Stop; a frame not sent yet is dropped. Idempotent."""
        if self._stop.is_set():
            return
        self._stop.set()
        self._wake.set()
        self._thread.join(timeout=1.0)
        if self._sock is not None:
            self._sock.close()
            self._sock = None


def start_frames(cfg, arm, T_tool0_cam, T_tool0_tip=None):
    """A FrameSender if the config's live_view.enabled and live_view.frames, else None."""
    c = cfg.get_path('live_view', {}) or {}
    if not (c.get('enabled', False) and c.get('frames', False)):
        return None
    host, port = str(c.get('host', '127.0.0.1')), int(c.get('frames_port', FRAMES_PORT))
    log.info('Live view: sending the camera frames to tcp://%s:%d.', host, port)
    return FrameSender(arm.model.NAME, T_tool0_cam, T_tool0_tip, host, port, arm=arm)


class CameraPreview:
    """The camera's newest colour image to the viewer's camera window `hz` times a second, all the
    time the task runs -- not only when it captures (the user, 2026-11-02). Taken with
    camera.preview(): only while no capture is under way (a capture never waits on it), no depth, no
    listeners -- so it reaches neither the camera layer nor the collision world, which keep to the
    task's own captures. Sent as FrameSender.send_preview: a half-resolution JPEG, latest-only."""

    def __init__(self, camera, sender, arm=None, hz=10.0):
        self.camera, self.sender, self.arm = camera, sender, arm
        self.period = 1.0 / max(float(hz), 0.1)
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name='camera-preview', daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            t0 = time.monotonic()
            try:
                color = self.camera.preview()
                if color is not None:
                    self.sender.send_preview(color, getattr(self.arm, 'phase', '') or '')
            except Exception as exc:                 # noqa: BLE001 -- a preview only
                log.debug('live view: no preview (%s)', exc)
            self._stop.wait(max(0.0, self.period - (time.monotonic() - t0)))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


def start_preview(cfg, camera, sender, arm=None):
    """A CameraPreview if there is a frame sender and live_view.preview_hz > 0 (10 by default), else None."""
    hz = float((cfg.get_path('live_view', {}) or {}).get('preview_hz', 10.0) or 0.0)
    if sender is None or hz <= 0.0 or not hasattr(camera, 'preview'):
        return None
    log.info('Live view: the camera previewed at %.0f Hz.', hz)
    return CameraPreview(camera, sender, arm, hz)
