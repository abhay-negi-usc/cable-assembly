"""THE HELD PLUG'S POSE FROM FOUNDATIONPOSE (pose6d.in_hand.foundationpose; the user, 2026-11-23: "update the in-hand
pose estimator with the implementation of ~/abhay_ws/FoundationPose-abhay").

The estimator runs in a process of its own (foundationpose_server.py, the `foundationpose` env) and is asked one view
at a time. Per view:

  1. THE MASK it registers from (seed 'depth_axis', the default): in_hand_depth.py's measure of the plug's tip and
     axis from the depth about the belief (pose6d.in_hand.depth_axis's region and gates -- it found the plug in every
     2026-11-18 hand load, 16-36 mm from the nominal), then the depth pixels within seed_radius_mm of THAT axis, from
     seed_behind_mm behind its junction to seed_ahead_mm past its tip. The wide region about the belief itself
     (radius_mm / behind_mm / ahead_mm) took in the fixture and the cable: replayed on 2026-11-18/20 views, one fit
     114 deg off and one slid 12 mm back along the plug. Where the depth measure refuses the view: no estimate
     (seed_fallback 'none', the default) -- or that wide region (seed_fallback 'belief'; also seed 'belief'). Replayed
     over every saved load (2026-11-23): seeded, 21 of 21 views kept and on the plug; unseeded (the wide region), 5
     of 13 kept, two of them wrong -- the operator's hand in view (where the depth measure refuses: not elongated)
     or the plug before the pegboard with patchy depth. The pads, on the cable further back, stay out of both
     (pickup.cable_grasp: 45 mm behind).
     The frame is cropped about the mask before it is sent (the D435i's 1920 x 1080 ran out of GPU memory beside the
     sim's jobs): the poses are the camera's all the same.
  2. REGISTER (mode register): FoundationPose's own hypotheses (its viewpoint x in-plane grid at the mask's centre)
     plus the belief's and the depth measure's rotations, each also turned half round about the plug's axis, refined and scored
     together; the top_k come back, best first.
  3. THE CHOICE: the best-scored hypothesis that passes the gates -- its tip within max_tip_mm and its axis within
     max_axis_deg of the belief's, its depth fit >= min_fit (NaN, too little depth to tell, passes).
  4. WHICH WAY UP (turn): a USB-A plug looks the same half a turn round (FoundationPose-abhay live_pose/README.md:
     two registrations of one still scene came out flipped) -- 'measured': FoundationPose's turn, the half turn
     nearer the belief's; 'belief': its tip and axis only, the turn the belief's (as depth_axis / rgb2d).

ONCE MEASURED (tracked: until the next grasp or hand load) the plug is where it says: mode refine -- FoundationPose's
tracking step from the belief alone (~0.1 s), held to the tracked gates.

THE MESH'S FRAME is not the estimator part's: FoundationPose-abhay's usb_plug.ply is the sim's (build_usb.py, the
SOCKET frame, seated: tip at z -4.84, +z toward the cable); pose6d's usb_plug is the cord's STEP turned Rz(180)
(mating face +z at 469.2). (x, y, z)_mesh = (x, -y + 0.456, 464.363 - z)_part [mm] -- checked on the two meshes:
0.13 mm median apart (half a turn about y instead: 0.60).
"""

import atexit
import json
import logging
import os
import subprocess
import tempfile
import threading

import numpy as np

from . import in_hand_depth as ID
from . import in_hand_plug2d as IP2

log = logging.getLogger(__name__)

SERVER = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'foundationpose_server.py')

# T_mesh_part: the part's frame in the mesh's (a point's part coordinates -> mesh coordinates)
T_MESH_PART = {
    'usb_plug': np.array([[1.0, 0.0, 0.0, 0.0],
                          [0.0, -1.0, 0.0, 0.000456],
                          [0.0, 0.0, -1.0, 0.464363],
                          [0.0, 0.0, 0.0, 1.0]]),
}
MESH = {'usb_plug': 'assets/objects/usb_plug/usb_plug.ply',
        # the USB socket AS MOUNTED: RAG-6DPose's usb_adapter_mount (obj 13) coloured, in its own frame
        # (scripts/make_foundationpose_socket_mesh.py) -- so T_MESH_PART is the identity
        'usb_socket': 'assets/objects/usb_socket/usb_socket_mount.ply'}
T_MESH_PART['usb_socket'] = np.eye(4)

DEFAULTS = dict(python='~/miniconda3/envs/foundationpose/bin/python', repo='~/abhay_ws/FoundationPose-abhay',
                mesh=None, max_batch=32, timeout_s=120.0, iters=5, top_k=16, turn='measured', local_deg=None,
                seed='depth_axis', seed_fallback='none', seed_radius_mm=14.0, seed_behind_mm=5.0, seed_ahead_mm=8.0, crop_grow=1.6, crop_min_px=200,
                radius_mm=25.0, behind_mm=8.0, ahead_mm=60.0, depth_range_mm=(100.0, 600.0), min_mask_px=150,
                max_tip_mm=60.0, max_axis_deg=30.0, min_fit=0.5, fallback='none',
                tracked=dict(mode='refine', iters=2, max_tip_mm=8.0, max_axis_deg=8.0, min_fit=0.7))


class FoundationPoseError(RuntimeError):
    pass


def settings(block):
    """DEFAULTS updated from a `pose6d.in_hand.foundationpose:` block (mm / deg); `tracked` merged over the rest."""
    s = {k: (dict(v) if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    for k, v in dict(block or {}).items():
        if k == 'tracked':
            s['tracked'].update(dict(v or {}))
        elif k in s and k != 'enabled':
            s[k] = tuple(float(x) for x in v) if isinstance(s[k], tuple) else v
    for k in ('iters', 'top_k', 'max_batch', 'min_mask_px', 'crop_min_px'):
        s[k] = int(s[k])
    for k in ('radius_mm', 'behind_mm', 'ahead_mm', 'max_tip_mm', 'max_axis_deg', 'min_fit', 'timeout_s',
              'seed_radius_mm', 'seed_behind_mm', 'seed_ahead_mm', 'crop_grow'):
        s[k] = float(s[k])
    s['turn'] = str(s['turn']).strip().lower()
    s['seed'] = str(s['seed'] or 'belief').strip().lower()
    s['seed_fallback'] = str(s['seed_fallback'] or 'none').strip().lower()
    s['fallback'] = str(s['fallback'] or 'none').strip().lower()
    return s


def tracked(s):
    """The settings once the plug is measured in the hand: `tracked` over the rest."""
    t = dict(s)
    t.update(s['tracked'])
    t['mode'] = str(t.get('mode', 'refine')).lower()
    return t


# ---------------------------------------------------------------------------------------------------- geometry
def region_mask(depth_m, K, T_cam_part, junction_z, mating_z, s):
    """(H, W) bool: the valid depth pixels whose points lie within radius_mm of the part's z axis at `T_cam_part`,
    from behind_mm behind `junction_z` to ahead_mm past `mating_z`."""
    D = np.asarray(depth_m, float)
    H, W = D.shape
    lo, hi = s['depth_range_mm'][0] / 1000.0, s['depth_range_mm'][1] / 1000.0
    ok = np.isfinite(D) & (D > lo) & (D < hi)
    vs, us = np.nonzero(ok)
    Z = D[vs, us]
    K = np.asarray(K, float)
    X = np.c_[(us - K[0, 2]) * Z / K[0, 0], (vs - K[1, 2]) * Z / K[1, 1], Z]
    T = np.linalg.inv(np.asarray(T_cam_part, float))
    P = X @ T[:3, :3].T + T[:3, 3]                       # in the part's frame: its axis is z
    r = np.hypot(P[:, 0], P[:, 1])
    keep = ((r <= s['radius_mm'] / 1000.0) & (P[:, 2] >= junction_z - s['behind_mm'] / 1000.0)
            & (P[:, 2] <= mating_z + s['ahead_mm'] / 1000.0))
    m = np.zeros((H, W), bool)
    m[vs[keep], us[keep]] = True
    return m


def crop_box(mask, grow, min_px, shape):
    """[u0, v0, u1, v1) about `mask`'s pixels: its box grown `grow` about the middle, at least min_px a side."""
    vs, us = np.nonzero(mask)
    H, W = shape[:2]
    c = np.array([(us.min() + us.max()) / 2.0, (vs.min() + vs.max()) / 2.0])
    h = np.maximum(grow * np.array([us.max() - us.min() + 1, vs.max() - vs.min() + 1]) / 2.0, min_px / 2.0)
    u0, v0 = np.maximum(np.floor(c - h), 0).astype(int)
    u1, v1 = np.minimum(np.ceil(c + h), [W, H]).astype(int)
    return int(u0), int(v0), int(u1), int(v1)


def half_turn(T_part):
    """The part turned half round about its own z axis."""
    return np.asarray(T_part, float) @ np.diag([-1.0, -1.0, 1.0, 1.0])


def compare(T_part, T_prior, mating_z):
    """(tip mm, axis deg, turn deg) of `T_part` from `T_prior` (both in one frame): the mating points' distance, the
    z axes' angle, and the x axes' angle about the z axis."""
    A, B = np.asarray(T_part, float), np.asarray(T_prior, float)
    tip = lambda T: T[:3, :3] @ [0.0, 0.0, mating_z] + T[:3, 3]      # noqa: E731
    d = 1000.0 * float(np.linalg.norm(tip(A) - tip(B)))
    ax = float(np.degrees(np.arccos(np.clip(A[:3, 2] @ B[:3, 2], -1.0, 1.0))))
    xb = A[:3, :3].T @ B[:3, 0]                          # the prior's x in the part's frame
    turn = float(np.degrees(np.arctan2(xb[1], xb[0])))
    return d, ax, turn


def least_turn(T_part, T_prior):
    """`T_part` with the prior's turn about its z axis: the prior turned the least that brings its z onto T_part's,
    placed at T_part's origin."""
    Rp = np.asarray(T_prior, float)[:3, :3]
    a, b = Rp[:, 2], np.asarray(T_part, float)[:3, 2]
    w = np.cross(a, b)
    sn, cs = float(np.linalg.norm(w)), float(a @ b)
    R = np.eye(3)
    if sn > 1e-12:
        k = w / sn
        Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
        th = np.arctan2(sn, cs)
        R = np.eye(3) + np.sin(th) * Kx + (1 - np.cos(th)) * Kx @ Kx
    T = np.eye(4)
    T[:3, :3] = R @ Rp
    T[:3, 3] = np.asarray(T_part, float)[:3, 3]
    return T


def choose(reply, T_cam_prior, T_mesh_part, mating_z, s):
    """The server's reply -> {'found', 'T_cam_part', 'terms', ...} or {'found': False, 'why', 'terms'}: the best-scored
    pose that passes the gates, its half turn (or its whole turn, turn 'belief') the prior's."""
    if 'error' in reply:
        return {'found': False, 'why': f"FoundationPose: {reply['error']}"}
    rows, first_why = [], None
    for i, P in enumerate(reply.get('poses') or []):
        T = np.asarray(P, float) @ T_mesh_part           # T_cam_mesh -> T_cam_part
        d, ax, turn = compare(T, T_cam_prior, mating_z)
        if abs(turn) > 90.0:                             # which way up: never FoundationPose's to tell
            T = half_turn(T)
            d, ax, turn = compare(T, T_cam_prior, mating_z)
        fit = reply['fits'][i]
        fit = float('nan') if fit is None else float(fit)
        sc = reply['scores'][i]
        terms = {'rank': i, 'score': None if sc is None else round(float(sc), 3),
                 'fit': None if np.isnan(fit) else round(fit, 3), 'tip_mm': round(d, 2), 'axis_deg': round(ax, 2),
                 'turn_deg': round(turn, 2), 'ms': reply.get('ms'), 'mask_px': reply.get('mask_px')}
        why = None
        if d > s['max_tip_mm']:
            why = f'tip {d:.1f} mm from the belief\'s (max_tip_mm {s["max_tip_mm"]:.0f})'
        elif ax > s['max_axis_deg']:
            why = f'axis {ax:.1f} deg from the belief\'s (max_axis_deg {s["max_axis_deg"]:.0f})'
        elif not np.isnan(fit) and fit < s['min_fit']:
            why = f'depth fit {fit:.2f} (min_fit {s["min_fit"]:.2f})'
        rows.append(terms)
        if why is None:
            if s['turn'] == 'belief':
                T = least_turn(T, T_cam_prior)
            return {'found': True, 'T_cam_part': T, 'terms': terms, 'candidates': rows}
        first_why = first_why or why
    return {'found': False, 'why': f'no FoundationPose hypothesis passed the gates (best: {first_why})'
            if rows else 'FoundationPose returned no pose', 'terms': rows[0] if rows else {}, 'candidates': rows}


# ---------------------------------------------------------------------------------------------------- the process
class FoundationPoseService:
    """The estimator process (foundationpose_server.py in the foundationpose env), and requests to it."""

    def __init__(self, s, part):
        self.s, self.part = s, part
        self.python = os.path.expanduser(str(s['python']))
        self.repo = os.path.expanduser(str(s['repo']))
        mesh = s.get('mesh') or MESH.get(part)
        if mesh is None or part not in T_MESH_PART:
            raise FoundationPoseError(f'no FoundationPose mesh / frame for {part} (foundationpose.py MESH, T_MESH_PART)')
        self.mesh = mesh if os.path.isabs(os.path.expanduser(mesh)) else os.path.join(self.repo, mesh)
        if not os.path.isfile(self.python):
            raise FoundationPoseError(f'no Python at {self.python} (pose6d.in_hand.foundationpose.python)')
        if not os.path.isfile(self.mesh):
            raise FoundationPoseError(f'no mesh at {self.mesh}')
        env = {k: v for k, v in os.environ.items() if k not in ('PYTHONPATH', 'VIRTUAL_ENV')}
        env['PYTHONNOUSERSITE'] = '1'
        self._dir = tempfile.mkdtemp(prefix='fpose_', dir='/dev/shm' if os.path.isdir('/dev/shm') else None)
        self.loaded = {part: self.mesh}
        self._proc = subprocess.Popen([self.python, '-u', SERVER, '--repo', self.repo, '--mesh', f'{part}={self.mesh}',
                                       '--max_batch', str(int(s['max_batch']))], cwd=self.repo,
                                      stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                                      bufsize=1, env=env)
        self._lock, self._n = threading.Lock(), 0
        threading.Thread(target=self._relay, name='fpose-log', daemon=True).start()
        log.info('Starting FoundationPose (pid %d, %s) for the %s.', self._proc.pid, self.repo, part)
        ready = self._read(max(self.s['timeout_s'], 120.0))
        if not ready.get('ready'):
            self.close()
            raise FoundationPoseError(f"FoundationPose did not start: {ready.get('error', ready)}")
        log.info('FoundationPose ready (%s, diameter %.1f mm).', os.path.basename(self.mesh),
                 1000.0 * ready.get('diameter_m', 0.0))

    def _relay(self):
        for line in self._proc.stderr:
            line = line.rstrip()
            if line.startswith('[foundationpose]') or 'Error' in line or 'error' in line:
                log.info('  %s', line)
            else:
                log.debug('  %s', line)

    def _read(self, timeout):
        out = {}

        def read():
            while True:                                  # a stray non-protocol line is logged and skipped
                line = self._proc.stdout.readline()
                if not line or line.lstrip().startswith('{'):
                    out['line'] = line
                    return
                log.debug('  FoundationPose stdout: %s', line.rstrip())

        t = threading.Thread(target=read, daemon=True)
        t.start()
        t.join(timeout)
        if t.is_alive():
            raise FoundationPoseError(f'FoundationPose did not answer in {timeout:.0f} s')
        if not out.get('line'):
            raise FoundationPoseError(f'FoundationPose exited (code {self._proc.poll()})')
        return json.loads(out['line'])

    def ensure(self, part, mesh=None):
        """`part`'s mesh loaded in the running process (op load: the networks shared), once."""
        if part in self.loaded:
            return
        mesh = mesh or MESH.get(part)
        if mesh is None or part not in T_MESH_PART:
            raise FoundationPoseError(f'no FoundationPose mesh / frame for {part} (foundationpose.py MESH, T_MESH_PART)')
        path = mesh if os.path.isabs(os.path.expanduser(mesh)) else os.path.join(self.repo, mesh)
        if not os.path.isfile(os.path.expanduser(path)):
            raise FoundationPoseError(f'no mesh at {path} (scripts/make_foundationpose_socket_mesh.py for the socket)')
        with self._lock:
            self._n += 1
            self._proc.stdin.write(json.dumps({'op': 'load', 'id': self._n, 'object': part, 'mesh': path}) + '\n')
            self._proc.stdin.flush()
            out = self._read(max(self.s['timeout_s'], 120.0))
        if 'error' in out:
            raise FoundationPoseError(f"FoundationPose could not load {part}: {out['error']}")
        self.loaded[part] = path
        log.info('FoundationPose: %s loaded (%s).', part, os.path.basename(path))

    def ask(self, rgb, depth_m, K, mask, mode, prior_mesh, extra_mesh=(), iters=5, top_k=8, obj=None, local_deg=None):
        """One request about `obj` (default: the part it was started for): the server's reply (poses T_cam_mesh)."""
        with self._lock:
            self._n += 1
            path = os.path.join(self._dir, f'v{self._n % 4}.npz')
            arrays = dict(rgb=np.ascontiguousarray(rgb, dtype=np.uint8), depth_m=np.asarray(depth_m, np.float32),
                          K=np.asarray(K, float))
            if mask is not None:
                arrays['mask'] = np.asarray(mask, bool)
            np.savez(path, **arrays)
            req = {'op': 'estimate', 'id': self._n, 'object': obj or self.part, 'npz': path, 'mode': mode, 'iters': int(iters), 'top_k': int(top_k),
                   'prior': None if prior_mesh is None else np.asarray(prior_mesh, float).tolist(),
                   'extra': [np.asarray(T, float).tolist() for T in extra_mesh],
                   'local_deg': None if not local_deg else [float(x) for x in local_deg]}
            self._proc.stdin.write(json.dumps(req) + '\n')
            self._proc.stdin.flush()
            return self._read(self.s['timeout_s'])

    def estimate(self, rgb, depth_m, K, T_cam_prior, junction_z, mating_z, s=None, seed=None):
        """The held part at T_cam_prior (its frame, m) -> choose()'s result, plus 'mask' (what was registered from,
        full frame), 'mode' and 'seed' (the depth measure's terms, or why it was not used). `seed`: in_hand_depth
        settings (pose6d.in_hand.depth_axis) for s['seed'] 'depth_axis'; None: its defaults."""
        s = self.s if s is None else s
        Tmp = T_MESH_PART[self.part]
        Tpm = np.linalg.inv(Tmp)
        T_cam_prior = np.asarray(T_cam_prior, float)
        mode = str(s.get('mode', 'register')).lower()
        if mode == 'refine':
            r = self.ask(rgb, depth_m, K, None, mode, T_cam_prior @ Tpm, iters=s['iters'], top_k=1)
            return dict(choose(r, T_cam_prior, Tmp, mating_z, s), mask=None, mode=mode, seed=None)
        # 1. the mask: about the depth measure's plug (seed depth_axis), else about the belief, wider
        T_ref, seed_info, region = T_cam_prior, None, s
        if s['seed'] == 'depth_axis':
            e = ID.estimate(depth_m, K, np.eye(4), T_cam_prior, junction_z, mating_z,
                            ID.settings({}) if seed is None else seed)      # "tool0" = the camera: one frame
            if 'why' in e:
                seed_info = {'used': False, 'why': e['why']}
                if s['seed_fallback'] != 'belief':
                    return {'found': False, 'why': f"the depth measure refused the view ({e['why']}; seed_fallback "
                                                   f"{s['seed_fallback']})", 'mask': None, 'mode': mode, 'seed': seed_info}
            else:
                T_ref = IP2.pose(e['tip'], e['axis'], T_cam_prior, mating_z)
                region = dict(s, radius_mm=s['seed_radius_mm'], behind_mm=s['seed_behind_mm'],
                              ahead_mm=s['seed_ahead_mm'])
                seed_info = {'used': True, 'tip_mm': round(float(e['tip_mm']), 2),
                             'axis_deg': round(float(e['axis_deg']), 2)}
        mask = region_mask(depth_m, K, T_ref, junction_z, mating_z, region)
        if mask.sum() < s['min_mask_px']:
            return {'found': False, 'why': f'{int(mask.sum())} depth pixels about the '
                                          f'{"depth measure" if T_ref is not T_cam_prior else "belief"} '
                                          f'(min_mask_px {s["min_mask_px"]})', 'mask': mask, 'mode': mode,
                    'seed': seed_info}
        # 2. cropped about it: the same rays, the principal point moved
        u0, v0, u1, v1 = crop_box(mask, s['crop_grow'], s['crop_min_px'], np.shape(depth_m))
        Kc = np.asarray(K, float).copy()
        Kc[0, 2] -= u0
        Kc[1, 2] -= v0
        extra = [half_turn(T_cam_prior) @ Tpm]
        if T_ref is not T_cam_prior:
            extra += [T_ref @ Tpm, half_turn(T_ref) @ Tpm]
        r = self.ask(np.asarray(rgb)[v0:v1, u0:u1], np.asarray(depth_m)[v0:v1, u0:u1], Kc, mask[v0:v1, u0:u1], mode,
                     T_cam_prior @ Tpm, extra_mesh=extra, iters=s['iters'], top_k=s['top_k'], local_deg=s.get('local_deg'))
        out = choose(r, T_cam_prior, Tmp, mating_z, s)
        out.update(mask=mask, mode=mode, seed=seed_info, crop=[u0, v0, u1, v1])
        return out

    def close(self):
        try:
            if self._proc.poll() is None:
                try:
                    self._proc.stdin.write(json.dumps({'op': 'quit'}) + '\n')
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5.0)
                except (OSError, subprocess.TimeoutExpired, ValueError):
                    self._proc.kill()
        finally:
            import shutil
            shutil.rmtree(self._dir, ignore_errors=True)


_SERVICE = None
_STARTING = threading.Lock()
_PRELOAD = None


_FAILED = None                  # (monotonic time, why) of the last failed start
RETRY_S = 60.0                  # a failed start is not tried again for this long (2026-11-23: out of GPU memory beside
                                # an Isaac Lab eval and the RAG-6DPose server, it was relaunched every tracker step)


NEED_MIB = 2000                 # what it takes on the GPU (2026-11-24, measured: 1.5 GB peak at max_batch 32 registering
                                # the plug or the socket; 1.0-1.4 GB at 16) plus a margin


def gpu_report():
    """(free MiB or None, one line: used / total, and who holds it). A process drawing on the GPU through OpenGL /
    Vulkan (the live viewer, Isaac Sim's window) is not in nvidia-smi's compute list: what the list does not account
    for is said as 'graphics / other'."""
    import subprocess
    try:
        q = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                           capture_output=True, text=True, timeout=5).stdout.split('\n')[0]
        used, total = (int(v) for v in q.split(','))
        apps = subprocess.run(['nvidia-smi', '--query-compute-apps=pid,used_memory', '--format=csv,noheader,nounits'],
                              capture_output=True, text=True, timeout=5).stdout
        held, parts = 0, []
        for line in apps.strip().splitlines():
            pid, mib = (v.strip() for v in line.split(','))
            held += int(mib)
            try:
                with open(f'/proc/{pid}/cmdline', 'rb') as fh:
                    cmd = fh.read().replace(b'\0', b' ').decode(errors='replace').strip()
            except OSError:
                cmd = '?'
            parts.append(f'{int(mib)} MiB pid {pid} ({cmd[:90]})')
        parts.append(f'{used - held} MiB graphics / other (the desktop ~600, OpenGL viewers, Isaac Sim windows)')
        return total - used, f'GPU {used} / {total} MiB used: ' + '; '.join(parts)
    except Exception as exc:                            # noqa: BLE001 -- a report, never the failure
        return None, f'(nvidia-smi: {exc})'


def service(s, part):
    """The run's one FoundationPose process, started on first use (or by preload). A start that failed is not tried
    again for RETRY_S: FoundationPoseError meanwhile, saying why."""
    global _SERVICE, _FAILED
    import time
    with _STARTING:
        if _SERVICE is None:
            if _FAILED is not None and time.monotonic() - _FAILED[0] < RETRY_S:
                # ... unless the GPU has room NOW (2026-11-24: the operator freed it and pressed retry, and the
                # back-off refused for 15 s more)
                free, _ = gpu_report()
                if free is None or free < NEED_MIB:
                    raise FoundationPoseError(f'not started ({_FAILED[1]}); retried '
                                              f'{RETRY_S - (time.monotonic() - _FAILED[0]):.0f} s from now, or as soon '
                                              f'as {NEED_MIB} MiB of the GPU is free ({free} MiB now)')
                log.info('FoundationPose: %s MiB of the GPU free now -- starting it again.', free)
            try:
                _SERVICE = FoundationPoseService(s, part)
            except Exception as exc:
                why = str(exc)
                if 'out of memory' in why.lower() or 'OutOfMemory' in why:
                    free, who = gpu_report()
                    why = f'CUDA out of memory: it needs ~{NEED_MIB} MiB, {free} MiB free -- {who}'
                _FAILED = (time.monotonic(), why)
                log.warning('FoundationPose could not start (%s); the in-hand estimate retries in %.0f s.', why, RETRY_S)
                raise FoundationPoseError(why) from exc
            _FAILED = None
            atexit.register(shutdown)
    _SERVICE.ensure(part, s.get('mesh'))
    return _SERVICE


def preload(s, part):
    """Start it NOW, in the background (a failure is only logged: the first use tries again)."""
    global _PRELOAD
    if _PRELOAD is not None and _PRELOAD.is_alive():
        return _PRELOAD

    def run():
        try:
            service(s, part)
        except Exception as exc:                         # noqa: BLE001
            log.warning('FoundationPose: preloading failed (%s); it starts on first use instead.', exc)

    _PRELOAD = threading.Thread(target=run, name='fpose-preload', daemon=True)
    _PRELOAD.start()
    return _PRELOAD


def shutdown():
    global _SERVICE
    if _SERVICE is not None:
        _SERVICE.close()
        _SERVICE = None
