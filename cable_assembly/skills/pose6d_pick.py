"""The connector (the BNC's or an RJ45, pose6d.plug) and its socket found by the 6D pose
estimator, from several views.

    pose_method: pose6d      (bnc_assembly.yaml; the `pose6d:` block tunes it)

`estimate_part` is the shared procedure, for the connector (Pose6DScanner, the pick's scanner)
and the socket (bnc_assembly's target, assembly.target_source pose6d):
  1. A VIEW FROM WHERE THE ARM IS: the estimator's full search on it (perception/pose6d.py).
  2. AN ORBIT ABOUT WHAT IT FOUND: the camera tilts `pose6d.orbit.tilts_deg` off its line of sight
     to the part's middle, toward `pans` directions round it (apps/splat_scan.py's orbit_views;
     every line checked first as move_l will walk it, force-guarded, the app's step prompt
     first) and comes back.
  3. ALL THE VIEWS TOGETHER: the estimator again, the first estimate as the prior -- each view
     refined from it, the ones that disagree dropped, one pose refined against all the rest.
Not found in the first view, or the joint estimate failing the gate: None, said why. The views
are kept (`views`) for a collision scene.

Pose6DScanner gives the pick the junction frame every scanner gives (perception/pose6d.py
T_cord_junction): on the plug's axis where the cable leaves the strain relief, x toward the
mating face, z as near up as that allows -- for an RJ45 too, whose latch side is measured: that turn is
kept apart (`turn`, P6.grasp_junction), so a plug lying latch down is still grasped from above and the
belief carries the latch. It is ON the axis (pose_on_axis): no resting-height
correction. It never loads SAM3 (detector None).

AFTER THE SCAN, THROUGH THE PICK AND IN THE HAND (ConnectorTracker, pose6d.in_hand): the plug
keeps being estimated, one frame at a time, each from the last pose -- in base while it lies
still, in tool0 once the gripper holds it. bnc_assembly reads the in-hand pose before the
stand-off and, if enough estimates agree, takes it as the belief (measured_belief).

IN THE LIVE VIEW: the plug's CAD where it is estimated (overlay 'pose6d_connector', following the
gripper once held), its junction frame, each view's axis; the socket's CAD, the seated plug and
the target (overlay 'pose6d_socket', bnc_assembly).
"""

import atexit
import re
import threading
import time

import cv2
import numpy as np

from .. import log as urlog
from ..perception import foundationpose as FPOSE
from ..perception import in_hand_depth as ID
from ..perception import in_hand_plug2d as IP2
from ..perception import pose6d as P6
from scipy.spatial.transform import Rotation

from ..transforms import inverse, pose_error, translation_matrix

log = urlog.get('pose6d')

OVERLAY_CONNECTOR, OVERLAY_SOCKET = 'pose6d_connector', 'pose6d_socket'
GOLD, ORANGE, GREY, BLUE = [1.0, 0.85, 0.2], [1.0, 0.55, 0.1], [0.55, 0.55, 0.55], [0.3, 0.8, 1.0]


# ---------------------------------------------------------------------------- the live view

def part_items(cfg, part, T_base_obj, color, radius=0.0007):
    """`part`'s CAD at `T_base_obj` as overlay points ([] if the service cannot give them)."""
    try:
        p = P6.service(cfg).model_points(part)
    except P6.Pose6DError as exc:
        log.debug('no CAD points for the %s: %s', part, exc)
        return []
    T = np.asarray(T_base_obj, dtype=float)
    return [{'type': 'points', 'points': (p @ T[:3, :3].T + T[:3, 3]).round(4).tolist(), 'color': color,
             'radius': radius}]


def axis_item(T_base_obj, part, color, half_m=0.025):
    """The part's axis through its middle, as a line."""
    T = np.asarray(T_base_obj, dtype=float)
    c, a = T[:3, :3] @ P6.CENTRE_M[part] + T[:3, 3], T[:3, 2]
    return {'type': 'line', 'points': [(c - half_m * a).round(4).tolist(), (c + half_m * a).round(4).tolist()],
            'color': color}


def send_overlay(robot, name, items, text=()):
    tx = getattr(robot, 'live_frames', None)
    if tx is None:
        return
    try:
        tx.send_overlay(name, items, text)
    except Exception as exc:                                       # noqa: BLE001 -- drawing only
        log.debug('%s overlay: %s', name, exc)


def mesh_item(cfg, part, T_base_obj, color, name=None):
    """`part`'s CAD (or objects.yaml's `name`) at `T_base_obj` as an overlay mesh (the file's path: the
    viewer reads it, as it does the held part's), or None without one."""
    mesh = P6.cad_mesh(cfg, part, name)
    if mesh is None:
        return None
    return {'type': 'mesh', 'mesh': str(mesh[0]), 'scale': float(mesh[1]),
            'T': np.asarray(T_base_obj, dtype=float).round(6).tolist(), 'color': color}


MOUNT_GREY = [0.28, 0.28, 0.32]


def draw_socket(cfg, robot, reply, T_target, socket=P6.SOCKET):
    """The socket's CAD where the views put it (a mesh; its points without one), the mount it sits in
    (P6.MOUNTS, dark grey), and its frame -- only those (the user: no plug drawn seated in it; the
    mount shown too, 2026-11-03). `T_target` is not drawn."""
    T_s = reply['T_base_obj']
    m = mesh_item(cfg, socket, T_s, BLUE)
    items = [m] if m is not None else part_items(cfg, socket, T_s, BLUE)
    if socket in P6.MOUNTS:
        mount = mesh_item(cfg, socket, T_s, MOUNT_GREY, name=P6.MOUNTS[socket])
        if mount is not None:
            items.append(mount)
    items.append({'type': 'pose', 'T': np.asarray(T_s, dtype=float).tolist(), 'length': 0.04})
    send_overlay(robot, OVERLAY_SOCKET, items,
                 [(f"6D pose: socket from {reply.get('n_used', 1)} views, score {reply.get('score', 0.0):.2f} "
                   f"({_terms(reply)})")])


def _orbit_cfg(cfg, override=None):
    """pose6d.orbit, with `override` (a dict of the same keys, e.g. assembly.visual_target.orbit for
    the socket) on top."""
    c = dict(cfg.section('pose6d') or {}) if cfg.get('pose6d') else {}
    o = {**dict(c.get('orbit') or {}), **dict(override or {})}
    return {'tilts': np.radians(np.asarray(o.get('tilts_deg', [20.0]), dtype=float)), 'pans': int(o.get('pans', 6)),
            'caps': dict(o.get('speed') or {'max_cartesian_translation_mm_s': 50.0, 'max_cartesian_rotation_deg_s': 60.0,
                                            'max_joint_velocity_deg_s': 60.0}),
            'settle_s': float(o.get('settle_s', 0.5)), 'frames': int(o.get('frames_per_view', 3)),
            'clearance_m': float(o.get('min_clearance_mm', 60.0)) / 1000.0,
            'guard_n': float(o.get('guard_force_n', 15.0)), 'enabled': bool(o.get('enabled', True)),
            'max_views': None if o.get('max_views') is None else int(o['max_views']),
            'low': [dict(v) for v in (o.get('low_views') or [])],
            'bench_z': float(cfg.get_path('ground_plane.z_mm', 0.0) or 0.0) / 1000.0}


# STILL ENOUGH TO TAKE A VIEW (the user, 2026-11-03: less waiting, no image on the move, no blur).
STILL_POLL_S = 0.02           # how often the joints are read while waiting
STILL_WINDOW_S = 0.06         # still = no joint moved more than STILL_DEG over this long
STILL_DEG = 0.02
MAX_IMAGE_SHIFT_PX = 0.5      # first vs last frame of a view: more = the camera was still moving (blur)
VIEW_TRIES = 3


def wait_still(arm, max_s):
    """Until the arm is still (no joint more than STILL_DEG over STILL_WINDOW_S), at most `max_s`;
    the time waited. Replaces a fixed settle: a view is taken as soon as the arm has stopped."""
    t0 = time.monotonic()
    tol = np.radians(STILL_DEG)
    hist = [(t0, np.asarray(arm.q(), dtype=float))]
    while time.monotonic() - t0 < max_s:
        time.sleep(STILL_POLL_S)
        now = time.monotonic()
        hist.append((now, np.asarray(arm.q(), dtype=float)))
        hist = [h for h in hist if now - h[0] <= STILL_WINDOW_S + 1e-3]
        if now - t0 >= STILL_WINDOW_S and len(hist) >= 2:
            qs = np.array([q for _, q in hist])
            if np.max(np.ptp(qs, axis=0)) <= tol:
                break
    return time.monotonic() - t0


def image_shift_px(a, b):
    """How far the image moved between two colour frames (BGR), px: phase correlation on the central
    512 x 512 crop. 0 for frames with nothing in them (a dry run's)."""
    import cv2
    ga, gb = (cv2.cvtColor(np.ascontiguousarray(x), cv2.COLOR_BGR2GRAY).astype(np.float32) for x in (a, b))
    h, w = ga.shape
    c = (slice(max(0, h // 2 - 256), h // 2 + 256), slice(max(0, w // 2 - 256), w // 2 + 256))
    ga, gb = ga[c], gb[c]
    if ga.std() < 1.0 or gb.std() < 1.0:
        return 0.0
    (dx, dy), _ = cv2.phaseCorrelate(ga, gb)
    return float(np.hypot(dx, dy))


def still_view(camera, arm, n_frames, settle_s=0.5):
    """(joints, one Frame with the median depth of `n_frames`), or None if no still view came in
    VIEW_TRIES. Waits until the arm IS still (wait_still, at most `settle_s`), then takes the frames
    with the joints read either side; a view whose first and last frames differ by more than
    MAX_IMAGE_SHIFT_PX (the camera still moving -- blur) is taken again."""
    from ..apps.capture_rgbd import median_depth, still_frames
    for attempt in range(VIEW_TRIES):
        waited = wait_still(arm, settle_s)
        got = still_frames(camera, arm.q, n_frames)
        if got is None:
            log.debug('view: the joints moved through the exposure (try %d)', attempt + 1)
            continue
        frames = got[1]
        shift = image_shift_px(frames[0].color, frames[-1].color) if len(frames) > 1 else 0.0
        if shift > MAX_IMAGE_SHIFT_PX:
            log.debug('view: the image moved %.2f px across the exposure (try %d)', shift, attempt + 1)
            continue
        log.debug('view: still after %.2f s, image steady to %.2f px', waited, shift)
        frame = frames[-1]
        if frame.depth is not None:
            frame.depth = median_depth(frames)
        return np.asarray(got[0], dtype=float), frame
    return None


def _spread(plan, T_tool0_cam, cam0, n):
    """`n` of the planned views [(name, T_base_tool0)], spread as far apart as they go (their camera
    positions' closest pair farthest apart) -- the 2026-11-03
    socket data: 4 SPREAD views agree with 12 to 0.8 mm / 1.3 deg, 4 neighbouring ones do not."""
    import itertools
    cams = np.array([(T @ T_tool0_cam)[:3, 3] for _, T in plan])
    n = min(n, len(plan))
    if n <= 1:
        return [plan[int(np.argmax(np.linalg.norm(cams - np.asarray(cam0, dtype=float), axis=1)))]][:n]
    D = np.linalg.norm(cams[:, None, :] - cams[None], axis=2)
    # every set (a ring of 16 has 560 of 3): the one whose CLOSEST pair is farthest apart -- greedy
    # picking takes two opposite views first and crowds the third
    chosen = max(itertools.combinations(range(len(plan)), n),
                 key=lambda c: (min(D[a, b] for a, b in itertools.combinations(c, 2)),
                                sum(D[a, b] for a, b in itertools.combinations(c, 2))))
    return [plan[k] for k in sorted(chosen)]


def low_views(T0, T_tool0_cam, pivot, specs):
    """tool0 targets LOOKING UP at `pivot` (the user, 2026-11-06: "the socket estimate is biased pitched down,
    add a view of the socket from a lower angle that looks upwards towards the socket"). Each spec
    {elevation_deg, azimuth_deg}: the camera swung rigidly about the pivot -- first `azimuth_deg` about the
    vertical through it, then in that vertical plane -- until its line of sight to the pivot rises
    `elevation_deg` above horizontal. The distance is kept, and the pivot stays where it was in the image (a
    rigid turn about it), so a view framed past a held part stays framed."""
    cam = np.asarray(T0, dtype=float) @ np.asarray(T_tool0_cam, dtype=float)
    p = np.asarray(pivot, dtype=float)[:3]
    a = p - cam[:3, 3]
    a /= np.linalg.norm(a)
    P = translation_matrix(p)
    out = []
    for spec in specs:
        az = np.radians(float(spec.get('azimuth_deg', 0.0) or 0.0))
        el = np.radians(float(spec.get('elevation_deg', 15.0)))
        Rz = Rotation.from_rotvec([0.0, 0.0, az])
        a1 = Rz.apply(a)
        hz = np.array([a1[0], a1[1], 0.0])
        if np.linalg.norm(hz) < 1e-6:
            continue                                   # looking straight down: no vertical plane to swing in
        hz /= np.linalg.norm(hz)
        a2 = np.cos(el) * hz + np.array([0.0, 0.0, np.sin(el)])
        axis = np.cross(a1, a2)
        ang = float(np.arctan2(np.linalg.norm(axis), np.dot(a1, a2)))
        R = Rz if ang < 1e-9 else Rotation.from_rotvec(axis / np.linalg.norm(axis) * ang) * Rz
        M = np.eye(4)
        M[:3, :3] = R.as_matrix()
        T_cam = P @ M @ inverse(P) @ cam
        out.append((f'low view: looking up {np.degrees(el):+.0f} deg, azimuth {np.degrees(az):+.0f} deg',
                    T_cam @ inverse(np.asarray(T_tool0_cam, dtype=float))))
    return out


def _unhide(robot, plan, occlusion, label):
    """`plan` [(name, T_base_tool0)] with each view turned (aim_view) so the tool does not hide the part
    (`occlusion`: {'K', 'size', 'part_pts' (base), 'ac'}); a view no turn clears is left out, said why."""
    K, size, pts, ac = occlusion['K'], occlusion['size'], occlusion['part_pts'], occlusion['ac']
    mask = tool_mask(robot, K, size)
    out = []
    for name, T in plan:
        a, T2, vis, ins = aim_view(robot, K, size, mask, T, pts, ac)
        if a is None:
            log.info('%s: %s left out -- the tool hides the part there (%.0f%% clear%s) and no turn within %.0f deg '
                     'clears it.', label, name, 100 * vis, '' if ins else ', part of it off the image', ac['max_deg'])
            continue
        if T2 is not None:
            log.info('%s: %s turned %.1f deg so the tool does not hide the part (%.0f%% clear before).', label, name,
                     np.degrees(a), 100 * vis)
            T = T2
        out.append((name, T))
    return out


def _occlusion_at(occlusion, T_base_obj, part, cfg):
    """`occlusion` ({'K', 'size', 'ac'}) with the part's CAD points placed at T_base_obj (base) -- or None."""
    if occlusion is None or T_base_obj is None:
        return None
    from ..robot import tool_geometry
    mesh = P6.cad_mesh(cfg, part, name=P6.OBJECTS[part])
    if mesh is None:
        return None
    pts = tool_geometry.read_ply(mesh[0])[0] * mesh[1]
    if len(pts) > 600:
        pts = pts[np.linspace(0, len(pts) - 1, 600).astype(int)]
    T = np.asarray(T_base_obj, dtype=float)
    return dict(occlusion, part_pts=(T[:3, :3] @ pts.T).T + T[:3, 3])


def orbit_views(robot, camera, pivot, oc, confirm=None, label='orbit', on_view=None, occlusion=None):
    """[(joints, Frame)] from an orbit of the camera about `pivot` (base frame), the arm back where
    it started; [] when it cannot run (too few views reachable, declined). `on_view(view)` is called
    with each view as it is taken (estimate_part sends it to the estimator then, while the arm moves on).
    `occlusion` ({'K', 'size', 'part_pts', 'ac'}): every view turned first so the gripper and the held part do not
    hide the part looked at (_unhide)."""
    from ..apps.splat_scan import check_plan
    from ..apps.splat_scan import orbit_views as plan_orbit
    arm = robot.arm
    q0 = np.asarray(arm.q(), dtype=float)
    T0 = arm.fk(q0)
    cam0 = (T0 @ robot.T_tool0_cam)[:3, 3]
    plan = plan_orbit(T0, inverse(T0) @ np.append(pivot, 1.0), inverse(T0) @ np.append(cam0, 1.0), oc['tilts'], oc['pans'])
    if occlusion is not None:
        plan = _unhide(robot, plan, occlusion, label)
    quiet = urlog.get('arm')
    level = quiet.level
    quiet.setLevel(50)
    try:
        plan = check_plan(arm, q0, T0, plan, robot.T_tool0_fingertip, oc['bench_z'], oc['clearance_m'])
    finally:
        quiet.setLevel(level)
    if not plan:
        log.warning('%s: too few views reachable from here -- this view only.', label)
        return []
    if oc.get('max_views') is not None and len(plan) > oc['max_views']:
        plan = _spread(plan, robot.T_tool0_cam, cam0, oc['max_views'])
        log.info('%s: the %d most spread of the reachable views (orbit max_views): %s.', label, len(plan),
                 ', '.join(n for n, _ in plan))
    # THE LOW VIEWS, after the ring and always kept (not thinned by max_views): the whole walk checked again
    # with them on the end; one that cannot be reached is left out, said why.
    if oc.get('low'):
        low = low_views(T0, robot.T_tool0_cam, pivot, oc['low'])
        if occlusion is not None:
            low = _unhide(robot, low, occlusion, label)
        quiet.setLevel(50)
        try:
            full = check_plan(arm, q0, T0, list(plan) + low, robot.T_tool0_fingertip, oc['bench_z'], oc['clearance_m'])
        finally:
            quiet.setLevel(level)
        kept = [n for n, _ in (full or []) if n.startswith('low view')]
        if full is not None and kept:
            plan = full
            log.info('%s: + %s.', label, ', '.join(kept))
        else:
            log.warning('%s: no low view reachable from here (%s) -- the ring views only.', label,
                        ', '.join(n for n, _ in low) or 'none planned')
    if confirm is not None and not confirm(f'{label}: orbit for {len(plan)} more views'):
        log.info('%s: orbit declined -- this view only.', label)
        return []
    return _take_views(robot, camera, T0, plan, oc, label, on_view)


def _take_views(robot, camera, T0, plan, oc, label, on_view=None):
    """[(joints, Frame)]: the checked `plan` [(name, T_base_tool0)] walked in straight lines, guarded (oc['guard_n']),
    a still view at each, and back to `T0`."""
    arm = robot.arm
    views = []
    arm.zero_ft()
    arm.add_guard(lambda: arm.force() > oc['guard_n'])
    try:
        for k, (name, T) in enumerate(plan, start=1):
            if not arm.move_l(T, label=f'{label} {name}', caps=oc['caps']):
                log.error('%s: the move to view %d stopped short; using what was seen.', label, k)
                break
            got = still_view(camera, arm, oc['frames'], oc['settle_s'])     # waits only until still
            if got is None:
                log.warning('  %s view %d: the arm moved through the exposure; skipped.', label, k)
                continue
            views.append(got)
            if on_view is not None:
                on_view(got)
        if not arm.move_l(T0, label=f'{label}: back', caps=oc['caps']):
            log.error('%s: the move back stopped short.', label)
    finally:
        arm.clear_guards()
    return views


# ------------------------------------------------- a small scan for the scene, from the socket view
# THE SCENE FROM MORE THAN ONE LOOK (the user, 2026-11-13: "do a small scan at initial socket view to increase the
# range and accuracy of the scene"). The stand-off is planned round what THIS run's camera saw with the gripper
# EMPTY (robot/world.py: a frame taken with a part in the hand only clears, it occupies nothing) -- on a two-stage
# run that is the ONE coarse view of the socket (2026-11-13 10:32: "172 occupied voxels seen this run"). From the
# same pose, before the pick:
#   the RING   the camera swung about the socket (tilts_deg, pans: an orbit's views) -- the fixture read from
#              several sides and a baseline apart: what one view's depth gets wrong (shadows, flying pixels at
#              edges) the others carve away, and its sides are seen
#   the LOOKS  the camera turned about ITS OWN centre, look_deg toward `looks` directions round its line of sight --
#              no parallax, a wider field: what is beside, above and below the fixture, where the arm goes next
# Each still view goes into the world as every frame does (the camera's listener); nothing is estimated from them.
def scan_cfg(cfg, override=None):
    """assembly.visual_target.scene_scan over pose6d.orbit (its speed, settle, frames, clearance and guard), as
    _orbit_cfg gives it, + 'look' (rad) and 'looks'. Off unless enabled there."""
    o = dict(override or {})
    oc = _orbit_cfg(cfg, {'tilts_deg': [12.0], 'pans': 4, 'max_views': None, 'low_views': [],
                          **{k: v for k, v in o.items() if k not in ('look_deg', 'looks')}, 'enabled': True})
    oc['enabled'] = bool(o.get('enabled', False))
    oc['look'] = np.radians(float(o.get('look_deg', 20.0)))
    oc['looks'] = int(o.get('looks', 4))
    return oc


def look_views(T0, T_tool0_cam, look_rad, n):
    """tool0 targets: the camera turned `look_rad` about its own centre toward `n` directions round its line of
    sight (0 deg: about its x, the image's horizontal -- up or down; 90 deg: left or right)."""
    Tc = np.asarray(T_tool0_cam, dtype=float)
    out = []
    for j in range(max(0, int(n))):
        th = 2.0 * np.pi * j / n
        R = np.eye(4)
        R[:3, :3] = Rotation.from_rotvec(look_rad * np.array([np.cos(th), np.sin(th), 0.0])).as_matrix()
        out.append((f'look {np.degrees(look_rad):.0f} deg, toward {np.degrees(th):.0f} deg',
                    np.asarray(T0, dtype=float) @ Tc @ R @ inverse(Tc)))
    return out


def scene_scan(robot, camera, pivot, sc, confirm=None, label='scene scan'):
    """[(joints, Frame)] of a small scan from where the arm is, for the collision scene (scan_cfg): a ring about
    `pivot` (base frame) and looks about the camera's own centre; each view the arm cannot reach in a straight
    line, inside its limits and clear of the bench, is left out. The arm back where it started. [] when off,
    declined, or nothing is reachable."""
    from ..apps.splat_scan import check_plan
    from ..apps.splat_scan import orbit_views as plan_orbit
    if not sc.get('enabled'):
        return []
    arm = robot.arm
    q0 = np.asarray(arm.q(), dtype=float)
    T0 = arm.fk(q0)
    cam0 = (T0 @ robot.T_tool0_cam)[:3, 3]
    plan = []
    if sc['pans'] > 0 and len(sc['tilts']):
        plan += plan_orbit(T0, inverse(T0) @ np.append(np.asarray(pivot, dtype=float)[:3], 1.0),
                           inverse(T0) @ np.append(cam0, 1.0), sc['tilts'], sc['pans'])
    if sc['looks'] > 0 and sc['look'] > 0.0:
        plan += look_views(T0, robot.T_tool0_cam, sc['look'], sc['looks'])
    if not plan:
        return []
    n_planned = len(plan)
    quiet = urlog.get('arm')
    level = quiet.level
    quiet.setLevel(50)
    try:
        plan = check_plan(arm, q0, T0, plan, robot.T_tool0_fingertip, sc['bench_z'], sc['clearance_m'])
    finally:
        quiet.setLevel(level)
    if not plan:
        log.warning('%s: too few of its %d views are reachable from here -- the scene is this view only.', label,
                    n_planned)
        return []
    if confirm is not None and not confirm(f'{label}: {len(plan)} more views for the scene'):
        log.info('%s: declined -- the scene is this view only.', label)
        return []
    t0 = time.monotonic()
    views = _take_views(robot, camera, T0, plan, sc, label)
    log.info('%s: %d of %d views taken in %.1f s (%s).', label, len(views), n_planned, time.monotonic() - t0,
             '; '.join(n for n, _ in plan))
    return views


def estimate_part(cfg, robot, camera, part, confirm=None, label=None, prior=None, orbit=None, hints=None,
                  occlusion=None):
    """(the service's reply, [(joints, Frame)] used) for `part` (perception/pose6d.py PLUG, SOCKET,
    RJ45 or RJ45_SOCKET) from where the arm is plus an orbit about it; (None, views) if not found.

    `prior` (T_base_obj, e.g. the socket from a recorded mate): the first view refines from it
    (its projection boxes the part) before searching the whole image; found in neither, the orbit
    still runs about it and the views together decide. Every view and reply is kept (save_views).
    `orbit`: keys over pose6d.orbit for this part (_orbit_cfg)."""
    label = label or f'6D pose: the {part}'
    oc = _orbit_cfg(cfg, orbit)
    svc = P6.service(cfg)
    replies = []
    first = still_view(camera, robot.arm, oc['frames'], oc['settle_s'])
    if first is None:
        log.error('%s: the arm was moving.', label)
        return None, []
    views = [first]
    try:
        r0 = {'found': False}
        if prior is not None:
            r0 = svc.estimate(part, [first[1]], prior=prior)
            replies.append(('first view, from the prior', r0))
        if prior is not None and r0.get('found'):
            log.info('%s: found in the first view from the recorded pose, score %.2f (%s); %.1f mm from it.', label,
                     r0['score'], _terms(r0), 1000 * np.linalg.norm(r0['T_base_obj'][:3, 3] - prior[:3, 3]))
        elif prior is not None:
            log.warning('%s: not found from the recorded pose in the first view (%s) -- searching the image.',
                        label, r0.get('why') or _terms(r0))
        if not r0.get('found'):
            r0 = svc.estimate(part, [first[1]])
            replies.append(('first view, searched', r0))
        if r0.get('found') and part == P6.plug_part(cfg):
            r0 = _lying_flat(cfg, svc, part, first[1], r0, replies, label)
        if r0.get('found'):
            T0 = r0['T_base_obj']
            log.info('%s: found in the first view, score %.2f (%s).', label, r0['score'], _terms(r0))
        elif prior is not None and oc['enabled']:
            T0 = np.asarray(prior, dtype=float)
            log.warning('%s: not found in the first view (%s) -- orbiting about the recorded pose anyway; the '
                        'views together decide.', label, r0.get('why') or _terms(r0))
        else:
            log.error('%s: not found in the first view (%s).', label, r0.get('why') or _terms(r0))
            # A CANDIDATE THAT FITTED BUT MISSED THE GATE, for the caller to look at closer (`hints`): on
            # 2026-11-04 13:53 the plug lay against the finger, its mask took the cable along, and the
            # fit -- in the right place -- scored IoU 0.69.
            if hints is not None:
                best = max((v for v in r0.get('views', []) if v.get('T_base_obj') is not None),
                           key=lambda v: v.get('score', 0.0), default=None)
                if best is not None:
                    hints.append((np.asarray(best['T_base_obj'], dtype=float), best))
            return None, views
        if not oc['enabled']:
            _passed(label, r0, svc, 'the first view')
            return r0, views
        pivot = T0[:3, :3] @ P6.CENTRE_M[part] + T0[:3, 3]
        # EACH VIEW TO THE ESTIMATOR AS IT IS TAKEN (the user, 2026-11-04): refined on the server while
        # the arm drives to the next, the joint pose asked for once the last is in -- the same estimate
        # as all of them sent at the end (pose6d_server session ops), without the wait. The session
        # opens with the first orbit view, so an orbit that takes none costs nothing.
        ses = []

        def on_view(got):
            if not ses:
                ses.append(svc.session(part, prior=T0))
                ses[0].add(first[1])
            ses[0].add(got[1])
        t_orbit = time.monotonic()
        views = [first] + orbit_views(robot, camera, pivot, oc, confirm, label, on_view=on_view,
                                      occlusion=_occlusion_at(occlusion, T0, part, cfg))
        if len(views) == 1:
            if r0.get('found'):
                _passed(label, r0, svc, 'the first view (no orbit view reached)')
            return (r0 if r0.get('found') else None), views
        t_wait = time.monotonic()
        r = ses[0].finish()
        log.info('%s: the orbit took %.1f s; the estimate was ready %.1f s after the arm was back.', label,
                 t_wait - t_orbit, time.monotonic() - t_wait)
        replies.append(('all views', r))
        if not r.get('found'):
            log.error('%s: the %d views together fail the gate (%s) -- not trusted.', label, len(views), _terms(r))
            return None, views
        gap = np.linalg.norm(r['T_base_obj'][:3, 3] - T0[:3, 3])
        log.info('%s: %d of %d views together, score %.2f (%s); %.1f mm from the first view\'s estimate.',
                 label, r['n_used'], len(views), r['score'], _terms(r), 1000 * gap)
        _passed(label, r, svc, f"{r['n_used']} of {len(views)} views fused")
        return r, views
    finally:
        save_views(cfg, label, views, replies, prior)


# ------------------------------------------------- looking past the part in the hand
# THE HELD PLUG IN THE SOCKET VIEW (the user, 2026-11-04): with the connector in the hand, the
# socket views put the socket mid-image and the plug -- rigid on the camera, ~0.2 m in front of
# it -- stood up from the bottom edge into it (data/pose6d/20261104_071018_*: its tip at v ~400 px,
# the socket's lower edge at ~410). The camera is pitched about its own centre until the socket's
# CAD, projected from its last estimate, sits `margin_px` above the plug's; then looked at again and
# re-aimed from what that view measures (servoing on the estimate) until the correction is small.
# An orbit about the socket from there keeps it at that place in the image.

def _px(K, T_cam_x, points):
    """(u, v) of `points` (N, 3, in frame x) seen from a camera at T_cam_x; those in front only."""
    p = points @ T_cam_x[:3, :3].T + T_cam_x[:3, 3]
    p = p[p[:, 2] > 0.02]
    uv = p @ np.asarray(K, dtype=float).T
    return uv[:, :2] / uv[:, 2:3]


def _rot_x(a):
    T = np.eye(4)
    c, s = np.cos(a), np.sin(a)
    T[1:3, 1:3] = [[c, -s], [s, c]]
    return T


def held_points(held):
    """The held part's CAD vertices in tool0 (robot/held_part.HeldPart)."""
    from ..robot import tool_geometry
    p = tool_geometry.read_ply(held.mesh_path)[0] * held.scale
    return p @ held.T_tool0_obj[:3, :3].T + held.T_tool0_obj[:3, 3]


def aim_cfg(cfg, aim):
    """assembly.visual_target.aim_past_held, with the orbit's speed, frames and bench clearance."""
    a = dict(aim or {})
    oc = _orbit_cfg(cfg)
    return {'enabled': bool(a.get('enabled', False)), 'margin_px': float(a.get('margin_px', 15.0)),
            'edge_px': float(a.get('edge_px', a.get('top_margin_px', 30.0))),
            'max_deg': float(a.get('max_deg', a.get('max_pitch_deg', 25.0))),
            'min_visible': float(a.get('min_visible', 0.95)),
            'orbit': bool(a.get('orbit', True)),
            'servo_iters': int(a.get('servo_iters', 3)), 'tol_deg': float(a.get('tol_deg', 1.0)),
            **{k: oc[k] for k in ('caps', 'frames', 'settle_s', 'bench_z', 'clearance_m')}}


# ------------------------------------------------- what the tool hides from the wrist camera
# THE GRIPPER AND THE HELD PART, IN THE IMAGE (the user, 2026-11-12: "update the socket viewing prior to approach to
# take into account occlusion from the gripper and held connector"). Both are fixed in the camera's frame (all on
# the flange), so their silhouette is one mask, whatever the arm does: the 2F-85 as tool_geometry's view envelope
# (its housing and fingers closed on the part, and the V3's knuckles and outer links), the held part as its CAD's
# convex outline. A view sees the socket when its CAD's outline lies inside the image (edge_px in from every edge)
# and at least min_visible of it is clear of that mask grown by margin_px. ANY DIRECTION: the D405 on its own mount
# (2026-11-12) has the gripper at the TOP of the image, where the D415 had it at the bottom -- the rule this replaced
# ("the socket above the held part in the image") could then never be met, and the refine viewed from where it was.

_MASK_SCALE = 4                       # the masks at 1/4 of the image: ~1 px of the real one is plenty here


def tool_mask(robot, K, size):
    """(H/4, W/4) bool: the image's pixels the gripper and the held part cover (the camera on the flange)."""
    from ..robot import tool_geometry as G
    w, h = int(size[0]), int(size[1])
    sc = _MASK_SCALE
    m = np.zeros((h // sc + 1, w // sc + 1), np.uint8)
    T_cam_tool0 = inverse(robot.T_tool0_cam)
    K = np.asarray(K, dtype=float)
    tip = float(robot.T_tool0_fingertip[2, 3])
    spheres = (G.gripper_spheres(tip, open_half_m=0.006)                      # closed on a part
               + G.gripper_view_spheres(tip)[len(G.gripper_spheres(tip)):])   # the V3's knuckles and outer links
    for c, r in spheres:
        pc = T_cam_tool0[:3, :3] @ np.asarray(c) + T_cam_tool0[:3, 3]
        if pc[2] <= 0.02:
            continue
        uv = K @ pc
        cv2.circle(m, (int(uv[0] / uv[2] / sc), int(uv[1] / uv[2] / sc)), max(1, int(K[0, 0] * r / pc[2] / sc)), 1, -1)
    if getattr(robot, 'held', None) is not None:
        uv = _px(K, T_cam_tool0, held_points(robot.held))
        if len(uv) >= 3:
            cv2.fillConvexPoly(m, cv2.convexHull((uv / sc).astype(np.int32)), 1)
    return m.astype(bool)


def view_of(K, size, mask, T_base_cam, part_pts, margin_px, edge_px):
    """(visible fraction, inside): of the part's outline (its CAD points, base) seen from T_base_cam, how much is
    clear of the tool's mask grown by margin_px, and whether all of it is edge_px inside the image."""
    w, h = int(size[0]), int(size[1])
    uv = _px(K, inverse(T_base_cam), part_pts)
    if len(uv) < 3:
        return 0.0, False
    inside = bool(uv[:, 0].min() >= edge_px and uv[:, 1].min() >= edge_px
                  and uv[:, 0].max() <= w - edge_px and uv[:, 1].max() <= h - edge_px)
    sc = _MASK_SCALE
    part = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(part, cv2.convexHull(np.clip(uv / sc, -1e4, 1e4).astype(np.int32)), 1)
    n = int(part.sum())
    if n == 0:
        return 0.0, inside
    k = max(1, int(round(margin_px / sc)))
    grown = cv2.dilate(mask.astype(np.uint8), np.ones((2 * k + 1, 2 * k + 1), np.uint8)).astype(bool)
    return 1.0 - float((part.astype(bool) & grown).sum()) / n, inside


def visible_fraction(K, size, mask, T_base_cam, part_pts):
    """Of the part's outline (its CAD points' convex outline, base, seen from T_base_cam), the fraction that is in
    the image and clear of the tool's mask (tool_mask); 0 when it is behind the camera."""
    uv = _px(K, inverse(T_base_cam), part_pts)
    if len(uv) < 3:
        return 0.0
    sc = _MASK_SCALE
    hull = cv2.convexHull(uv.astype(np.float32))
    area = float(cv2.contourArea(hull)) / (sc * sc)
    if area < 1.0:
        return 0.0
    part = np.zeros(mask.shape, np.uint8)
    cv2.fillConvexPoly(part, np.clip(hull / sc, -1e4, 1e4).astype(np.int32), 1)
    return min(1.0, float((part.astype(bool) & ~mask).sum()) / area)


def _turn(ax, ay):
    """The camera turned about its own x by ax, then its y by ay (rad), about its centre."""
    T = np.eye(4)
    T[:3, :3] = Rotation.from_euler('xy', [ax, ay]).as_matrix()
    return T


def aim_view(robot, K, size, mask, T_base_tool0, part_pts, ac, reach=None):
    """(turn rad, T_base_tool0, visible, inside) -- the least turn of the camera about its own centre, across its
    line of sight in any direction, within max_deg, that shows the part (view_of: min_visible clear of the tool,
    inside the image) and that `reach(T)` accepts (None: any); (0, None, ...) when this view already does; (None,
    None, ...) when no turn does. The tool's mask is fixed in the image, so only the part moves in it."""
    T_cam0 = np.asarray(T_base_tool0, dtype=float) @ robot.T_tool0_cam
    vis0, in0 = view_of(K, size, mask, T_cam0, part_pts, ac['margin_px'], ac['edge_px'])
    if in0 and vis0 >= ac['min_visible']:
        return 0.0, None, vis0, in0
    lim = np.radians(ac['max_deg'])
    g = np.radians(np.arange(-ac['max_deg'], ac['max_deg'] + 1e-9, 1.0))
    cands = sorted(((ax, ay) for ax in g for ay in g if np.hypot(ax, ay) <= lim + 1e-9), key=lambda t: np.hypot(*t))
    tried = 0
    for ax, ay in cands:
        T_cam = T_cam0 @ _turn(ax, ay)
        vis, ins = view_of(K, size, mask, T_cam, part_pts, ac['margin_px'], ac['edge_px'])
        if not (ins and vis >= ac['min_visible']):
            continue
        T = T_cam @ inverse(robot.T_tool0_cam)
        tried += 1
        if reach is None or reach(T):
            return float(np.hypot(ax, ay)), T, vis, ins
        if tried >= 40:                          # reachability is the slow test: the 40 least turns that show it
            break
    return None, None, vis0, in0


def aim_past_held(robot, K, T_base_socket, socket_pts, ac, size=None):
    """(turn rad, T_base_tool0) from where the arm is: aim_view, reachable on a straight line
    (splat_scan.check_plan); (0, None) when no turn is needed, (None, None) when none does it."""
    from ..apps.splat_scan import check_plan
    arm = robot.arm
    q0 = np.asarray(arm.q(), dtype=float)
    T0 = arm.fk(q0)
    size = size or (int(round(2 * K[0, 2])), int(round(2 * K[1, 2])))
    S = (np.asarray(T_base_socket)[:3, :3] @ socket_pts.T).T + np.asarray(T_base_socket)[:3, 3]
    mask = tool_mask(robot, K, size)
    a, T, vis, ins = aim_view(robot, K, size, mask, T0, S, ac,
                              reach=lambda Tv: bool(check_plan(arm, q0, T0, [('aim past the held part', Tv)],
                                                               robot.T_tool0_fingertip, ac['bench_z'],
                                                               ac['clearance_m'])))
    ac['_last'] = {'visible': vis, 'inside': ins}
    return a, T


def view_past_held(cfg, robot, camera, part, prior, ac, label):
    """The arm turned, from where it is, so the held part does not hide `part` (see above): aimed
    from `prior` (its last estimate, base), then re-aimed from each new view's estimate -- at most
    `servo_iters` moves, until the correction is under `tol_deg`. The latest estimate of `part`
    (T_base_obj, `prior` if none was had); the arm stays at the last aim."""
    from ..robot import tool_geometry
    mesh = P6.cad_mesh(cfg, part, name=P6.OBJECTS[part])
    if robot.held is None or mesh is None or camera is None:
        return prior
    socket_pts = tool_geometry.read_ply(mesh[0])[0] * mesh[1]
    svc = P6.service(cfg)
    K = np.asarray(camera.K, dtype=float)
    T_obj = np.asarray(prior, dtype=float)
    quiet = urlog.get('arm')
    for it in range(1, int(ac['servo_iters']) + 1):
        level = quiet.level
        quiet.setLevel(50)
        try:
            a, T = aim_past_held(robot, K, T_obj, socket_pts, ac, size=(camera.width, camera.height))
        finally:
            quiet.setLevel(level)
        seen = ac.get('_last', {})
        if a is None:
            log.warning('%s: no reachable turn within %.0f deg shows the %s clear of the gripper and the %s in the '
                        'hand (%.0f%% clear here%s) -- viewing from here.', label, ac['max_deg'], part, robot.held.name,
                        100 * seen.get('visible', 0.0), '' if seen.get('inside', True) else ', part of it off the image')
            return T_obj
        if T is None or abs(a) < np.radians(ac['tol_deg']):
            log.info('%s: the %s is %s the gripper and the %s in the hand%s.', label, part,
                     'clear of' if T is None else 'nearly clear of', robot.held.name,
                     '' if it == 1 else f' after {it - 1} re-aim(s)')
            return T_obj
        log.info('%s: turning the camera %.1f deg so the gripper and the %s in the hand do not hide the %s '
                 '(%.0f%% clear before; aim %d, from %s).', label, np.degrees(a), robot.held.name, part,
                 100 * seen.get('visible', 0.0), it, 'its last estimate' if it == 1 else 'this view')
        if not robot.arm.move_l(T, label=f'{label}: aim past the held part', caps=ac['caps']):
            log.error('%s: the aim move stopped short.', label)
            return T_obj
        got = still_view(camera, robot.arm, ac['frames'], ac['settle_s'])
        if got is None:
            return T_obj
        r = svc.estimate(part, [got[1]], prior=T_obj)
        if not r.get('found'):
            log.warning('%s: not found after the aim (%s) -- keeping the aim from the last estimate.', label,
                        r.get('why') or _terms(r))
            return T_obj
        log.info('%s: after aim %d, %.1f mm from the estimate it was aimed from (%s).', label, it,
                 1000.0 * np.linalg.norm(r['T_base_obj'][:3, 3] - T_obj[:3, 3]), _terms(r))
        T_obj = np.asarray(r['T_base_obj'], dtype=float)
    return T_obj


# ------------------------------------------------- a closer look at the part, servoed
# THE CONNECTOR CLOSER, BEFORE THE PICK (the user, 2026-11-04): the scan sees the plug from ~0.43 m,
# near the top of the image (v ~124 px on 2026-11-04 08:11) -- a few hundred pixels of it. The camera
# is brought `distance_mm` from the plug's middle along its present line of sight to it, the plug
# centred, and looks; the estimate from that view re-aims it (servoing on the estimate), until a view
# agrees with the estimate it was aimed from to tol_mm / tol_deg, or servo_iters looks are spent.
# Depth is used: 0.30 m was still inside what the D415 read (the D405 reads from ~7 cm).

def close_cfg(cfg):
    """pose6d.close_view, with the orbit's speed, frames and bench clearance."""
    c = dict(cfg.section('pose6d') or {}) if cfg.get('pose6d') else {}
    a = dict(c.get('close_view') or {})
    oc = _orbit_cfg(cfg)
    return {'enabled': bool(a.get('enabled', False)), 'distance_m': float(a.get('distance_mm', 300.0)) / 1000.0,
            'max_distance_m': float(a.get('max_distance_mm', 380.0)) / 1000.0,
            'servo_iters': int(a.get('servo_iters', 3)), 'tol_m': float(a.get('tol_mm', 3.0)) / 1000.0,
            'tol_rad': np.radians(float(a.get('tol_deg', 3.0))),
            'max_shift_m': float(a.get('max_shift_mm', 15.0)) / 1000.0,
            'max_shift_rad': np.radians(float(a.get('max_shift_deg', 20.0))),
            **{k: oc[k] for k in ('caps', 'frames', 'settle_s', 'bench_z', 'clearance_m')}}


def close_view_pose(robot, centre, dist):
    """tool0 for the camera `dist` from `centre` (base), on its present line of sight to it, aimed at it
    (look_at: its roll kept as near as the new direction allows)."""
    from ..transforms import look_at
    T_cam = robot.arm.fk(robot.arm.q()) @ robot.T_tool0_cam
    ray = np.asarray(centre, dtype=float) - T_cam[:3, 3]
    ray /= np.linalg.norm(ray)
    return look_at(np.asarray(centre, dtype=float) - dist * ray, centre, T_cam) @ inverse(robot.T_tool0_cam)


def servo_close_view(cfg, robot, camera, part, prior, sc, label, max_shift=None):
    """(reply, [(joints, Frame)]): `part` looked at from close up (above), servoing on its estimate,
    starting from `prior` (T_base_obj). The reply is the last view's that passed the gate and stayed
    within max_shift of `prior`; None (said why) when none did -- the caller keeps its own. The arm
    stays at the last view."""
    from ..apps.splat_scan import check_plan
    arm = robot.arm
    svc = P6.service(cfg)
    T_obj, best, views, replies = np.asarray(prior, dtype=float), None, [], []
    try:
        for it in range(1, sc['servo_iters'] + 1):
            centre = T_obj[:3, :3] @ P6.CENTRE_M[part] + T_obj[:3, 3]
            T = None
            quiet = urlog.get('arm')
            level = quiet.level
            quiet.setLevel(50)
            try:
                q0 = np.asarray(arm.q(), dtype=float)
                for d in np.arange(sc['distance_m'], sc['max_distance_m'] + 1e-9, 0.02):
                    cand = close_view_pose(robot, centre, d)
                    if check_plan(arm, q0, arm.fk(q0), [('close view', cand)], robot.T_tool0_fingertip,
                                  sc['bench_z'], sc['clearance_m']):
                        T = cand
                        break
            finally:
                quiet.setLevel(level)
            if T is None:
                log.warning('%s: no reachable close view within %.0f mm of the %s -- %s.', label,
                            1000 * sc['max_distance_m'], part, 'keeping the last' if best else 'the scan stands')
                break
            cam_d = np.linalg.norm((T @ robot.T_tool0_cam)[:3, 3] - centre)
            log.info('%s: close view %d, the camera %.0f mm from the %s, aimed at %s.', label, it, 1000 * cam_d,
                     part, 'the scan\'s estimate' if it == 1 else 'the last view\'s')
            if not arm.move_l(T, label=f'{label}: close view {it}', caps=sc['caps']):
                log.error('%s: the move to the close view stopped short.', label)
                break
            got = still_view(camera, arm, sc['frames'], sc['settle_s'])
            if got is None:
                break
            views.append(got)
            r = svc.estimate(part, [got[1]], prior=T_obj)
            replies.append((f'close view {it}', r))
            if not r.get('found'):
                log.warning('%s: not found in close view %d (%s).', label, it, r.get('why') or _terms(r))
                break
            d_lin, d_ang = pose_error(np.asarray(prior, dtype=float), r['T_base_obj'])
            if P6.SYMMETRY[part] == 'axis_z':        # round: its turn about the axis is a convention
                d_ang = float(np.arccos(np.clip(np.asarray(prior)[:3, 2] @ r['T_base_obj'][:3, 2], -1.0, 1.0)))
            lim_m, lim_rad = max_shift if max_shift is not None else (sc['max_shift_m'], sc['max_shift_rad'])
            if d_lin > lim_m or d_ang > lim_rad:
                log.warning('%s: close view %d puts it %.1f mm / %.1f deg from the scan -- over pose6d.close_view.'
                            'max_shift_mm/_deg, not trusted.', label, it, 1000 * d_lin, np.degrees(d_ang))
                break
            log.info('%s: close view %d, score %.2f (%s); %.1f mm / %.1f deg from the scan.', label, it,
                     r['score'], _terms(r), 1000 * d_lin, np.degrees(d_ang))
            best = r
            # CONVERGED when the view agrees with the estimate it was aimed from: aiming again would
            # look from (nearly) the same place
            c_lin, c_ang = pose_error(T_obj, r['T_base_obj'])
            if P6.SYMMETRY[part] == 'axis_z':
                c_ang = float(np.arccos(np.clip(T_obj[:3, 2] @ r['T_base_obj'][:3, 2], -1.0, 1.0)))
            T_obj = np.asarray(r['T_base_obj'], dtype=float)
            if c_lin < sc['tol_m'] and c_ang < sc['tol_rad']:
                log.info('%s: close view %d agrees with the estimate it was aimed from (%.1f mm / %.1f deg) -- '
                         'converged.', label, it, 1000 * c_lin, np.degrees(c_ang))
                break
        if best is not None:
            _passed(label, best, svc, 'the close view')
        return best, views
    finally:
        save_views(cfg, label, views, replies, prior)


def plug_tilt_deg(T_base_obj):
    """How far the plug's axis (its model z) stands off the base plane, deg."""
    return float(np.degrees(np.arcsin(min(1.0, abs(float(np.asarray(T_base_obj, dtype=float)[2, 2]))))))


def _lying_flat(cfg, svc, part, frame, r, replies, label, headings=12):
    """A plug on the table lies on it: an estimate standing more than pose6d.max_lying_tilt_deg off the
    base plane (null: no check) is re-fitted from FLAT starts -- its centre kept, the axis level at
    `headings` headings round -- and the best of those that pass the gate wins; none passing, the
    estimate is not trusted. 2026-11-03: the plug pointing almost straight away from the wrist camera
    showed only its round head, and the search stood it up on end, nose up."""
    c = dict(cfg.section('pose6d') or {}) if cfg.get('pose6d') else {}
    limit = c.get('max_lying_tilt_deg', 25.0)
    tilt = plug_tilt_deg(r['T_base_obj'])
    if limit is None or tilt <= float(limit):
        return r
    T = np.asarray(r['T_base_obj'], dtype=float)
    centre = T[:3, :3] @ P6.CENTRE_M[part] + T[:3, 3]
    log.warning('%s: the estimate stands %.0f deg off the table (pose6d.max_lying_tilt_deg %.0f) -- a plug lying '
                'there cannot; re-fitting from %d level headings.', label, tilt, float(limit), headings)
    best = None
    for a in np.linspace(0.0, 2.0 * np.pi, int(headings), endpoint=False):
        z = np.array([np.cos(a), np.sin(a), 0.0])
        x = np.array([0.0, 0.0, 1.0])
        R = np.column_stack([x, np.cross(z, x), z])
        prior = np.eye(4)
        prior[:3, :3] = R
        prior[:3, 3] = centre - R @ P6.CENTRE_M[part]
        rr = svc.estimate(part, [frame], prior=prior)
        if rr.get('found') and plug_tilt_deg(rr['T_base_obj']) <= float(limit) and (
                best is None or rr['score'] > best['score']):
            best = rr
    replies.append(('first view, level re-fit', best or {'found': False}))
    if best is None:
        log.error('%s: no level fit passes the gate -- not trusted.', label)
        return {'found': False, 'why': f'stood {tilt:.0f} deg off the table; no level fit passed the gate'}
    log.info('%s: level re-fit, score %.2f (%s), %.0f deg off the table.', label, best['score'], _terms(best),
             plug_tilt_deg(best['T_base_obj']))
    return best


def save_views(cfg, label, views, replies, prior=None):
    """One estimate's views (as the splat scan writes them: rgb, depth_m, K, T_base_cam, joints_rad)
    and the service's replies, under <data_dir>/pose6d/<time>_<label>/ -- to look at a failure, and
    re-run the estimator on it, without the robot. Best-effort: it never fails the run."""
    import json
    import os
    import re
    try:
        d = os.path.join(cfg.get('data_dir', 'data'), 'pose6d',
                         time.strftime('%Y%m%d_%H%M%S_') + re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_'))
        os.makedirs(d, exist_ok=True)
        for k, (q, f) in enumerate(views):
            np.savez_compressed(os.path.join(d, f'view_{k:02d}.npz'), rgb=np.ascontiguousarray(f.color[..., ::-1]),
                                depth_m=np.asarray(f.depth, dtype=np.float32), K=np.asarray(f.K, float),
                                T_base_cam=np.asarray(f.T_base_cam, float), joints_rad=np.asarray(q, float))

        def plain(x):
            return x.tolist() if isinstance(x, np.ndarray) else x

        out = {'label': label, 'prior': plain(prior),
               'replies': [{'what': w, **{k: plain(v) for k, v in r.items() if k != 'views'},
                            'views': [{k: plain(v) for k, v in vv.items()} for vv in r.get('views', [])]}
                           for w, r in replies]}
        with open(os.path.join(d, 'replies.json'), 'w') as fh:
            json.dump(out, fh, indent=1, default=str)
        log.info('%s: views and replies kept in %s', label, d)
    except Exception as exc:                                       # noqa: BLE001 -- a record, never the run
        log.warning('%s: the views were not kept (%s).', label, exc)


def _terms(r):
    t = r.get('terms') or {}
    return ', '.join(f'{k} {v:.2f}' for k, v in t.items()) or 'no terms'


def _passed(label, r, svc, how):
    """The one PASSED line (as apps/bnc_assembly.py prints for each phase): the estimate's terms
    against the gate the server tested them on (perception/pose6d_server.py defaults)."""
    q = getattr(svc, 'request', {}) or {}
    t = r.get('terms') or {}
    gate = [('iou', 'min_iou', 0.75), ('edge_fwd', 'min_edge', 0.5), ('edge_cover', 'min_cover', 0.7)]
    log.info('PASSED %s: %s -- %s', label, how, ', '.join(
        f'{k} {t[k]:.2f} >= {float(q.get(m, d)):.2f}' for k, m, d in gate if k in t) or _terms(r))



def _free_sam3(det):
    """SAM3's GPU memory back (the model dropped, the cache emptied) -- also after a load that failed
    part way, which left 2.3 GB held in this process on 2026-11-04."""
    import gc
    if det is not None:
        for attr in ('core', 'detector'):
            if hasattr(det, attr):
                setattr(det, attr, None)
    gc.collect()
    try:
        import torch
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:                                      # noqa: BLE001
        pass



class Pose6DArmError(Exception):
    """The arm could not return from a look -- the scan stops where it is."""

class Pose6DScanner:
    """The pick's scanner (scan()/reset()/reselect(), .camera/.estimator/.listeners) for
    pose_method pose6d: the plug's junction frame from estimate_part."""

    def __init__(self, robot, camera, estimator, cfg, data_root='data'):
        self.robot, self.camera, self.estimator, self.cfg = robot, camera, estimator, cfg
        self.detector = None                    # no SAM3 in this mode
        self.listeners, self.tracker = [], None
        self.part = P6.plug_part(cfg)
        self.in_hand = None                     # a ConnectorTracker, started from each scan's pose
        self.pose_on_axis = True
        self.scene = None
        self.last = None
        self._selection = None
        self.data_root = data_root
        self.used_fallback = False
        # THE PLUG'S TURN IN THE GRASP (P6.grasp_junction): scan() returns the junction frame z up, the one
        # every grasp is written in; the plug as the jaws will hold it is that @ self.turn. The identity for
        # a round plug; an RJ45's latch side, squared to pose6d.grasp_square_deg.
        self.turn = np.eye(4)

    def _grasp_frame(self, T_junction, label):
        """(the levelled junction frame the pick grasps, the turn kept in self.turn) -- see P6.grasp_junction."""
        c = dict(self.cfg.section('pose6d') or {}) if self.cfg.get('pose6d') else {}
        sq = c.get('grasp_square_deg', 90.0)
        amb = c.get('grasp_ambiguous_deg')
        T, self.turn = P6.grasp_junction(T_junction, self.part, None if sq is None else float(sq),
                                         ambiguous_deg=None if amb is None else float(amb))
        if P6.SYMMETRY[self.part] == 'none':
            R = T[:3, :3].T @ np.asarray(T_junction, dtype=float)[:3, :3]
            log.info('%s: its latch side %.0f deg round from up (about its axis); the jaws will hold it at %+.0f '
                     '(pose6d.grasp_square_deg %s) -- the grasp is written in the levelled frame, the belief '
                     'carries the turn.', label, np.degrees(np.arctan2(R[2, 1], R[1, 1])), P6.turn_deg(self.turn),
                     sq)
            phi = np.degrees(np.arctan2(R[2, 1], R[1, 1]))
            if sq and amb is not None and abs(phi - float(sq) * round(phi / float(sq))) > float(amb):
                log.warning('%s: its turn about the axis (%.0f deg) is over %.0f deg from any way it can lie '
                            '(pose6d.grasp_ambiguous_deg) -- NOT believed: held as grasped (0), which way up '
                            'is left to the contact (assembly.engage.way_up).', label, phi, float(amb))
        return T

    def reset(self):
        pass

    def reselect(self):
        self._selection = None

    def fallback_scan(self, confirm=None):
        """THE 6D ESTIMATOR DID NOT FIND THE CONNECTOR (the user, 2026-11-04): SAM3, its cable centreline
        traced to the junction, the junction's pose on the bench plane fitted from the depth
        (skills/ground_pick.py DepthPlaneScanner) -- pose6d.fallback. T_base_junction, or None.

        GPU MEMORY (the 13:48 run: "CUDA out of memory" loading SAM3 beside the 6D server's 4 GB and a
        2.2 GB training run, on a 9.6 GB card): with fallback.free_6d (default) the 6D server is stopped
        first, SAM3 loaded, the scan made, SAM3 unloaded, and the 6D server started again in the
        background for what comes next (the socket). SAM3 is not kept between scans."""
        c = dict(self.cfg.section('pose6d') or {}) if self.cfg.get('pose6d') else {}
        fb = dict(c.get('fallback') or {})
        if not fb.get('enabled', False):
            return None
        from ..perception.sam3 import make_detector
        from .ground_pick import DepthPlaneScanner
        free = bool(fb.get('free_6d', True))
        log.warning('6D pose: FALLING BACK to SAM3 + the centreline trace + the junction on the depth-fitted '
                    'bench plane (pose6d.fallback)%s. Loading SAM3...',
                    ' -- the 6D server stopped first, for its GPU memory' if free else '')
        if free:
            P6.shutdown()
        det, T = None, None
        try:
            try:
                det = make_detector(self.cfg)
            except Exception as exc:                       # noqa: BLE001 -- e.g. CUDA out of memory
                log.error('6D pose: the fallback could not load SAM3 (%s: %s) -- no pose.', type(exc).__name__,
                          str(exc).split('.')[0])
                return None
            scanner = DepthPlaneScanner(self.robot, self.camera, det, self.estimator, self.cfg,
                                        data_root=self.data_root, plane_cfg=fb.get('plane'))
            T = scanner.scan(confirm)
        finally:
            _free_sam3(det)
            if free:
                P6.preload(self.cfg)                    # back in the background for the socket
        if T is None:
            log.error('6D pose: the SAM3 fallback found no connector either.')
            return None
        self.used_fallback, self.last = True, None       # no 6D reply: nothing downstream refines from one
        self.turn = np.eye(4)                              # SAM3 sees the axis, not a latch
        if P6.SYMMETRY[self.part] == 'none':
            log.warning('6D pose: the SAM3 fallback cannot tell which way round the %s lies -- its turn about the '
                        'axis is taken as z up (the latch up), which may be the wrong way round.', self.part)
        self._selection = T[:3, 3].copy()
        log.info('PASSED 6D pose: the connector (SAM3 fallback): junction at %s mm, heading %.1f deg.',
                 (T[:3, 3] * 1000).round(1), np.degrees(np.arctan2(T[1, 0], T[0, 0])))
        return T

    def _rest_on_plane(self, r):
        """`pose6d.rest_on_plane_mm` (base frame; null = off): the estimate moved straight up or down
        so the plug's lowest CAD point is on that plane -- its heading and tilt as estimated. For a
        plug known to lie on a known surface (0: the plane the robot stands on), when the camera
        chain's height is in question (the 2026-11-02 estimates put the plug's underside 4.3-5.2 mm
        above the robot's plane). A copy of the reply; the estimate as made is kept as T_base_obj_raw."""
        c = dict(self.cfg.section('pose6d') or {}) if self.cfg.get('pose6d') else {}
        plane_mm = c.get('rest_on_plane_mm')
        if plane_mm is None:
            return r
        from ..robot import tool_geometry
        mesh = P6.cad_mesh(self.cfg, self.part)
        if mesh is None:
            log.warning('pose6d.rest_on_plane_mm: no CAD for %s -- the estimate as made.', self.part)
            return r
        verts = np.asarray(tool_geometry.read_ply(mesh[0])[0], dtype=float) * mesh[1]
        T = np.array(r['T_base_obj'], dtype=float)
        bottom = float(np.min(verts @ T[2, :3] + T[2, 3]))
        dz = float(plane_mm) / 1000.0 - bottom
        T[2, 3] += dz
        log.info('6D pose: rested on the plane at z %.1f mm (pose6d.rest_on_plane_mm): the plug\'s underside was '
                 'estimated at %.1f mm, moved %+.1f mm.', float(plane_mm), 1000.0 * bottom, 1000.0 * dz)
        return {**r, 'T_base_obj': T, 'T_base_obj_raw': np.array(r['T_base_obj'], dtype=float), 'rested_dz': dz}

    def _plausible(self, r, label):
        """`r` if the plug could be there, else None: its junction within pose6d.max_off_bench_mm (40) of the
        bench (ground_plane.z_mm) -- the plug lies on it. On 2026-11-06 01:02 an estimate put the junction at
        z -451 mm, 457 mm UNDER the bench: the coaxial grasp had no IK (read as the cable's heading), the square
        pick was refused against the bench, and the run asked for a person over a cable it had never touched."""
        if r is None:
            return None
        c = dict(self.cfg.section('pose6d') or {}) if self.cfg.get('pose6d') else {}
        lim = c.get('max_off_bench_mm', 40.0)
        if lim is None:
            return r
        bench = float(self.cfg.get_path('ground_plane.z_mm', 0.0) or 0.0) / 1000.0
        z = float(P6.junction_from_plug(r['T_base_obj'], part=self.part)[2, 3])
        if abs(z - bench) * 1000.0 <= float(lim):
            return r
        log.warning('%s: REJECTED -- it puts the junction at z %.0f mm, %.0f mm %s the bench (z %.1f mm; '
                    'pose6d.max_off_bench_mm %.0f). Not the plug lying on the bench.', label, 1000.0 * z,
                    abs(1000.0 * (z - bench)), 'under' if z < bench else 'over', 1000.0 * bench, float(lim))
        return None

    def _attempt(self, confirm, label, sc):
        """One 6D estimate of the connector from where the camera is: (reply or None, views, looked_close).
        Not found, but a candidate fitted and missed the gate: that candidate looked at from close up
        (centred, clear of the gripper -- the 13:53 plug lay against the finger), the close view's own
        estimate passing the gate; the arm back where the attempt started."""
        hints = []
        r, views = estimate_part(self.cfg, self.robot, self.camera, self.part, confirm, label, hints=hints)
        if r is not None or not hints or not sc['enabled']:
            return r, list(views), False
        T_hint, v = hints[0]
        log.warning('%s: the best candidate fitted but missed the gate (%s) -- looking at it from close up.',
                    label, _terms(v))
        T_here = self.robot.arm.fk(self.robot.arm.q())
        rc, close = servo_close_view(self.cfg, self.robot, self.camera, self.part, T_hint, sc,
                                     label + ' (close, from a near miss)', max_shift=(0.04, np.radians(35.0)))
        if close and not self.robot.arm.move_l(T_here, label='back from the close view', caps=sc['caps']):
            raise Pose6DArmError('could not go back from the close view')
        return rc, list(views) + list(close), rc is not None

    def scan(self, confirm=None):
        """The connector by the 6D estimator ONLY (the user, 2026-11-04): from the scan pose; not found
        there, from the camera moved by each of pose6d.retry_views in the base x-y plane (+/-50 mm in x, then
        y), one after another, until one finds it. Then the close view (pose6d.close_view), and the arm
        back at the scan pose -- the pick starts there. The SAM3 fallback only when pose6d.fallback is on."""
        self.scene = None
        if self.in_hand is not None:
            self.in_hand.stop()                 # the service is this scan's now
        sc = close_cfg(self.cfg)
        c = dict(self.cfg.section('pose6d') or {}) if self.cfg.get('pose6d') else {}
        offsets = [(0.0, 0.0)] + [(float(o.get('x_mm', 0.0)) / 1000.0, float(o.get('y_mm', 0.0)) / 1000.0)
                                  for o in (c.get('retry_views') or [])]
        arm = self.robot.arm
        T_home = arm.fk(arm.q())
        r, views, looked_close = None, [], False
        try:
            for k, (dx, dy) in enumerate(offsets):
                label = '6D pose: the connector' + ('' if k == 0 else ' (camera %+.0f, %+.0f mm)' % (1000 * dx, 1000 * dy))
                if k:
                    log.warning('6D pose: the connector not found -- moving the camera %+.0f mm in x, %+.0f mm in y '
                                '(base) and looking again (try %d of %d).', 1000 * dx, 1000 * dy, k, len(offsets) - 1)
                    T = translation_matrix([dx, dy, 0.0]) @ T_home
                    if not arm.move_l(T, label=f'{label}: the view', caps=sc['caps']):
                        log.warning('%s: that view is out of reach -- the next.', label)
                        continue
                r, v, looked_close = self._attempt(confirm, label, sc)
                views += v
                r = self._plausible(r, label)
                if r is not None:
                    if k:
                        log.info('%s: FOUND from the moved camera.', label)
                    break
            if r is not None and sc['enabled'] and not looked_close:
                # CLOSER, SERVOED on the estimate (the user, 2026-11-04): it replaces the scan's if trusted
                rc, close = servo_close_view(self.cfg, self.robot, self.camera, self.part, r['T_base_obj'], sc,
                                             '6D pose: the connector (close)')
                views += list(close)
                rc = self._plausible(rc, '6D pose: the connector (close)')
                if rc is not None:
                    r = rc
        except Pose6DArmError as exc:
            log.error('6D pose: %s.', exc)
            return None
        # BACK TO THE SCAN POSE, down a straight line: the pick's move to the pre-grasp starts from there.
        # From the close view (A5 115, A6 -33) that joint move swung A6 96 deg and dipped the fingertip to
        # 30 mm over the bench (2026-11-04 08:51 and 08:56); from the scan pose it keeps >= 108 mm.
        if pose_error(arm.fk(arm.q()), T_home)[0] > 1e-3 or pose_error(arm.fk(arm.q()), T_home)[1] > 1e-3:
            if not arm.move_l(T_home, label='back to the scan pose', caps=sc['caps']):
                log.error('6D pose: could not go back to the scan pose.')
                return None
        self.scene = self._scene(views)
        self.used_fallback = False
        if r is None:
            if c.get('fallback', {}).get('enabled', False):
                return self.fallback_scan(confirm)
            log.error('6D pose: the connector not found from the scan pose or any of the %d moved views.',
                      len(offsets) - 1)
            return None
        r = self._rest_on_plane(r)
        T_measured = P6.junction_from_plug(r['T_base_obj'], part=self.part)
        T = self._grasp_frame(T_measured, '6D pose: the connector')
        self.last = r
        self._selection = T[:3, 3].copy()
        log.info('6D pose: the connector\'s junction at %s mm, heading %.1f deg, %.1f deg off level.',
                 (T[:3, 3] * 1000).round(1), np.degrees(np.arctan2(T[1, 0], T[0, 0])),
                 np.degrees(np.arcsin(np.clip(T[2, 0], -1, 1))))
        self._draw(r, T_measured)
        if self.in_hand is not None:
            self.in_hand.start(T_base_plug=r['T_base_obj'])
        return T

    def refine_before_close(self, robot, geom):
        """ONE MORE LOOK, from the grasp pose with the fingers still open round the plug, just before
        they close (the user, 2026-11-03): the in-hand pose is the estimate carried rigidly from the
        close (pose6d.rigid_grasp), so the nearer the estimate is made to the close, the less the
        plug can have been mis-seen or nudged. Refined from the scan's estimate in one view, its
        depth ignored (the plug is ~0.18 m from the camera, nearer than the D415 reads): the
        silhouette's size sets the range. Taken only if it passes the gate and lies within
        pose6d.refine_before_close.max_shift_mm / _deg of the scan's (a jump that size is a misfit,
        not a correction) -- then it REPLACES geom.T_base_detection, which the in-hand belief is
        held from. The grasp itself does not move: the fingers are already round the plug.
        True when it replaced the estimate."""
        c = dict(self.cfg.section('pose6d') or {}) if self.cfg.get('pose6d') else {}
        rc = c.get('refine_before_close') or {}
        if not rc.get('enabled', False) or self.last is None or self.camera is None or robot.arm.dry_run:
            return False
        label = '6D pose: the connector before the close'
        svc = P6.service(self.cfg)
        oc = _orbit_cfg(self.cfg, None)
        view = still_view(self.camera, robot.arm, oc['frames'], oc['settle_s'])
        if view is None:
            log.warning('%s: the arm was moving -- the scan\'s estimate stays.', label)
            return False
        T_prior = np.asarray(self.last['T_base_obj'], dtype=float)
        r = {'found': False}
        try:
            r = svc.estimate(self.part, [view[1]], prior=T_prior,
                             use_depth=bool(rc.get('use_depth', False)))
        except P6.Pose6DError as exc:
            r = {'found': False, 'why': f'the estimator failed: {exc}'}
        save_views(self.cfg, label, [view], [('before the close', r)], T_prior)
        if not r.get('found'):
            log.warning('%s: not found (%s) -- the scan\'s estimate stays.', label, r.get('why') or _terms(r))
            return False
        r = self._rest_on_plane(r)
        from ..transforms import pose_error
        d_lin, d_ang = pose_error(T_prior, r['T_base_obj'])
        if P6.SYMMETRY.get(self.part) == 'axis_z':        # round: compare the axis, not the turn about it
            d_ang = float(np.arccos(np.clip(T_prior[:3, 2] @ np.asarray(r['T_base_obj'])[:3, 2], -1.0, 1.0)))
        lim_mm, lim_deg = float(rc.get('max_shift_mm', 10.0)), float(rc.get('max_shift_deg', 15.0))
        if 1000.0 * d_lin > lim_mm or np.degrees(d_ang) > lim_deg:
            log.warning('%s: %.1f mm / %.1f deg from the scan\'s estimate, over the %.0f mm / %.0f deg a correction '
                        'may be -- taken for a misfit; the scan\'s estimate stays.', label, 1000.0 * d_lin,
                        np.degrees(d_ang), lim_mm, lim_deg)
            return False
        T_measured = P6.junction_from_plug(r['T_base_obj'], part=self.part)
        T = self._grasp_frame(T_measured, label)
        geom.T_base_detection = T
        self.last = r
        _passed(label, r, svc, 'one view at the grasp, %.1f mm / %.1f deg from the scan\'s estimate (<= %.0f mm / '
                '%.0f deg)' % (1000.0 * d_lin, np.degrees(d_ang), lim_mm, lim_deg))
        log.info('%s: the in-hand pose will be held from THIS estimate (score %.2f, %s).', label,
                 r.get('score', 0.0), _terms(r))
        self._draw(r, T_measured)
        return True

    def _draw(self, r, T_junction):
        items = part_items(self.cfg, self.part, r['T_base_obj'], GOLD)
        items += [axis_item(v['T_base_obj'], self.part, ORANGE if v.get('consistent', True) else GREY)
                  for v in r.get('views', []) if v.get('found') and v.get('T_base_obj') is not None]
        items.append({'type': 'pose', 'T': T_junction.tolist(), 'length': 0.03})
        send_overlay(self.robot, OVERLAY_CONNECTOR, items,
                     [(f"6D pose: connector from {r.get('n_used', 1)} views, score {r.get('score', 0.0):.2f} "
                       f"({_terms(r)}); lines: each view's axis")])

    def _scene(self, views):
        """The views as a collision scene (perception/scene.py), for planning the approach."""
        return scene_from_views(self.cfg, self.robot, views)


def load_saved_views(cfg, label):
    """(directory, [(joints, Frame)]) of the newest views save_views kept under `label` -- the views
    a run can reuse instead of looking again (a fixture that has not moved) -- or (None, [])."""
    import glob
    import os
    import re
    from ..perception.camera import Frame
    tag = re.sub(r'[^a-z0-9]+', '_', label.lower()).strip('_')
    dirs = sorted(d for d in glob.glob(os.path.join(cfg.get('data_dir', 'data'), 'pose6d', '*_' + tag))
                  if glob.glob(os.path.join(d, 'view_*.npz')))
    if not dirs:
        return None, []
    views = []
    for p in sorted(glob.glob(os.path.join(dirs[-1], 'view_*.npz'))):
        with np.load(p) as z:
            views.append((np.asarray(z['joints_rad'], dtype=float),
                          Frame(np.ascontiguousarray(z['rgb'][..., ::-1]), np.asarray(z['K'], dtype=float), None,
                                0.0, np.asarray(z['T_base_cam'], dtype=float), np.asarray(z['depth_m'], dtype=np.float32))))
    return dirs[-1], views


def scene_from_views(cfg, robot, views):
    """[(joints, Frame)] as a collision scene (perception/scene.py OccupancyScene, the robot left out
    of every frame), or None without a usable view."""
    good = [(q, f) for q, f in views if f.depth is not None and f.T_base_cam is not None]
    if not good:
        return None
    from ..perception.scene import OccupancyScene
    arm = robot.arm
    scene = OccupancyScene.for_cell(cfg)
    for q, f in good:
        scene.add({'depth_m': f.depth, 'K': f.K, 'T_base_cam': np.asarray(f.T_base_cam, dtype=float),
                   'T_base_tool0': arm.fk(q), 'T_tool0_fingertip': robot.T_tool0_fingertip,
                   'joints_rad': q, 'robot': arm.model.NAME})
    return scene


# ---------------------------------------------------------------------------- after the scan

def in_hand_tracker(cfg, robot, camera, scanner):
    """A ConnectorTracker for a Pose6DScanner (pose6d.in_hand.enabled, a real arm), attached to it
    so each scan starts it -- or None."""
    if not isinstance(scanner, Pose6DScanner) or robot.arm.dry_run or camera is None:
        return None
    tracker = ConnectorTracker(cfg, robot, camera)
    if not tracker.enabled:
        return None
    if tracker.fpose is not None:
        FPOSE.preload(tracker.fpose, tracker.part)        # loading in the background while the run sets up
    scanner.in_hand = tracker
    return tracker


def jaw_constrained(T_tool0_conn, T_tool0_conn_ref, round_part=True):
    """(the in-hand connector pose with what a parallel jaw FIXES taken from `ref`, the shift along the closing
    axis dropped [m], the tilt out of the pads' plane dropped [rad]).

    THE PADS FIX 2 DOF (the user, 2026-11-13: "the gripper only constrains 2DOF"; 2026-11-12: "estimate the
    remaining" ones). Two flat pads closing along tool0's y hold the part's middle on their mid-plane and its axis
    (connector +X) parallel to their faces: a shift along y and a tilt of the axis out of the x-z plane are not the
    part moving in the hand, they are the estimate's error -- taken from `ref`, the grasp as it was commanded. What
    the part CAN do is slide along the pads (tool x, z), pivot about the closing axis and TURN ABOUT ITS OWN AXIS
    (it rolls between the pads): those four are taken from the estimate. A round part's turn about its axis shows
    in no view, so that one is `ref`'s."""
    E, Rf = np.asarray(T_tool0_conn, dtype=float), np.asarray(T_tool0_conn_ref, dtype=float)
    y = np.array([0.0, 1.0, 0.0])
    a_e, a_r = E[:3, 0], Rf[:3, 0]
    tilt = float(abs(np.arcsin(np.clip(a_e @ y, -1.0, 1.0)) - np.arcsin(np.clip(a_r @ y, -1.0, 1.0))))
    out = np.eye(4)
    if round_part:                           # its axis alone, pivoted in the plane: the turn about it is ref's
        a, b = a_r - (a_r @ y) * y, a_e - (a_e @ y) * y
        th = 0.0 if min(np.linalg.norm(a), np.linalg.norm(b)) < 1e-9 else float(np.arctan2(np.cross(a, b) @ y, a @ b))
        out[:3, :3] = Rotation.from_rotvec(th * y).as_matrix() @ Rf[:3, :3]
    else:                                    # the estimate's rotation, its axis brought back to ref's tilt (the
        s = float(np.clip(a_r @ y, -1.0, 1.0))                                 # least turn that does it)
        b = a_e - (a_e @ y) * y
        if np.linalg.norm(b) < 1e-9:
            b = a_r - (a_r @ y) * y
        a_t = np.sqrt(max(0.0, 1.0 - s * s)) * b / max(np.linalg.norm(b), 1e-12) + s * y
        w = np.cross(a_e, a_t)
        n = float(np.linalg.norm(w))
        fix = np.eye(3) if n < 1e-12 else Rotation.from_rotvec(w / n * np.arctan2(n, float(a_e @ a_t))).as_matrix()
        out[:3, :3] = fix @ E[:3, :3]
    out[:3, 3] = [E[0, 3], Rf[1, 3], E[2, 3]]
    return out, float(E[1, 3] - Rf[1, 3]), tilt


class ConnectorTracker:
    """The plug kept estimated from the scan on -- through the approach, in the gripper, after the
    lift -- one frame at a time, each estimate starting from the last; drawn in the live view.

    pose6d.in_hand (bnc_assembly.yaml). LYING STILL, before the grasp: the estimate is in base,
    and the next starts from it. HELD -- the gripper closed (past `closed_counts`) with the
    fingertip within `attach_mm` of the plug's axis, as the cable model decides it -- it moves
    with the flange: the estimate is kept in tool0, from the camera's own frame (the camera is on
    the flange: no arm timing enters it), and the next starts from it carried to where the arm
    is. Let go (a missed grasp, the put-back, seated in the socket), it lies where it was let go
    and is tracked there, until the next scan or stop(). Each request only refines (refine_only):
    a plug out of view is no pose, not a search of the image; after a miss it waits `miss_wait_s`.

    IN THE HAND the fingers hide some of the plug, so the gate is looser (in_hand.min_iou,
    min_edge, min_cover) and agreement over time makes up for it: in_hand() is the medoid of the
    last `history` estimates and how many agree with it (agree_mm, agree_deg). The camera is on
    the flange too, so the held plug is seen from ONE viewpoint whatever the arm does: more frames
    average the noise (the lighting, what is behind it), they add no viewpoint.

    It observes. bnc_assembly reads it once, before the stand-off (measured_belief)."""

    def __init__(self, cfg, robot, camera):
        c = dict((cfg.section('pose6d') or {}).get('in_hand') or {}) if cfg.get('pose6d') else {}
        self.cfg, self.robot, self.camera = cfg, robot, camera
        self.part = P6.plug_part(cfg)
        self.enabled = bool(c.get('enabled', True))
        self.gap = float(c.get('gap_s', 1.0))
        self.overlay_hz = float(c.get('overlay_hz', 5.0))
        self.attach_m = float(c.get('attach_mm', 25.0)) / 1000.0
        # HELD BY ITS CABLE (pickup.cable_grasp, usb_assembly.yaml): the fingers close that far BEHIND the plug, on
        # the cable carried straight back from it -- the stretch `hold` takes as the part's, with the plug itself
        cg = cfg.get_path('pickup.cable_grasp') or {}
        self.attach_back_m = float(cg.get('distance_mm', 0.0)) / 1000.0 if cg.get('enabled', False) else 0.0
        self.closed_counts = int(c.get('closed_counts', 150))
        self.request = {k: c[k] for k in ('min_iou', 'min_edge', 'min_cover') if k in c}
        # DEPTH, per estimate: `auto` uses it while the plug is at least depth_min_mm from the camera
        # and not nearer, where the camera reads nothing true (the D405: ~7 cm; the iiwa's D415 before
        # it: 0.3 m, so nothing in the hand).
        ud = c.get('use_depth', 'auto')
        self.use_depth = None if str(ud).lower() == 'auto' else bool(ud)
        self.depth_min_m = float(c.get('depth_min_mm', 70.0)) / 1000.0
        self.request['joint_iters'] = int(c.get('joint_iters', 0))       # one view: its refinement is it
        self.request['refine_only'] = True
        self.request['quiet'] = True             # one after another: its lines would bury the prompts
        self.miss_wait = float(c.get('miss_wait_s', 1.0))
        self.history = max(1, int(c.get('history', 9)))
        self.agree_m = float(c.get('agree_mm', 3.0)) / 1000.0
        self.agree_rad = np.radians(float(c.get('agree_deg', 5.0)))
        self.update_belief = bool(c.get('update_belief', True))
        self.min_estimates = max(1, int(c.get('min_estimates', 3)))
        self.wait_s = float(c.get('wait_s', 30.0))
        self.max_corr_m = float(c.get('max_correction_mm', 15.0)) / 1000.0
        self.max_corr_rad = np.radians(float(c.get('max_correction_deg', 20.0)))
        # THE JAWS' 2 FIXED DOF (jaw_constrained): kept from the grasp as commanded -- `jaw_ref`, the belief the app
        # sets at each grasp (T_ftip_conn at the pick / the hand load); the belief passed in without one
        self.jaw_constraint = bool(c.get('jaw_constraint', True))
        self.jaw_ref = None
        # THE HELD PLUG FITTED AS THE JAWS LET IT MOVE (pose6d.in_hand.jaw_fit; pose6d_server._jaw_fit): each
        # in-hand estimate is the grasp slid along the pads, pivoted about the closing axis and turned about the
        # plug's own axis -- searched on the estimator's score from `jaw_ref` -- not a free 6-DOF refinement
        jf = c.get('jaw_fit')
        self.jaw_fit = None if not jf or not dict(jf).get('enabled', True) else {
            k: float(dict(jf)[k]) for k in ('slide_mm', 'pivot_deg', 'turn_deg', 'trim_mm') if k in dict(jf)}
        # HELD BY ITS CABLE, THE JAWS FIX NOTHING OF THE PLUG (pickup.cable_grasp): it hangs on the cable, free in
        # all six -- on 2026-11-13 12:05 it hung 6.7 mm off the pads' mid-plane and 5-8 deg out of it, which the jaw
        # fit pinned to zero (its tip 7 mm from the depth's). On those views and the 10:37 run's, each fit started
        # 12 mm / 10 deg off: the jaw fit's tip a median 7.5 mm from the depth's (4 of 16 past the gate), the free
        # 6-DOF refinement 2.2 mm (15 of 16; one flew off, which the agreement between estimates is for). The whole
        # plug is in view there, so the free fit has the outline the overmold grasp never gave it.
        if self.attach_back_m > 0.0 and (self.jaw_constraint or self.jaw_fit is not None):
            log.info('6D IN HAND: the plug is held by its cable (pickup.cable_grasp) -- estimated free in all six, '
                     'no jaw constraint or jaw fit.')
            self.jaw_constraint, self.jaw_fit = False, None
        # THE HELD PLUG FROM ITS 2D OUTLINE (pose6d.in_hand.rgb2d; perception/in_hand_plug2d.py; the user,
        # 2026-11-14, for the USB plug held by its cable in front of the D435i, too near for its depth): SAM2's mask
        # of the plug, its width for the range, its axis from the tip to the grip -- in place of the server's CAD
        # render-and-compare for every estimate in the hand. Its turn about its own axis is the belief's.
        # fallback_cad: a view it refuses (its gates) is estimated by the server as before, so the two can mix in
        # the agreement; false: a refused view is no estimate. agree_mm / agree_deg: the agreement it is held to
        # (its views spread a few mm and up to ~10 deg about the axis -- looser than the CAD fit's 3 mm / 5 deg).
        rb = dict(c.get('rgb2d') or {})
        self.rgb2d = IP2.settings(rb) if rb.get('enabled', False) else None
        self.rgb2d_fallback = bool(rb.get('fallback_cad', True))
        self.rgb2d_last = None                   # the last rgb2d result: {'found', 'why' | 'tip_mm', 'axis', 'Z_mm'}
        self._rgb2d_rec = None                   # the last rgb2d prompts and mask, for _keep
        # THE IN-HAND ESTIMATES' REFUSALS, COUNTED, AND THEIR VIEWS KEPT (2026-11-18: hand-load trials with every
        # view refused for 30 s and nothing said why -- the refusals were DEBUG, the views not kept): the reasons,
        # tallied since begin(), go into the in-hand step's warning; the first pose6d.in_hand.save_views held views
        # after each begin() -- and every view the socket views' in-hand update uses -- go to
        # data/pose6d/<time>_in_hand/: view_NN.npz (rgb, depth_m, K, T_base_cam, T_cam_tool0, T_tool0_prior, ftip_z,
        # and the 2D outline's prompts and mask when it ran) and view_NN.json (the estimator's reply, which method,
        # depth or not, accepted into the belief or not); measure.jsonl: each in-hand measurement's outcome. For
        # analysis/ to replay without the robot. 0 (the default): none kept.
        self.why = {}                            # reason (numbers dropped) -> [count, the last one in full]
        self.keep_n = int(c.get('save_views', 0))      # off unless the task asks (usb_assembly.yaml): tests write none
        self.keep_dir, self.kept = None, 0
        if self.rgb2d is not None:
            self.agree_m = float(rb.get('agree_mm', 6.0)) / 1000.0
            self.agree_rad = np.radians(float(rb.get('agree_deg', 10.0)))
            log.info('6D IN HAND: the plug from its 2D outline (pose6d.in_hand.rgb2d: width %.1f mm, colour trim '
                     'saturation < %.0f)%s; agreement %.0f mm / %.0f deg.', self.rgb2d['width_mm'],
                     self.rgb2d['sat_max'], ', the CAD fit where it refuses a view' if self.rgb2d_fallback else '',
                     1000.0 * self.agree_m, np.degrees(self.agree_rad))
        # THE HELD PLUG FROM THE DEPTH ALONE (pose6d.in_hand.depth_axis; perception/in_hand_depth.py; the user,
        # 2026-11-18: "do option 1, the depth-based measure"): the depth points about the belief's plug, their long
        # axis, the tip from the overmold's front -- in place of the CAD fit (and of rgb2d) for every estimate in the
        # hand. Its turn about its own axis is the belief's. fallback_cad: a view it refuses goes to the CAD fit
        # (false: no estimate). No estimator call: ~35 ms a view.
        da = dict(c.get('depth_axis') or {})
        self.depth_axis = ID.settings(da) if da.get('enabled', False) else None
        self.depth_axis_fallback = bool(da.get('fallback_cad', False))
        # ONCE MEASURED IN THE HAND, TIGHT (depth_axis.tracked; 2026-11-18 run 20261118_203116): the wide region and
        # gates are for finding a plug placed anywhere along the cable; after an in-hand measurement is taken the
        # plug is where it says, and near the socket the receptacle's box joins its points -- one such view, 56.6
        # mm from the belief, passed max_tip_mm 60 and moved the tracked plug 55 mm. `in_hand_measured`: a
        # measurement taken since the grasp (cleared by a new grasp, a hand load, a let-go). NOT `measured`: that is
        # SocketTracker's method, which the flag hid (run 2026-11-19 17:06: 'bool' object is not callable).
        self.depth_axis_tracked = ID.settings({**da, **dict(da.get('tracked') or {'ahead_mm': 15.0, 'max_tip_mm': 10.0,
                                                                                  'max_axis_deg': 10.0})})
        self.in_hand_measured = False
        if self.depth_axis is not None:
            log.info('6D IN HAND: the plug from the depth alone (pose6d.in_hand.depth_axis: within %.0f mm of the '
                     'belief\'s axis, tip %.1f mm past the overmold\'s front)%s; agreement %.0f mm / %.0f deg.',
                     self.depth_axis['radius_mm'], self.depth_axis['front_to_tip_mm'],
                     ', the CAD fit where it refuses a view' if self.depth_axis_fallback else '',
                     1000.0 * self.agree_m, np.degrees(self.agree_rad))
        # THE HELD PLUG FROM FOUNDATIONPOSE (pose6d.in_hand.foundationpose; perception/foundationpose.py; the user,
        # 2026-11-23: "update the in-hand pose estimator with the implementation of ~/abhay_ws/FoundationPose-abhay"):
        # NVlabs' render-and-compare networks on the plug's coloured mesh, in a process of its own (the foundationpose
        # env) -- in place of depth_axis / rgb2d / the CAD fit for every estimate in the hand. Registered on the depth
        # pixels about depth_axis's measure of the plug (its region and gates: this tracker's depth_axis block), its
        # turn about the axis the half nearer the belief's; once measured (in_hand_measured), refined from the belief
        # alone (its `tracked` block). fallback: 'depth_axis' -- a view it refuses goes to the depth measure; 'none'.
        fp = dict(c.get('foundationpose') or {})
        self.fpose = FPOSE.settings(fp) if fp.get('enabled', False) else None
        # seed auto: the depth measure when held by the cable (the plug whole in view), else -- held by its body
        # (the user, 2026-11-23), too little of it for the depth measure's gates -- a tight region about the belief
        if self.fpose is not None and self.fpose['seed'] == 'auto':
            self.fpose['seed'] = 'depth_axis' if self.attach_back_m > 0.0 else 'belief'
            if self.fpose['seed'] == 'belief':
                self.fpose.update(seed_fallback='belief', radius_mm=self.fpose['seed_radius_mm'],
                                  behind_mm=self.fpose['seed_behind_mm'], ahead_mm=self.fpose['seed_ahead_mm'])
                # ... and only orientations near the belief (pose6d.in_hand.foundationpose.body_local_deg): held by its
                # body, ~20 mm of the plug shows and FoundationPose's whole-sphere search ranked a pose ~110 deg / 30 mm
                # off first in 5 of 8 views (2026-11-23 18:46, the right one 2nd-5th at a near-equal score)
                if self.fpose.get('local_deg') is None:
                    self.fpose['local_deg'] = list(fp.get('body_local_deg', [5.0, 10.0, 15.0]))
                # ... and its axis gated tight (body_max_axis_deg; 2026-11-24: placed by hand per the prompt, the
                # measured plugs were within 7.4 deg of the belief in the three runs that went in; the outliers that
                # sank the other two were 26 / 29 deg off). Past it a view is refused, and the belief stays.
                self.fpose['max_axis_deg'] = float(fp.get('body_max_axis_deg', 15.0))
                # ... and held where the prompt says (body_max_slide_mm; 2026-11-24 12:41: gripped by the cable
                # behind the body -- measured right, 24 mm further out -- the plug bent at the contact and slid off
                # the face): measured further along its axis than this from the belief, the grasp is refused, and a
                # hand load asks for it to be placed again.
                bs = fp.get('body_max_slide_mm', 10.0)
                self.max_slide_m = None if bs is None else float(bs) / 1000.0
        self.fpose_tracked = FPOSE.tracked(self.fpose) if self.fpose is not None else None
        self.fpose_seed = ID.settings(da)        # the depth measure that seeds its mask (whether depth_axis is on or not)
        if self.fpose is not None:
            log.info('6D IN HAND: the plug from FoundationPose (pose6d.in_hand.foundationpose: %s, mask from %s; '
                     'gates %.0f mm / %.0f deg, depth fit >= %.2f; tracked: %s)%s; agreement %.0f mm / %.0f deg.',
                     self.fpose['mesh'] or FPOSE.MESH.get(self.part), self.fpose['seed'], self.fpose['max_tip_mm'],
                     self.fpose['max_axis_deg'], self.fpose['min_fit'], self.fpose_tracked['mode'],
                     ', the depth measure where it refuses a view' if self.fpose['fallback'] == 'depth_axis' else '',
                     1000.0 * self.agree_m, np.degrees(self.agree_rad))
        # what the last measured_belief did: {'outcome': 'taken' | 'refused' | 'none' | 'off', 'mm', 'deg', 'why'}
        self.last_measure = {'outcome': 'none'}
        self.T_base_plug = None                  # lying still: the last estimate
        self.T_tool0_plug = None                 # held: where it is in the hand
        self.T_tool0_anchor = None               # held: the grasp's belief, the prior until measured (step)
        self.held = []                           # [(monotonic time, T_tool0_plug)] accepted, held
        self.last = None                         # the last reply
        self.stats = {'estimates': 0, 'accepted': 0}
        self._epoch = 0                          # +1 each time it is taken or let go
        self._was_closed = None
        self._version = self._drawn = 0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._threads = []
        self._exit_hook = False

    # ------------------------------------------------------------------ running
    def begin(self, T_base_plug=None, T_tool0_plug=None):
        """The state to track from: the plug lying at `T_base_plug`, or held at `T_tool0_plug`."""
        with self._lock:
            self.T_base_plug = None if T_base_plug is None else np.asarray(T_base_plug, dtype=float)
            self.T_tool0_plug = None if T_tool0_plug is None else np.asarray(T_tool0_plug, dtype=float)
            self.T_tool0_anchor = self.T_tool0_plug          # the grasp's belief: every estimate's prior until measured
            self.held, self.last = [], None
            self.stats = {'estimates': 0, 'accepted': 0}
            self.why, self.keep_dir, self.kept = {}, None, 0
            self._was_closed = None              # held only when it is seen to CLOSE on it
            self._epoch += 1
            self._version += 1

    def start(self, T_base_plug=None, T_tool0_plug=None):
        """Track, in threads of its own, from the plug lying at `T_base_plug` or held at `T_tool0_plug`."""
        if not self.enabled:
            return
        self.stop()
        self.begin(T_base_plug, T_tool0_plug)
        self._stop = stop = threading.Event()        # this run's: one still finishing must not run on
        self._threads = [threading.Thread(target=self._estimate_loop, args=(stop,), name='pose6d-track', daemon=True),
                         threading.Thread(target=self._draw_loop, args=(stop,), name='pose6d-draw', daemon=True)]
        for t in self._threads:
            t.start()
        if not self._exit_hook:
            atexit.register(self.stop)           # before the service's own shutdown (registered first)
            self._exit_hook = True
        log.info('6D tracking: the connector, %s.', 'in the hand' if T_tool0_plug is not None else 'from the scan')

    def stop(self):
        self._stop.set()
        for t in self._threads:
            if t is not threading.current_thread():
                t.join(timeout=1.0)              # a request in flight finishes on its own
        self._threads = []
        # HELD, AND NO LONGER FOLLOWED (the user, 2026-11-12: "the yellow points should fade away once the cable
        # connector is moved out of that pose"): the overlay was drawn where the tool WAS, and would stay there, in
        # the air, while the arm carries the plug on. Cleared -- the plug's CAD on the tool still shows the belief.
        with self._lock:
            held = getattr(self, 'T_tool0_plug', None) is not None
        if held and type(self) is ConnectorTracker:
            send_overlay(self.robot, OVERLAY_CONNECTOR, [], ['6D: the connector is in the hand (not tracked now)'])

    def running(self):
        return any(t.is_alive() for t in self._threads)

    def _estimate_loop(self, stop):
        try:
            while not stop.is_set():
                if not self.step():
                    break
                found = self.last is not None and self.last.get('found')
                stop.wait(self.gap if found else max(self.gap, self.miss_wait))
        except Exception as exc:                 # noqa: BLE001 -- an observer: it stops, the run goes on
            log.warning('6D tracking stopped: %s', exc)

    def _draw_loop(self, stop):
        arm = self.robot.arm
        try:
            while not stop.is_set():
                tool = arm.fk(arm.q())
                self.hold(tool, self._counts())
                self.draw(tool)
                stop.wait(1.0 / max(self.overlay_hz, 0.1))
        except Exception as exc:                 # noqa: BLE001 -- drawing only
            log.debug('6D tracking overlay stopped: %s', exc)

    def _counts(self):
        return getattr(getattr(self.robot, 'gripper', None), 'last_counts', None)

    # ------------------------------------------------------------------ one estimate
    def step(self, frame=None):
        """One frame, one estimate from the last pose. False with nothing to track from."""
        if frame is None:
            try:
                frame = self.camera.capture(reconnect=False)
            except TypeError:                    # a camera without that option
                frame = self.camera.capture()
        if frame is None or frame.T_base_cam is None or frame.depth is None:
            return True
        tool = np.asarray(frame.T_base_cam, dtype=float) @ inverse(self.robot.T_tool0_cam)   # at the exposure
        with self._lock:
            epoch, held = self._epoch, self.T_tool0_plug is not None
            prior = tool @ self.T_tool0_plug if held else self.T_base_plug
            # UNTIL MEASURED IN THE HAND, EVERY ESTIMATE FROM THE GRASP'S BELIEF (the anchor), not from the running
            # medoid (2026-11-24 12:47 and 12:28: the first estimate accepted was 25.7 / 29.1 deg off -- an outlier --
            # the medoid of one is itself, the next estimates were searched about it, "agreed", and the belief moved
            # 26 / 40 deg; the arm put the plug against the socket's face, tilted). Independent estimates about the
            # belief: an outlier stays one, and the medoid drops it.
            anchor = getattr(self, 'T_tool0_anchor', None)
            if held and anchor is not None and not getattr(self, 'in_hand_measured', False):
                prior = tool @ anchor
        if prior is None:
            return False
        use_depth = self.use_depth
        if use_depth is None:
            centre = prior[:3, :3] @ P6.CENTRE_M[self.part] + prior[:3, 3]
            use_depth = bool(np.linalg.norm(centre - np.asarray(frame.T_base_cam, dtype=float)[:3, 3]) >= self.depth_min_m)
        self._rgb2d_rec = None
        if held:
            r = self._held_estimate(frame, tool, prior, use_depth)
        else:
            r = P6.service(self.cfg).estimate(self.part, [frame], prior=prior, use_depth=use_depth, hide_gripper=True,
                                              **self.request)
        if held:
            self._tally(r)
            self._keep(frame, tool, prior, r, use_depth, 'tracker', r.get('found') and epoch == self._epoch)
        with self._lock:
            self.stats['estimates'] += 1
            self.last = r
            if not r.get('found') or epoch != self._epoch:      # rejected, or taken / let go meanwhile
                return True
            self.stats['accepted'] += 1
            if held:
                self.held = (self.held + [(time.monotonic(), inverse(tool) @ r['T_base_obj'])])[-self.history:]
                self.T_tool0_plug = P6.robust_pose([T for _, T in self.held], self.part, self.agree_m,
                                                   self.agree_rad)[0]
            else:
                self.T_base_plug = r['T_base_obj']
            self._version += 1
        return True

    def _held_estimate(self, frame, tool, prior, use_depth):
        """One estimate of the HELD plug, as the server's reply reads: the depth measure (depth_axis) if on, else the
        2D outline (rgb2d) if on -- each falling back to the CAD fit for a view it refuses when its fallback_cad is
        set -- else the CAD fit. `prior`: T_base_plug (the belief carried to `tool`, the flange at the exposure)."""
        r = None
        if getattr(self, 'fpose', None) is not None:
            r = self._foundationpose(frame, tool, prior)
            if r.get('found') or self.fpose['fallback'] != 'depth_axis':
                return r
            self._tally(r, 'FoundationPose: ')
            return self._depth_axis(frame, tool, prior)
        if getattr(self, 'depth_axis', None) is not None:
            r = self._depth_axis(frame, tool, prior)
            if r.get('found') or not self.depth_axis_fallback:
                return r
            self._tally(r, 'depth: ')
        svc = P6.service(self.cfg)
        if getattr(self, 'rgb2d', None) is not None:
            r = self._rgb2d(svc, frame, tool, prior)
            if r.get('found') or not self.rgb2d_fallback:
                return r
        return svc.estimate(self.part, [frame], prior=prior, use_depth=use_depth, hide_gripper=False,
                            **self.request, **self._jaw(tool, frame))

    def _foundationpose(self, frame, tool, prior):
        """One estimate of the held plug from FoundationPose (perception/foundationpose.py), as the server's reply
        reads: {'found', 'T_base_obj', 'method': 'foundationpose', 'terms'} or {'found': False, 'why'}. `prior`:
        T_base_plug (the belief carried to `tool`, the flange at the exposure)."""
        depth = getattr(frame, 'depth', None)
        if depth is None or frame.T_base_cam is None:
            return {'found': False, 'method': 'foundationpose', 'why': 'no depth in the frame'}
        T_base_cam = np.asarray(frame.T_base_cam, dtype=float)
        T_cam_prior = inverse(T_base_cam) @ np.asarray(prior, dtype=float)
        tracked = getattr(self, 'in_hand_measured', False)
        try:
            svc = FPOSE.service(self.fpose, self.part)
            e = svc.estimate(np.ascontiguousarray(np.asarray(frame.color)[..., ::-1]), depth, frame.K, T_cam_prior,
                             P6.JUNCTION_Z[self.part], P6.MATING_Z[self.part],
                             s=self.fpose_tracked if tracked else self.fpose, seed=self.fpose_seed)
        except FPOSE.FoundationPoseError as exc:
            return {'found': False, 'method': 'foundationpose', 'why': str(exc)}
        terms = dict(e.get('terms') or {}, mode=e.get('mode'), seed=e.get('seed'))
        if not e.get('found'):
            log.debug('6D IN HAND (FoundationPose): view refused -- %s', e['why'])
            return {'found': False, 'method': 'foundationpose', 'why': e['why'], 'terms': terms}
        T = T_base_cam @ e['T_cam_part']
        tip = T[:3, :3] @ [0.0, 0.0, P6.MATING_Z[self.part]] + T[:3, 3]
        T_t = inverse(tool) @ T
        return {'found': True, 'method': 'foundationpose', 'T_base_obj': T, 'terms': terms,
                'tip_mm': (1000.0 * (inverse(tool)[:3, :3] @ tip + inverse(tool)[:3, 3])).round(1).tolist(),
                'axis': T_t[:3, 2].round(4).tolist(), 'candidates': e.get('candidates')}

    def _depth_axis(self, frame, tool, prior):
        """One estimate of the held plug from the depth alone (perception/in_hand_depth.py), as the server's reply
        reads: {'found', 'T_base_obj', 'method': 'depth_axis', 'terms'} or {'found': False, 'why'}."""
        depth = getattr(frame, 'depth', None)
        if depth is None:
            return {'found': False, 'method': 'depth_axis', 'why': 'no depth in the frame'}
        T_cam_tool0 = inverse(np.asarray(self.robot.T_tool0_cam, dtype=float))
        T_tool0_prior = inverse(tool) @ np.asarray(prior, dtype=float)
        e = ID.estimate(depth, frame.K, T_cam_tool0, T_tool0_prior, P6.JUNCTION_Z[self.part], P6.MATING_Z[self.part],
                        self.depth_axis_tracked if getattr(self, 'in_hand_measured', False) else self.depth_axis)
        terms = {k: round(float(e[k]), 2) for k in ('n', 'elong', 'extent_mm', 'rms_mm', 'axis_deg', 'tip_mm',
                                                     'front_to_end_mm') if e.get(k) is not None}
        if 'why' in e:
            log.debug('6D IN HAND (depth): view refused -- %s', e['why'])
            return {'found': False, 'method': 'depth_axis', 'why': e['why'], 'terms': terms}
        T = IP2.pose(e['tip'], e['axis'], T_tool0_prior, P6.MATING_Z[self.part])
        return {'found': True, 'method': 'depth_axis', 'T_base_obj': tool @ T, 'terms': terms,
                'tip_mm': (1000.0 * e['tip']).round(1).tolist(), 'axis': np.asarray(e['axis']).round(4).tolist()}

    def _rgb2d(self, svc, frame, tool, prior):
        """One estimate of the held plug from its 2D outline (perception/in_hand_plug2d.py), as the server's reply
        reads: {'found', 'T_base_obj', 'method': 'rgb2d', 'terms'} or {'found': False, 'why'}. `prior`: T_base_plug
        (the belief carried to `tool`, the flange at the exposure)."""
        T_cam_tool0 = inverse(np.asarray(self.robot.T_tool0_cam, dtype=float))
        T_tool0_prior = inverse(tool) @ np.asarray(prior, dtype=float)
        ftip_z = float(np.asarray(self.robot.T_tool0_fingertip, dtype=float)[2, 3])
        color = np.asarray(frame.color)
        pr = IP2.prompts(frame.K, T_cam_tool0, T_tool0_prior, svc.model_points(self.part), ftip_z, color.shape)
        mask = None
        if pr is None:
            out = {'found': False, 'method': 'rgb2d', 'why': 'the belief is not in the image'}
        else:
            try:
                mask = svc.segment(frame, pr[0], pr[1], pr[2])
            except P6.Pose6DError as exc:
                mask = None
                out = {'found': False, 'method': 'rgb2d', 'why': f'no mask ({exc})'}
            if mask is not None:
                e = IP2.estimate(color, mask, frame.K, T_cam_tool0, ftip_z, T_tool0_prior, P6.MATING_Z[self.part],
                                 self.rgb2d)
                if 'why' in e:
                    out = {'found': False, 'method': 'rgb2d', 'why': e['why']}
                else:
                    T = IP2.pose(e['tip'], e['axis'], T_tool0_prior, P6.MATING_Z[self.part])
                    out = {'found': True, 'method': 'rgb2d', 'T_base_obj': tool @ T,
                           'terms': {'range_mm': 1000.0 * e['Z']},
                           'tip_mm': (1000.0 * e['tip']).round(1).tolist(), 'axis': e['axis'].round(4).tolist(),
                           'axis_from': e['axis_from']}
        self.rgb2d_last = {k: v for k, v in out.items() if k != 'T_base_obj'}
        self._rgb2d_rec = {'box': [] if pr is None else pr[0], 'pos': [] if pr is None else pr[1],
                           'neg': [] if pr is None else pr[2], 'mask': mask, 'result': self.rgb2d_last}
        if not out['found']:
            log.debug('6D IN HAND (2D outline): view refused -- %s', out['why'])
            if self.rgb2d_fallback:
                self._tally(out, '2D outline: ')
        return out

    def _tally(self, r, prefix=''):
        """Count a refused estimate's reason (its numbers dropped) for refusals()."""
        if r.get('found'):
            return
        why = prefix + str(r.get('why') or r.get('error') or 'refused (no reason given)')
        key = re.sub(r'-?\d+(\.\d+)?', 'N', why)
        if not hasattr(self, 'why'):
            self.why = {}
        self.why[key] = [self.why.get(key, [0, ''])[0] + 1, why]

    def refusals(self):
        """The in-hand estimates' refusals since begin(), most first: 'N x reason (last: one in full)'; '' without."""
        rows = sorted(getattr(self, 'why', {}).items(), key=lambda kv: -kv[1][0])
        return '; '.join(f'{n} x {full}' if k == full else f'{n} x {k} (last: {full})' for k, (n, full) in rows)

    def _keep_dir(self):
        """data/pose6d/<time>_in_hand/, made on first use after begin(); None if it cannot be."""
        import os
        if self.keep_dir is None:
            self.keep_dir = os.path.join(self.cfg.get('data_dir', 'data'), 'pose6d',
                                         time.strftime('%Y%m%d_%H%M%S_in_hand'))
            os.makedirs(self.keep_dir, exist_ok=True)
            log.info('6D IN HAND: the first %d held views (and their replies) kept in %s', self.keep_n, self.keep_dir)
        return self.keep_dir

    def _keep(self, frame, tool, prior, r, use_depth, source, accepted, force=False):
        """One held view and its estimate under _keep_dir() (the first pose6d.in_hand.save_views since begin(), or
        any with `force`). Best-effort: a record, never the run."""
        if not hasattr(self, 'keep_n'):          # made without __init__ (the tests): keep nothing
            self.keep_n, self.keep_dir, self.kept = 0, None, 0
        if self.keep_n <= 0 or (self.kept >= self.keep_n and not force):
            return
        import json
        import os
        try:
            d = self._keep_dir()
            k = self.kept
            self.kept += 1
            rec = getattr(self, '_rgb2d_rec', None) or {}
            depth = getattr(frame, 'depth', None)
            mask = rec.get('mask')
            np.savez_compressed(
                os.path.join(d, f'view_{k:03d}.npz'),
                rgb=np.ascontiguousarray(np.asarray(frame.color)[..., ::-1]),
                depth_m=np.zeros((0, 0), np.float32) if depth is None else np.asarray(depth, dtype=np.float32),
                K=np.asarray(frame.K, float), T_base_cam=np.asarray(frame.T_base_cam, float),
                T_cam_tool0=inverse(np.asarray(self.robot.T_tool0_cam, dtype=float)),
                T_tool0_prior=inverse(tool) @ np.asarray(prior, dtype=float),
                ftip_z=float(np.asarray(self.robot.T_tool0_fingertip, dtype=float)[2, 3]),
                box=np.asarray(rec.get('box', []), float), pos=np.asarray(rec.get('pos', []), float).reshape(-1, 2),
                neg=np.asarray(rec.get('neg', []), float).reshape(-1, 2),
                mask=np.zeros((0, 0), bool) if mask is None else np.asarray(mask, bool))

            def plain(x):
                if isinstance(x, np.ndarray):
                    return x.tolist()
                if isinstance(x, dict):
                    return {kk: plain(vv) for kk, vv in x.items()}
                if isinstance(x, (list, tuple)):
                    return [plain(vv) for vv in x]
                return x

            with open(os.path.join(d, f'view_{k:03d}.json'), 'w') as fh:
                json.dump({'t': time.time(), 'source': source, 'part': self.part, 'method': r.get('method', 'cad'),
                           'use_depth': bool(use_depth), 'accepted': bool(accepted), 'reply': plain(r),
                           'disparity_shift': getattr(self.camera, 'disparity_shift', None),
                           'rgb2d': rec.get('result'), 'rgb2d_settings': getattr(self, 'rgb2d', None),
                           'request': plain(self.request)}, fh, indent=1, default=str)
        except Exception as exc:                                   # noqa: BLE001 -- a record, never the run
            log.warning('6D IN HAND: the view was not kept (%s).', exc)
            self.keep_n = 0

    def _keep_measure(self, row):
        """One in-hand measurement's outcome, a line of measure.jsonl in _keep_dir() (best-effort)."""
        if getattr(self, 'keep_n', 0) <= 0 and getattr(self, 'keep_dir', None) is None:
            return
        import json
        import os
        try:
            with open(os.path.join(self._keep_dir(), 'measure.jsonl'), 'a') as fh:
                fh.write(json.dumps(dict(row, t=time.time(), estimates=self.stats['estimates'],
                                         accepted=self.stats['accepted'], refused=self.refusals()), default=str) + '\n')
        except Exception as exc:                                   # noqa: BLE001
            log.warning('6D IN HAND: the measurement was not recorded (%s).', exc)

    def _jaw(self, tool, frame):
        """The request's `jaw` for a held plug (pose6d.in_hand.jaw_fit), or {}: the tool frame in the camera's."""
        jf = getattr(self, 'jaw_fit', None)
        if jf is None or not self.jaw_constraint:
            return {}
        return {'jaw': dict(jf, T_cam_tool=(inverse(np.asarray(frame.T_base_cam, dtype=float))
                                                      @ np.asarray(tool, dtype=float)).tolist())}

    def hold(self, tool, counts):
        """Take the plug into the hand when the gripper closes on it, leave it where it is let go.
        True while it is held."""
        closed = counts is not None and int(counts) >= self.closed_counts
        with self._lock:
            closing, self._was_closed = closed and self._was_closed is False, closed if counts is not None else None
            if self.T_tool0_plug is None and closing and self.T_base_plug is not None:
                tip = inverse(self.T_base_plug) @ np.append((tool @ self.robot.T_tool0_fingertip)[:3, 3], 1.0)
                s = float(np.clip(tip[2], P6.JUNCTION_Z[self.part] - getattr(self, 'attach_back_m', 0.0),
                                  P6.MATING_Z[self.part]))
                if np.linalg.norm(tip[:3] - [0.0, 0.0, s]) < self.attach_m:
                    self.T_tool0_plug = inverse(tool) @ self.T_base_plug
                    self.T_tool0_anchor = self.T_tool0_plug
                    self.in_hand_measured = False
                    self.held = []
                    self._epoch += 1
                    self._version += 1
                    log.info('6D tracking: the gripper holds the connector; tracking it in the hand.')
            elif self.T_tool0_plug is not None and counts is not None and not closed:
                self.T_base_plug = tool @ self.T_tool0_plug
                self.T_tool0_plug = None
                self.in_hand_measured = False
                self._epoch += 1
                self._version += 1
                log.info('6D tracking: the gripper let go of the connector; tracking it where it was let go.')
            return self.T_tool0_plug is not None

    # ------------------------------------------------------------------ results
    def in_hand(self, since=None):
        """(T_tool0_plug -- the medoid --, how many agree with it, how many) from the estimates in
        the hand (since `since`, monotonic); None without one."""
        with self._lock:
            got = [T for t, T in self.held if since is None or t >= since]
        if not got:
            return None
        T, n_agree = P6.robust_pose(got, self.part, self.agree_m, self.agree_rad)
        return T, n_agree, len(got)

    def measured_belief(self, T_ftip_conn, T_tool0_fingertip, T_junction_connector, since=None):
        """The in-hand belief from the estimates made since `since` (monotonic; now if None), once
        `min_estimates` agree (waiting up to `wait_s`) and it is within max_correction_mm/_deg of
        `T_ftip_conn` -- else `T_ftip_conn` unchanged, said why."""
        if not self.update_belief:
            self.last_measure = {'outcome': 'off', 'why': 'pose6d.in_hand.update_belief is false'}
            return T_ftip_conn
        with self._lock:
            held = self.T_tool0_plug is not None
        if not held:
            log.warning('6D IN HAND: the connector is not being tracked in the hand -- the pick\'s belief stays.')
            self.last_measure = {'outcome': 'none', 'why': 'the connector is not tracked in the hand'}
            return T_ftip_conn
        since = time.monotonic() if since is None else since
        deadline = time.monotonic() + self.wait_s
        log.info('6D IN HAND: measuring the connector in the gripper (%d agreeing estimates, up to %.0f s).',
                 self.min_estimates, self.wait_s)
        while True:
            got = self.in_hand(since)
            if (got is not None and got[1] >= self.min_estimates) or time.monotonic() >= deadline \
                    or not self.running():
                break
            time.sleep(0.2)
        if got is None or got[1] < self.min_estimates:
            log.warning('6D IN HAND: %s in %.0f s -- the pick\'s belief stays.',
                        'no estimate passed the gate' if got is None
                        else f'{got[1]} of {got[2]} estimates agree (need {self.min_estimates})', self.wait_s)
            log.warning('6D IN HAND: %d estimates made since the grasp, %d accepted; refused: %s',
                        self.stats['estimates'], self.stats['accepted'], self.refusals() or 'none')
            self.last_measure = {'outcome': 'none', 'why': 'no estimate passed the gate' if got is None
                                 else f'{got[1]} of {got[2]} estimates agree (need {self.min_estimates})'}
            self._keep_measure(dict(self.last_measure, source='tracker'))
            return T_ftip_conn
        out = self._take(got, T_ftip_conn, T_tool0_fingertip, T_junction_connector)
        self._keep_measure(dict(self.last_measure, source='tracker', agree=got[1], of=got[2],
                                T_tool0_plug_medoid=np.asarray(got[0]).tolist()))
        return out

    def constrain(self, T_ftip_conn_new, T_ftip_conn, T_tool0_fingertip):
        """The measured belief with the jaws' 2 fixed DOF kept from the grasp (jaw_constrained); as it is with
        pose6d.in_hand.jaw_constraint off. (belief, shift dropped m, tilt dropped rad)."""
        if not self.jaw_constraint:
            return np.asarray(T_ftip_conn_new, dtype=float), 0.0, 0.0
        ref = T_ftip_conn if self.jaw_ref is None else self.jaw_ref
        Tf = np.asarray(T_tool0_fingertip, dtype=float)
        C, dy, tilt = jaw_constrained(Tf @ np.asarray(T_ftip_conn_new, dtype=float), Tf @ np.asarray(ref, dtype=float),
                                      round_part=P6.SYMMETRY[self.part] != 'none')
        return inverse(Tf) @ C, dy, tilt

    def _take(self, got, T_ftip_conn, T_tool0_fingertip, T_junction_connector, what='estimates'):
        """`got` (the medoid T_tool0_plug, how many agree, how many) as the belief: the jaws' fixed DOF kept, and
        only within max_correction_mm/_deg of `T_ftip_conn` -- else `T_ftip_conn`, said why."""
        T_ftip_plug = inverse(T_tool0_fingertip) @ got[0]
        T_new = P6.belief_from_plug(T_ftip_plug, T_junction_connector, T_ftip_conn, self.part)
        T_new, dy, tilt = self.constrain(T_new, T_ftip_conn, T_tool0_fingertip)
        d_lin, d_ang = pose_error(T_ftip_conn, T_new)
        T_old = np.asarray(T_ftip_conn, dtype=float)
        slide = float((np.asarray(T_new)[:3, 3] - T_old[:3, 3]) @ T_old[:3, 0])     # along the connector's +X
        max_slide = getattr(self, 'max_slide_m', None)
        if max_slide is not None and abs(slide) > max_slide:
            why = ('held %.0f mm %s along the plug than the prompt places it (over body_max_slide_mm %.0f): not by its '
                   'body -- re-place it, the pads on the black body' % (1000 * abs(slide),
                                                                        'further out' if slide > 0 else 'further in',
                                                                        1000 * max_slide))
            log.error('6D IN HAND: the measured connector is %s.', why)
            self.last_measure = {'outcome': 'refused', 'mm': 1000 * d_lin, 'deg': float(np.degrees(d_ang)),
                                 'slide_mm': 1000 * slide, 'why': why}
            return T_ftip_conn
        if d_lin > self.max_corr_m or d_ang > self.max_corr_rad:
            log.error('6D IN HAND: the measured connector is %.1f mm / %.1f deg from the pick\'s belief -- over '
                      'pose6d.in_hand.max_correction_mm/_deg (%.0f mm / %.0f deg); the pick\'s belief stays.', 1000 * d_lin,
                      np.degrees(d_ang), 1000 * self.max_corr_m, np.degrees(self.max_corr_rad))
            self.last_measure = {'outcome': 'refused', 'mm': 1000 * d_lin, 'deg': float(np.degrees(d_ang)),
                                 'why': 'over the correction limit'}
            return T_ftip_conn
        self.in_hand_measured = True                     # from here the depth measure holds it tight (depth_axis.tracked)
        self.last_measure = {'outcome': 'taken', 'mm': 1000 * d_lin, 'deg': float(np.degrees(d_ang)),
                             'jaw_shift_mm': 1000 * dy, 'jaw_tilt_deg': float(np.degrees(tilt))}
        log.info('6D IN HAND: %d of %d %s agree; the belief moves %.1f mm / %.1f deg to the measured '
                 'connector (%s).%s', got[1], got[2], what, 1000 * d_lin, np.degrees(d_ang),
                 'its whole pose' if P6.SYMMETRY[self.part] == 'none' else 'its axis and position; its turn about the axis kept',
                 '' if not self.jaw_constraint else
                 ' The jaws fix 2 DOF: of the estimate, %+.1f mm along the closing axis and %.1f deg out of the pads\' '
                 'plane were not taken -- its slide along the pads, its pivot about the closing axis and its turn about '
                 'its own axis were.'
                 % (1000 * dy, np.degrees(tilt)))
        return T_new

    def from_views(self, views, T_ftip_conn, T_tool0_fingertip, T_junction_connector, label='views'):
        """THE IN-HAND BELIEF FROM VIEWS TAKEN FOR SOMETHING ELSE (the user, 2026-11-12: "when socket is viewed from
        multiple angles, also update the connector in-hand pose"). The held plug is in every frame of the socket's
        refine -- at one place in the image (the camera is on the flange) but against a different background and
        light from each view: each frame gives one estimate from the belief, and those that agree (min_estimates)
        are taken as measured_belief takes its own -- the jaws' fixed DOF kept, within max_correction. `views`:
        [(joints, Frame)]. Not while the tracker's own loop runs (the estimator is one at a time)."""
        if not self.update_belief or not views:
            return T_ftip_conn
        T_tool0_plug = T_tool0_fingertip @ P6.plug_from_belief(T_ftip_conn, T_junction_connector, self.part)
        est, n2d, why2d = [], 0, []
        for _q, frame in views:
            if getattr(frame, 'T_base_cam', None) is None:
                continue
            self._rgb2d_rec = None
            tool = np.asarray(frame.T_base_cam, dtype=float) @ inverse(self.robot.T_tool0_cam)
            prior = tool @ T_tool0_plug
            use_depth = self.use_depth
            if use_depth is None:
                centre = prior[:3, :3] @ P6.CENTRE_M[self.part] + prior[:3, 3]
                use_depth = bool(getattr(frame, 'depth', None) is not None and np.linalg.norm(
                    centre - np.asarray(frame.T_base_cam, dtype=float)[:3, 3]) >= self.depth_min_m)
            try:
                r = self._held_estimate(frame, tool, prior, use_depth)
            except P6.Pose6DError as exc:
                log.warning('6D IN HAND (%s): the estimator failed on a view (%s).', label, exc)
                continue
            if r.get('found'):
                est.append(inverse(tool) @ np.asarray(r['T_base_obj'], dtype=float))
                n2d += r.get('method') == 'rgb2d'
            self._tally(r)
            self._keep(frame, tool, prior, r, use_depth, f'views ({label})', r.get('found'), force=True)
            if getattr(self, 'rgb2d', None) is not None and (self.rgb2d_last or {}).get('why'):
                why2d.append(self.rgb2d_last['why'])
        if getattr(self, 'rgb2d', None) is not None:
            log.info('6D IN HAND (%s): %d of %d views from the 2D outline%s%s.', label, n2d, len(views),
                     f', {len(est) - n2d} from the CAD fit' if self.rgb2d_fallback else '',
                     ('; refused: ' + '; '.join(why2d)) if why2d else '')
        if not est:
            self.last_measure = {'outcome': 'none', 'why': f'no view of {len(views)} passed the gate'}
            self._keep_measure(dict(self.last_measure, source=f'views ({label})'))
            log.warning('6D IN HAND (%s): the connector passed the gate in none of %d views -- the belief stays.',
                        label, len(views))
            return T_ftip_conn
        T, n_agree = P6.robust_pose(est, self.part, self.agree_m, self.agree_rad)
        if n_agree < self.min_estimates:
            self.last_measure = {'outcome': 'none', 'why': f'{n_agree} of {len(est)} views agree (need {self.min_estimates})'}
            self._keep_measure(dict(self.last_measure, source=f'views ({label})'))
            log.warning('6D IN HAND (%s): %d of %d views agree (need %d) -- the belief stays.', label, n_agree,
                        len(est), self.min_estimates)
            return T_ftip_conn
        out = self._take((T, n_agree, len(est)), T_ftip_conn, T_tool0_fingertip, T_junction_connector,
                         what=f'views ({label})')
        self._keep_measure(dict(self.last_measure, source=f'views ({label})', agree=n_agree, of=len(est),
                                T_tool0_plug_medoid=np.asarray(T).tolist()))
        return out

    def report(self, T_tool0_fingertip, T_ftip_junction_commanded):
        """Log where the junction is in the fingertip's frame, measured in the hand, against where
        the grasp meant it to be (the inverse of fingertip_in_connector)."""
        got = self.in_hand()
        if got is None:
            log.info('6D IN HAND: no estimate in the hand passed the gate (%d/%d accepted overall).',
                     self.stats['accepted'], self.stats['estimates'])
            return None
        J = inverse(T_tool0_fingertip) @ got[0] @ P6.T_cord_junction(self.part)
        C = np.asarray(T_ftip_junction_commanded, dtype=float)
        d = inverse(C) @ J
        tilt = np.degrees(np.arccos(np.clip(J[:3, 0] @ C[:3, 0], -1.0, 1.0)))
        log.info('6D IN HAND (%d of %d estimates agree): the junction sits %s mm from where the grasp meant it '
                 '(its frame: x along the connector), its axis %.1f deg off.', got[1], got[2],
                 (d[:3, 3] * 1000).round(1).tolist(), tilt)
        return d

    # ------------------------------------------------------------------ the live view
    def draw(self, tool):
        with self._lock:
            held = self.T_tool0_plug is not None
            if not held and self._version == self._drawn:
                return
            self._drawn = self._version
            T = tool @ self.T_tool0_plug if held else self.T_base_plug
            r, n = self.last, len(self.held)
        if T is None:
            return
        items = part_items(self.cfg, self.part, T, GOLD if r is None or r.get('found') else GREY)
        items.append({'type': 'pose', 'T': P6.junction_from_plug(T, part=self.part).tolist(), 'length': 0.03})
        where = 'in the gripper' if held else 'lying'
        last = 'no estimate yet' if r is None else (
            f"last {'accepted' if r.get('found') else 'rejected'} ({_terms(r)})")
        agree = ''
        if held and n:
            got = self.in_hand()
            agree = f'; {got[1]} of {got[2]} in-hand estimates agree' if got else ''
        send_overlay(self.robot, OVERLAY_CONNECTOR, items,
                     [(f"6D tracking: connector {where}; {last}{agree}; "
                       f"{self.stats['accepted']}/{self.stats['estimates']} accepted")])


# ================================================================================ ONLINE THROUGH CONTACT
def online_cfg(cfg):
    """pose6d.online (bnc_assembly.yaml), as a dict ({} without one)."""
    return dict((cfg.section('pose6d') or {}).get('online') or {}) if cfg.get('pose6d') else {}


def socket_tracker(cfg, robot, camera):
    """A SocketTracker (pose6d.online.enabled, a real arm, a camera), or None."""
    if robot.arm.dry_run or camera is None or not bool(online_cfg(cfg).get('enabled', False)):
        return None
    return SocketTracker(cfg, robot, camera)


class SocketTracker(ConnectorTracker):
    """THE SOCKET KEPT ESTIMATED THROUGH CONTACT (the user, 2026-11-11: "update both the in-hand connector
    pose and the socket pose via the RGBD data online during all contact phases"). The ConnectorTracker's
    loop -- one wrist frame, one estimate refined from the last, in a thread of its own -- for the socket,
    which never moves: every accepted estimate is kept in base, and the pose is the medoid of the last
    `history` (pose6d.online.socket). The held plug hides part of it, so the gate is looser than the
    localization's and agreement over time makes up for it. Drawn as the socket's overlay (pose6d_socket),
    so the live view shows the socket where the newest agreed estimate puts it. It observes; OnlinePoses
    decides what the run does with it.

    NOT FROM A VIEW THE TOOL HIDES IT IN (pose6d.online.socket.min_visible; 2026-11-12 22:17): within ~15 mm of
    the mate the gripper and the plug stand in front of the socket -- its barrel behind the plug's front -- and
    the single-view estimates made there put it ~5 mm / 3 deg off the 5-view refine, which the engage camera's
    frames show was right; the insertion followed them 8.5 mm sideways, off the socket. A frame in which less than
    min_visible of the socket's outline (at its last pose) is clear of the tool's mask (tool_mask) is not
    estimated from: the pose stays the last agreed one."""

    def __init__(self, cfg, robot, camera):
        super().__init__(cfg, robot, camera)
        c = dict(online_cfg(cfg).get('socket') or {})
        self.part = P6.socket_part(cfg)
        self.rgb2d = None                        # the held plug's 2D estimate: not the socket's
        self.enabled = bool(online_cfg(cfg).get('enabled', False))
        self.gap = float(c.get('gap_s', 0.5))
        self.miss_wait = float(c.get('miss_wait_s', 1.0))
        self.request = {k: c[k] for k in ('min_iou', 'min_edge', 'min_cover') if k in c}
        self.request.update(joint_iters=0, refine_only=True, quiet=True)
        ud = c.get('use_depth', 'auto')
        self.use_depth = None if str(ud).lower() == 'auto' else bool(ud)
        self.depth_min_m = float(c.get('depth_min_mm', 70.0)) / 1000.0
        self.history = max(1, int(c.get('history', 7)))
        self.agree_m = float(c.get('agree_mm', 3.0)) / 1000.0
        self.agree_rad = np.radians(float(c.get('agree_deg', 5.0)))
        self.base = []                           # [(monotonic time, T_base_socket)] accepted
        self.min_visible = float(c.get('min_visible', 0.8))
        self.visible = None                      # of its outline, clear of the tool in the newest frame (0..1)
        self._pts = None                         # its CAD points (False: none to be had)
        self._mask = (None, None)                # (what it was made for, the tool's mask)
        self._hidden_said = None

    def start(self, T_base_plug=None, T_tool0_plug=None):
        """Track from the socket at `T_base_plug` (its last 6D pose)."""
        if not self.enabled or T_base_plug is None:
            return
        super().start(T_base_plug=T_base_plug)
        with self._lock:
            self.base = []
            self.visible, self._hidden_said = None, None

    def hold(self, tool, counts):
        return False                             # the socket is never in the hand

    def step(self, frame=None):
        if frame is None:
            try:
                frame = self.camera.capture(reconnect=False)
            except TypeError:
                frame = self.camera.capture()
        if frame is None or frame.T_base_cam is None or frame.depth is None:
            return True
        with self._lock:
            epoch, prior = self._epoch, self.T_base_plug
        if prior is None:
            return False
        vis = self._visible(frame, prior)
        hidden = vis is not None and vis < self.min_visible
        with self._lock:
            self.visible = vis
            if hidden:
                self.stats['hidden'] = self.stats.get('hidden', 0) + 1
                self._version += 1
        if hidden != self._hidden_said and vis is not None:
            self._hidden_said = hidden
            log.info('6D ONLINE: the socket is %.0f%% clear of the gripper and the held part -- %s '
                     '(pose6d.online.socket.min_visible %.0f%%).', 100 * vis,
                     'NOT estimated from here: its last agreed pose stays' if hidden else 'estimated from here',
                     100 * self.min_visible)
        if hidden:
            return True
        use_depth = self.use_depth
        if use_depth is None:
            centre = prior[:3, :3] @ P6.CENTRE_M[self.part] + prior[:3, 3]
            use_depth = bool(np.linalg.norm(centre - np.asarray(frame.T_base_cam, dtype=float)[:3, 3]) >= self.depth_min_m)
        r = P6.service(self.cfg).estimate(self.part, [frame], prior=prior, use_depth=use_depth, hide_gripper=True,
                                          **self.request)
        with self._lock:
            self.stats['estimates'] += 1
            self.last = r
            if not r.get('found') or epoch != self._epoch:
                return True
            self.stats['accepted'] += 1
            self.base = (self.base + [(time.monotonic(), np.asarray(r['T_base_obj'], dtype=float))])[-self.history:]
            self.T_base_plug = P6.robust_pose([T for _, T in self.base], self.part, self.agree_m, self.agree_rad)[0]
            self._version += 1
        return True

    def _visible(self, frame, prior):
        """Of the socket's outline at `prior`, the fraction clear of the tool in `frame` (visible_fraction); None
        when it is not asked for (min_visible 0) or cannot be told (no CAD, no image)."""
        if self.min_visible <= 0.0 or self._pts is False or getattr(frame, 'color', None) is None:
            return None
        try:
            if self._pts is None:
                from ..robot import tool_geometry
                mesh = P6.cad_mesh(self.cfg, self.part, name=P6.OBJECTS[self.part])
                if mesh is None:
                    self._pts = False
                    return None
                pts = tool_geometry.read_ply(mesh[0])[0] * mesh[1]
                self._pts = pts[np.linspace(0, len(pts) - 1, min(len(pts), 600)).astype(int)]
            size = (int(frame.color.shape[1]), int(frame.color.shape[0]))
            key = (id(getattr(self.robot, 'held', None)), size)
            if self._mask[0] != key:
                self._mask = (key, tool_mask(self.robot, frame.K, size))
            T = np.asarray(prior, dtype=float)
            return visible_fraction(frame.K, size, self._mask[1], frame.T_base_cam,
                                    (T[:3, :3] @ self._pts.T).T + T[:3, 3])
        except Exception as exc:                 # noqa: BLE001 -- a gate that cannot be computed gates nothing
            log.debug('6D ONLINE: the socket\'s visibility could not be told (%s).', exc)
            self._pts = False
            return None

    def measured(self, since=None):
        """(T_base_socket -- the medoid --, how many agree with it, how many) from the estimates since `since`
        (monotonic), or None without one."""
        with self._lock:
            got = [T for t, T in self.base if since is None or t >= since]
        if not got:
            return None
        T, n_agree = P6.robust_pose(got, self.part, self.agree_m, self.agree_rad)
        return T, n_agree, len(got)

    def draw(self, tool):
        with self._lock:
            if self._version == self._drawn:
                return
            self._drawn = self._version
            T, r, n = self.T_base_plug, self.last, len(self.base)
            vis, hid = self.visible, self.stats.get('hidden', 0)
        if T is None:
            return
        m = mesh_item(self.cfg, self.part, T, BLUE)
        items = [m] if m is not None else part_items(self.cfg, self.part, T, BLUE)
        items.append({'type': 'pose', 'T': np.asarray(T, dtype=float).tolist(), 'length': 0.04})
        last = 'no estimate yet' if r is None else f"last {'accepted' if r.get('found') else 'rejected'} ({_terms(r)})"
        got = self.measured() if n else None
        agree = f'; {got[1]} of {got[2]} agree' if got else ''
        seen = '' if vis is None else (f'; {100 * vis:.0f}% clear of the tool'
                                       + (f' -- hidden, not estimated ({hid} frames)' if vis < self.min_visible else ''))
        send_overlay(self.robot, OVERLAY_SOCKET, items,
                     [f"6D online: socket; {last}{agree}; {self.stats['accepted']}/{self.stats['estimates']} accepted"
                      f"{seen}"])


def _limited_step(A, G, max_m, max_rad):
    """`A` moved toward `G` (4x4, in the same frame) by at most `max_m` of translation and `max_rad` of turn."""
    d = G[:3, 3] - A[:3, 3]
    n = float(np.linalg.norm(d))
    out = np.array(A, dtype=float)
    out[:3, 3] = A[:3, 3] + (d if n <= max_m else d * (max_m / n))
    rv = Rotation.from_matrix(G[:3, :3] @ A[:3, :3].T).as_rotvec()
    a = float(np.linalg.norm(rv))
    if a > max_rad:
        rv = rv * (max_rad / a)
    out[:3, :3] = Rotation.from_rotvec(rv).as_matrix() @ A[:3, :3]
    return out


def _drop(D, axis, axial, round_part):
    """A delta in a part's own frame with what is not to be taken from vision dropped: the translation along
    `axis` (0 = x, 2 = z) unless `axial`, and -- for a round part -- the turn about it (no view tells it): only
    the axis's tilt is kept."""
    D = np.array(D, dtype=float)
    if not axial:
        D[axis, 3] = 0.0
    if round_part:
        e = np.zeros(3)
        e[axis] = 1.0
        a = D[:3, :3] @ e
        rv = np.cross(e, a)
        s = float(np.linalg.norm(rv))
        ang = float(np.arctan2(s, float(e @ a)))
        D[:3, :3] = np.eye(3) if s < 1e-12 else Rotation.from_rotvec(rv / s * ang).as_matrix()
    return D


class OnlinePoses:
    """THE SOCKET AND THE HELD CONNECTOR, UPDATED ONLINE THROUGH CONTACT (pose6d.online; the user, 2026-11-11).

    Every contact reference the insertion builds is `T_target @ row @ inv(T_tool0_conn)` (bnc_assembly
    traj_ref). A re-measured target T' and in-hand pose C' turn ANY such reference into

        ref' = T' @ row @ inv(C') = L @ ref @ R,      L = T' T^-1 (base),  R = C C'^-1 (tool0)

    so the correction is applied in one place -- the compliance controller's command (robot/admittance.py:
    the arm's `reference_correction`) -- and reaches every loop of the phase without touching them.

    WHAT IS TAKEN FROM THE ESTIMATES: the socket tracker's medoid and the in-hand tracker's, once
    `min_estimates` agree since the phase began, each as a delta in the part's OWN frame from the beliefs the
    phase started on -- without the translation along the insertion axis (`axial: false`: the contact measures
    depth; a single view's range is its weakest direction) and, for a round part, without the turn about it.
    A delta past max_socket_mm/_deg (max_hand_mm/_deg) is refused (said once). APPLIED GRADUALLY: the applied
    deltas move toward those at `rate_mm_s` / `rate_deg_s`, so a new estimate is never a step in the reference
    while the plug is touching the socket.

    applied() gives the corrected socket pose and in-hand belief, for the run to adopt when the phase ends."""

    def __init__(self, cfg, robot, sock, conn, T_socket0, T_ftip_conn0, T_junction_conn, target_fn):
        c = online_cfg(cfg)
        self.robot, self.sock, self.conn = robot, sock, conn
        self.T_s0 = np.asarray(T_socket0, dtype=float)
        self.F0 = np.asarray(T_ftip_conn0, dtype=float)
        self.C0 = robot.T_tool0_fingertip @ self.F0
        self.T_jc = np.asarray(T_junction_conn, dtype=float)
        self.target_fn = target_fn               # socket pose -> the run's target frame (P6.target_from_socket)
        self.Tt0 = target_fn(self.T_s0)
        self.min_est = max(1, int(c.get('min_estimates', 2)))
        self.rate_m = float(c.get('rate_mm_s', 1.0)) / 1000.0
        self.rate_rad = np.radians(float(c.get('rate_deg_s', 1.0)))
        self.max_s = (float(c.get('max_socket_mm', 5.0)) / 1000.0, np.radians(float(c.get('max_socket_deg', 5.0))))
        self.max_h = (float(c.get('max_hand_mm', 5.0)) / 1000.0, np.radians(float(c.get('max_hand_deg', 5.0))))
        self.axial = bool(c.get('axial', False))
        self.since = time.monotonic()
        self.D = np.eye(4)                       # applied socket delta, in the socket's frame
        self.E = np.eye(4)                       # applied in-hand delta, in the connector's frame
        self.D_goal, self.E_goal = np.eye(4), np.eye(4)
        self._L, self._R = np.eye(4), np.eye(4)
        self._t_goal, self._t_last = 0.0, None
        self._refused = set()
        self.used = {'socket': 0, 'hand': 0}

    # -------------------------------------------------------------- the goals, from the trackers
    def _goals(self):
        if self.sock is not None:
            got = self.sock.measured(self.since)
            if got is not None and got[1] >= self.min_est:
                D = _drop(inverse(self.T_s0) @ got[0], 2, self.axial, P6.SYMMETRY[self.sock.part] != 'none')
                lin, ang = float(np.linalg.norm(D[:3, 3])), float(Rotation.from_matrix(D[:3, :3]).magnitude())
                if lin <= self.max_s[0] and ang <= self.max_s[1]:
                    self.D_goal, self.used['socket'] = D, got[2]
                elif ('socket', got[2]) not in self._refused:
                    self._refused.add(('socket', got[2]))
                    log.warning('6D ONLINE: the socket estimate is %.1f mm / %.1f deg from the one the contact began on '
                                '-- over pose6d.online.max_socket_mm/_deg; not followed.', 1000 * lin, np.degrees(ang))
        if self.conn is not None:
            got = self.conn.in_hand(self.since)
            if got is not None and got[1] >= self.min_est:
                F = P6.belief_from_plug(inverse(self.robot.T_tool0_fingertip) @ got[0], self.T_jc, self.F0,
                                        self.conn.part)
                if hasattr(self.conn, 'constrain'):          # the jaws' 2 fixed DOF kept (jaw_constrained)
                    F = self.conn.constrain(F, self.F0, self.robot.T_tool0_fingertip)[0]
                E = _drop(inverse(self.C0) @ (self.robot.T_tool0_fingertip @ F), 0, self.axial,
                          P6.SYMMETRY[self.conn.part] != 'none')
                lin, ang = float(np.linalg.norm(E[:3, 3])), float(Rotation.from_matrix(E[:3, :3]).magnitude())
                if lin <= self.max_h[0] and ang <= self.max_h[1]:
                    self.E_goal, self.used['hand'] = E, got[2]
                elif ('hand', got[2]) not in self._refused:
                    self._refused.add(('hand', got[2]))
                    log.warning('6D ONLINE: the in-hand estimate is %.1f mm / %.1f deg from the belief the contact began '
                                'on -- over pose6d.online.max_hand_mm/_deg; not followed.', 1000 * lin, np.degrees(ang))

    def _advance(self):
        now = time.monotonic()
        if now - self._t_goal >= 0.1:            # the trackers at most 10 times a second, not every servo cycle
            self._t_goal = now
            self._goals()
        dt = 0.0 if self._t_last is None else min(now - self._t_last, 0.1)
        self._t_last = now
        if dt > 0.0:
            self.D = _limited_step(self.D, self.D_goal, self.rate_m * dt, self.rate_rad * dt)
            self.E = _limited_step(self.E, self.E_goal, self.rate_m * dt, self.rate_rad * dt)
            self._L = self.target_fn(self.T_s0 @ self.D) @ inverse(self.Tt0)
            self._R = self.C0 @ inverse(self.E) @ inverse(self.C0)

    # -------------------------------------------------------------- the controller's hook
    def correct(self, T_ref):
        """The reference as the online estimates put it (each servo cycle)."""
        self._advance()
        return self._L @ np.asarray(T_ref, dtype=float) @ self._R

    def uncorrect(self, T):
        """A pose as the phase's own (uncorrected) references describe it: what correct() takes to `T`."""
        return inverse(self._L) @ np.asarray(T, dtype=float) @ inverse(self._R)

    # -------------------------------------------------------------- the result
    def applied(self):
        """(socket pose, in-hand belief T_ftip_conn, socket delta (mm, deg), in-hand delta (mm, deg)) as applied."""
        T_s = self.T_s0 @ self.D
        F = inverse(self.robot.T_tool0_fingertip) @ (self.C0 @ self.E)
        mm_deg = lambda M: (1000.0 * float(np.linalg.norm(M[:3, 3])),                 # noqa: E731
                            float(np.degrees(Rotation.from_matrix(M[:3, :3]).magnitude())))
        return T_s, F, mm_deg(self.D), mm_deg(self.E)
