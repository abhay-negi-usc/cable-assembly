"""Depth-scale check and calibration -- how far the wrist camera's DEPTH is off, against the marker sheet that the
colour camera and the arm both range true; and the correction for it (camera.depth_correction).

    python -m cable_assembly.apps.depth_scale_check                       # the iiwa bench
    python -m cable_assembly.apps.depth_scale_check --dry-run             # rehearse (a rendered sheet, depth 2.9% short)
    python -m cable_assembly.apps.depth_scale_check --resolve RUN_DIR     # fit a run on disk again; no arm, no camera
    python -m cable_assembly.apps.depth_scale_check --set depth_scale_check.raw=false   # VERIFY the correction

WHY (the user, 2026-11-23): the hand-eye calibration showed the D435i's colour camera ranges true and its depth ~2.9%
short at ~560 mm. The socket (~300 mm) and the held plug (~180 mm) are ranged from that depth. The model and the
two truths (arm, pnp) are perception/depth_scale.py's.

THE SETUP: the hand-eye calibration's -- the ArUco sheet flat and still on the bench (dictionary, marker size,
ids below; the calipered 42.8 mm), the arm where the camera looks down at it (start_joints_deg, or jog there). The
hand-eye must be the calibrated one: the `arm` truth leans on it.

THE RUN: the camera faces the sheet square on, over the middle of the markers it sees, and steps along the sheet's
normal through `distances_mm`, far to near (a distance where the gripper would come within min_clearance_mm of the
bench, or that the arm cannot reach on this wrist branch, is skipped). At each one it takes `frames` exposures at
every disparity shift in `shifts` whose range covers that distance (40 ranges ~133-550 mm, 0 from ~175 mm), the arm
still; their per-pixel median is the view's depth. Guarded, straight lines at speed_scale, back to the start.

THE OUTPUT (data/experiments/depth_scale_check_<stamp>/): view_NN.npz (the median depth, the raw colour, the
corners, K, D, the pose, the shift), views.csv (each view's measured and true range, both truths), result.yaml --
the fit per truth and shift, and THE CALIBRATION: `camera: depth_correction: {gain, offset_per_m}` to put in the
cell's yaml. The run measures RAW depth (it switches a configured correction off) unless depth_scale_check.raw is
false: then it measures what the correction leaves -- its residual should be ~0.
"""

import csv
import glob
import json
import os
import sys
import time

import cv2
import numpy as np
import yaml

from .. import config as urconfig
from .. import log as urlog
from ..perception import depth_scale as DS
from ..perception import hand_eye as he
from ..perception.aruco import get_dictionary
from ..transforms import from_cfg, inverse, pose_error, xyzrpy_to_matrix
from ._common import experiment_dir
from .hand_eye_calibration import _ask, _clearance, _face_on, _path_clearance

log = urlog.get('depth-scale')

FB_M_PX = 22.05          # the D435i's focal length x baseline at 848x480 (camera.set_disparity_shift)


def main():
    parser = urconfig.arg_parser('Depth-scale check: the depth camera against the marker sheet', 'depth_scale_check')
    parser.add_argument('--resolve', metavar='RUN_DIR', default=None,
                        help='fit a run already on disk again (its view_NN.npz), with this config\'s marker sizes and '
                             'hand-eye; no arm, no camera')
    args = parser.parse_args()
    cfg = urconfig.from_args(args)
    urlog.setup()
    if args.resolve:
        sys.exit(0 if resolve(cfg, args.resolve) else 1)

    from ..robot import make_arm
    arm = make_arm(cfg)
    camera = None
    ok = False
    try:
        camera = _camera(cfg, arm)
        ok = run(cfg, arm, camera, args.yes)
    except KeyboardInterrupt:
        log.warning('Interrupted.')
    finally:
        if camera is not None:
            try:
                camera.set_disparity_shift(camera.base_disparity_shift)
            except Exception:                       # noqa: BLE001
                pass
            camera.close()
        arm.disconnect()
    sys.exit(0 if ok else 1)


# ---------------------------------------------------------------------------------------------- settings
def settings(cfg):
    h = dict(cfg.section('depth_scale_check'))
    s = dict(dictionary='DICT_4X4_50', marker_size_mm=42.8, marker_sizes_mm={}, marker_ids=None,
             start_joints_deg=None, distances_mm=[550, 450, 380, 320, 280, 240, 210], shifts=[0, 40], frames=5,
             speed_scale=0.3, guard_force_n=15.0, settle_s=0.8, min_clearance_mm=30.0, min_markers=3, erode_px=4,
             truth='arm', raw=True, shift_margin=0.9, min_pnp_markers=4)
    s.update({k: v for k, v in h.items() if v is not None or k in ('marker_ids', 'start_joints_deg')})
    return s


def sizes_of(s, ids):
    per = {int(k): float(v) / 1000.0 for k, v in (s['marker_sizes_mm'] or {}).items()}
    return {m: per.get(m, float(s['marker_size_mm']) / 1000.0) for m in ids}


def shift_range_mm(shift, margin=0.9):
    """The distances a disparity shift ranges at 848x480: (fB / (126 + shift), fB / shift), inside by `margin`."""
    near = 1000.0 * FB_M_PX / (126.0 + shift) / margin
    far = 1000.0 * FB_M_PX / shift * margin if shift > 0 else np.inf
    return near, far


def _keep(corners, only):
    return {m: c for m, c in corners.items() if not only or m in set(int(i) for i in only)}


# ---------------------------------------------------------------------------------------------- dry run
def _camera(cfg, arm):
    from ..perception import RealSenseCamera
    cam = RealSenseCamera(cfg)
    if arm.dry_run:
        return _RenderedSheet(cam, arm, from_cfg(cfg.section('hand_eye')), settings(cfg))
    return cam


class _RenderedSheet:
    """Dry-run camera: a 3 x 2 grid of markers on a plane 500 mm below the start view, and that plane's depth as a
    D435i 2.9% short (gain 0.971) with a 0.004 /m disparity bias and 0.5 mm of noise -- the fit should find those."""
    GAIN, OFFSET = 0.971, 0.004

    def __init__(self, cam, arm, X, s):
        self.cam, self.arm, self.X = cam, arm, X
        self.K, self.D = cam.K, np.zeros(5)
        self.dictionary = get_dictionary(s['dictionary'])
        size = float(s['marker_size_mm']) / 1000.0
        T0 = arm.tcp_pose() @ X
        self.markers = [(36 + i, size, T0 @ xyzrpy_to_matrix([0.07 * (i % 3 - 1), 0.07 * (i // 3 - 0.5), 0.50],
                                                             [np.pi, 0.0, 0.1])) for i in range(6)]
        self.plane = self.markers[0][2]
        self.base_disparity_shift, self.depth_correction = 0, getattr(cam, 'depth_correction', None)
        log.warning('DRY RUN: a rendered sheet of markers %s, its depth %.3f x short with a %.3f /m bias.',
                    [m[0] for m in self.markers], self.GAIN, self.OFFSET)

    def set_disparity_shift(self, shift, settle_frames=5):
        return None

    def capture(self):
        T_base_cam = self.arm.tcp_pose() @ self.X
        Tc = inverse(T_base_cam)
        img = he.render_markers(self.K, self.cam.width, self.cam.height,
                                [(mid, s, Tc @ T) for mid, s, T in self.markers], self.dictionary)
        n, d = self._plane(Tc)
        H, W = self.cam.height, self.cam.width
        vs, us = np.mgrid[0:H, 0:W]
        R = DS.rays(self.K, vs.ravel().astype(float), us.ravel().astype(float))
        Zt = (d / (R @ n)).reshape(H, W)
        Zm = self.GAIN / (1.0 / Zt - self.OFFSET) + np.random.default_rng().normal(0, 0.0005, Zt.shape)
        frame = self.cam.capture()
        Zm = Zm.astype(np.float32)
        if self.depth_correction:                       # as RealSenseCamera does to every depth frame
            Zm = DS.correct(Zm, *self.depth_correction)
        frame.color, frame.D, frame.depth = img, self.D, Zm
        return frame

    def _plane(self, Tc):
        P = Tc @ self.plane
        n, p = P[:3, 2], P[:3, 3]
        return (n, float(n @ p)) if n[2] > 0 else (-n, float(-n @ p))

    def close(self):
        self.cam.close()


# ---------------------------------------------------------------------------------------------- the run
def run(cfg, arm, camera, assume_yes=False):
    s = settings(cfg)
    X = from_cfg(cfg.section('hand_eye'))
    detector = he.make_detector(get_dictionary(s['dictionary']))
    only = s['marker_ids']
    scale, f_max = float(s['speed_scale']), float(s['guard_force_n'])
    if s['raw'] and getattr(camera, 'depth_correction', None):
        log.warning('camera.depth_correction %s is OFF for this run: it measures the raw depth '
                    '(--set depth_scale_check.raw=false measures what the correction leaves).', camera.depth_correction)
        camera.depth_correction = None
    corrected = getattr(camera, 'depth_correction', None)

    if s['start_joints_deg'] is not None:
        if not _ask(assume_yes, f'Move to start_joints_deg {list(s["start_joints_deg"])}?'):
            return False
        if not arm.move_j(np.radians(np.asarray(s['start_joints_deg'], float)), label='start view', caps=scale):
            return False

    A0, frame, corners = _still(arm, camera, detector, only, s['settle_s'])
    if len(corners) < int(s['min_markers']):
        log.error('%d markers in view (min_markers %d). Put the sheet under the camera and try again.',
                  len(corners), int(s['min_markers']))
        return False
    sizes = sizes_of(s, corners)
    P_cam = np.vstack(list(DS.marker_points(corners, sizes, frame.K, frame.D).values()))
    T_base_cam0 = A0 @ X
    n_c, d_c, how = DS.sheet_plane(corners, sizes, frame.K, frame.D, depth=frame.depth)
    tilt0 = np.degrees(np.arccos(np.clip(n_c[2], -1, 1)))
    if d_c <= 0.05 or tilt0 > 60.0:
        log.error('The sheet makes no sense from the start view (%.0f mm away, tilted %.0f deg; markers %s, by their %s): '
                  'more markers in view, spread out, please.', 1000 * d_c, tilt0, sorted(corners), how)
        return False
    centre = T_base_cam0[:3, :3] @ P_cam.mean(axis=0) + T_base_cam0[:3, 3]
    normal = -(T_base_cam0[:3, :3] @ n_c)                    # out of the sheet, toward the camera
    sheet = np.eye(4)
    z = normal
    x = np.cross([0.0, 1.0, 0.0] if abs(z[1]) < 0.9 else [1.0, 0.0, 0.0], z)
    x /= np.linalg.norm(x)
    sheet[:3, :3] = np.c_[x, np.cross(z, x), z]
    sheet[:3, 3] = centre
    log.info('Start view: markers %s, the sheet %.0f mm away along its normal (tilted %.1f deg from the line of sight; '
             'by the markers\' %s).', sorted(corners), 1000.0 * d_c, tilt0, how)

    # ---- THE PLAN: face on, along the normal; clear of the bench; reachable on this branch ----
    from ..robot import tool_geometry as G
    spheres = [(np.asarray(c, float), float(r)) for c, r in G.tool_spheres(cfg)]
    bench = (centre, normal)
    clear = float(s['min_clearance_mm']) / 1000.0
    plan, q, T_prev = [], np.asarray(arm.q()), A0
    for dmm in sorted((float(v) for v in s['distances_mm']), reverse=True):
        T = _face_on(sheet, T_base_cam0, dmm / 1000.0) @ inverse(X)
        shifts = [int(sh) for sh in s['shifts'] if shift_range_mm(int(sh), s['shift_margin'])[0] <= dmm
                  <= shift_range_mm(int(sh), s['shift_margin'])[1]]
        why = None
        if not shifts:
            why = 'no disparity shift in %s ranges it' % list(s['shifts'])
        elif _clearance(T, spheres, bench) < clear or _path_clearance(T_prev, T, spheres, bench) < min(
                clear, _clearance(T_prev, spheres, bench)):
            why = 'the gripper would come within %.0f mm of the bench' % (1000 * clear)
        else:
            sol = arm.ik(T, qnear=q)
            if sol is None or not arm.joints_ok(sol) or np.max(np.abs(np.asarray(sol) - q)) > np.radians(
                    60.0) + pose_error(T_prev, T)[1]:
                why = 'out of reach on this wrist branch'
        if why:
            log.warning('  %3.0f mm: skipped -- %s.', dmm, why)
            continue
        plan.append((dmm, T, shifts))
        q, T_prev = np.asarray(sol), T
    if len(plan) < 2:
        log.error('Fewer than two distances to measure at (%s) -- start nearer face on to the sheet, or change '
                  'distances_mm.', [p[0] for p in plan])
        return False
    n_views = sum(len(p[2]) for p in plan)
    if not _ask(assume_yes, f'The camera will face the sheet and step through {[int(p[0]) for p in plan]} mm '
                f'({n_views} views x {int(s["frames"])} frames), at {scale:.0%} speed, guarded, then return here. '
                'Hand on the e-stop?'):
        return False

    out = experiment_dir(cfg, 'depth_scale_check')     # only for a run that measures
    peak = [0.0]

    def guard():
        f = arm.force()
        peak[0] = max(peak[0], f)
        return f > f_max

    def move(T, label):
        arm.zero_ft()                                # re-tared before each move (hand_eye_calibration: the drift)
        peak[0] = 0.0
        if arm.move_l(T, label=label, caps=scale):
            return True
        log.error('Move "%s" stopped (the force peaked at %.1f N, guard_force_n %.0f): the arm is LEFT WHERE IT '
                  'STOPPED.', label, peak[0], f_max)
        return False

    views, k = [], 0
    arm.add_guard(guard)
    try:
        for dmm, T, shifts in plan:
            if not move(T, f'{dmm:.0f} mm'):
                break
            for sh in shifts:
                camera.set_disparity_shift(sh)
                v = _view(arm, camera, detector, only, s, sh)
                if v is None:
                    log.warning('  %3.0f mm, shift %2d: fewer than %d markers seen -- no view.', dmm, sh,
                                int(s['min_markers']))
                    continue
                v.update(k=k, target_mm=dmm, corrected=list(corrected) if corrected else None)
                _save(out, v)
                r = DS.measure(v['depth'], v['K'], DS.hull_mask(v['corners'], v['depth'].shape, int(s['erode_px'])),
                               *DS.sheet_plane(v['corners'], sizes_of(s, v['corners']), v['K'], v['D'])[:2])
                log.info('  view %2d  %3.0f mm  shift %2d  %2d markers  %s', k, dmm, sh, len(v['corners']),
                         'no depth on the sheet' if r is None else
                         f'depth {r["z_meas_mm"]:6.1f} vs colour {r["z_true_mm"]:6.1f} mm  (x{r["ratio"]:.4f}, '
                         f'{r["n_px"]} px)')
                views.append(v)
                k += 1
        camera.set_disparity_shift(camera.base_disparity_shift)
        move(A0, 'back to start')
    finally:
        arm.clear_guards()
    if not views:
        log.error('No views.')
        return False
    return report(cfg, out, views, s)


def _still(arm, camera, detector, only, settle):
    """(T_base_tool0, frame, corners) with the arm still across the exposure."""
    for _ in range(5):
        time.sleep(settle)
        q0 = np.asarray(arm.q())
        frame = camera.capture()
        q1 = np.asarray(arm.q())
        if np.max(np.abs(q1 - q0)) < np.radians(0.01):
            return arm.fk(q1), frame, _keep(he.detect_corners(detector, frame.color), only)
    raise RuntimeError('the arm kept moving through the exposure')


def _view(arm, camera, detector, only, s, shift):
    """One view: `frames` exposures with the arm still -- their per-pixel median depth (0 where under half read),
    the first frame's colour and corners."""
    A, frame, corners = _still(arm, camera, detector, only, s['settle_s'])
    if len(corners) < int(s['min_markers']):
        return None
    stack = [frame.depth]
    for _ in range(int(s['frames']) - 1):
        f = camera.capture()
        if f.depth is not None:
            stack.append(f.depth)
    if any(d is None for d in stack):
        return None
    S = np.stack(stack).astype(np.float32)
    S[S <= 0] = np.nan
    good = np.sum(np.isfinite(S), axis=0) * 2 >= len(S)
    with np.errstate(all='ignore'):
        depth = np.where(good, np.nanmedian(S, axis=0), 0.0).astype(np.float32)
    if pose_error(A, arm.fk(np.asarray(arm.q())))[0] > 2e-4:
        log.warning('  the arm moved during the exposures -- view kept, its pose the first frame\'s.')
    return {'T_base_tool0': np.asarray(A, float), 'color': frame.color, 'depth': depth, 'corners': corners,
            'K': np.asarray(frame.K, float), 'D': np.asarray(frame.D, float).ravel(), 'shift': int(shift),
            'n_frames': len(stack)}


def _save(out, v):
    np.savez_compressed(os.path.join(out, f'view_{v["k"]:02d}.npz'), depth=v['depth'], color=v['color'],
                        K=v['K'], D=v['D'], T_base_tool0=v['T_base_tool0'],
                        meta=json.dumps({'k': v['k'], 'shift': v['shift'], 'target_mm': v['target_mm'],
                                         'n_frames': v['n_frames'], 'corrected': v['corrected'],
                                         'corners': {str(m): c.tolist() for m, c in v['corners'].items()}}))
    img = v['color'].copy()
    for m, c in v['corners'].items():
        cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 2)
    cv2.putText(img, f'{v["k"]:02d} {v["target_mm"]:.0f} mm shift {v["shift"]}', (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
    cv2.imwrite(os.path.join(out, f'view_{v["k"]:02d}.jpg'), img)


def load(run_dir):
    views = []
    for p in sorted(glob.glob(os.path.join(run_dir, 'view_*.npz'))):
        z = np.load(p)
        m = json.loads(str(z['meta']))
        views.append({'k': m['k'], 'shift': m['shift'], 'target_mm': m['target_mm'], 'n_frames': m['n_frames'],
                      'corrected': m['corrected'], 'depth': z['depth'], 'color': z['color'], 'K': z['K'], 'D': z['D'],
                      'T_base_tool0': z['T_base_tool0'],
                      'corners': {int(i): np.asarray(c, float) for i, c in m['corners'].items()}})
    return views


def resolve(cfg, run_dir):
    views = load(run_dir)
    if not views:
        log.error('%s: no view_NN.npz.', run_dir)
        return False
    log.info('RE-FITTING %s: %d views.', run_dir, len(views))
    return report(cfg, run_dir, views, settings(cfg))


# ---------------------------------------------------------------------------------------------- the fit
def analyse(views, X, s):
    """Each view against both truths, and the fits. Returns (rows, fits): fits[truth][shift or 'all']."""
    pts = {}
    for v in views:
        sizes = sizes_of(s, v['corners'])
        pts[v['k']] = np.vstack(list(DS.marker_points(v['corners'], sizes, v['K'], v['D']).values()))
    # the ARM truth: the sheet's plane in base, through every view's marker centres -- a misread one left out
    P_base = np.vstack([DS.to_frame(v['T_base_tool0'] @ X, pts[v['k']]) for v in views])
    n_b, d_b, rms_b, kept = DS.fit_plane_robust(P_base)
    ids = sorted({m for v in views for m in v['corners']})
    across = np.linalg.svd(P_base[kept] - P_base[kept].mean(axis=0), compute_uv=False)[1] / np.sqrt(kept.sum())
    if len(ids) < 4 or across < 0.03:
        log.error('THE ARM TRUTH IS NOT A PLANE: the views saw markers %s, %.0f mm across their line (need >= 4, '
                  '>= 30 mm) -- a plane through markers in a line tilts freely about it. Use --set '
                  'depth_scale_check.truth=pnp only if the views had >= 4 markers spread out; better, run again with '
                  'more of the sheet in view.', ids, 1000 * across)
    rows = []
    for v in views:
        mask = DS.hull_mask(v['corners'], v['depth'].shape, int(s['erode_px']))
        row = {'k': v['k'], 'target_mm': v['target_mm'], 'shift': v['shift'], 'markers': len(v['corners'])}
        # the PNP truth needs min_pnp_markers (4: three nearly in a line tilted it 81 deg, 2026-11-24)
        own = DS.sheet_plane(v['corners'], sizes_of(s, v['corners']), v['K'], v['D'])
        own = own[:2] if own[2] == 'centres' and len(v['corners']) >= int(s['min_pnp_markers']) else None
        for name, plane in (('arm', DS.plane_in(inverse(v['T_base_tool0'] @ X), n_b, d_b)), ('pnp', own)):
            r = None if plane is None else DS.measure(v['depth'], v['K'], mask, *plane)
            for key in ('z_true_mm', 'z_meas_mm', 'ratio', 'tilt_deg', 'rms_mm', 'n_px'):
                row[f'{name}_{key}'] = np.nan if r is None else r[key]
        rows.append(row)
    fits = {}
    for truth in ('arm', 'pnp'):
        ok = [r for r in rows if np.isfinite(r[f'{truth}_z_meas_mm'])]
        fits[truth] = {}
        for key, sel in [('all', ok)] + [(int(sh), [r for r in ok if r['shift'] == sh])
                                         for sh in sorted({r['shift'] for r in ok})]:
            if len(sel) >= 2:
                fits[truth][key] = DS.fit([r[f'{truth}_z_meas_mm'] for r in sel], [r[f'{truth}_z_true_mm'] for r in sel])
    return rows, fits, {'sheet_rms_mm': 1000.0 * rms_b, 'n_points': len(P_base), 'n_dropped': int((~kept).sum())}


def report(cfg, out, views, s):
    X = from_cfg(cfg.section('hand_eye'))
    rows, fits, sheet = analyse(views, X, s)
    with open(os.path.join(out, 'views.csv'), 'w', newline='') as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    truth = s['truth'] if s['truth'] in fits and 'all' in fits[s['truth']] else 'pnp'
    log.info('=' * 78)
    log.info('DEPTH vs THE SHEET, %d views (%s). The sheet\'s plane in base: %.2f mm rms over %d marker centres '
             '(%d misread, left out; the hand-eye, the PnP and the paper together).', len(rows),
             'RAW depth' if not views[0].get('corrected') else f'CORRECTED by {views[0]["corrected"]}',
             sheet['sheet_rms_mm'], sheet['n_points'], sheet['n_dropped'])
    log.info('  view  dist  shift   %-30s %-30s tilt  rms', 'arm: depth / true (ratio)', 'pnp: depth / true (ratio)')
    for r in rows:
        log.info('  %4d  %4.0f   %3d    %6.1f / %6.1f mm (x%.4f)    %6.1f / %6.1f mm (x%.4f)   %4.1f  %4.1f', r['k'],
                 r['target_mm'], r['shift'], r['arm_z_meas_mm'], r['arm_z_true_mm'], r['arm_ratio'],
                 r['pnp_z_meas_mm'], r['pnp_z_true_mm'], r['pnp_ratio'], r['arm_tilt_deg'], r['arm_rms_mm'])
    for t in ('arm', 'pnp'):
        for key, f in fits[t].items():
            line = (f'  {t:3s} {"all shifts" if key == "all" else f"shift {key}":10s} n {f["n"]:2d}: raw error rms '
                    f'{f["raw"]["rms_mm"]:5.2f} max {f["raw"]["max_mm"]:5.2f} mm | scale x{1 / f["scale"]["gain"]:.4f} '
                    f'(gain {f["scale"]["gain"]:.4f}) -> rms {f["scale"]["rms_mm"]:4.2f} mm')
            if 'offset' in f:
                line += (f' | gain {f["offset"]["gain"]:.4f} + {f["offset"]["offset_per_m"]:+.4f}/m -> rms '
                         f'{f["offset"]["rms_mm"]:4.2f} mm')
            log.info(line)
    if 'all' not in fits.get(truth, {}):
        log.error('Too few views with depth on the sheet to fit.')
        return False
    f = fits[truth]['all']
    model = DS.choose(f)
    g, b = f[model]['gain'], f[model]['offset_per_m']
    if views[0].get('corrected'):
        g0, b0 = views[0]['corrected']                  # what is left, composed onto what was applied
        g, b = g * g0, g * b0 + b
    others = {k: v['scale']['gain'] for k, v in fits[truth].items() if k != 'all'}
    spread = (max(others.values()) - min(others.values())) if len(others) > 1 else 0.0
    result = {'n_views': len(rows), 'truth': truth, 'model': model, 'raw_depth': not views[0].get('corrected'),
              'fits': {t: {str(k): v for k, v in fv.items()} for t, fv in fits.items()}, 'sheet': sheet,
              'camera': {'depth_correction': {'gain': round(float(g), 5), 'offset_per_m': round(float(b), 5)}}}
    with open(os.path.join(out, 'result.yaml'), 'w') as fh:
        yaml.safe_dump(result, fh, sort_keys=False)
    log.info('=' * 78)
    log.info('THE CALIBRATION (the %s truth, the %s model: %.2f mm rms left, from %.2f raw; the shifts\' scales %s):',
             truth, model, f[model]['rms_mm'], f['raw']['rms_mm'],
             ', '.join(f'{k}: x{1 / v:.4f}' for k, v in others.items()) or '-')
    if spread > 0.005:
        log.warning('The shifts disagree by %.1f%% in scale -- a per-shift correction may be needed; look at '
                    'views.csv.', 100 * spread)
    if truth == 'arm' and 'all' in fits['pnp']:
        gp = fits['pnp']['all']['scale']['gain']
        if abs(gp - f['scale']['gain']) > 0.005:
            log.warning('The two truths disagree on the scale (arm x%.4f, pnp x%.4f): suspect the hand-eye or the '
                        'marker size.', 1 / f['scale']['gain'], 1 / gp)
    log.info('Put this in configs/cells/<cell>.yaml, under camera:')
    log.info('  depth_correction:        # %s', os.path.basename(os.path.normpath(out)))
    log.info('    gain: %.5f', g)
    log.info('    offset_per_m: %.5f', b)
    log.info('Then run this again with --set depth_scale_check.raw=false: the error left should be ~0.')
    log.info('Saved: %s', out)
    return result


if __name__ == '__main__':
    main()
