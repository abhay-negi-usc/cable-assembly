"""THE DEPTH CAMERA'S RANGE ERROR, measured against the colour camera's markers and the arm (apps/depth_scale_check;
the user, 2026-11-23: "write this test ... and write the calibration as well based on the data of this test").

WHY. The hand-eye calibration (2026-11-23) showed the D435i's COLOUR camera ranges true -- its marker sheet re-solved
3% small or large fits 3x worse -- while its DEPTH read the same sheet ~2.9% short (depth/colour 0.971 at ~560 mm).

THE MODEL. A D400 measures disparity and reports Z = fB / disparity. A wrong focal length x baseline (fB) scales every
depth; a sub-pixel disparity bias adds an error growing as Z^2. Both are one straight line in INVERSE depth:

    1 / Z_true = gain / Z_measured + offset_per_m

gain = fB_reported / fB_true (0.971: depth 2.9% short), offset_per_m = -bias / fB_true. The disparity shift is an
exact integer added to the disparity, so the same two numbers hold at every shift. The correction (camera.py, every
depth frame, camera.depth_correction) is Z_true = Z / (gain + offset_per_m * Z).

THE TRUTH, per view, is the marker sheet's plane in the camera frame, two ways:
  arm   the sheet's plane in base_link -- fitted once to the marker corners of EVERY view (each view's colour PnP
        carried to base by FK and the hand-eye) -- brought into each view by FK and the hand-eye. Its noise averages
        over the views; it leans on the hand-eye (calibrated 2026-11-23, 0.78 px).
  pnp   the plane through that view's own marker corners (colour PnP, the calipered marker size). Needs no arm;
        noisier (a 42.8 mm marker at 600 mm is ~65 px across).
For each depth pixel inside the markers' hull: the true range along its ray, Z_true = d / (n . ray).
"""

import cv2
import numpy as np

from . import hand_eye as he


# ---------------------------------------------------------------------------------------------- planes
def fit_plane(P):
    """(n, d) of the least-squares plane n . X = d through the (N, 3) points, n's z >= 0 (away from a camera at the
    origin looking along +z), plus its rms (m)."""
    P = np.asarray(P, float)
    c = P.mean(axis=0)
    _, _, Vt = np.linalg.svd(P - c, full_matrices=False)
    n = Vt[2]
    if n[2] < 0:
        n = -n
    return n, float(n @ c), float(np.sqrt(np.mean(((P - c) @ n) ** 2)))


def fit_plane_robust(P, k=3.0, floor_mm=1.0, iters=5):
    """fit_plane without the outliers: points more than k x the residuals' MAD (at least floor_mm) off it are left
    out, refitting until none is. (2026-11-24: one marker read 29 mm off the sheet -- half out of the image -- put
    the plane's rms at 4.5 mm and its tilt off.) Returns (n, d, rms, kept: bool mask)."""
    P = np.asarray(P, float)
    keep = np.ones(len(P), bool)
    for _ in range(iters):
        n, d, _ = fit_plane(P[keep])
        e = np.abs(P @ n - d)
        tol = max(k * 1.4826 * np.median(e[keep]), floor_mm / 1000.0)
        new = e <= tol
        if new.sum() < 3 or np.array_equal(new, keep):
            break
        keep = new
    n, d, rms = fit_plane(P[keep])
    return n, d, rms, keep


def marker_points(corners, sizes, K, D):
    """{id: (1, 3) the marker's CENTRE in the camera frame} from its colour PnP -- the mean of IPPE's two solutions'.
    NOT its corners: the two solutions are mirrored tilts several degrees apart (hand_eye.marker_poses), which moves
    a 42.8 mm marker's corners +-2 mm in depth (the dry run: 2.7 mm rms about the sheet's plane, the fit's offset
    pulled 4x); the centre is the same in both."""
    out = {}
    for m, c in corners.items():
        Ts = he.marker_poses(c, sizes[m], K, D)
        out[m] = np.mean([T[:3, 3] for T in Ts], axis=0)[None, :]
    return out


def marker_normal(corners, sizes, K, D, iters=3):
    """The markers' common normal (camera frame, z > 0): each marker's IPPE solution (of its two mirrored tilts) that
    agrees best with the others -- NOT each one's better-reprojecting one: face on, that pick is a coin toss and the
    mean came out 20 deg off (the test)."""
    sols = []
    for m, c in corners.items():
        zs = [T[:3, 2] for T in he.marker_poses(c, sizes[m], K, D)]
        sols.append([-z if z[2] < 0 else z for z in zs])
    # every solution a candidate; the one the markers agree with best (summed cosines of each marker's nearer
    # solution) seeds; then the mean of the nearer solutions, refined
    cands = [z for zs in sols for z in zs]
    n = max(cands, key=lambda c: sum(max(z @ c for z in zs) for zs in sols))
    for _ in range(iters):
        n = np.mean([max(zs, key=lambda z: z @ n) for zs in sols], axis=0)
        n /= np.linalg.norm(n)
    return n


def sheet_plane(corners, sizes, K, D, depth=None, min_spread_mm=30.0, max_disagree_deg=15.0):
    """The sheet's plane in the camera frame from the markers seen: (n, d, how), n . X = d, n's z > 0.
    how 'centres': the robust plane through the marker centres -- only with >= 4 markers spread >= min_spread_mm
    ACROSS their line (2026-11-24: three markers nearly in a line [38, 43, 46] gave a plane tilted 79 deg, the sheet
    "-95 mm away", and every pose was refused) and within max_disagree_deg of the markers' common normal.
    how 'depth' (with `depth`): else the robust plane through the depth over the markers' hull grown by two marker
    widths (the paper about them) -- its tilt is good whatever its scale; its distance the markers' (colour's).
    how 'normals': else the markers' common normal (marker_normal) through the centres' median.
    Only 'centres' is a truth to measure depth against; the other two are for aiming."""
    P = np.vstack(list(marker_points(corners, sizes, K, D).values()))
    n_m = marker_normal(corners, sizes, K, D)
    if len(P) >= 4:
        sv = np.linalg.svd(P - P.mean(axis=0), compute_uv=False)
        if sv[1] / np.sqrt(len(P)) * 1000.0 >= min_spread_mm:
            n, d, _, _ = fit_plane_robust(P)
            if np.degrees(np.arccos(np.clip(n @ n_m, -1.0, 1.0))) <= max_disagree_deg:
                return n, d, 'centres'
    if depth is not None:
        side_px = np.median([np.linalg.norm(np.asarray(c)[0] - np.asarray(c)[1]) for c in corners.values()])
        mask = hull_mask(corners, np.shape(depth))
        g = int(2 * side_px)
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * g + 1, 2 * g + 1), np.uint8)).astype(bool)
        Dm = np.asarray(depth, float)
        vs, us = np.nonzero(mask & np.isfinite(Dm) & (Dm > 0.05))
        if len(us) >= 500:
            pick = np.random.default_rng(0).choice(len(us), min(len(us), 20000), replace=False)
            vs, us = vs[pick], us[pick]
            n, _, _, _ = fit_plane_robust(rays(K, vs, us) * Dm[vs, us][:, None], floor_mm=2.0)
            return n, float(np.median(P @ n)), 'depth'
    return n_m, float(np.median(P @ n_m)), 'normals'


def to_frame(T, P):
    return (np.asarray(T)[:3, :3] @ np.asarray(P, float).T).T + np.asarray(T)[:3, 3]


def plane_in(T_frame_from, n, d):
    """The plane n . X = d (in frame `from`) in another frame, given T_frame_from; n's z >= 0 there when that frame
    is a camera's."""
    T = np.asarray(T_frame_from, float)
    n2 = T[:3, :3] @ n
    d2 = d + n2 @ T[:3, 3]
    if n2[2] < 0:
        n2, d2 = -n2, -d2
    return n2, float(d2)


# ---------------------------------------------------------------------------------------------- pixels
def hull_mask(corners, shape, erode_px=0):
    """(H, W) bool: inside the convex hull of every marker's corners (the sheet between them too), eroded."""
    P = np.vstack([np.asarray(c, float) for c in corners.values()]).astype(np.float32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillConvexPoly(m, cv2.convexHull(P).astype(np.int32), 1)
    if erode_px > 0:
        m = cv2.erode(m, np.ones((2 * erode_px + 1, 2 * erode_px + 1), np.uint8))
    return m.astype(bool)


def rays(K, vs, us):
    K = np.asarray(K, float)
    return np.c_[(us - K[0, 2]) / K[0, 0], (vs - K[1, 2]) / K[1, 1], np.ones(len(us))]


def measure(depth_m, K, mask, n, d, min_px=200):
    """The depth against the plane n . X = d (camera frame) over `mask`: {'n_px', 'z_true_mm', 'z_meas_mm' (medians),
    'ratio' (median of Z_measured / Z_true), 'tilt_deg' (the depth's own plane against the truth's), 'rms_mm' (the
    depth about its own plane)}; None with fewer than min_px valid pixels."""
    D = np.asarray(depth_m, float)
    ok = mask & np.isfinite(D) & (D > 0.05)
    vs, us = np.nonzero(ok)
    if len(us) < min_px:
        return None
    Zm = D[vs, us]
    R = rays(K, vs, us)
    Zt = d / (R @ n)
    r = Zm / Zt
    keep = np.abs(r - np.median(r)) < 5.0 * (np.median(np.abs(r - np.median(r))) + 1e-6)   # speckle / edges out
    Zm, Zt, R, r = Zm[keep], Zt[keep], R[keep], r[keep]
    n_d, _, rms = fit_plane(R * Zm[:, None])
    return {'n_px': int(keep.sum()), 'z_true_mm': 1000.0 * float(np.median(Zt)),
            'z_meas_mm': 1000.0 * float(np.median(Zt)) * float(np.median(r)), 'ratio': float(np.median(r)),
            'tilt_deg': float(np.degrees(np.arccos(np.clip(abs(n_d @ n), -1.0, 1.0)))), 'rms_mm': 1000.0 * rms}


# ---------------------------------------------------------------------------------------------- the model
def correct(depth_m, gain=1.0, offset_per_m=0.0):
    """Z_true = Z / (gain + offset_per_m * Z) for valid (> 0) depth; the rest as it was. float32."""
    Z = np.asarray(depth_m, np.float32)
    if gain == 1.0 and offset_per_m == 0.0:
        return Z
    out = Z.copy()
    ok = Z > 0
    out[ok] = Z[ok] / (np.float32(gain) + np.float32(offset_per_m) * Z[ok])
    return out


def fit(z_meas_mm, z_true_mm):
    """Both models through the views' (measured, true) ranges: {'scale': {gain, offset_per_m 0, rms_mm, max_mm},
    'offset': {gain, offset_per_m, rms_mm, max_mm}, 'raw': {rms_mm, max_mm}, 'n'}. rms / max are the corrected ranges'
    errors (mm)."""
    zm = np.asarray(z_meas_mm, float) / 1000.0
    zt = np.asarray(z_true_mm, float) / 1000.0
    x, y = 1.0 / zm, 1.0 / zt

    def err(g, b):
        e = 1000.0 * (zm / (g + b * zm) - zt)
        return {'gain': float(g), 'offset_per_m': float(b), 'rms_mm': float(np.sqrt(np.mean(e ** 2))),
                'max_mm': float(np.max(np.abs(e)))}

    g0 = float(x @ y / (x @ x))
    out = {'n': int(len(zm)), 'raw': {k: v for k, v in err(1.0, 0.0).items() if k.endswith('mm')},
           'scale': err(g0, 0.0)}
    if len(zm) >= 3 and np.ptp(x) > 0.15 * np.mean(x):          # the distances span enough to tell the two apart
        A = np.c_[x, np.ones_like(x)]
        g1, b1 = np.linalg.lstsq(A, y, rcond=None)[0]
        out['offset'] = err(g1, b1)
    return out


def choose(f, better=0.7):
    """The model to apply: the offset one only when it cuts the scale one's rms to `better` of it or less."""
    if 'offset' in f and f['offset']['rms_mm'] <= better * f['scale']['rms_mm']:
        return 'offset'
    return 'scale'
