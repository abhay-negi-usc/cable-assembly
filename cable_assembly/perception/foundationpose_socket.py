"""THE SOCKET FROM FOUNDATIONPOSE (pose6d.socket_method: foundationpose; the user, 2026-11-23: "please implement
FoundationPose-abhay methodology option for the USB socket").

NO TRAINING: FoundationPose is model-based and zero-shot -- its refiner and scorer networks (FoundationPose-abhay
weights/) take any part from a mesh. What it needs is the mesh, coloured like the part (it scores colour as well as
depth): scripts/make_foundationpose_socket_mesh.py makes it from the very model RAG-6DPose fits for the USB socket
(usb_adapter_mount, obj 13: the adapter's front + the mounting box), in that model's frame -- so its pose is the socket's.

WHAT IT REPLACES: every socket estimate WITH A PRIOR -- the coarse view (from the recorded / last socket), the refine
orbit's views (a session), the online tracker's -- goes to FoundationPose; one WITHOUT a prior (a search of the whole
image) stays RAG-6DPose's: FoundationPose registers from a mask, it does not find a part in an image. Its replies read
as RAG-6DPose's (pose6d_server.py): found, T_base_obj, score, terms, per-view `views`, n_used.

PER VIEW (register): the mask is the depth pixels whose points lie in the model's box at the prior, grown margin_mm
across and in front, and not within behind_mm of its back face (the wall the box is screwed to); the frame is cropped
about it; FoundationPose's hypotheses plus the prior's rotation and its half turn; the best-scored pose within
max_shift_mm / max_deg of the prior with a depth fit >= min_fit; its half turn about the socket's axis (z) the prior's
(the tongue up or down looks alike: as visual_target.half_turn_from_recorded). A request with refine_only (the online
tracker's) is FoundationPose's tracking step from the prior instead (~0.1 s).
SEVERAL VIEWS: the medoid of the views' poses (P6.robust_pose), its translation the mean of those agreeing with it
within agree_mm / agree_deg; found when at least min_agree do.
"""

import concurrent.futures
import logging

import numpy as np

from . import foundationpose as FP
from . import pose6d as P6

log = logging.getLogger(__name__)

# the as-mounted model's box (mm, its frame): x, y, z min / max -- obj 13
BOX_MM = {'usb_socket': ((-18.04, -43.54, -29.03), (18.04, 42.0, 6.65))}

DEFAULTS = dict(iters=5, top_k=8, margin_mm=6.0, behind_mm=3.0, max_shift_mm=30.0, max_deg=20.0, min_fit=0.6,
                agree_mm=3.0, agree_deg=3.0, min_agree=1, crop_grow=1.3, crop_min_px=200, min_mask_px=300,
                refine_iters=2, refine_max_shift_mm=8.0, refine_max_deg=6.0)


def settings(cfg):
    """DEFAULTS updated from `pose6d.socket_foundationpose:`, plus the in-hand block's process settings (python, repo,
    max_batch, timeout_s): one process for both."""
    c = dict(cfg.get_path('pose6d.socket_foundationpose') or {})
    s = dict(DEFAULTS)
    for k, v in c.items():
        if k in s:
            s[k] = type(s[k])(v)
    proc = FP.settings(cfg.get_path('pose6d.in_hand.foundationpose') or {})
    for k in ('python', 'repo', 'max_batch', 'timeout_s'):
        s[k] = c.get(k, proc[k])
    s['mesh'] = c.get('mesh')
    return s


def box_mask(depth_m, K, T_cam_part, part, s):
    """(H, W) bool: valid depth whose points, in the part's frame at T_cam_part, lie in its box grown margin_mm across
    and in front, and are more than behind_mm in front of its back face."""
    lo, hi = (np.asarray(b, float) / 1000.0 for b in BOX_MM[part])
    m, b = s['margin_mm'] / 1000.0, s['behind_mm'] / 1000.0
    D = np.asarray(depth_m, float)
    ok = np.isfinite(D) & (D > 0.05) & (D < 2.0)
    vs, us = np.nonzero(ok)
    Z = D[vs, us]
    K = np.asarray(K, float)
    X = np.c_[(us - K[0, 2]) * Z / K[0, 0], (vs - K[1, 2]) * Z / K[1, 1], Z]
    T = np.linalg.inv(np.asarray(T_cam_part, float))
    P = X @ T[:3, :3].T + T[:3, 3]
    keep = ((P[:, 0] >= lo[0] - m) & (P[:, 0] <= hi[0] + m) & (P[:, 1] >= lo[1] - m) & (P[:, 1] <= hi[1] + m)
            & (P[:, 2] >= lo[2] + b) & (P[:, 2] <= hi[2] + m))
    out = np.zeros(D.shape, bool)
    out[vs[keep], us[keep]] = True
    return out


def one_view(svc, frame, T_base_prior, part, s, refine=False):
    """One view's estimate, as a RAG-6DPose view reads: {'found', 'T_base_obj', 'score', 'terms'} or {'found': False,
    'why'}."""
    if frame.depth is None or frame.T_base_cam is None:
        return {'found': False, 'why': 'a view without depth or a camera pose'}
    T_base_cam = np.asarray(frame.T_base_cam, float)
    T_cam_prior = np.linalg.inv(T_base_cam) @ np.asarray(T_base_prior, float)
    rgb = np.ascontiguousarray(np.asarray(frame.color)[..., ::-1])
    gate = dict(max_tip_mm=s['refine_max_shift_mm' if refine else 'max_shift_mm'],
                max_axis_deg=s['refine_max_deg' if refine else 'max_deg'], min_fit=s['min_fit'], turn='measured')
    if refine:
        r = svc.ask(rgb, frame.depth, frame.K, None, 'refine', T_cam_prior, iters=s['refine_iters'], top_k=1, obj=part)
    else:
        mask = box_mask(frame.depth, frame.K, T_cam_prior, part, s)
        if mask.sum() < s['min_mask_px']:
            return {'found': False, 'why': f'{int(mask.sum())} depth pixels in the socket\'s box at the prior '
                                           f'(min_mask_px {s["min_mask_px"]})'}
        u0, v0, u1, v1 = FP.crop_box(mask, s['crop_grow'], s['crop_min_px'], mask.shape)
        Kc = np.asarray(frame.K, float).copy()
        Kc[0, 2] -= u0
        Kc[1, 2] -= v0
        r = svc.ask(rgb[v0:v1, u0:u1], np.asarray(frame.depth)[v0:v1, u0:u1], Kc, mask[v0:v1, u0:u1], 'register',
                    T_cam_prior, extra_mesh=[FP.half_turn(T_cam_prior)], iters=s['iters'], top_k=s['top_k'], obj=part)
    # the socket's frame: origin on its face, z out of the opening -- `tip` is its origin (mating_z 0); the mesh's
    # frame is the part's (T_MESH_PART identity)
    c = FP.choose(r, T_cam_prior, FP.T_MESH_PART[part], 0.0, gate)
    t = c.get('terms') or {}
    terms = {k: float(t[k]) for k in ('fit', 'score') if t.get(k) is not None}
    terms.update({'shift_mm': float(t.get('tip_mm', np.nan)), 'tilt_deg': float(t.get('axis_deg', np.nan)),
                  'turn_deg': float(t.get('turn_deg', np.nan))} if t else {})
    if not c.get('found'):
        return {'found': False, 'why': c.get('why'), 'terms': terms}
    return {'found': True, 'T_base_obj': T_base_cam @ c['T_cam_part'], 'score': terms.get('fit', 0.0), 'terms': terms}


def joint(views, part, s):
    """The views' estimates -> RAG-6DPose's reply."""
    good = [v for v in views if v.get('found')]
    if not good:
        whys = '; '.join(sorted({str(v.get('why')) for v in views}))
        return {'found': False, 'views': views, 'why': f'no view passed the gate ({whys})', 'n_used': 0}
    Ts = [np.asarray(v['T_base_obj'], float) for v in good]
    T, n = P6.robust_pose(Ts, part, s['agree_mm'] / 1000.0, np.radians(s['agree_deg']))
    c = T[:3, :3] @ P6.CENTRE_M[part] + T[:3, 3]
    agree = [i for i, Ti in enumerate(Ts)
             if np.linalg.norm(Ti[:3, :3] @ P6.CENTRE_M[part] + Ti[:3, 3] - c) <= s['agree_mm'] / 1000.0
             and np.arccos(np.clip((np.trace(T[:3, :3].T @ Ti[:3, :3]) - 1) / 2, -1, 1)) <= np.radians(s['agree_deg'])]
    T = T.copy()
    T[:3, 3] = np.mean([Ts[i][:3, 3] for i in agree], axis=0)
    keys = sorted({k for i in agree for k in good[i]['terms']})
    mean = {k: float(np.nanmean([good[i]['terms'].get(k, np.nan) for i in agree])) for k in keys}
    return {'found': len(agree) >= s['min_agree'], 'T_base_obj': T, 'score': mean.get('fit', 0.0),
            'score_best_view': max(v.get('score', 0.0) for v in good), 'terms': mean,
            'per_view_terms': [good[i]['terms'] for i in agree], 'views': views, 'n_used': len(agree),
            'method': 'foundationpose'}


class SocketService:
    """Pose6DService with the socket's estimates (with a prior) made by FoundationPose; everything else -- the plug,
    a search without a prior, model points, segmentation -- the RAG-6DPose service's (P6.service wraps it)."""

    def __init__(self, rag, cfg):
        self.rag, self.cfg = rag, cfg
        self.part = P6.socket_part(cfg)
        self.s = settings(cfg)
        self._said = False

    def __getattr__(self, name):                 # request, model_points, segment, depth_feasible, close, ...
        return getattr(self.rag, name)

    def _fp(self):
        return FP.service(self.s, self.part)

    def estimate(self, part, views, prior=None, **overrides):
        if part != self.part or prior is None:
            return self.rag.estimate(part, views, prior=prior, **overrides)
        if not self._said:
            self._said = True
            log.info('6D pose: the %s by FoundationPose (pose6d.socket_method foundationpose), from its prior.', part)
        refine = bool(overrides.get('refine_only')) and len(views) == 1
        svc = self._fp()
        return joint([one_view(svc, f, prior, part, self.s, refine=refine) for f in views], part, self.s)

    def session(self, part, prior=None, **overrides):
        if part != self.part or prior is None:
            return self.rag.session(part, prior=prior, **overrides)
        return _Session(self, part, prior)


class _Session:
    """SocketService.session(): views registered one by one in a worker thread as the orbit takes them."""

    def __init__(self, svc, part, prior):
        self.svc, self.part, self.prior = svc, part, np.asarray(prior, float)
        self.pool = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix='fpose-socket')
        self.futures = []

    def add(self, frame):
        self.futures.append(self.pool.submit(one_view, self.svc._fp(), frame, self.prior, self.part, self.svc.s))
        return self.futures[-1]

    def finish(self):
        try:
            views = [f.result() for f in self.futures]
        finally:
            self.pool.shutdown(wait=False)
        return joint(views, self.part, self.svc.s)
