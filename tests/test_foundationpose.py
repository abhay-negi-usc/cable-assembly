"""The in-hand FoundationPose estimator's client (perception/foundationpose.py) -- its frames, mask, gates and the
tracker's routing; the server (the foundationpose env, a GPU) is stubbed."""

from types import SimpleNamespace

import numpy as np
import pytest

from cable_assembly import config as C
from cable_assembly.perception import foundationpose as FP
from cable_assembly.perception import pose6d as P6

MZ, JZ = P6.MATING_Z['usb_plug'], P6.JUNCTION_Z['usb_plug']


def _rot(axis, deg):
    from scipy.spatial.transform import Rotation
    T = np.eye(4)
    T[:3, :3] = Rotation.from_rotvec(np.radians(deg) * np.asarray(axis, float)).as_matrix()
    return T


def _prior():
    """The plug ~185 mm in front of the camera, its axis across the image (camera x), cavity side toward -y."""
    T = _rot([0, 1, 0], 90.0)
    T[:3, 3] = [-0.44, 0.0, 0.185]                       # its middle (z ~0.445) about the optical axis
    return T


def test_the_mesh_frame_is_the_usb_plugs_turned_half_round_about_x():
    T = FP.T_MESH_PART['usb_plug']
    assert np.allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3)) and np.linalg.det(T[:3, :3]) == pytest.approx(1.0)
    tip = T @ [0.0, 0.0, MZ, 1.0]                        # the mating face: 4.84 mm out of the mesh's origin, along -z
    assert tip[:3] == pytest.approx([0.0, 0.000456, -0.004837], abs=1e-6)
    back = T @ [0.0, 0.0, JZ, 1.0]                       # the overmold's rear: z 43.16 mm in the mesh
    assert back[2] == pytest.approx(0.043163, abs=1e-5)


def test_choose_keeps_the_beliefs_half_turn_and_takes_the_best_that_passes():
    s = FP.settings({})
    Tp = _prior()
    Tmp, Tpm = FP.T_MESH_PART['usb_plug'], np.linalg.inv(FP.T_MESH_PART['usb_plug'])
    near = Tp @ _rot([0, 0, 1], 180.0 + 3.0)             # FoundationPose's flip of the belief, 3 deg more
    near[:3, 3] += [0.002, 0.0, 0.0]
    far = Tp.copy()
    far[:3, 3] += [0.0, 0.08, 0.0]                       # 80 mm off: past max_tip_mm
    reply = {'poses': [(far @ Tpm).tolist(), (near @ Tpm).tolist()], 'scores': [9.0, 5.0], 'fits': [0.9, 0.8]}
    out = FP.choose(reply, Tp, Tmp, MZ, s)
    assert out['found'] and out['terms']['rank'] == 1
    assert abs(out['terms']['turn_deg']) == pytest.approx(3.0, abs=1e-6)      # its half turn: the belief's
    assert out['terms']['tip_mm'] == pytest.approx(2.0, abs=1e-6)
    # a poor depth fit is refused; a pose no gate passes says why
    bad = FP.choose({'poses': [(near @ Tpm).tolist()], 'scores': [5.0], 'fits': [0.2]}, Tp, Tmp, MZ, s)
    assert not bad['found'] and 'depth fit' in bad['why']
    assert not FP.choose({'error': 'CUDA out of memory'}, Tp, Tmp, MZ, s)['found']
    # turn 'belief': its tip and axis, the belief's turn
    keep = FP.choose(reply, Tp, Tmp, MZ, dict(s, turn='belief'))
    assert np.allclose(keep['T_cam_part'][:3, :3], Tp[:3, :3], atol=1e-9)


def test_the_mask_is_the_depth_about_the_plugs_axis():
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    depth = np.full((480, 640), 0.40)                    # a wall behind
    depth[230:250, 150:500] = 0.185                      # the plug and its cable, across the image at its axis' range
    m = FP.region_mask(depth, K, _prior(), JZ, MZ, dict(FP.settings({}), radius_mm=14.0, behind_mm=5.0, ahead_mm=8.0))
    assert m[240, 320] and not m[100, 320] and not m[240, 600]
    assert m[230:250, 250:430].all() and not m[230:250, 150:230].any()   # u 242..440: junction - 5 mm .. tip + 8 mm


def test_tracked_settings_refine_and_tighten():
    s = FP.settings({'max_tip_mm': 60, 'tracked': {'max_tip_mm': 8}})
    t = FP.tracked(s)
    assert s['max_tip_mm'] == 60.0 and t['mode'] == 'refine' and t['max_tip_mm'] == 8 and t['min_fit'] == 0.7
    assert t['max_axis_deg'] == 8.0 and s['seed_fallback'] == 'none'


def test_the_usb_tracker_asks_foundationpose_wide_then_tracked(monkeypatch):
    from cable_assembly.skills import pose6d_pick as PP
    cfg = C.load('usb_assembly', ['cell=iiwa14_bench'])
    assert cfg.get_path('pose6d.in_hand.foundationpose.enabled') is True
    tr = PP.ConnectorTracker(cfg, SimpleNamespace(), None)
    assert tr.fpose is not None and tr.fpose['seed'] == 'belief'     # held by the body (the default): about the belief
    assert tr.fpose['local_deg'] == [5.0, 10.0, 15.0]                 # ... and only orientations near it (2026-11-24)
    asked = []

    class Stub:
        def estimate(self, rgb, depth, K, T_cam_prior, jz, mz, s=None, seed=None):
            asked.append((s.get('mode', 'register'), rgb.shape, seed is not None))
            return {'found': True, 'T_cam_part': T_cam_prior, 'terms': {'fit': 0.9}, 'mode': s.get('mode', 'register')}

    monkeypatch.setattr(PP.FPOSE, 'service', lambda s, part: Stub())
    T_base_cam = np.eye(4)
    frame = SimpleNamespace(color=np.zeros((48, 64, 3), np.uint8), depth=np.zeros((48, 64), np.float32),
                            K=np.eye(3), T_base_cam=T_base_cam)
    tool, prior = np.eye(4), _prior()
    r = tr._held_estimate(frame, tool, prior, True)
    assert r['found'] and r['method'] == 'foundationpose' and np.allclose(r['T_base_obj'], prior)
    tr.in_hand_measured = True
    tr._held_estimate(frame, tool, prior, True)
    assert asked == [('register', (48, 64, 3), True), ('refine', (48, 64, 3), True)]
    cable = PP.ConnectorTracker(C.load('usb_assembly', ['cell=iiwa14_bench', 'pickup.cable_grasp.enabled=true']),
                                SimpleNamespace(), None)
    assert cable.fpose['seed'] == 'depth_axis'
    # the BNC's tracker never asks it
    assert PP.ConnectorTracker(C.load('bnc_assembly', ['cell=iiwa14_bench']), SimpleNamespace(), None).fpose is None


def test_the_socket_mask_is_its_box_at_the_prior_and_not_the_wall():
    from cable_assembly.perception import foundationpose_socket as FS
    K = np.array([[600.0, 0, 320], [0, 600.0, 240], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])               # the socket facing the camera (its z toward it)
    T[2, 3] = 0.30
    depth = np.full((480, 640), 0.30 + 0.0290)           # the wall the box is screwed to (its back face, z -29 mm)
    depth[200:280, 280:360] = 0.30 - 0.0066              # the adapter's front
    m = FS.box_mask(depth, K, T, 'usb_socket', FS.DEFAULTS)
    assert m[240, 320] and not m[100, 320] and not m[240, 600]


def test_socket_views_join_and_the_service_routes_only_the_socket_with_a_prior(monkeypatch):
    from cable_assembly.perception import foundationpose_socket as FS
    s = dict(FS.DEFAULTS)
    T = np.eye(4)
    T[:3, 3] = [0.8, 0.2, 0.27]
    T2 = T.copy()
    T2[0, 3] += 0.002
    far = T.copy()
    far[0, 3] += 0.02
    views = [{'found': True, 'T_base_obj': T, 'score': 0.9, 'terms': {'fit': 0.9}},
             {'found': True, 'T_base_obj': T2, 'score': 0.8, 'terms': {'fit': 0.8}},
             {'found': True, 'T_base_obj': far, 'score': 0.7, 'terms': {'fit': 0.7}}, {'found': False, 'why': 'x'}]
    r = FS.joint(views, 'usb_socket', s)
    assert r['found'] and r['n_used'] == 2 and r['T_base_obj'][0, 3] == pytest.approx(0.801)
    assert not FS.joint([{'found': False, 'why': 'x'}], 'usb_socket', s)['found']
    cfg = C.load('usb_assembly', ['cell=iiwa14_bench', 'pose6d.socket_method=foundationpose'])
    calls = []

    class Rag:
        request = {'min_iou': 0.75}

        def estimate(self, part, views, prior=None, **o):
            calls.append(('rag', part, prior is not None))
            return {'found': True}

    svc = FS.SocketService(Rag(), cfg)
    monkeypatch.setattr(FS, 'one_view', lambda *a, **k: {'found': True, 'T_base_obj': T, 'score': 1.0, 'terms': {}})
    monkeypatch.setattr(FS.FP, 'service', lambda s, part: None)
    assert svc.request == {'min_iou': 0.75}                          # the rest is RAG-6DPose's
    svc.estimate('usb_socket', [object()])                           # no prior: RAG-6DPose searches
    svc.estimate('usb_plug', [object()], prior=T)                    # the plug: RAG-6DPose's
    out = svc.estimate('usb_socket', [object(), object()], prior=T)
    assert calls == [('rag', 'usb_socket', False), ('rag', 'usb_plug', True)] and out['method'] == 'foundationpose'
    assert C.load('usb_assembly', ['cell=iiwa14_bench']).get_path('pose6d.socket_method') == 'rag'


def test_a_failed_start_is_retried_at_once_when_the_gpu_has_room(monkeypatch):
    import time
    started = []

    class Svc:
        def __init__(self, s, part):
            started.append(part)

        def ensure(self, part, mesh):
            pass

    monkeypatch.setattr(FP, 'FoundationPoseService', Svc)
    monkeypatch.setattr(FP, '_SERVICE', None)
    monkeypatch.setattr(FP, '_FAILED', (time.monotonic(), 'CUDA out of memory'))
    monkeypatch.setattr(FP.atexit, 'register', lambda f: None)
    monkeypatch.setattr(FP, 'gpu_report', lambda: (500, 'full'))
    with pytest.raises(FP.FoundationPoseError, match='as soon as'):
        FP.service({}, 'usb_plug')                               # still full: the back-off holds
    monkeypatch.setattr(FP, 'gpu_report', lambda: (8000, 'room'))
    assert FP.service({}, 'usb_plug') is not None and started == ['usb_plug']   # room now: started at once
    monkeypatch.setattr(FP, '_SERVICE', None)


def test_until_measured_every_in_hand_estimate_starts_from_the_grasp_belief(monkeypatch):
    """2026-11-24 12:47: the first accepted estimate was a 26 deg outlier, the next were searched about it and agreed."""
    from cable_assembly.skills import pose6d_pick as PP
    cfg = C.load('usb_assembly', ['cell=iiwa14_bench'])
    tr = PP.ConnectorTracker(cfg, SimpleNamespace(T_tool0_cam=np.eye(4)), None)
    assert tr.fpose['max_axis_deg'] == 15.0 and tr.fpose['local_deg'] == [5.0, 10.0, 15.0]
    B = _prior()
    outlier = B @ _rot([0, 1, 0], 26.0)
    priors, replies = [], [outlier, B, B, B, B]
    monkeypatch.setattr(tr, '_keep', lambda *a, **k: None)

    def est(frame, tool, prior, use_depth):
        priors.append(np.asarray(prior).copy())
        return {'found': True, 'T_base_obj': tool @ replies[len(priors) - 1], 'method': 'foundationpose'}

    monkeypatch.setattr(tr, '_held_estimate', est)
    tr.begin(T_tool0_plug=B)
    frame = SimpleNamespace(color=np.zeros((4, 4, 3), np.uint8), depth=np.zeros((4, 4)), K=np.eye(3),
                            T_base_cam=np.eye(4))
    for _ in range(4):
        tr.step(frame)
    assert all(np.allclose(p, B) for p in priors)                       # never the outlier
    T, n, m = tr.in_hand()
    assert np.allclose(T, B) and n == 3 and m == 4                     # the medoid drops it
    tr.in_hand_measured = True                                         # measured: it follows the plug from here
    tr.step(frame)
    assert np.allclose(priors[-1], tr.T_tool0_plug)


def test_a_body_grasp_measured_far_along_the_plug_is_refused(monkeypatch):
    """2026-11-24 12:41: held by the cable behind the body, the plug measured 24 mm further out."""
    from cable_assembly.skills import pose6d_pick as PP
    cfg = C.load('usb_assembly', ['cell=iiwa14_bench'])
    tr = PP.ConnectorTracker(cfg, SimpleNamespace(T_tool0_cam=np.eye(4)), None)
    assert tr.max_slide_m == pytest.approx(0.010)
    tr.jaw_constraint = False
    old = np.eye(4)
    for slide, taken in ((0.024, False), (-0.012, False), (0.004, True)):
        new = old.copy()
        new[0, 3] = slide                                              # along the connector's +X
        monkeypatch.setattr(PP.P6, 'belief_from_plug', lambda *a, new=new: new)
        out = tr._take((np.eye(4), 3, 3), old, np.eye(4), np.eye(4))
        assert (tr.last_measure['outcome'] == 'taken') is taken
        assert np.allclose(out, new if taken else old)
    cable = PP.ConnectorTracker(C.load('usb_assembly', ['cell=iiwa14_bench', 'pickup.cable_grasp.enabled=true']),
                                SimpleNamespace(T_tool0_cam=np.eye(4)), None)
    assert getattr(cable, 'max_slide_m', None) is None                 # the cable grasp: placed anywhere along it
