"""The depth-scale check's maths (perception/depth_scale.py) and the app's settings -- no arm, no camera."""

import numpy as np
import pytest

from cable_assembly import config as C
from cable_assembly.perception import depth_scale as DS

K = np.array([[640.0, 0, 640], [0, 640.0, 360], [0, 0, 1]])


def _plane_depth(n, d, shape=(720, 1280)):
    vs, us = np.mgrid[0:shape[0], 0:shape[1]]
    R = DS.rays(K, vs.ravel().astype(float), us.ravel().astype(float))
    return (d / (R @ n)).reshape(shape)


def test_correct_inverts_the_model_and_keeps_holes():
    Zt = np.array([0.18, 0.30, 0.55])
    g, b = 0.971, 0.004
    Zm = g / (1.0 / Zt - b)                       # 1/Zt = g/Zm + b
    out = DS.correct(np.r_[Zm, 0.0], g, b)
    assert out[:3] == pytest.approx(Zt, abs=1e-6) and out[3] == 0.0
    assert DS.correct(Zm, 1.0, 0.0) is not None


def test_fit_recovers_scale_and_bias_and_picks_the_model():
    zt = np.array([205, 250, 320, 420, 550.0])
    zm = 0.971 * zt                               # a scale only
    f = DS.fit(zm, zt)
    assert f['raw']['rms_mm'] > 5 and f['scale']['gain'] == pytest.approx(0.971, abs=2e-4)
    assert DS.choose(f) == 'scale'
    zm2 = 0.965 / (1.0 / zt * 1000 - 0.03) * 1000   # a real disparity bias: the offset model wins
    f2 = DS.fit(zm2, zt)
    assert DS.choose(f2) == 'offset'
    assert f2['offset']['gain'] == pytest.approx(0.965, abs=1e-6)
    assert f2['offset']['offset_per_m'] == pytest.approx(0.03, abs=1e-6)
    assert 'offset' not in DS.fit(zm[:2], zt[:2])       # two views: scale only


def test_measure_reads_a_tilted_plane_and_its_ratio():
    n = np.array([0.0, np.sin(np.radians(10)), np.cos(np.radians(10))])
    d = 0.30
    D = _plane_depth(n, d) * 0.97
    mask = np.zeros(D.shape, bool)
    mask[200:500, 400:900] = True
    r = DS.measure(D, K, mask, n, d)
    assert r['ratio'] == pytest.approx(0.97, abs=1e-6) and r['tilt_deg'] < 0.05 and r['rms_mm'] < 0.01
    assert DS.measure(np.zeros_like(D), K, mask, n, d) is None


def test_planes_move_between_frames():
    from cable_assembly.transforms import xyzrpy_to_matrix
    T = xyzrpy_to_matrix([0.1, -0.2, 0.5], np.radians([170, 5, 30]))     # base -> camera-ish
    P = np.random.default_rng(0).normal(size=(30, 3)) * [0.1, 0.1, 0.0] + [0, 0, 0.4]
    n, d, rms = DS.fit_plane(P)
    nb, db = DS.plane_in(T, n, d)
    Pb = DS.to_frame(T, P)
    assert rms < 1e-9 and np.allclose(Pb @ nb * np.sign(db), abs(db) * np.ones(30) * np.sign(db), atol=1e-9)


def test_settings_shift_ranges_and_the_camera_reads_the_correction():
    from cable_assembly.apps import depth_scale_check as A
    cfg = C.load('depth_scale_check', ['cell=iiwa14_bench'])
    s = A.settings(cfg)
    assert s['marker_size_mm'] == 42.8 and s['truth'] == 'arm' and s['raw'] is True and 41 not in s['marker_ids']
    near40, far40 = A.shift_range_mm(40)
    assert 140 < near40 < 160 and 480 < far40 < 500 and A.shift_range_mm(0)[1] == np.inf
    from cable_assembly.perception.camera import RealSenseCamera
    cam = RealSenseCamera(C.load('depth_scale_check', ['cell=iiwa14_bench', 'dry_run=true',
                                                       'camera.depth_correction.gain=0.97',
                                                       'camera.depth_correction.offset_per_m=0.01']))
    assert cam.depth_correction == (0.97, 0.01)


def test_a_misread_marker_is_left_out_of_the_sheet():
    rng = np.random.default_rng(1)
    P = np.c_[rng.uniform(-0.1, 0.1, (12, 2)), rng.normal(0, 0.0005, 12) + 0.4]
    P[3, 2] -= 0.029                                   # 2026-11-24: marker 36 read 29 mm off the sheet
    n, d, rms, kept = DS.fit_plane_robust(P)
    assert not kept[3] and kept.sum() == 11 and rms < 0.001 and abs(d - 0.4 * n[2]) < 0.001


def test_markers_in_a_line_aim_by_their_normals_not_a_plane_through_them():
    from cable_assembly.perception import hand_eye as he
    T = np.eye(4)
    T[:3, :3] = np.diag([1.0, -1.0, -1.0])               # face on, 400 mm away
    size = 0.0428
    rng = np.random.default_rng(2)

    def corners_at(x, y):
        Tm = T.copy()
        Tm[:3, 3] = [x, y, 0.40]
        P = (Tm[:3, :3] @ he.object_points(size).T).T + Tm[:3, 3]
        uv = (K @ P.T).T
        return uv[:, :2] / uv[:, 2:] + rng.normal(0, 0.1, (4, 2))     # 0.1 px: as detected
    line = {38: corners_at(-0.08, 0.0), 43: corners_at(0.0, 0.0015), 46: corners_at(0.08, -0.001)}
    n, d, how = DS.sheet_plane(line, {m: size for m in line}, K, np.zeros(5))
    assert how == 'normals' and n[2] > 0.995 and d == pytest.approx(0.40, abs=0.003)
    grid = {**line, 40: corners_at(-0.05, 0.08), 45: corners_at(0.05, 0.08)}
    n, d, how = DS.sheet_plane(grid, {m: size for m in grid}, K, np.zeros(5))
    assert how == 'centres' and n[2] > 0.999 and d == pytest.approx(0.40, abs=0.001)
