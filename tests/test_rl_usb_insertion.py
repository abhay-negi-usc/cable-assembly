"""skills/rl_usb_insertion.py: the USB-A policies on the robot side (docs/RL_test_campaign.md).

Parity with the sim env itself (the observation, the clamps, the peck search, step for step, every variant) is
sim/scripts/newton_usb_deploy_check.py parity (GPU). Here, without the sim: the frames map the 6D model and the
bench's grasp onto the sim's plug and hand, the clamps and the search behave as the env's, the seated rule, the
wrapper app's settings, and a dry run of the loop on the simulated iiwa."""

import glob
import math
import os

import numpy as np
import pytest

from cable_assembly import config as C
from cable_assembly.config import cable_grasp_pose
from cable_assembly.perception import pose6d as P6
from cable_assembly.skills import rl_usb_insertion as RU
from cable_assembly.transforms import from_cfg, inverse, translation_matrix, xyzrpy_to_matrix

POLICIES = sorted(glob.glob(os.path.join(os.path.dirname(__file__), '..', 'configs', 'policies', 'usb_*.npz')))
needs_policy = pytest.mark.skipif(not POLICIES, reason='no exported USB policy (sim/scripts/newton_usb_export_npz.py --all)')

TILT = math.radians(20.0)
GRASP_Z_CABLE = 0.043163 + 0.025 + 0.020      # newton_usb_cable/model.py: OVERMOLD_BACK_Z + free cable + pads' hold


def env(**over):
    """The cable env's constants as an exported spec carries them (D2's)."""
    e = dict(obs_mode='poses', history=8, obs_action=True, obs_wrench=True, search=True, tap_localize=False,
             policy_hz=20.0, episode_s=40.0, pos_scale=0.001, rot_scale_deg=1.5,
             max_lead=[0.003, 0.007, math.radians(4.0)], pos_bounds=[[-0.016, -0.016, -0.020], [0.016, 0.016, 0.045]],
             max_tilt_deg=14.0, max_force=5.0, max_torque=0.03, base_push=0.4, start_height=[0.014, 0.018],
             start_clear=0.015, model={'lin_ke': 1.0e4, 'rot_ke': 10.0}, search_spacing=0.0015, search_touch=1.0,
             search_force=4.0, search_dwell=4, search_sink=0.001, search_lift=0.001, search_max=150,
             search_descend=0.0004, wrench_noise=[0.3, 0.005], wrench_bias=[0.3, 0.005])
    e.update(over)
    return e


def hand_in_plug():
    """newton_usb/model.py grasp_rotation(20) at the fingertip point on the cable axis."""
    fz = np.array([0.0, -math.sin(TILT), -math.cos(TILT)])
    fy = np.array([1.0, 0.0, 0.0])
    T = np.eye(4)
    T[:3, :3] = np.stack((np.cross(fy, fz), fy, fz), -1)
    T[:3, 3] = [0.0, 0.000456, GRASP_Z_CABLE]
    return T


def spec(kind='usb_cable', **over):
    s = {'kind': kind, 'variant': 'test', 'env': env(**over), 'plug_dy': 0.000456, 'cad_seat_z': 0.46920 - 0.004837,
         'grasp_z': GRASP_Z_CABLE if kind == 'usb_cable' else 0.032}
    if kind == 'usb_cable':
        s['hand_in_plug'] = hand_in_plug().tolist()
    return s


# ---------------------------------------------------------------------------- frames
def test_the_sim_plug_frame_is_build_usbs_seat_in_the_6d_models_frame():
    # build_usb.py: (x, y, z)_step -> (-x, y + PLUG_DY, SEAT_Z - z)_sim; the 6D model is the STEP turned half a turn
    # about z (prepare_models.py Z_HALF_TURN): (x, y, z)_model = (-x, -y, z)_step.
    sp = spec()
    T = RU.T_cad_simplug(sp)
    rng = np.random.default_rng(0)
    for _ in range(5):
        step = rng.uniform(-0.01, 0.01, 3) + [0.0, 0.0, 0.45]
        model = np.array([-step[0], -step[1], step[2], 1.0])
        sim = np.array([-step[0], step[1] + sp['plug_dy'], sp['cad_seat_z'] - step[2]])
        np.testing.assert_allclose((inverse(T) @ model)[:3], sim, atol=1e-12)


def test_the_sim_plug_and_the_6d_socket_agree_on_seated():
    # Seated, pose6d puts the plug's model frame at T_socket_cord_seated in the socket's; the sim, its plug frame AT
    # its socket frame. Same reversal of y and z: the two socket frames differ by a shift along the axis only (the
    # two CAD fits' seat depths, 1.1 mm) and PLUG_DY across.
    sp = spec()
    T_sock_simplug = P6.T_socket_cord_seated(P6.USB_SOCKET) @ RU.T_cad_simplug(sp)
    np.testing.assert_allclose(T_sock_simplug[:3, :3], np.eye(3), atol=1e-12)
    np.testing.assert_allclose(T_sock_simplug[:3, 3], [0.0, -sp['plug_dy'], 0.4655 - sp['cad_seat_z']], atol=1e-9)


def test_target_and_belief_map_through_the_same_transform():
    sp = spec()
    T_jc = xyzrpy_to_matrix([0.048, 0.0, 0.0], [0.0, 0.0, 0.0])
    T_cs = RU.T_conn_simplug(T_jc, sp)
    T_target = xyzrpy_to_matrix([0.5, 0.2, 0.1], [0.3, -0.2, 1.0])
    S = T_target @ T_cs
    P = T_target @ T_cs          # the plug believed AT the target: seated in the sim's socket
    np.testing.assert_allclose(inverse(S) @ P, np.eye(4), atol=1e-12)


def test_the_policys_hand_is_the_bench_fingertip_at_the_sims_grasp():
    # pickup.cable_grasp 45 mm / 20 deg / 0 (usb_assembly.SIM_CABLE_GRASP): the sim's hand point lands ON the bench's
    # fingertip point, the jaws' closing axes agree, and the fingers make 20 deg with the plug's axis on both. The
    # wrist leans to the OTHER side of the plug (the sim's over its cavity face, the bench's over the opposite one):
    # a mirror about the closing axis, 40 deg -- the cable is clamped along the same axis either way.
    sp = spec()
    g = cable_grasp_pose(45.0, 20.0, 0.0)
    grip = from_cfg({'xyz': [v / 1000.0 for v in g['xyz_mm']], 'rpy': list(np.radians(g['rpy_deg']))})
    T_ftip_sp = inverse(grip) @ inverse(P6.T_cord_junction(P6.USB)) @ RU.T_cad_simplug(sp)
    T_ftip_X = T_ftip_sp @ RU.T_plug_X(sp)
    np.testing.assert_allclose(T_ftip_X[:3, 3], 0.0, atol=1e-9)
    np.testing.assert_allclose(abs(T_ftip_X[:3, 1] @ [0.0, 1.0, 0.0]), 1.0, atol=1e-9)
    fingers = np.array([0.0, 0.0, -1.0])              # the bench fingertip frame's z points back up to the wrist
    down_the_plug = -T_ftip_sp[:3, 2]
    assert math.degrees(math.acos(fingers @ down_the_plug)) == pytest.approx(20.0, abs=1e-6)
    assert math.degrees(math.acos(T_ftip_X[:3, 2] @ fingers)) == pytest.approx(40.0, abs=1e-6)


# ---------------------------------------------------------------------------- the action
def ts_at(sp, h=0.03):
    ts = RU.UsbTaskSpace(sp)
    S = np.eye(4)
    P = translation_matrix([0.0, 0.0, h])
    ts.reset(S, P, RU.T_plug_X(sp))
    ts.observe(P, np.zeros(6))
    return ts, S, P


def test_zero_action_is_the_base_push_down_the_socket_axis():
    ts, S, P = ts_at(spec(search=False))
    T = ts.apply(np.zeros(6))
    np.testing.assert_allclose(T[:3, 3], [0.0, 0.0, 0.03 - 0.0004], atol=1e-12)
    np.testing.assert_allclose(T[:3, :3], np.eye(3), atol=1e-12)


def test_the_target_keeps_the_training_clamps():
    sp = spec(search=False, max_force=float('inf'), max_torque=float('inf'))
    ts, S, P = ts_at(sp)
    for _ in range(15):                               # the lead: 3 mm across, 7 mm along (0.6 mm a step up)
        T = ts.apply(np.array([1.0, 1.0, 1.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(T[:3, 3], [0.003, 0.003, 0.03 + 0.007], atol=1e-9)
    ts, S, P = ts_at(sp, h=0.044)
    T = ts.apply(np.array([0.0, 0.0, 1.0, 0.0, 0.0, 0.0]))
    assert T[2, 3] <= 0.045 + 1e-12                   # the box (pos_bounds)
    ts, S, P = ts_at(sp)
    for _ in range(20):
        T = ts.apply(np.array([0.0, 0.0, 0.4, 1.0, 0.0, 0.0]))
        ts.observe(T, np.zeros(6))                    # the plug follows its target
    assert math.degrees(math.acos(T[2, 2])) == pytest.approx(14.0, abs=1e-6)   # the tilt bound


def test_the_force_cap_bounds_the_springs_pull():
    sp = spec(search=False)
    ts, S, P = ts_at(sp)
    ts.P_tgt = translation_matrix([0.0, 0.0, 0.02])    # 10 mm below the plug: 100 N of pull at 1e4 N/m
    T = ts.apply(np.zeros(6))
    stretch = np.linalg.norm(T[:3, 3] - P[:3, 3])
    assert stretch == pytest.approx(5.0 / 1e4, rel=1e-9)


# ---------------------------------------------------------------------------- the peck search
def test_the_spiral_starts_at_the_centre_one_point_per_spacing_squared():
    pk = RU.Peck(env())
    np.testing.assert_allclose(pk.pts[0], [0.0, 0.0])
    r = np.linalg.norm(pk.pts, axis=1)
    np.testing.assert_allclose(r[100], 1.5 / math.sqrt(math.pi) * 10.0, rtol=1e-12)


def test_the_peck_lifts_off_the_face_moves_and_probes_again():
    e = env()
    pk = RU.Peck(e)
    a = lambda: np.array([0.0, 0.0, -0.4, 0.0, 0.0, 0.0])  # noqa: E731
    out = pk(a(), 0.011, 2.0, 1.0)                    # a touch: its height recorded
    assert pk.touched and pk.h0 == 0.011 and pk.phase == 0
    for _ in range(4):                                # held over 4 N, no sink: stuck after the dwell
        out = pk(a(), 0.011, 4.5, 1.0)
    assert pk.k == 1 and pk.phase == 2 and out[2] == pytest.approx(1.0)   # lifted 1 mm, moving next
    target = pk.pts[1]
    out = pk(a(), 0.012, 0.0, 1.0)                    # the move: toward the next point, holding height
    assert out[2] == 0.0
    # (the env's step is d * min(1/|d|, 1) * min(|d|, 1): under 1 mm away it moves |d| x d, and counts as there --
    # kept as trained)
    np.testing.assert_allclose(pk.off, target * np.linalg.norm(target), atol=1e-12)
    assert pk.phase == 0 and not pk.touched           # arrived: a new probe


def test_the_peck_ends_once_the_plug_sinks_in():
    pk = RU.Peck(env())
    pk(np.zeros(6), 0.011, 2.0, 1.0)
    pk(np.zeros(6), 0.0098, 2.0, 1.0)                 # 1.2 mm below the touch
    assert pk.phase == 3
    out = pk(np.array([0.1, 0.2, -0.4, 0, 0, 0], dtype=float), 0.005, 3.0, 1.0)
    np.testing.assert_allclose(out[:3], [0.1, 0.2, -0.4])   # done: the policy's own


def test_seated_is_advance_below_the_probes_touch_held():
    ts, S, P = ts_at(spec())
    det = RU.SeatDetector(1.0, 0.008, 0.5)
    ts.peck.touched, ts.peck.h0, ts.peck.phase = True, 0.011, 3
    ts.p_rel = np.array([0.0, 0.0, 0.004])            # 7 mm below: not yet
    assert not det(ts, 0.0)
    ts.p_rel = np.array([0.0, 0.0, 0.0025])           # 8.5 mm: held 0.5 s
    assert not det(ts, 1.0) and not det(ts, 1.3) and det(ts, 1.5)


# ---------------------------------------------------------------------------- observations
def test_poses_observation_frames_and_history():
    sp = spec()
    ts = RU.UsbTaskSpace(sp)
    P = translation_matrix([0.001, -0.002, 0.03])
    ts.reset(np.eye(4), P, RU.T_plug_X(sp))
    o = ts.observe(P, np.zeros(6))
    assert o.shape == (8 * 30,)
    f = o[-30:]
    M = inverse(RU.T_plug_X(sp))                      # frozen in-hand: the plug in the hand is the belief
    np.testing.assert_allclose(f[0:3], M[:3, 3] / 0.1, atol=1e-12)
    X = P @ RU.T_plug_X(sp)
    np.testing.assert_allclose(f[9:12], X[:3, :3].T @ (-X[:3, 3]) / 0.1, atol=1e-12)
    np.testing.assert_allclose(o[:30], f)              # the history starts full of the first frame


def test_wrench_observation_matches_the_plug_held_envs_layout():
    sp = spec('usb', obs_mode='wrench', history=4, search=False)
    ts = RU.UsbTaskSpace(sp)
    S = np.eye(4)
    P = translation_matrix([0.0, 0.0, 0.03])
    ts.reset(S, P, RU.T_plug_X(sp))
    o = ts.observe(P, np.array([1.0, 2.0, -3.0, 0.02, 0.04, 0.06]))
    assert o.shape == (78,)
    np.testing.assert_allclose(o[45 + 9:45 + 15], [0.1, 0.2, -0.3, 0.1, 0.2, 0.3])
    assert ts.meas_push == pytest.approx(3.0)


@needs_policy
@pytest.mark.parametrize('path', POLICIES, ids=[os.path.basename(p) for p in POLICIES])
def test_every_exported_policy_takes_its_observation(path):
    pol = RU.load_policy(path)
    ts = RU.UsbTaskSpace(pol.spec)
    P = translation_matrix([0.0, 0.0, 0.03])
    ts.reset(np.eye(4), P, RU.T_plug_X(pol.spec))
    o = ts.observe(P, np.zeros(6))
    assert o.shape == (pol.obs_dim,)
    a = pol(o)
    assert a.shape == (6,) and np.all(np.isfinite(a))


# ---------------------------------------------------------------------------- the app
def test_the_wrapper_sets_each_variants_grasp():
    from cable_assembly.apps import usb_assembly_rl as R
    sets = R.with_defaults(['--variant', 'D2', '--offset-mm', '4', '0', '0', '--cell', 'iiwa14_bench'])
    kv = [sets[i + 1] for i in range(0, len(sets) - 2, 2) if sets[i] == '--set']
    assert 'assembly.insertion_mode=rl' in kv and 'assembly.rl_usb.policy=policies/usb_D2.npz' in kv
    assert 'pickup.cable_grasp.angle_deg=20' in kv and 'pickup.cable_grasp.distance_mm=45' in kv
    assert 'assembly.rl_usb.socket_offset_mm=[4, 0, 0]' in kv and sets[-2:] == ['--cell', 'iiwa14_bench']
    kv = R.with_defaults(['--variant', 'P1'])
    assert 'pickup.cable_grasp.enabled=false' in kv
    with pytest.raises(SystemExit):
        R.with_defaults(['--variant', 'D2', '--reaim'])


def test_usb_assembly_refuses_rl_at_a_grasp_the_policies_never_saw():
    from cable_assembly.apps import usb_assembly as U
    cfg = C.load('usb_assembly', ['assembly.insertion_mode=rl', 'pickup.cable_grasp.enabled=true',
                                  'pickup.cable_grasp.angle_deg=45'])
    assert not U.configure(cfg)
    cfg = C.load('usb_assembly', ['assembly.insertion_mode=rl', 'pickup.cable_grasp.enabled=true',
                                  'pickup.cable_grasp.angle_deg=20', 'pickup.cable_grasp.distance_mm=45',
                                  'pickup.cable_grasp.z_mm=0'])
    assert U.configure(cfg)


@needs_policy
def test_a_dry_run_of_the_policy_never_touches_and_times_out():
    # The dry-run arm measures no wrench: the base push drives the plug down to the box's floor and the peck search
    # never touches -- a miss, not a seat.
    from cable_assembly.robot import Robot
    cfg = C.load('usb_assembly', ['cell=iiwa14_bench', 'robot.dry_run=true', 'live_view.enabled=false',
                                  'robot.world.enabled=false'])
    robot = Robot(cfg, with_gripper=False, needs=())
    path = [p for p in POLICIES if p.endswith('usb_D2.npz')] or POLICIES
    pol = RU.load_policy(path[0])
    T0 = robot.arm.tcp_pose()
    T_tool0_sp = translation_matrix([0.0, 0.0, 0.2]) @ xyzrpy_to_matrix([0, 0, 0], [math.pi, 0.0, 0.0])
    S = T0 @ T_tool0_sp @ translation_matrix([0.0, 0.0, -0.03])   # the socket 30 mm below the believed plug
    status, info = RU.run(robot, pol, S, T_tool0_sp, {'max_s': 1.0, 'guard_force_n': 10.0})
    assert status == 'timeout' and info['steps'] == 20 and info['h_touch_mm'] is None


# ------------------------------------------------------------------------------------------------- the teach step
def test_write_target_replaces_one_entry_and_keeps_every_comment(tmp_path):
    import shutil

    from cable_assembly import tool_frames as TF
    src = os.path.join(os.path.dirname(__file__), '..', 'configs', 'cells', 'iiwa14_bench.frames.yaml')
    p = str(tmp_path / 'frames.yaml')
    shutil.copy(src, p)
    before = open(p).read().split('\n')
    targets0, frames0 = TF.load_targets(path=p), TF.load_frames(path=p)
    T = xyzrpy_to_matrix([0.81234, 0.22345, 0.27056], np.radians([1.5, -2.25, 178.0]))
    old = TF.write_target(p, 'usb_connector', T, ['TAUGHT test'])
    assert np.allclose(old, targets0['usb_connector'])
    after = open(p).read().split('\n')
    targets1 = TF.load_targets(path=p)
    assert np.abs(targets1['usb_connector'] - T).max() < 1e-5
    assert all(np.allclose(targets1[k], v) for k, v in targets0.items() if k != 'usb_connector')
    assert all(np.allclose(TF.load_frames(path=p)[k], v) for k, v in frames0.items())
    comments = lambda ls: [ln for ln in ls if ln.strip().startswith('#')]          # noqa: E731
    new = [c for c in comments(after) if c not in comments(before)]
    assert len(comments(after)) == len(comments(before)) + 2 and set(comments(before)) <= set(comments(after))
    assert 'TAUGHT test' in new[0] and '(was xyz_mm' in new[1]
    assert len(after) == len(before) + 2
    TF.write_target(p, 'usb_connector', T @ translation_matrix([0.001, 0, 0]), ['again'])   # twice: still one entry
    assert sum(ln.strip() == 'usb_connector:' for ln in open(p).read().split('\n')) == 2      # frames: + targets:
    assert np.abs(TF.load_targets(path=p)['usb_connector'] - T @ translation_matrix([0.001, 0, 0])).max() < 1e-5


class GuidedArm:
    """An arm the operator pushes: wrench_fn(k) the force ON the tool (base_link) applied at the guide's point (and,
    with 6 values, a moment about that point), k the servo cycle; the commanded pose is where it is."""
    dry_run, compliance = False, 'admittance'

    def __init__(self, wrench_fn, p_tool0_point):
        self.T, self.k, self.wrench_fn, self.p = np.eye(4), 0, wrench_fn, np.asarray(p_tool0_point, dtype=float)
        self.T[:3, 3] = [0.6, 0.1, 0.4]

    def zero_ft(self, **_):
        pass

    def tcp_pose(self):
        return self.T.copy()

    def wrench(self):
        w = np.asarray(self.wrench_fn(self.k), dtype=float)
        f, m = w[:3], (w[3:] if len(w) == 6 else np.zeros(3))
        return np.concatenate([f, m + np.cross(self.T[:3, :3] @ self.p, f)])   # the moment at tool0

    def servo_l(self, T, *a):
        self.T, self.k = np.array(T, dtype=float), self.k + 1

    def servo_stop(self):
        pass


WARM = 62                                          # the admittance's warm-up: 0.5 s of 125 Hz cycles, held still


def guided(wrench_fn, answer_after=300, answer='', **guide):
    import time as _t
    from types import SimpleNamespace
    F = translation_matrix([0.0, -0.03, 0.15])                  # the plug's frame in tool0
    arm = GuidedArm(wrench_fn, F[:3, 3])

    def wait():
        while arm.k < answer_after:
            _t.sleep(0.001)
        return answer
    T0 = arm.tcp_pose()
    status, T1, info = RU.hand_guide(SimpleNamespace(arm=arm), F, wait, {'max_mm': 20.0, **guide})
    return status, T0, T1, info


def test_the_hand_guide_follows_a_push_at_its_capped_speed_and_stops_when_let_go():
    status, T0, T1, info = guided(lambda k: [0.0, 0.0, -13.0] if k < WARM + 88 else [0.0, 0.0, 0.0])
    d = T1[:3, 3] - T0[:3, 3]
    # 11.5 N over the deadband at 400 N s/m is 29 mm/s, capped at 15: 88 cycles of 8 ms -> 10.6 mm, then still
    assert status == 'done' and abs(d[2] + 0.0106) < 0.0003 and np.abs(d[:2]).max() < 1e-9
    status, T0, T1, _ = guided(lambda k: [0.0, 0.0, -3.5] if k < WARM + 100 else [0.0, 0.0, 0.0])
    assert abs(T1[2, 3] - T0[2, 3] + 0.8 * 2.0 / 400.0) < 2e-4         # under the cap: 2 N over / 400 for 0.8 s


def test_the_hand_guide_ignores_the_deadband_and_clamps():
    status, T0, T1, _ = guided(lambda k: [1.2, 0.0, 0.0])         # under 1.5 N: the estimate's error, not a push
    assert status == 'done' and np.allclose(T1, T0)
    status, T0, T1, _ = guided(lambda k: [0.0, 30.0, 0.0], answer_after=2000)
    assert abs(T1[1, 3] - T0[1, 3] - 0.020) < 1e-6               # max_mm


def test_the_hand_guide_does_not_turn_unless_asked():
    push = lambda k: [0.0, 0.0, -10.0, 0.0, 2.0, 0.0] if k < WARM + 100 else [0.0] * 6   # noqa: E731 -- off-centre
    _, T0, T1, info = guided(push)
    assert info['turned_deg'] < 1e-6 and np.allclose(T1[:3, :3], T0[:3, :3])
    _, T0, T1, info = guided(push, free_rotation=True)
    assert 2.0 < info['turned_deg'] < 2.5                        # capped at 3 deg/s for 0.8 s


def test_the_hand_guide_aborts_stops_on_force_and_does_nothing_in_a_dry_run():
    from types import SimpleNamespace
    assert guided(lambda k: [0.0, 0.0, 0.0], answer_after=10, answer='q')[0] == 'abort'
    assert guided(lambda k: [0.0, 0.0, 0.0], answer_after=10, answer=None)[0] == 'abort'
    assert guided(lambda k: [0.0, 45.0, 0.0], answer_after=20)[0] == 'force'
    arm = GuidedArm(lambda k: [0, 0, 0], [0, 0, 0])
    arm.dry_run = True
    assert RU.hand_guide(SimpleNamespace(arm=arm), np.eye(4), lambda: '')[:2] == ('dry', None)


def test_the_wrapper_teach_flag():
    from cable_assembly.apps import usb_assembly_rl as R
    kv = R.with_defaults(['--teach', '--cell', 'iiwa14_bench'])
    assert 'assembly.rl_usb.teach=true' in kv and 'assembly.rl_usb.policy=policies/usb_P1.npz' in kv
    with pytest.raises(SystemExit):
        R.with_defaults(['--teach', '--offset-mm', '4', '0', '0'])


# ------------------------------------------------------------------------------------------------- the turn cap
def test_cap_turn_cuts_the_turn_about_the_same_axis_and_keeps_the_position():
    from cable_assembly.skills.rl_insertion import from_rotvec, rotvec
    P0 = xyzrpy_to_matrix([0.1, 0.2, 0.3], [0.2, -0.1, 0.4])
    ax = np.array([1.0, 2.0, -0.5]) / np.linalg.norm([1.0, 2.0, -0.5])
    P1 = P0.copy()
    P1[:3, :3] = from_rotvec(ax * math.radians(1.5)) @ P0[:3, :3]
    P1[:3, 3] += [0.001, -0.0005, 0.0002]
    P, asked = RU.cap_turn(P0, P1, math.radians(0.4))
    d = rotvec(P[:3, :3] @ P0[:3, :3].T)
    assert asked == pytest.approx(math.radians(1.5))
    assert np.linalg.norm(d) == pytest.approx(math.radians(0.4))
    assert np.allclose(d / np.linalg.norm(d), ax)
    assert np.allclose(P[:3, 3], P1[:3, 3])
    P, asked = RU.cap_turn(P0, P1, math.radians(2.0))   # under the cap: untouched
    assert asked is None and np.allclose(P, P1)


def test_the_bench_config_caps_the_turn():
    cfg = C.load('usb_assembly', ['cell=iiwa14_bench'])
    assert cfg['assembly']['rl_usb']['max_turn_deg_step'] == pytest.approx(0.4)


# ------------------------------------------------------------------------------------------------- synth torque
@needs_policy
def test_synth_torque_is_the_tip_force_times_its_lever_about_the_spring_point():
    path = [p for p in POLICIES if p.endswith('usb_P1.npz')]
    if not path:
        pytest.skip('no P1 export')
    spec = RU.load_policy(path[0]).spec
    ts = RU.UsbTaskSpace(spec)
    ts.torque_mode = 'synth'
    S = np.eye(4)
    P = translation_matrix([0.0, 0.0, 0.02])
    ts.reset(S, P, RU.T_plug_X(spec))
    lever = float(spec['grasp_z']) - RU.TIP_IN_PLUG[2]           # X up the axis, the tip below the origin
    # pushed straight up the axis through the tip's centreline: no moment but the shell's 0.46 mm offset's
    o = ts.observe(P, [0.0, 0.0, 5.0, 9.0, 9.0, 9.0])            # the measured torque (9 N m) is ignored
    t = o[45 + 12:45 + 15] * 0.2
    assert np.allclose(t, np.cross(RU.TIP_IN_PLUG - [0, 0, float(spec['grasp_z'])], [0, 0, 5.0]), atol=1e-9)
    assert abs(t[0]) < 0.003 and abs(t[1]) < 1e-9 and abs(t[2]) < 1e-9
    # a sideways push at the tip: the lever's moment, about the other horizontal axis
    ts.reset(S, P, RU.T_plug_X(spec))
    o = ts.observe(P, [2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    t = o[45 + 12:45 + 15] * 0.2
    assert t[1] == pytest.approx(-lever * 2.0, abs=1e-6)
    assert t[2] == pytest.approx(-RU.TIP_IN_PLUG[1] * 2.0, abs=1e-9)   # the shell's centreline 0.46 mm off the axis
    # the forces themselves untouched
    assert np.allclose(o[45 + 9:45 + 12] * 10.0, [2.0, 0.0, 0.0])


def test_the_wrapper_passes_synth_torque():
    from cable_assembly.apps import usb_assembly_rl as R
    argv = R.with_defaults(['--variant', 'P1', '--wrench-torque', 'synth'])
    assert 'assembly.rl_usb.wrench_torque=synth' in argv


def test_the_force_budget_bounds_the_targets_lead_by_the_measured_push():
    # A fake arm whose measured push is constant: 25 N (over the 12 N budget: the target ABOVE the believed plug by
    # 1.3 mm) and 8 N (under: the target at most 0.4 mm below it).
    import math as _m
    from types import SimpleNamespace
    path = [p for p in POLICIES if p.endswith('usb_P1.npz')]
    if not path:
        pytest.skip('no P1 export')
    pol = RU.load_policy(path[0])
    for push, lead_max in ((25.0, -1.3e-3), (8.0, 0.4e-3)):
        class Arm:
            dry_run = True
            def __init__(s): s.T = translation_matrix([0.6, 0.2, 0.4])
            def tcp_pose(s): return s.T.copy()
            def wrench(s): return np.zeros(6)
            def wrench_in(s, *a): return np.array([0.0, 0.0, -push, 0.0, 0.0, 0.0])   # the face pushes the hand out of
            #                                                                         # the socket: its +z, base -z here
            def zero_ft(s, *a, **k): return True
            def servo_l(s, T, *a): s.T = np.array(T)
            def servo_stop(s): pass
            def stop(s): pass
        arm = Arm()
        Tsp = xyzrpy_to_matrix([0, 0, 0], [_m.pi, 0, 0])            # the plug's z down base -z: the socket axis base z
        S = arm.T @ Tsp @ translation_matrix([0, 0, -0.031])
        leads = []
        RU.run(SimpleNamespace(arm=arm), pol, S, Tsp, {'max_s': 0.3, 'guard_force_n': 100.0, 'force_limit_n': 12.0,
                                                       'max_turn_deg_step': 0.0},
               on_step=lambda k, o, a, Pb, Pt, w, ts: leads.append(((np.linalg.inv(S) @ Pb)[2, 3]
                                                                     - (np.linalg.inv(S) @ Pt)[2, 3])))
        assert max(leads) <= lead_max + 1e-9, (push, leads)
