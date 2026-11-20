"""USB-A INSERTION BY A TRAINED POLICY -- from above the receptacle to the plug seated (assembly.insertion_mode: rl in
usb_assembly; the policies and the campaign: docs/RL_test_campaign.md).

THE POLICIES were trained in Newton (sim/src/cable_assembly_sim/newton_usb, newton_usb_cable) and exported by
sim/scripts/newton_usb_export_npz.py to one .npz each: the GRU actor's weights (run here by rl_insertion.Policy, in
numpy) and the env's every constant (spec['env']). Two kinds (spec['kind']):

  usb        the plug held by its OVERMOLD (P1, P2). The actor sees, over `history` frames, the BELIEVED plug in the
             observed socket and the wrench, in the socket's axes; then velocity, its last action and how far the
             target leads the plug (newton_usb/env.py _observe). No vision during the insertion.
  usb_cable  the CABLE held, the plug hanging below the pads (A4..D2), obs_mode 'poses': each frame the plug as the
             wrist camera MEASURES it in the hand, the observed socket in the hand, the last action and (D1, D2) the
             wrench in the hand's axes (newton_usb_cable/env.py _observe_poses). The controller runs a PECK SEARCH
             (B4..D2: spec env 'search') under the policy's residual: touch, sink in or lift and move to the next
             point of a sunflower spiral about the estimated socket (env.py _peck), ported here step for step.

FRAMES (the sim's; every pose below is in base_link):
  S       the observed socket = the target connector frame . T_conn_sp: the sim's socket frame is its plug frame
          SEATED, so the same transform maps the target and the belief (T_conn_simplug)
  P_bel   the believed plug = tool0 (measured joints) . T_tool0_sp, the in-hand belief at the start (fixed: the sim's
          believed grasp follows a slip but not the cable's bend)
  X       the arm spring's point (the sim's D6 drive) = P_bel . T_P_X: usb, the fingertip point GRASP_Z up the plug
          (32 mm); usb_cable, the HAND -- the fingertip point on the cable axis, y the jaws' closing axis, z the
          fingers, as the sim's nominal grasp puts it in the plug (spec['hand_in_plug']). The hand-frame observations
          are taken in that frame, rigid with the tool, whatever the bench's fingertip frame convention: the bench
          grasp is set to the sim's (45 mm behind the junction, 20 deg), and how far the real fingertips sit from it
          is logged at the start.
The software admittance runs about X with the sim's nominal spring (1e4 N/m, 10 N m/rad); its reference is the
policy's target. The wrench the policy sees is the arm's measured contact wrench, moved to X, sign flipped (the hand
on the plug, as the sim's spring wrench is).

THE CLAMPS, exactly as the env's _apply_action: the base push (-0.4 mm a step along the socket axis), the peck search
on top, then the target's lead over the plug (3 mm across, 7 mm along, 4 deg), the box about the socket (pos_bounds),
the tilt off the socket axis (14 deg), the spring's torque and force caps (max_torque / k_rot, max_force / k_lin).

SEATED, WITHOUT GROUND TRUTH: the believed plug has advanced `seated_advance_mm` below the height of the probe that
sank (the peck search's touch height; without a search, the first push over touch_n), for hold_s. Calibrate it on
the sim with sim/scripts/newton_usb_deploy_check.py.
"""

import time

import numpy as np

from .. import log as urlog
from .rl_insertion import Policy, from_rotvec, rotvec

log = urlog.get('rl-usb')

__all__ = ['Policy', 'UsbTaskSpace', 'Peck', 'SeatDetector', 'T_cad_simplug', 'T_conn_simplug', 'run', 'start_pose',
           'load_policy']


def load_policy(path):
    """The exported policy (.npz), refused unless it is a USB one."""
    pol = Policy(path)
    kind = pol.spec.get('kind')
    if kind not in ('usb', 'usb_cable'):
        raise ValueError(f'{path}: spec kind {kind!r} is not a USB policy (sim/scripts/newton_usb_export_npz.py)')
    return pol


def _clip(v, lo, hi):
    return np.minimum(np.maximum(v, lo), hi)


# ---------------------------------------------------------------------------- the peck search (env.py _peck)
class Peck:
    """The cable env's peck search for one world, a residual under the policy (newton_usb_cable/env.py _peck).
    Phases: 0 probe (descend until a touch; sink -> done; held over search_force search_dwell steps without
    sinking -> lift), 1 lift, 2 move to the next spiral point, 3 done. Units: the action's (pos_scale), mm."""

    def __init__(self, e):
        self.e = e
        self.max = int(e['search_max'])
        k = np.arange(self.max + 1, dtype=float)
        c = float(e['search_spacing']) * 1e3 / np.sqrt(np.pi)
        ang = k * np.pi * (3.0 - np.sqrt(5.0))
        self.pts = np.stack((c * np.sqrt(k) * np.cos(ang), c * np.sqrt(k) * np.sin(ang)), -1)
        self.reset()

    def reset(self):
        self.phase, self.cnt, self.contact, self.k = 0, 0, 0, 0
        self.h0, self.touched = 0.0, False
        self.off = np.zeros(2)

    def __call__(self, a, z_b, push, mm):
        """The pushed action `a` (modified in place and returned) given the believed plug's height `z_b` [m] in the
        socket frame and the push [N] along the socket axis (the hand on the plug, down = +)."""
        e = self.e
        ph = self.phase
        probe = ph == 0
        light = probe and push > float(e['search_touch'])
        first = light and not self.touched
        self.touched = self.touched or light
        if first:
            self.h0 = float(z_b)
        sunk = probe and self.touched and (self.h0 - z_b > float(e['search_sink']))
        touching = probe and push > float(e['search_force'])
        self.contact = self.contact + 1 if touching else 0
        if sunk:
            ph = 3
        stuck = touching and not sunk and self.contact >= int(e['search_dwell'])
        if stuck:
            self.k += 1
        if stuck and self.k > self.max:
            ph = 3
        if stuck and self.k <= self.max:
            ph, self.cnt = 1, 0
        if probe and self.k > 0 and not touching:                # back down faster after a probe's move
            a[2] = a[2] - float(e['search_descend']) * 1e3 / mm
        lift = ph == 1
        if lift:
            a[2] = float(e['search_lift']) * 1e3 / mm
        move = ph == 2
        d = self.pts[min(self.k, self.max)] - self.off
        dn = float(np.linalg.norm(d))
        step = d * min(1.0, 1.0 / max(dn, 1e-9)) * min(dn, 1.0) if move else np.zeros(2)
        a[0:2] = a[0:2] + step / mm
        if move:
            a[2] = 0.0
        self.off = self.off + step
        arrived = move and dn <= 1.0
        if lift:
            ph = 2
        if arrived:
            ph, self.contact, self.touched = 0, 0, False
        self.phase = ph
        return a


# ---------------------------------------------------------------------------- the env, one world
class UsbTaskSpace:
    """The env's observation and action for one arm, in any frame (base_link on the robot, the true socket's in the
    sim): S_obs, P_bel and the targets are 4x4 poses in it."""

    def __init__(self, spec):
        e = spec['env']
        self.spec, self.e, self.kind = spec, e, spec['kind']
        self.mode = str(e.get('obs_mode', 'wrench'))
        self.k_lin, self.k_rot = float(e['model']['lin_ke']), float(e['model']['rot_ke'])
        self.step_dt = 1.0 / float(e['policy_hz'])
        self.hist_n = int(e['history'])
        self.obs_action = bool(e.get('obs_action', False))
        self.obs_wrench = bool(e.get('obs_wrench', False))
        self.search = self.kind == 'usb_cable' and bool(e.get('search', False))
        if self.kind == 'usb_cable' and bool(e.get('tap_localize', False)):
            raise ValueError('tap_localize policies are not ported (the handoff: off, and not yet working)')
        self.mm = float(e['pos_scale']) * 1e3
        self.peck = Peck(e) if self.search else None
        self.zero_torque = False   # the torque inputs zeroed in the observation (assembly.rl_usb.wrench_torque: zero)
        self.S = None

    def reset(self, S_obs, P_bel, T_P_X):
        """A new episode: the socket the policy believes in, the believed plug now (the target starts there), and
        the arm spring's point in the believed plug."""
        self.S = np.asarray(S_obs, dtype=float)
        self.P_bel = np.asarray(P_bel, dtype=float).copy()
        self.P_tgt = self.P_bel.copy()
        self.T_P_X = np.asarray(T_P_X, dtype=float)
        self.actions = np.zeros(6)
        self.hist, self.prev = None, None
        self.meas_push = 0.0
        self.push = 0.0
        self.p_rel = np.zeros(3)
        if self.peck is not None:
            self.peck.reset()

    def hand(self, P_bel=None):
        """The arm spring's point X (the hand, for usb_cable) for the believed plug."""
        return (self.P_bel if P_bel is None else P_bel) @ self.T_P_X

    # ---- observe ---------------------------------------------------------------------------------
    def observe(self, P_bel, w_X, T_X_plug=None, dt=None, w_push=None):
        """The 'policy' observation. `P_bel` the believed plug; `w_X` the wrench the hand applies to the plug, at X,
        in the frame's own axes (base_link on the robot); `T_X_plug` (usb_cable) the plug as measured in the hand
        (None: the belief, T_P_X^-1 -- no live in-hand estimate); `dt` since the last observation (None: the
        policy's step). `w_push` (the sim's check only) the wrench the peck search reads, if not `w_X`."""
        e = self.e
        P_bel = np.asarray(P_bel, dtype=float)
        self.P_bel = P_bel
        R_o, p_o = self.S[:3, :3], self.S[:3, 3]
        Ro = R_o.T
        w = np.asarray(w_X, dtype=float)
        if self.zero_torque:
            w = np.concatenate([w[:3], np.zeros(3)])
        self.p_rel = Ro @ (P_bel[:3, 3] - p_o)
        self.meas_push = -float((Ro @ w[:3])[2])
        wp = w if w_push is None else np.asarray(w_push, dtype=float)
        self.push = -float((Ro @ wp[:3])[2])
        if self.mode == 'poses':
            X = self.hand(P_bel)
            RXt = X[:3, :3].T
            M = np.linalg.inv(self.T_P_X) if T_X_plug is None else np.asarray(T_X_plug, dtype=float)
            p_hs = RXt @ (p_o - X[:3, 3])
            R_hs = RXt @ R_o
            parts = [M[:3, 3] / 0.1, M[:3, 0], M[:3, 1], p_hs / 0.1, R_hs[:, 0], R_hs[:, 1]]
            if self.obs_action:
                parts.append(self.actions)
            if self.obs_wrench:
                parts.append(np.concatenate([RXt @ w[:3] / 5.0, RXt @ w[3:] / 0.03]))
            frame = np.concatenate(parts)
            self.hist = np.tile(frame, (self.hist_n, 1)) if self.hist is None else np.vstack([self.hist[1:], frame])
            return np.nan_to_num(self.hist.ravel())
        # 'wrench' (newton_usb/env.py _observe)
        R_rel = Ro @ P_bel[:3, :3]
        frame = np.concatenate([self.p_rel / 0.01, R_rel[:, 0], R_rel[:, 1], Ro @ w[:3] / 10.0, Ro @ w[3:] / 0.2])
        if self.hist is None:
            self.hist = np.tile(frame, (self.hist_n, 1))
            vel, ang = np.zeros(3), np.zeros(3)
        else:
            self.hist = np.vstack([self.hist[1:], frame])
            dt = self.step_dt if dt is None else float(np.clip(dt, 0.5 * self.step_dt, 2.0 * self.step_dt))
            vel = Ro @ ((P_bel[:3, 3] - self.prev[:3, 3]) / dt) / 0.02
            ang = Ro @ rotvec(P_bel[:3, :3] @ self.prev[:3, :3].T) / dt
        self.prev = P_bel.copy()
        ml = e['max_lead']
        lead_p = Ro @ (self.P_tgt[:3, 3] - P_bel[:3, 3]) / np.array([ml[0], ml[0], ml[1]])
        lead_r = Ro @ rotvec(self.P_tgt[:3, :3] @ P_bel[:3, :3].T) / ml[2]
        return np.nan_to_num(np.concatenate([self.hist.ravel(), vel, ang, self.actions, lead_p, lead_r]))

    # ---- act -------------------------------------------------------------------------------------
    def apply(self, action):
        """The policy's raw action -> the believed plug's new target (4x4), as the env's step and _apply_action:
        clamp, the base push, the peck search, then the lead, box, tilt, torque and force clamps."""
        e = self.e
        a = np.clip(np.asarray(action, dtype=float), -1.0, 1.0)
        self.actions = a.copy()
        a = a.copy()
        if float(e.get('base_push', 0.0)):
            a[2] = float(np.clip(a[2] - float(e['base_push']), -1.0, 1.0))
        if self.peck is not None:
            a = self.peck(a, float(self.p_rel[2]), self.push, self.mm)
        R_o, p_o = self.S[:3, :3], self.S[:3, 3]
        R_bel, p_bel = self.P_bel[:3, :3], self.P_bel[:3, 3]
        R_tgt, p_tgt = self.P_tgt[:3, :3], self.P_tgt[:3, 3]
        d_pos = R_o @ (a[:3] * float(e['pos_scale']))
        d_rot = R_o @ (a[3:] * np.radians(float(e['rot_scale_deg'])))
        l_xy, l_z, l_r = (float(v) for v in e['max_lead'])
        lim = np.array([l_xy, l_xy, l_z])
        lead = _clip(R_o.T @ (p_tgt + d_pos - p_bel), -lim, lim)
        p = p_bel + R_o @ lead
        lo, hi = (np.asarray(b, dtype=float) for b in e['pos_bounds'])
        p_tgt = p_o + R_o @ _clip(R_o.T @ (p - p_o), lo, hi)

        R = from_rotvec(d_rot) @ R_tgt
        lr = rotvec(R @ R_bel.T)
        ang = float(np.linalg.norm(lr))
        R = from_rotvec(lr * min(1.0, l_r / max(ang, 1e-9))) @ R_bel
        R_rel = R_o.T @ R
        z = R_rel[:, 2]
        tilt = float(np.arccos(np.clip(z[2], -1.0, 1.0)))
        excess = max(0.0, tilt - np.radians(float(e['max_tilt_deg'])))
        axis = np.cross(z, [0.0, 0.0, 1.0])
        axis = axis / max(float(np.linalg.norm(axis)), 1e-9)
        R_tgt = R_o @ (from_rotvec(axis * excess) @ R_rel)
        if np.isfinite(float(e['max_torque'])):
            st = rotvec(R_tgt @ R_bel.T)
            n = float(np.linalg.norm(st))
            R_tgt = from_rotvec(st * min(1.0, float(e['max_torque']) / self.k_rot / max(n, 1e-9))) @ R_bel
        if np.isfinite(float(e['max_force'])):
            c = self.T_P_X[:3, 3]
            s = p_tgt + R_tgt @ c - (p_bel + R_bel @ c)
            n = float(np.linalg.norm(s))
            p_tgt = p_tgt - s * (1.0 - min(1.0, float(e['max_force']) / self.k_lin / max(n, 1e-9)))
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_tgt, p_tgt
        self.P_tgt = T
        return T


# ---------------------------------------------------------------------------- frames
def T_cad_simplug(spec):
    """The sim's plug frame in the USB 6D model's (perception/pose6d.py usb_plug: the cord's STEP turned half a turn
    about z). The sim maps the STEP to its socket frame, seated, as (x, y, z) -> (-x, y + PLUG_DY, SEAT_Z - z)
    (build_usb.py); with the model's half turn that is (x, y, z)_model -> (x, -y + PLUG_DY, SEAT_Z - z): the same
    y-and-z reversal as pose6d.T_socket_cord_seated."""
    T = np.diag([1.0, -1.0, -1.0, 1.0])
    T[:3, 3] = [0.0, float(spec['plug_dy']), float(spec['cad_seat_z'])]
    return T


def T_conn_simplug(T_junction_conn, spec):
    """The sim's plug frame in the app's connector frame: connector -> junction -> 6D model -> sim plug."""
    from ..perception import pose6d as P6
    from ..transforms import inverse
    return inverse(T_junction_conn) @ inverse(P6.T_cord_junction(P6.USB)) @ T_cad_simplug(spec)


def T_plug_X(spec):
    """The arm spring's point X in the (believed) sim plug: usb, GRASP_Z up its axis; usb_cable, the sim's nominal
    hand."""
    if spec['kind'] == 'usb_cable':
        return np.asarray(spec['hand_in_plug'], dtype=float)
    T = np.eye(4)
    T[2, 3] = float(spec['grasp_z'])
    return T


def start_pose(spec, S, scale=1.0):
    """The believed plug where the sim starts it: on the socket's axis, turned as the socket, mid start_height +
    start_clear x `scale` (the pose error's) above it."""
    e = spec['env']
    T = np.eye(4)
    T[2, 3] = float(np.mean(e['start_height'])) + float(e['start_clear']) * float(scale)
    return np.asarray(S, dtype=float) @ T


# ---------------------------------------------------------------------------- seated
class SeatDetector:
    """Seated from the arm's own measurements: the believed plug `advance_m` below the height of the probe that went
    in (the peck search's touch, else the first push over touch_n), held hold_s."""

    def __init__(self, touch_n, advance_m, hold_s):
        self.touch_n, self.advance_m, self.hold_s = float(touch_n), float(advance_m), float(hold_s)
        self.h_touch, self.since = None, None

    def ref(self, ts):
        p = ts.peck
        if p is not None:
            return p.h0 if (p.touched or p.phase == 3) else None
        return self.h_touch

    def __call__(self, ts, t):
        h = float(ts.p_rel[2])
        if ts.peck is None and self.h_touch is None and ts.meas_push > self.touch_n:
            self.h_touch = h
        r = self.ref(ts)
        if r is not None and r - h >= self.advance_m:
            self.since = t if self.since is None else self.since
            return t - self.since >= self.hold_s - 1e-9
        self.since = None
        return False


# ---------------------------------------------------------------------------- the run
def run(robot, policy, S, T_tool0_sp, rc, in_hand_fn=None, on_step=None):
    """The policy's insertion from where the arm is (the believed plug at start_pose above S). `S` the socket the
    policy believes in (the sim's socket frame, base_link); `T_tool0_sp` the believed sim plug in tool0; `rc` the
    config (assembly.rl_usb: admittance, touch_n, seated_advance_mm, hold_s, guard_force_n, max_s, box_mm,
    wrench_torque 'keep'/'zero', zero_action: the controller alone -- the base push and the peck search, the policy's
    action held at zero (rung R0's V0));
    `in_hand_fn()` -> the sim plug in tool0 as the wrist camera measures it now, or None (usb_cable, in_hand
    'tracked'). Returns (status, info): 'seated', 'timeout', 'force' (the measured force over guard_force_n), 'box'
    (the believed plug left the box about S), 'servo' (a command refused)."""
    from ..robot.admittance import AdmittanceController
    from ..transforms import inverse, slerp_matrix
    spec = policy.spec
    e = spec['env']
    ts = UsbTaskSpace(spec)
    arm = robot.arm
    T_P_X = T_plug_X(spec)
    T_tool0_X = T_tool0_sp @ T_P_X
    P0 = arm.tcp_pose() @ T_tool0_sp
    ts.reset(S, P0, T_P_X)
    ts.zero_torque = str(rc.get('wrench_torque', 'keep')).strip().lower() == 'zero'
    zero_action = bool(rc.get('zero_action', False))
    policy.reset()
    # THE SIM'S ARM SPRING (its nominal; trained over 5e3-2e4 N/m, 5-20 N m/rad) unless the config says otherwise;
    # the mass is the robot's (rl_insertion's BNC settings: ~5 Hz, critically damped).
    adm_cfg = {'stiffness': [ts.k_lin] * 3 + [ts.k_rot] * 3, 'mass': [10.0, 10.0, 10.0, 0.01, 0.01, 0.01],
               'damping_ratio': [1.0] * 6, **(rc.get('admittance') or {})}
    adm = AdmittanceController(arm, {**adm_cfg, 'frame': T_tool0_X})
    # The caps bound the SPRING's pull (max_force / k): the sim's k is the world's arm; here it is the admittance's.
    ts.k_lin, ts.k_rot = float(adm.S[0]), float(adm.S[3])
    det = SeatDetector(rc.get('touch_n', 1.0), float(rc.get('seated_advance_mm', 8.0)) / 1000.0,
                       rc.get('hold_s', 0.5))
    hz = float(e['policy_hz'])
    max_s = float(rc.get('max_s') or e['episode_s'])
    n_steps = int(round(max_s * hz))
    cycles = max(1, int(round(adm.rate / hz)))
    guard_n = float(rc.get('guard_force_n', 10.0))
    box = np.asarray(e['pos_bounds'], dtype=float) + np.array([[-1.0], [1.0]]) * float(rc.get('box_mm', 5.0)) / 1000.0
    arm.zero_ft()
    T_ref = arm.tcp_pose()
    T_ref_prev = T_ref
    adm.warmup(T_ref)
    info = {'steps': 0, 'advance_mm': 0.0, 'peak_n': 0.0, 'h_touch_mm': None, 'probes': 0, 'search': None}
    status, t0, t_prev = 'timeout', time.monotonic(), None
    rel0 = inverse(S) @ P0
    log.info('RL INSERTION (USB, %s %s%s): %d steps at %.0f Hz max (%.0f s); the believed plug %.1f mm above the '
             'socket, %.2f mm off its axis; guard %.0f N%s.', spec.get('variant') or '', spec['kind'],
             ' -- THE CONTROLLER ALONE, the policy\'s action held at zero' if zero_action else '', n_steps, hz, max_s,
             1000 * rel0[2, 3], 1000 * np.linalg.norm(rel0[:2, 3]), guard_n,
             '; the torque inputs zeroed' if ts.zero_torque else '')
    try:
        for k in range(n_steps):
            T_tool0 = arm.tcp_pose()
            P_bel = T_tool0 @ T_tool0_sp
            X = T_tool0 @ T_tool0_X
            Xb = np.eye(4)
            Xb[:3, 3] = X[:3, 3]
            w = np.asarray(arm.wrench_in(Xb, T_tool0), dtype=float)   # the plug on the hand, at X, base axes
            w_hand = -w
            T_X_plug = None
            if in_hand_fn is not None:
                T_meas = in_hand_fn()
                if T_meas is not None:
                    T_X_plug = inverse(T_tool0_X) @ np.asarray(T_meas, dtype=float)
            now = time.monotonic()
            obs = ts.observe(P_bel, w_hand, T_X_plug, None if t_prev is None else now - t_prev)
            t_prev = now
            a = np.zeros(6) if zero_action else policy(obs)
            P_tgt = ts.apply(a)
            T_ref = P_tgt @ inverse(T_tool0_sp)
            f = float(np.linalg.norm(w[:3]))
            info['peak_n'] = max(info['peak_n'], f)
            info['steps'] = k + 1
            if ts.peck is not None:
                info['probes'], info['search'] = ts.peck.k, ts.peck.phase
            if on_step is not None:
                on_step(k, obs, a, P_bel, P_tgt, w_hand, ts)
            if det(ts, now - t0):
                status = 'seated'
                break
            r = det.ref(ts)
            info['h_touch_mm'] = None if r is None else 1000.0 * r
            info['advance_mm'] = 0.0 if r is None else 1000.0 * (r - float(ts.p_rel[2]))
            if f > guard_n:
                status = 'force'
                break
            if np.any(ts.p_rel < box[0]) or np.any(ts.p_rel > box[1]):
                status = 'box'
                break
            # the new target ramped in over the step's servo cycles (rl_insertion.run: a jump trips the stream's
            # branch guard)
            for c in range(cycles):
                adm._step(slerp_matrix(T_ref_prev, T_ref, (c + 1) / cycles), 1.0 / adm.rate)
            T_ref_prev = T_ref
    finally:
        adm.stop()
    r = det.ref(ts)
    if r is not None:
        info['h_touch_mm'] = 1000.0 * r
        info['advance_mm'] = 1000.0 * (r - float(ts.p_rel[2]))
    return status, info
