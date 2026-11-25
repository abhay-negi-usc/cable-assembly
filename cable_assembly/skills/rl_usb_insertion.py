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
sank (the peck search's touch height; without a search, the first push over touch_n), for hold_s. FOR THE CABLE
POLICIES IT DOES NOT WORK (newton_usb_deploy_check.py eval, D2, 2026-11-19: at 8 mm 35% of episodes were declared
seated and were not; no threshold under 7% false without missing a third of the seats): a plug blocked on the face
lets the hand go on down as the cable bends, so the believed plug advances and the real one does not. With
seated_advance_mm None the run goes its whole episode (as the sim's do: seating does not end them) and the app asks
the operator (assembly.rl_usb.verdict: operator).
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
        # THE TORQUE INPUTS (assembly.rl_usb.wrench_torque): keep (as measured), zero, or synth -- the moment a contact at
        # the plug's TIP would make with the measured force, r_tip x F about X. Why (P1 on the bench, 2026-11-24
        # 15:38): pressed on the face the iiwa reported -0.84 / -0.29 / -0.42 N m about X where force x the tip's lever
        # gives -0.015 / +0.08 / ~0 (a 0.42 N m twist about the plug's own axis, which a face contact cannot make) --
        # the force estimate's error carried ~0.19 m out from the flange, 10-50x the real moment; free air scatters
        # 0.22 N m against the sim's 0.02. The force inputs are ~2x the sim's noise, so their moment keeps the tilt
        # information in a form the physics allows. Wrong when the contact is not at the tip (the shell on a wall).
        self.torque_mode = 'keep'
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
        if self.torque_mode == 'zero':
            w = np.concatenate([w[:3], np.zeros(3)])
        elif self.torque_mode == 'synth':
            X = self.hand(P_bel)
            r = P_bel[:3, :3] @ TIP_IN_PLUG + P_bel[:3, 3] - X[:3, 3]
            w = np.concatenate([w[:3], np.cross(r, w[:3])])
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
# The plug's tip in the sim plug frame [m]: the shell's centreline (model.PLUG_DY) at its end, TIP_DEPTH below the
# frame's origin (sim newton_usb/model.py; render.py draws the tip there). The same plug in the cable env.
TIP_IN_PLUG = np.array([0.0, 0.000456, -0.004837])


def cap_turn(P_prev, P_new, cap_rad):
    """The target `P_new` with its orientation change from `P_prev` cut to `cap_rad` (about the same axis, the
    position kept). Returns (P, the asked turn [rad] if it was cut, else None)."""
    P_prev, P_new = np.asarray(P_prev, dtype=float), np.asarray(P_new, dtype=float)
    d = rotvec(P_new[:3, :3] @ P_prev[:3, :3].T)
    n = float(np.linalg.norm(d))
    if n <= cap_rad:
        return P_new, None
    P = P_new.copy()
    P[:3, :3] = from_rotvec(d * (cap_rad / n)) @ P_prev[:3, :3]
    return P, n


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
    wrench_torque 'keep'/'zero'/'synth', zero_action: the controller alone -- the base push and the peck search, the policy's
    action held at zero (rung R0's V0));
    `in_hand_fn()` -> the sim plug in tool0 as the wrist camera measures it now, or None (usb_cable, in_hand
    'tracked'). Returns (status, info): 'seated', 'timeout', 'force' (the measured force over guard_force_n), 'box'
    (the believed plug left the box about S), 'speed' (the hand faster than max_speed_mm_s / _deg_s), 'servo' (a command
    refused)."""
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
    ts.torque_mode = str(rc.get('wrench_torque', 'keep')).strip().lower()
    if ts.torque_mode not in ('keep', 'zero', 'synth'):
        raise ValueError(f"assembly.rl_usb.wrench_torque: keep, zero or synth, not {ts.torque_mode!r}")
    zero_action = bool(rc.get('zero_action', False))
    policy.reset()
    # THE SIM'S ARM SPRING (its nominal; trained over 5e3-2e4 N/m, 5-20 N m/rad) unless the config says otherwise;
    # the mass is the robot's (rl_insertion's BNC settings: ~5 Hz, critically damped).
    # ROTATION RIGID by default (selected_axes): the iiwa's torque ESTIMATE swings ~1 N m while the arm moves (A4 on the
    # bench, 2026-11-20 18:34: std 0.4-0.5 N m, against 0.05-0.2 still), which the sim's 10 N m/rad spring turned into
    # ~6 deg -- the motion made more torque error, and the wrist swung A5-A7 +-5-9 deg in 1.5 s, the plug 16 mm a step.
    # The caps keep the sim's rotational spring (ts.k_rot): the policy's turns are bounded as in training.
    adm_cfg = {'stiffness': [ts.k_lin] * 3 + [ts.k_rot] * 3, 'mass': [10.0, 10.0, 10.0, 0.01, 0.01, 0.01],
               'damping_ratio': [1.0] * 6, 'selected_axes': [1, 1, 1, 0, 0, 0], **(rc.get('admittance') or {})}
    adm = AdmittanceController(arm, {**adm_cfg, 'frame': T_tool0_X})
    # The caps bound the SPRING's pull (max_force / k): the sim's k is the world's arm; here it is the admittance's.
    ts.k_lin, ts.k_rot = float(adm.S[0]), float(adm.S[3])
    adv = rc.get('seated_advance_mm')
    det = SeatDetector(rc.get('touch_n', 1.0), float(adv if adv is not None else np.inf) / 1000.0,
                       rc.get('hold_s', 0.5))   # (None: never declared -- the whole episode runs)
    hz = float(e['policy_hz'])
    max_s = float(rc.get('max_s') or e['episode_s'])
    n_steps = int(round(max_s * hz))
    cycles = max(1, int(round(adm.rate / hz)))
    guard_n = float(rc.get('guard_force_n', 10.0))
    # THE SPEED GUARD: the policy's own motion is ~1.4 mm a step (its action + the base push; 30 mm/s) and a degree or
    # two; faster is the arm, not the policy -- stop.
    v_max = float(rc.get('max_speed_mm_s', 50.0)) / 1000.0
    w_max = np.radians(float(rc.get('max_speed_deg_s', 30.0)))
    # THE TURN CAP: each step's change of the target's orientation, at most this. The policy turns the plug about its own
    # frame; on the iiwa the flange is ~0.19 m from it (the 45 deg body grasp), so the sim's 1.5 deg a step is ~5 mm of
    # flange travel in 50 ms. P1 on the bench, 2026-11-24 15:02: ~1 deg on the first step put the flange at 84 mm/s in
    # free air, the arm's own dynamics read 5-9 N in the torque-based wrench (trained: 0.5 N noise, 1 N bias), the
    # policy took it for contact and lifted and jerked sideways -- the speed guard at 150 ms. None: no cap (the sim's).
    # THE TURN SCALE: the rotation actions applied x this -- the training's EnvCfg.turn_scale (P1b, fine-tuned on the
    # bench's conditions: 0.1). 1: as the action says (P1 and the rest; then max_turn_deg_step caps it).
    turn_scale = float(rc.get('turn_scale', spec['env'].get('turn_scale', 1.0)))
    _fl = rc.get('force_limit_n')
    f_lim = None if _fl is None else float(_fl)
    _tc = rc.get('max_turn_deg_step')
    turn_cap = None if _tc is None else np.radians(float(_tc))
    X_hist = []
    speed_window_s = float(rc.get('speed_window_s', 0.15))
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
             {'keep': '', 'zero': '; the torque inputs zeroed',
              'synth': '; the torque inputs synthesised (the force at the tip x its lever)'}[ts.torque_mode])
    try:
        step_s = 1.0 / hz
        t_step = time.monotonic()
        belief_cmd = str(rc.get('belief', 'commanded')).strip().lower() == 'commanded'
        for k in range(n_steps):
            T_tool0 = arm.tcp_pose()
            # THE BELIEF FROM THE COMMAND (assembly.rl_usb.belief: commanded): the pose the admittance last sent -- the
            # reference displaced by the spring's give, as the sim's hand is its drive's target displaced by contact --
            # not the measured one, which trails it: on the bench (P1, 2026-11-24 15:28) the plug had covered a
            # median 60% (-40..140%) of a step's command by the next observation, against ~100% in the sim, and on an
            # ideal arm a one-step lag alone makes P1 flip direction nearly every step. The guards (speed, force) and
            # the wrench stay on the measured pose.
            T_cmd = adm.last_cmd if belief_cmd else None
            T_bel_tool0 = T_tool0 if T_cmd is None else adm._uncorrected(T_cmd)
            P_bel = T_bel_tool0 @ T_tool0_sp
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
            P_tgt_prev = ts.P_tgt.copy()
            if turn_scale != 1.0:   # the turns APPLIED x turn_scale, as the policy was trained (P1b: 0.1); the policy
                a_ = np.asarray(a, dtype=float).copy()   # observes its own raw action, as in that training
                a_[3:] = a_[3:] * turn_scale
                P_tgt = ts.apply(a_)
                ts.actions = np.clip(np.asarray(a, dtype=float), -1.0, 1.0)
            else:
                P_tgt = ts.apply(a)
            if turn_cap is not None:
                P_tgt, turned = cap_turn(P_tgt_prev, P_tgt, turn_cap)
                ts.P_tgt = P_tgt   # (the lead the policy observes next is to the target it actually got)
                if turned is not None:
                    info['turn_capped'] = info.get('turn_capped', 0) + 1
                    info['turn_asked_deg_max'] = max(info.get('turn_asked_deg_max', 0.0), float(np.degrees(turned)))
            if f_lim is not None:
                # THE FORCE BUDGET, from the MEASURED push: the target may lead the believed plug down the socket axis
                # by at most (f_lim - push) / k -- the force a step can still add -- and backs off by (push - f_lim) / k
                # once over. Why: the policy caps its spring's pull at max_force (15 N) by keeping the target within
                # max_force/k of the BELIEVED plug -- in the sim the hand, which cannot go into the face. On the bench
                # the belief is the admittance's command, which a press drives INTO the face (the pads and the arm give)
                # before the admittance yields: presses of 15-28 N at 10, 3 and 1.5 kg alike, the 25 N guard ending every
                # run (P1, 2026-11-24 15:50-16:38). A limit that only backed off once over (16:48) was a step late: the
                # push went 10.6 -> 23.3 N in one step (a 1.27 mm lead at ~10 N/mm).
                Ro = ts.S[:3, :3]
                z_new = float((Ro.T @ (P_tgt[:3, 3] - ts.S[:3, 3]))[2])
                z_min = float(ts.p_rel[2]) + (ts.meas_push - f_lim) / ts.k_lin
                if z_new < z_min:
                    P_tgt = P_tgt.copy()
                    P_tgt[:3, 3] += Ro[:, 2] * (z_min - z_new)
                    ts.P_tgt = P_tgt
                    if ts.meas_push > 0.5 * f_lim:   # (counted where it bites in contact, not the free-air lead)
                        info['force_limited'] = info.get('force_limited', 0) + 1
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
            # THE SPEED, over the last ~0.15 s of observations (X_hist), not one step: the step-to-step interval
            # jitters (31-70 ms) and the measured arm trails its command and catches up, so a single step read 54
            # mm/s on a 20 mm/s descent in free air (P1, 2026-11-24 15:44) -- a false trip.
            if not getattr(arm, 'dry_run', False):
                X_hist.append((now, X))
                while len(X_hist) > 2 and now - X_hist[1][0] >= speed_window_s:
                    X_hist.pop(0)
                t_a, X_a = X_hist[0]
                if now - t_a >= 0.5 * speed_window_s:
                    _dt = now - t_a
                    v_X = float(np.linalg.norm(X[:3, 3] - X_a[:3, 3])) / _dt
                    w_X = float(np.linalg.norm(rotvec(X[:3, :3] @ X_a[:3, :3].T))) / _dt
                    info['peak_mm_s'] = max(info.get('peak_mm_s', 0.0), 1000.0 * v_X)
                    if v_X > v_max or w_X > w_max:
                        log.error('RL INSERTION (USB): SPEED GUARD -- the hand moved %.0f mm/s / %.0f deg/s over %.2f s '
                                  '(limits %.0f, %.0f).', 1000.0 * v_X, np.degrees(w_X), _dt, 1000.0 * v_max,
                                  np.degrees(w_max))
                        status = 'speed'
                        break
            if np.any(ts.p_rel < box[0]) or np.any(ts.p_rel > box[1]):
                status = 'box'
                break
            # the new target ramped in over the step's servo cycles (rl_insertion.run: a jump trips the stream's
            # branch guard) -- BY THE CLOCK, to the end of the step's period: a fixed count of cycles let the step
            # run as long as they and the step's own work took (P1, 2026-11-24 15:28: 87 ms a step, 11 Hz, not the
            # 20 Hz the policy was trained at). The ODE advances by each cycle's real duration.
            if getattr(arm, 'dry_run', False):
                for c in range(cycles):
                    adm._step(slerp_matrix(T_ref_prev, T_ref, (c + 1) / cycles), 1.0 / adm.rate)
            else:
                t_r0 = time.monotonic()
                t_end = max(t_step + step_s, t_r0 + 1.0 / adm.rate)
                t_c = t_r0
                while True:
                    u = min(1.0, (time.monotonic() + 1.0 / adm.rate - t_r0) / max(t_end - t_r0, 1e-3))
                    adm._step(slerp_matrix(T_ref_prev, T_ref, u), float(np.clip(time.monotonic() - t_c,
                                                                                  0.5 / adm.rate, 3.0 / adm.rate)))
                    t_c = time.monotonic()
                    if u >= 1.0 or t_c >= t_end:
                        if u < 1.0:   # out of time: the target itself, the stream's limits ramp the rest
                            adm._step(T_ref, 1.0 / adm.rate)
                        break
                info['late_steps'] = info.get('late_steps', 0) + (t_c - t_step > 1.5 * step_s)
            t_step = t_end if not getattr(arm, 'dry_run', False) and t_end > time.monotonic() - step_s else \
                time.monotonic()
            T_ref_prev = T_ref
    finally:
        adm.stop()
    info['rate_hz'] = info['steps'] / max(time.monotonic() - t0, 1e-6)
    r = det.ref(ts)
    if r is not None:
        info['h_touch_mm'] = 1000.0 * r
        info['advance_mm'] = 1000.0 * (r - float(ts.p_rel[2]))
    return status, info


# ------------------------------------------------------------------------------------------------- THE TEACH STEP
# THE GUIDE: a pure damper with a SPEED CAP, translation only unless free_rotation. The first version (no cap, all
# six axes free about the plug, 300 N s/m, a 3 N deadband) lurched on the bench (2026-11-20 18:03): a ~25 N push
# moved the flange 84 mm sideways and 33 mm down and turned it 17 deg in ~1.5 s, into the panel, before the 40 N
# guard stopped it.
TEACH_GUIDE = {'damping_n_s_m': 400.0,          # 5 N over the deadband -> 12.5 mm/s
               'deadband_n': 1.5,               # the iiwa's estimated force reads ~0.5 N with nothing touching
               'max_speed_mm_s': 15.0,          # however hard it is pushed
               'free_rotation': False,          # False: the plug keeps the start's orientation (the 6D estimate's)
               'damping_nm_s_rad': 6.0, 'deadband_nm': 0.3, 'max_speed_deg_s': 3.0,   # free_rotation only
               'max_mm': 45.0, 'max_deg': 10.0,                    # how far from where it starts it may be pushed
               'guard_n': 40.0}                                    # the measured force that stops it


def hand_guide(robot, T_tool0_frame, wait_fn, guide=None, on_step=None):
    """THE ARM HAND-GUIDED, from where it is, as a DAMPER at `T_tool0_frame` (the plug's connector frame), in its
    axes: each cycle the measured force there, less a deadband, moves it at force / damping, capped at
    max_speed_mm_s per axis; let go and it stops at once (no mass, no spring). Translation only unless
    free_rotation (then the moment about the plug turns it, the same way, capped at max_speed_deg_s). At most
    max_mm / max_deg from the start.

    `wait_fn()` blocks until the operator answers (run on a thread; the servo loop goes on meanwhile): '' (Enter) is
    DONE, 'q' or None (no terminal) ABORT. Returns (status, T_tool0, info): status 'done', 'abort', 'force' (the
    measured force over guard_n: the guide stopped) or 'dry' (a dry run: nothing guided, T_tool0 None); T_tool0 the
    MEASURED flange pose when it ended; info {'s', 'peak_n', 'moved_mm', 'turned_deg', 'answer'}."""
    import threading

    from ..robot.admittance import AdmittanceController
    from ..transforms import inverse
    g = {**TEACH_GUIDE, **(guide or {})}
    arm = robot.arm
    info = {'s': 0.0, 'peak_n': 0.0, 'moved_mm': 0.0, 'turned_deg': 0.0, 'answer': None}
    if getattr(arm, 'dry_run', False):
        log.info('TEACH: [dry-run] no hand guide -- nothing is pushed home.')
        return 'dry', None, info
    F = np.asarray(T_tool0_frame, dtype=float)
    F_inv = inverse(F)
    adm = AdmittanceController(arm, {})            # its servo constants (rate, lookahead, gain) and warm-up only
    dt = 1.0 / adm.rate
    free_rot = bool(g['free_rotation'])
    D = np.array([g['damping_n_s_m']] * 3 + [g['damping_nm_s_rad']] * 3, dtype=float)
    band = np.array([g['deadband_n']] * 3 + [g['deadband_nm']] * 3, dtype=float)
    vmax = np.array([g['max_speed_mm_s'] / 1000.0] * 3 + [np.radians(g['max_speed_deg_s'])] * 3)
    lim = np.array([g['max_mm'] / 1000.0] * 3 + [np.radians(g['max_deg'])] * 3)
    sel = np.array([1.0] * 3 + [1.0 if free_rot else 0.0] * 3)
    answer = []
    th = threading.Thread(target=lambda: answer.append(wait_fn()), daemon=True)
    arm.zero_ft()
    T0 = arm.tcp_pose()
    adm.warmup(T0)
    delta = np.zeros(6)
    status, t0 = None, time.monotonic()
    th.start()
    try:
        while status is None:
            T_ref = T0 @ F @ _pose_of(delta) @ F_inv
            R = (T_ref @ F)[:3, :3]                                        # the plug's axes, base_link
            wb = np.asarray(arm.wrench(), dtype=float)                     # ON the tool, base_link, at tool0
            tb = wb[3:] + np.cross(-(T_ref[:3, :3] @ F[:3, 3]), wb[:3])   # the moment about the plug
            w = np.concatenate([R.T @ wb[:3], R.T @ tb])
            w = np.sign(w) * np.maximum(np.abs(w) - band, 0.0) * sel
            v = np.clip(w / D, -vmax, vmax)
            delta = np.clip(delta + v * dt, -lim, lim)
            arm.servo_l(T0 @ F @ _pose_of(delta) @ F_inv, dt, adm.lookahead, adm.gain)
            f = float(np.linalg.norm(wb[:3]))
            info['peak_n'] = max(info['peak_n'], f)
            if f > float(g['guard_n']):
                status = 'force'
            elif answer:
                a = answer[0]
                info['answer'] = a
                status = 'done' if a is not None and a.strip().lower() not in ('q', 'quit', 'n', 'no') else 'abort'
            if on_step is not None:
                on_step(delta, w)
    finally:
        adm.stop()
    T1 = arm.tcp_pose()
    d = inverse(T0 @ F) @ (T1 @ F)
    info.update(s=time.monotonic() - t0, moved_mm=1000.0 * float(np.linalg.norm(d[:3, 3])),
                turned_deg=float(np.degrees(np.linalg.norm(rotvec(d[:3, :3])))))
    if status == 'force':
        log.error('TEACH: the hand guide STOPPED -- %.1f N measured (over %.0f N). The arm holds still: press Enter.',
                  info['peak_n'], g['guard_n'])
    th.join()               # the prompt's own answer, so it cannot swallow the next prompt's
    return status, T1, info


def _pose_of(delta):
    T = np.eye(4)
    T[:3, :3] = from_rotvec(delta[3:])
    T[:3, 3] = delta[:3]
    return T
