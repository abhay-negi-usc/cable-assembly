"""The iiwa's measured wrench at the fingertip point, with nothing touched -- measurement M1 of the RL test campaign
(docs/RL_test_campaign.md): what the policies' wrench inputs and the peck search's touch threshold will see.

    python -m cable_assembly.apps.wrench_noise --cell iiwa14_bench [--hold-s 30] [--move-mm 20] [--speed-mm-s 5]

Hold the plug in the gripper as for a run (by its cable, the sim's grasp) and clear of everything. Two segments,
each logged at 20 Hz (the policy's rate) as the hand-on-plug wrench at the fingertip point, in the fingertip frame's
axes (as the run reads it at its hand point, which is the fingertip point at the sim's grasp):

  HOLD   the arm still under the software admittance the RL run uses (the sim's spring, 1e4 N/m, 10 N m/rad), the
         wrench tared first, as the run tares it.
  MOVE   the admittance's reference moved up (base +z) `move_mm` and back down at `speed_mm_s` -- the free-air
         descent the run makes before its first touch is 8 mm/s.

Writes data/experiments/wrench_noise_<stamp>/wrench.csv and summary.json (per axis: mean, std, peak |w|; the
drift of the mean over the hold) and prints the summary -- the numbers for M1 and for newton_usb_deploy_check.py
eval --wrench_noise / --wrench_bias.
"""

import csv
import json
import os
import time
from datetime import datetime

import numpy as np

from .. import log as urlog
from ._runner import run_app

log = urlog.get('wrench-noise')


def add_args(parser):
    parser.add_argument('--hold-s', type=float, default=30.0)
    parser.add_argument('--move-mm', type=float, default=20.0)
    parser.add_argument('--speed-mm-s', type=float, default=5.0)

    def apply(args, cfg):
        cfg.set_path('wrench_noise', {'hold_s': args.hold_s, 'move_mm': args.move_mm, 'speed_mm_s': args.speed_mm_s})
    return apply


def summary(rows):
    W = np.array([[r[f'w{i}'] for i in range(6)] for r in rows]) if rows else np.zeros((0, 6))
    if not len(W):
        return {}
    half = len(W) // 2
    return {'n': int(len(W)), 'mean': W.mean(0).round(4).tolist(), 'std': W.std(0).round(4).tolist(),
            'peak_abs': np.abs(W).max(0).round(4).tolist(),
            'drift_of_mean': (W[half:].mean(0) - W[:half].mean(0)).round(4).tolist() if half else None,
            'force_std_n': float(np.linalg.norm(W[:, :3].std(0))), 'torque_std_nm': float(np.linalg.norm(W[:, 3:].std(0)))}


def build_and_run(cfg, robot, camera, args):
    from ..robot.admittance import AdmittanceController
    from ..transforms import inverse, translation_matrix
    c = dict(cfg.get('wrench_noise') or {})
    hold_s, move_m, v = float(c.get('hold_s', 30.0)), float(c.get('move_mm', 20.0)) / 1000.0, float(c.get('speed_mm_s', 5.0)) / 1000.0
    arm = robot.arm
    T_tool0_F = robot.T_tool0_fingertip
    adm = AdmittanceController(arm, {'stiffness': [1e4] * 3 + [10.0] * 3, 'mass': [10.0] * 3 + [0.01] * 3,
                                     'damping_ratio': [1.0] * 6, 'frame': T_tool0_F})
    hz = 20.0
    cycles = max(1, int(round(adm.rate / hz)))
    out = os.path.join(cfg.get('data_dir', 'data'), 'experiments', 'wrench_noise_' + datetime.now().strftime('%Y%m%d_%H%M%S'))
    os.makedirs(out, exist_ok=True)
    arm.zero_ft()
    T0 = arm.tcp_pose()
    adm.warmup(T0)
    rows, t0 = [], time.monotonic()

    def sample(seg, T_ref):
        T_tool0 = arm.tcp_pose()
        F = T_tool0 @ T_tool0_F
        w = -np.asarray(arm.wrench_in(F, T_tool0), dtype=float)       # the hand on the plug, fingertip axes
        rows.append({'seg': seg, 't': time.monotonic() - t0, 'z_ref_mm': 1000.0 * (T_ref[2, 3] - T0[2, 3]),
                     **{f'w{i}': float(x) for i, x in enumerate(w)}})

    def run_for(seg, T_of_t, seconds):
        t_start = time.monotonic()
        k = 0
        while time.monotonic() - t_start < seconds:
            T_ref = T_of_t(k / hz)
            sample(seg, T_ref)
            for _ in range(cycles):
                adm._step(T_ref, 1.0 / adm.rate)
            k += 1

    try:
        log.info('HOLD: %.0f s, the arm still under the run\'s admittance.', hold_s)
        run_for('hold', lambda t: T0, hold_s)
        if move_m > 0 and v > 0:
            T_up = lambda t: translation_matrix([0.0, 0.0, min(v * t, move_m)]) @ T0          # noqa: E731
            log.info('MOVE: up %.0f mm and back at %.1f mm/s.', 1000 * move_m, 1000 * v)
            run_for('move', T_up, move_m / v)
            T_dn = lambda t: translation_matrix([0.0, 0.0, max(move_m - v * t, 0.0)]) @ T0    # noqa: E731
            run_for('move', T_dn, move_m / v)
    finally:
        adm.stop()
    with open(os.path.join(out, 'wrench.csv'), 'w', newline='') as fh:
        w_ = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w_.writeheader()
        w_.writerows(rows)
    res = {seg: summary([r for r in rows if r['seg'] == seg]) for seg in ('hold', 'move')}
    res['frame'] = 'hand on plug, at the fingertip point, fingertip axes; N and N m'
    with open(os.path.join(out, 'summary.json'), 'w') as fh:
        json.dump(res, fh, indent=1)
    for seg in ('hold', 'move'):
        s = res[seg]
        if s:
            log.info('%s: force std %s N (|.| %.2f), torque std %s N m (|.| %.3f); mean %s; drift %s.', seg.upper(),
                     s['std'][:3], s['force_std_n'], s['std'][3:], s['torque_std_nm'], s['mean'], s['drift_of_mean'])
    log.info('Written: %s', out)
    return True


def main():
    run_app('Wrench noise at the fingertip point (RL campaign M1)', 'usb_assembly', build_and_run, needs_camera=False,
            add_args=add_args)


if __name__ == '__main__':
    main()
