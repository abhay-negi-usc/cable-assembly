"""usb_assembly with a TRAINED POLICY doing the insertion (assembly.insertion_mode: rl) -- the bench side of the RL
test campaign (docs/RL_test_campaign.md; the policies: sim/checkpoints/usb, exported to configs/policies/usb_<V>.npz
by sim/scripts/newton_usb_export_npz.py --all; the runner: skills/rl_usb_insertion.py).

    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load [--dry-run]
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load --target taught
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load --offset-mm 4 0 0
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant P1 --hand-load --trials 5
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --teach --hand-load

THE SAME TASK AS usb_assembly (localize the receptacle, the plug in the hand -- --hand-load: you put the CABLE
between the pads, Enter closes them, the in-hand estimate measures it --, the stand-off, then the POLICY from the
sim's start above the socket until seated or a guard, release, back off). What this wrapper sets, as --set in front
of yours (yours, after, win):

  --variant V      assembly.rl_usb.policy = policies/usb_V.npz, and the GRASP THE POLICY WAS TRAINED WITH:
                     V0               the CONTROLLER ALONE (the base push and the peck search, D2's constants, the
                                      policy's action held at zero: assembly.rl_usb.zero_action) -- rung R0
                     A4 B4 C2 D1 D2   the cable, as the sim: 45 mm behind the junction, 20 deg, on the cable axis
                     P1 P2            the overmold (pickup.cable_grasp off: the overmold grasp, also 20 deg), and
                                      the guard at 25 N (their cap is 15 N)
                     P1b              P1 fine-tuned on the bench's conditions: the overmold grasp and 25 N guard as
                                      P1, plus what it was trained under -- synth torque, a 20 N force budget, no
                                      turn cap (its turns are x0.1, from the policy file), a 3 kg admittance
  --in-hand M      assembly.rl_usb.in_hand: frozen (the estimate before the insertion, held) or tracked (the online
                   in-hand 6D, the last in_hand_window_s) -- the cable policies only
  --target T       pose6d (the 6D socket estimate, as usb_assembly) or taught (the frames file's usb_connector:
                   record it with the plug hand-guided home -- rung R0/R1, zero socket error)
  --offset-mm X Y Z / --offset-deg R P Y   the socket the policy believes in, moved in its own axes (x across the
                   plug's width, y across its thickness, z out of the receptacle): the injected error of rung R3
  --max-s S        end the run after S seconds (default: the variant's training episode)
  --wrench-torque M  the torque inputs of the observation: zero, or synth (the measured force at the plug's tip times
                   its lever: the iiwa's own moment estimate at the plug is 10-50x off in contact, 2026-11-24)
  --teach          NO POLICY: TEACH THE MATE that --target taught runs to. The same run to the RL start above the
                   socket (the 6D estimate), then the arm HAND-GUIDED (no spring, a damper, about the plug): push the
                   gripper until the plug is home, let go, Enter; the connector there (the measured flange times the
                   in-hand belief) is written, if you say so, as the frames file's targets.usb_connector (comments
                   kept, the old value in one). Then release and back off as after a seat. Its distance from the 6D
                   estimate is one M2 sample (teach.json in the trial folder). --variant only picks the grasp (default
                   P1: by the overmold, the stiffest to push with).

Never with --reaim: the 20 deg grasp leaves the re-aim's back-out no joint margin (usb_assembly.yaml's IK table). For
the same reason the escape after the release keeps only its first leg (the fingers straight back off the cable):
assembly.clocking_retract.target_distance_mm=0.

SEATED? You say (assembly.rl_usb.verdict: operator): the run goes its whole episode, then the app asks. The arm alone
cannot tell for the cable policies (skills/rl_usb_insertion.py).
"""

import argparse
import sys

from . import bnc_assembly, usb_assembly
from ._runner import run_app

CABLE = ('A4', 'B4', 'C2', 'D1', 'D2')
PLUG = ('P1', 'P2', 'P1b')
# P1b: P1 fine-tuned on the bench's conditions (newton_usb_train.py --bench --force_budget 20 --force_soft 13,
# 2026-11-26): what the robot side must match -- turns x0.1 (from the spec), the torque inputs synthesised, the force
# budget it was trained under, no per-step turn cap (the 0.1 scale already holds a step to 0.15 deg), and an admittance
# mass inside the trained 2-5 kg.
P1B = ('assembly.rl_usb.wrench_torque=synth', 'assembly.rl_usb.force_limit_n=20',
       'assembly.rl_usb.max_turn_deg_step=null', 'assembly.rl_usb.admittance.mass=[3, 3, 3, 0.01, 0.01, 0.01]')
SIM_GRASP = tuple(f'pickup.cable_grasp.{k}={v:g}' for k, v in usb_assembly.SIM_CABLE_GRASP.items())


def with_defaults(argv):
    """The wrapper's own flags turned into `--set`s, in FRONT of the rest (so the operator's own --set wins)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--variant', choices=('V0',) + CABLE + PLUG, default=None)
    p.add_argument('--wrench-torque', choices=('keep', 'zero', 'synth'), default=None)
    p.add_argument('--in-hand', choices=('frozen', 'tracked'), default=None)
    p.add_argument('--target', choices=('pose6d', 'taught'), default=None)
    p.add_argument('--offset-mm', type=float, nargs=3, default=None)
    p.add_argument('--offset-deg', type=float, nargs=3, default=None)
    p.add_argument('--max-s', type=float, default=None)
    p.add_argument('--teach', action='store_true')
    a, rest = p.parse_known_args(argv)
    if '--reaim' in rest or any(x.startswith('--reaim=') for x in rest):
        sys.exit('usb_assembly_rl: no --reaim -- the 20 deg grasp leaves its back-out no joint margin.')
    # (the escape after the release: only the first leg, the open fingers 100 mm straight back off the cable -- at the
    # 20 deg grasp the second, 100 or even 30 mm back along the connector -X, leaves the iiwa's reach: dry run,
    # 2026-11-19; the end reset takes the arm home from there)
    sets = ['assembly.insertion_mode=rl', 'assembly.engage.reaim.enabled=false',
            'assembly.clocking_retract.target_distance_mm=0']
    if a.teach:
        if a.offset_mm or a.offset_deg or a.target == 'taught':
            sys.exit('usb_assembly_rl: --teach goes to the 6D estimate, with no offset -- it records the mate.')
        a.variant = a.variant or 'P1'
        sets.append('assembly.rl_usb.teach=true')
    if a.variant is None:
        sys.exit('usb_assembly_rl: --variant is required (%s)' % ', '.join(('V0',) + CABLE + PLUG))
    if a.variant == 'V0':
        sets += ['assembly.rl_usb.policy=policies/usb_D2.npz', 'assembly.rl_usb.zero_action=true']
    else:
        sets.append(f'assembly.rl_usb.policy=policies/usb_{a.variant}.npz')
    if a.variant == 'P1b':
        sets += list(P1B)
    if a.wrench_torque:
        sets.append(f'assembly.rl_usb.wrench_torque={a.wrench_torque}')
    if a.variant in CABLE or a.variant == 'V0':
        sets += ['pickup.cable_grasp.enabled=true', *SIM_GRASP]
    else:
        sets += ['pickup.cable_grasp.enabled=false', 'assembly.rl_usb.guard_force_n=25']
    if a.in_hand:
        sets.append(f'assembly.rl_usb.in_hand={a.in_hand}')
    if a.target == 'taught':
        sets.append('assembly.target_source=kinematic')
    elif a.target == 'pose6d':
        sets.append('assembly.target_source=pose6d')
    if a.offset_mm:
        sets.append('assembly.rl_usb.socket_offset_mm=[%g, %g, %g]' % tuple(a.offset_mm))
    if a.offset_deg:
        sets.append('assembly.rl_usb.socket_offset_deg=[%g, %g, %g]' % tuple(a.offset_deg))
    if a.max_s:
        sets.append(f'assembly.rl_usb.max_s={a.max_s:g}')
    return [x for kv in sets for x in ('--set', kv)] + list(rest)


def main(argv=None):
    sys.argv = [sys.argv[0]] + with_defaults(sys.argv[1:] if argv is None else argv)
    run_app('USB assembly by a trained policy (RL test campaign)', 'usb_assembly', usb_assembly.build_and_run,
            needs_camera=True, precheck=usb_assembly.precheck, add_args=bnc_assembly.add_args)


if __name__ == '__main__':
    main()
