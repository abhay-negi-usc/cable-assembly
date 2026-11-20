"""usb_assembly with a TRAINED POLICY doing the insertion (assembly.insertion_mode: rl) -- the bench side of the RL
test campaign (docs/RL_test_campaign.md; the policies: sim/checkpoints/usb, exported to configs/policies/usb_<V>.npz
by sim/scripts/newton_usb_export_npz.py --all; the runner: skills/rl_usb_insertion.py).

    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load [--dry-run]
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load --target taught
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load --offset-mm 4 0 0
    python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant P1 --hand-load --trials 5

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
  --in-hand M      assembly.rl_usb.in_hand: frozen (the estimate before the insertion, held) or tracked (the online
                   in-hand 6D, the last in_hand_window_s) -- the cable policies only
  --target T       pose6d (the 6D socket estimate, as usb_assembly) or taught (the frames file's usb_connector:
                   record it with the plug hand-guided home -- rung R0/R1, zero socket error)
  --offset-mm X Y Z / --offset-deg R P Y   the socket the policy believes in, moved in its own axes (x across the
                   plug's width, y across its thickness, z out of the receptacle): the injected error of rung R3
  --max-s S        end the run after S seconds (default: the variant's training episode)
  --wrench-torque zero   the torque inputs of the observation zeroed (D1, D2: when the bench's torque noise swamps them)

Never with --reaim: the 20 deg grasp leaves the re-aim's back-out no joint margin (usb_assembly.yaml's IK table).
"""

import argparse
import sys

from . import bnc_assembly, usb_assembly
from ._runner import run_app

CABLE = ('A4', 'B4', 'C2', 'D1', 'D2')
PLUG = ('P1', 'P2')
SIM_GRASP = tuple(f'pickup.cable_grasp.{k}={v:g}' for k, v in usb_assembly.SIM_CABLE_GRASP.items())


def with_defaults(argv):
    """The wrapper's own flags turned into `--set`s, in FRONT of the rest (so the operator's own --set wins)."""
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument('--variant', choices=('V0',) + CABLE + PLUG, default=None)
    p.add_argument('--wrench-torque', choices=('keep', 'zero'), default=None)
    p.add_argument('--in-hand', choices=('frozen', 'tracked'), default=None)
    p.add_argument('--target', choices=('pose6d', 'taught'), default=None)
    p.add_argument('--offset-mm', type=float, nargs=3, default=None)
    p.add_argument('--offset-deg', type=float, nargs=3, default=None)
    p.add_argument('--max-s', type=float, default=None)
    a, rest = p.parse_known_args(argv)
    if '--reaim' in rest or any(x.startswith('--reaim=') for x in rest):
        sys.exit('usb_assembly_rl: no --reaim -- the 20 deg grasp leaves its back-out no joint margin.')
    sets = ['assembly.insertion_mode=rl', 'assembly.engage.reaim.enabled=false']
    if a.variant is None:
        sys.exit('usb_assembly_rl: --variant is required (%s)' % ', '.join(('V0',) + CABLE + PLUG))
    if a.variant == 'V0':
        sets += ['assembly.rl_usb.policy=policies/usb_D2.npz', 'assembly.rl_usb.zero_action=true']
    else:
        sets.append(f'assembly.rl_usb.policy=policies/usb_{a.variant}.npz')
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
