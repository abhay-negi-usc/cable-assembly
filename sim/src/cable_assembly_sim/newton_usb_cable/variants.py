"""The USB-A policy variants tested on the bench (docs/RL_test_campaign.md), and the env each was trained in.

The checkpoints came over as bare rsl_rl files (sim/checkpoints/usb/policy_<V>.pt: weights, iteration; no
config.json). Each one's env is rebuilt here from the branch's history: the env's defaults at the commit its run
was trained on, plus the training flags the reports give. `scripts/newton_usb_variants.py --check` builds every env
and compares its actor and critic input widths with the checkpoint's -- the widths change with the options that
matter (history, last action, wrench, slip), so a wrong reconstruction shows there.

    run (handoff table)                         commit of its env       what it changed
    A4  usb_cable_newton/2026-11-14_19-59-34    b4525be                 5 N cap, 1-3 N latch, 10 links, 8 frames + last action
    B4  usb_cable_newton/2026-11-15_13-15-29    1db3578                 + the peck search in the controller
    C2  usb_cable_newton/2026-11-16_06-49-26    278cd2a                 + in-gripper slip (--slip 1), 0.03 N m torque cap
    D1  usb_cable_newton/2026-11-16_11-43-42    ca38d2c                 + the measured wrench in the observation
    D2  usb_cable_newton/2026-11-17_15-03-14    ca38d2c                 + 40 s episodes (--episode_s 40)
    P1  usb_newton/2026-11-12_23-44-45          2e600b3                 the plug held by its overmold (stage 1e)
    P2  usb_newton/2026-11-13_13-57-02          2e600b3                 + slip (stage 2)

Every cable variant ran before 48a41fc widened pos_bounds to +-30 mm (for tapping) and added tap_localize, so both
take their earlier values here.
"""

from __future__ import annotations

import dataclasses
import os

OLD_BOUNDS = ((-0.016, -0.016, -0.020), (0.016, 0.016, 0.045))

# What every cable variant shares (A4's env: commit b4525be), and what later variants add.
_CABLE = dict(obs_mode="poses", history=8, obs_action=True, obs_wrench=False, max_force=5.0, max_torque=1.0,
              search=False, tap_localize=False, slip=False, pos_bounds=OLD_BOUNDS, episode_s=25.0,
              wrench_noise=(0.5, 0.02), wrench_bias=(1.0, 0.03))
_B4 = dict(_CABLE, search=True)
_C2 = dict(_B4, slip=True, max_torque=0.03)
_D1 = dict(_C2, obs_wrench=True, wrench_noise=(0.3, 0.005), wrench_bias=(0.3, 0.005))
_D2 = dict(_D1, episode_s=40.0)

VARIANTS = {
    "A4": dict(env="usb_cable", run="usb_cable_newton/2026-11-14_19-59-34", cfg=_CABLE,
               note="zero pose error only; no peck search"),
    "B4": dict(env="usb_cable", run="usb_cable_newton/2026-11-15_13-15-29", cfg=_B4, note="45% at full error"),
    "C2": dict(env="usb_cable", run="usb_cable_newton/2026-11-16_06-49-26", cfg=_C2, note="~31% at full error"),
    "D1": dict(env="usb_cable", run="usb_cable_newton/2026-11-16_11-43-42", cfg=_D1, note="43-48% (25 s)"),
    "D2": dict(env="usb_cable", run="usb_cable_newton/2026-11-17_15-03-14", cfg=_D2, note="57% (40 s)"),
    "P1": dict(env="usb", run="usb_newton/2026-11-12_23-44-45", cfg=dict(slip=False),
               note="96%; the plug held by its overmold"),
    "P2": dict(env="usb", run="usb_newton/2026-11-13_13-57-02", cfg=dict(slip=True),
               note="~73% (in progress); overmold grasp + slip"),
}

CHECKPOINT_DIR = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..",
                                               "checkpoints", "usb"))


def env_classes(kind: str):
    """(cfg class, env class) of 'usb' (the plug held) or 'usb_cable' (the cable held)."""
    if kind == "usb_cable":
        from .env import CableEnvCfg, UsbCableEnv
        return CableEnvCfg, UsbCableEnv
    from cable_assembly_sim.newton_usb.env import EnvCfg, UsbNewtonEnv
    return EnvCfg, UsbNewtonEnv


def make_cfg(name: str, **over):
    """The variant's env config (curriculum off, noise scale 1), with `over` on top."""
    v = VARIANTS[name]
    cfg_cls, _ = env_classes(v["env"])
    return cfg_cls(**{**v["cfg"], "curriculum": "off", "noise_scale": 1.0, **over})


def config_json(name: str) -> dict:
    """What newton_usb_train.py writes as config.json, as far as the evaluation scripts read it."""
    return {"env": dataclasses.asdict(make_cfg(name)), "args": {"rnn": "gru", "env": VARIANTS[name]["env"],
                                                               "variant": name, "run": VARIANTS[name]["run"]},
            "variant": name, "reconstructed": True}
