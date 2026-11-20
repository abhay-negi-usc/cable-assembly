"""Export a USB-A policy (newton_usb or newton_usb_cable) for the robot: its actor's weights, observation normaliser
and every constant of the env it was trained in, as ONE .npz the app runs in numpy
(cable_assembly/skills/rl_usb_insertion.py, through rl_insertion.Policy -- no torch or rsl_rl on the robot PC).

    ./run_usb.sh python scripts/newton_usb_export_npz.py --checkpoint checkpoints/usb/D2/model_1400.pt \
        --out ../configs/policies/usb_D2.npz
    ./run_usb.sh python scripts/newton_usb_export_npz.py --all        # every installed variant -> configs/policies/usb_<V>.npz

The env comes from the config.json beside the checkpoint (a training run's, or newton_usb_variants.py install's
reconstruction). The spec carries it whole plus the geometry the robot side needs to map frames:

    kind          'usb' (the plug held by its overmold) or 'usb_cable' (the cable held)
    grasp_z       usb: the arm spring's centre (the fingertip point) up the plug frame's z [m]
    hand_in_plug  usb_cable: the hand frame F (the fingertip point on the cable axis, y the jaws' closing axis, z the
                  fingers) in the sim plug frame, nominal (newton_usb_cable/model.py nominal_hand), 4x4
    cad_seat_z, plug_dy   the sim plug frame in the cord's CAD frame (build_usb.py: SEAT_Z, PLUG_DY)
    tip_depth, face_z     heights in the sim socket frame (newton_usb/model.py)

Checked before it is written: the numpy actor against torch's GRU + MLP on the same weights, over a random
observation sequence (the GRU state carried), to 1e-4.
"""

import argparse
import glob
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", ".."))  # the app (cable_assembly), for the check

CAD_SEAT_Z = 0.46920 - 0.004837  # build_usb.py SEAT_Z = SHELL_Z[1] + POCKET_FLOOR_Z [m]
PLUG_DY_M = 0.000456  # build_usb.py PLUG_DY [m]


def export(ckpt, out, variant=None):
    run_dir = os.path.dirname(os.path.abspath(ckpt))
    conf = json.load(open(os.path.join(run_dir, "config.json")))
    args = conf.get("args", {})
    kind = args.get("env", "usb_cable" if "grasp_control" in conf["env"] else "usb")
    if args.get("rnn", "gru") != "gru":
        sys.exit(f"only a GRU actor is exported (this run's: {args.get('rnn')})")
    from cable_assembly_sim.newton_usb.model import FACE_Z, GRASP_Z, PLUG_DY, TIP_DEPTH

    assert abs(PLUG_DY - PLUG_DY_M) < 1e-9, (PLUG_DY, PLUG_DY_M)
    ck = torch.load(ckpt, map_location="cpu", weights_only=True)
    sd = ck["actor_state_dict"]
    if any(k.startswith("rnn.") and "_l1" in k for k in sd):
        sys.exit("only a 1-layer GRU actor is exported")
    mlp = sorted({int(k.split(".")[1]) for k in sd if k.startswith("mlp.") and k.endswith(".weight")})
    spec = {"kind": kind, "variant": variant or conf.get("variant") or args.get("variant"),
            "checkpoint": os.path.abspath(ckpt), "iteration": int(ck["iter"]), "reconstructed": bool(conf.get("reconstructed")),
            "env": conf["env"], "args": args, "obs_group": "policy", "obs_eps": 0.01,
            "mlp": [list(sd[f"mlp.{i}.weight"].shape) for i in mlp],
            "cad_seat_z": CAD_SEAT_Z, "plug_dy": PLUG_DY, "tip_depth": TIP_DEPTH, "face_z": FACE_Z}
    if kind == "usb_cable":
        from dataclasses import fields

        from cable_assembly_sim.newton_usb_cable.model import CableModelCfg, nominal_hand

        m = conf["env"]["model"]
        mc = CableModelCfg(**{f.name: m[f.name] for f in fields(CableModelCfg) if f.name in m and not isinstance(m[f.name], (dict, list))})
        R_PF, p_PF = nominal_hand(mc)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_PF, p_PF
        spec["hand_in_plug"] = T.tolist()
        spec["grasp_z"] = float(mc.grasp_z)
    else:
        spec["grasp_z"] = float(GRASP_Z)
    arrays = {"obs_mean": sd["obs_normalizer._mean"][0].numpy(), "obs_std": sd["obs_normalizer._std"][0].numpy(),
              "gru_w_ih": sd["rnn.rnn.weight_ih_l0"].numpy(), "gru_w_hh": sd["rnn.rnn.weight_hh_l0"].numpy(),
              "gru_b_ih": sd["rnn.rnn.bias_ih_l0"].numpy(), "gru_b_hh": sd["rnn.rnn.bias_hh_l0"].numpy()}
    for j, i in enumerate(mlp):
        arrays[f"mlp_w{j}"] = sd[f"mlp.{i}.weight"].numpy()
        arrays[f"mlp_b{j}"] = sd[f"mlp.{i}.bias"].numpy()
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    np.savez(out, spec=json.dumps(spec), **arrays)

    # THE CHECK: torch's GRU + MLP on the same weights against the numpy actor, 200 steps.
    from cable_assembly.skills.rl_insertion import Policy

    pol = Policy(out)
    D, H = arrays["obs_mean"].shape[0], arrays["gru_w_hh"].shape[1]
    gru = torch.nn.GRU(D, H)
    gru.load_state_dict({k[len("rnn.rnn."):]: v for k, v in sd.items() if k.startswith("rnn.rnn.")})
    layers = []
    for j, i in enumerate(mlp):
        lin = torch.nn.Linear(*reversed(sd[f"mlp.{i}.weight"].shape))
        lin.load_state_dict({"weight": sd[f"mlp.{i}.weight"], "bias": sd[f"mlp.{i}.bias"]})
        layers += [lin] + ([torch.nn.ELU()] if j < len(mlp) - 1 else [])
    head = torch.nn.Sequential(*layers)
    rng = np.random.default_rng(0)
    h = torch.zeros(1, 1, H)
    worst = 0.0
    with torch.no_grad():
        for _ in range(200):
            o = arrays["obs_mean"] + arrays["obs_std"] * rng.standard_normal(D).astype(np.float32)
            x = (torch.from_numpy(o) - sd["obs_normalizer._mean"][0]) / (sd["obs_normalizer._std"][0] + 0.01)
            y, h = gru(x.view(1, 1, D), h)
            ref = head(y.view(H)).numpy()
            worst = max(worst, float(np.max(np.abs(pol(o) - ref))))
    if worst > 1e-4:
        os.remove(out)
        sys.exit(f"numpy actor disagrees with torch by {worst:.2e} -- not written")
    print(f"{out}: {spec['variant'] or ''} {kind}, iteration {spec['iteration']}, obs {D}, GRU {H}, mlp {spec['mlp']}; "
          f"numpy = torch to {worst:.1e}")


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint")
    p.add_argument("--out")
    p.add_argument("--all", action="store_true", help="every installed variant (checkpoints/usb/<V>/model_*.pt)")
    a = p.parse_args()
    if a.all:
        from cable_assembly_sim.newton_usb_cable.variants import CHECKPOINT_DIR, VARIANTS

        for v in VARIANTS:
            got = sorted(glob.glob(os.path.join(CHECKPOINT_DIR, v, "model_*.pt")))
            if not got:
                print(f"{v}: not installed (scripts/newton_usb_variants.py install)")
                continue
            export(got[-1], os.path.join(HERE, "..", "..", "configs", "policies", f"usb_{v}.npz"), v)
        return
    if not (a.checkpoint and a.out):
        p.error("--checkpoint and --out, or --all")
    export(a.checkpoint, a.out)


if __name__ == "__main__":
    main()
