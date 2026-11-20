"""Install and check the USB-A policy variants (cable_assembly_sim/newton_usb_cable/variants.py).

    ./run_usb.sh python scripts/newton_usb_variants.py install     # checkpoints/usb/policy_<V>.pt -> <V>/model_<it>.pt + config.json
    ./run_usb.sh python scripts/newton_usb_variants.py check       # each env built: input widths against the checkpoint's

INSTALL puts each bare checkpoint in a run directory of its own, beside a config.json rebuilt from the variant
registry, so the evaluation scripts (newton_usb_cable_failures.py, newton_usb_eval.py, newton_usb_failures.py) and
the export (newton_usb_export_npz.py) read it as they read a training run's. The checkpoints are gitignored
(sim/.gitignore: checkpoints/).

CHECK builds every variant's env (2 worlds) and compares the widths of its actor and critic observations with the
normalisers in the checkpoint, then loads the checkpoint into rsl_rl's runner for that env. The torch.load here is
weights_only (the files came in by hand).
"""

import argparse
import glob
import json
import os
import shutil
import sys

from cable_assembly_sim.newton_usb_cable.variants import CHECKPOINT_DIR, VARIANTS, config_json, env_classes, make_cfg  # first

import torch


def find(name, root):
    """The variant's checkpoint: <root>/<V>/model_*.pt (installed), else <root>/policy_<V>.pt."""
    got = sorted(glob.glob(os.path.join(root, name, "model_*.pt")))
    if got:
        return got[-1]
    p = os.path.join(root, f"policy_{name}.pt")
    return p if os.path.isfile(p) else None


def install(a):
    for name in a.variants:
        src = os.path.join(a.src, f"policy_{name}.pt")
        if not os.path.isfile(src):
            print(f"{name}: no {src} -- skipped")
            continue
        it = int(torch.load(src, map_location="cpu", weights_only=True)["iter"])
        d = os.path.join(a.root, name)
        os.makedirs(d, exist_ok=True)
        dst = os.path.join(d, f"model_{it}.pt")
        shutil.copy2(src, dst)
        with open(os.path.join(d, "config.json"), "w") as f:
            json.dump(config_json(name), f, indent=1)
        print(f"{name}: {dst} (iteration {it}) + config.json  [{VARIANTS[name]['run']}]")


def check(a):
    import argparse as ap

    from rsl_rl.runners import OnPolicyRunner

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from newton_usb_train import train_cfg

    bad = 0
    for name in a.variants:
        ck = find(name, a.root)
        if ck is None:
            print(f"{name}: no checkpoint under {a.root}")
            bad += 1
            continue
        sd = torch.load(ck, map_location="cpu", weights_only=True)
        n_act = int(sd["actor_state_dict"]["obs_normalizer._mean"].shape[-1])
        n_cri = int(sd["critic_state_dict"]["obs_normalizer._mean"].shape[-1])
        _, env_cls = env_classes(VARIANTS[name]["env"])
        env = env_cls(make_cfg(name, num_envs=2))
        obs = env.get_observations()
        e_act, e_cri = int(obs["policy"].shape[-1]), int(obs["critic"].shape[-1])
        ok = (e_act, e_cri) == (n_act, n_cri)
        msg = ""
        if ok:
            try:
                runner = OnPolicyRunner(env, train_cfg(ap.Namespace(seed=0, max_iters=1, save_interval=1, rnn="gru")),
                                        log_dir=None, device=str(env.device))
                runner.load(ck)
                msg = "; loads into the runner"
            except Exception as exc:  # noqa: BLE001
                ok, msg = False, f"; runner.load FAILED: {exc}"
        bad += not ok
        print(f"{name}: actor {e_act} (checkpoint {n_act}), critic {e_cri} (checkpoint {n_cri}) -> "
              f"{'OK' if ok else 'MISMATCH'}{msg}", flush=True)
        del env
        torch.cuda.empty_cache()
    sys.exit(1 if bad else 0)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("cmd", choices=["install", "check"])
    p.add_argument("--variants", nargs="+", default=list(VARIANTS))
    p.add_argument("--src", default=CHECKPOINT_DIR, help="where policy_<V>.pt are (install)")
    p.add_argument("--root", default=CHECKPOINT_DIR, help="where <V>/model_<it>.pt go")
    a = p.parse_args()
    {"install": install, "check": check}[a.cmd](a)


if __name__ == "__main__":
    main()
