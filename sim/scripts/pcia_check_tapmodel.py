"""Check active tapping's measurement model (pcia.active: the CAD top-surface heightmap's predicted touch height) on
recorded tap contacts AT THE TRUE POSE: measured plug height minus predicted, by where the tip was. On 2026-12-16
(4000 rows of tap_s4_b0, 1.5-6 N): median +0.02 mm, IQR +-0.25 mm (face +-0.18, panel +-0.4, opening +-0.35), 93%
within 1 mm -> the filter's likelihood is a Gaussian (sigma 0.35 mm) mixed with a 5% uniform outlier term.
CPU is enough (`--device cpu`).

    ./run_usb.sh python scripts/pcia_check_tapmodel.py [--sweep logs/pcia/usb_sweeps/tap_s4_b0.npz] [--device cpu]
"""

import argparse

import numpy as np
import torch

from cable_assembly_sim.pcia.active import HeightMap, TapFilter
from cable_assembly_sim.pcia.clearance import so3_exp


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sweep", default="logs/pcia/usb_sweeps/tap_s4_b0.npz", help="a sweep with the `tapping` column")
    ap.add_argument("--rows", type=int, default=4000)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    dev = a.device
    if dev.startswith("cuda"):
        torch.zeros(1, device=dev)  # CUDA before large host arrays (see pcia.clearance.Clearance)
    z = np.load(a.sweep)
    c = {k: i for i, k in enumerate(z["cols"])}
    X = z["rows"]
    F = np.linalg.norm(X[:, c["wx"]:c["wx"] + 3], axis=1)
    sel = (X[:, c["tapping"]] > 0.5) & (F > 1.5) & (F < 6)
    idx = np.random.default_rng(0).choice(np.flatnonzero(sel), min(a.rows, int(sel.sum())), replace=False)
    R = X[idx]
    key = R[:, c["world"]].astype(int) * 100000 + R[:, c["ep"]].astype(int)
    lut = {k: i for i, k in enumerate(z["ep_world"].astype(int) * 100000 + z["ep_ep"].astype(int))}
    D = z["ep_D"][[lut[k] for k in key]]
    hm = HeightMap(dev)
    tf = TapFilter(hm, len(idx), K=1)
    ids = torch.arange(len(idx), device=dev)
    tf.reset(ids, so3_exp(torch.deg2rad(torch.tensor(D[:, 3:], device=dev))), torch.tensor(D[:, :3], device=dev))
    m = torch.tensor(R[:, c["meas_x"]:c["meas_x"] + 6], device=dev)
    Rm = so3_exp(torch.deg2rad(m[:, 3:]))
    zp = torch.cat([tf.predict(ids[s:s + 256], m[s:s + 256, None, :2], Rm[s:s + 256])[:, 0, 0] for s in range(0, len(idx), 256)])
    res = (m[:, 2] - zp).cpu().numpy()
    tipz = R[:, c["z"]] - 4.837
    r_ = np.hypot(R[:, c["x"]], R[:, c["y"]])
    for nm, s in (("all", np.ones(len(res), bool)), ("face / plate (tip z > 5.5)", tipz > 5.5),
                  ("panel (4.5 < tip z < 5.3, r > 11)", (tipz > 4.5) & (tipz < 5.3) & (r_ > 11)),
                  ("in the opening (tip z < 5)", tipz < 5.0)):
        r = res[s]
        print(f"{nm:34s} n {s.sum():5d} median {np.median(r):+.3f} mm, IQR {np.percentile(r, 25):+.3f}..{np.percentile(r, 75):+.3f}, "
              f"|r| < 0.35: {(np.abs(r) < 0.35).mean():.2f}, < 1: {(np.abs(r) < 1).mean():.2f}")


if __name__ == "__main__":
    main()
