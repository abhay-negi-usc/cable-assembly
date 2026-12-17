"""Mode x region contingency of pcia_usb_modes.py runs (workstream "modes", task 1): do the modes separate the seated,
in-the-opening, face and panel contacts? Per run: k, stability, NMI(modes, region), and per region the share of its
rows that sit in modes dominated by another region (e.g. seated rows inside face modes: the wrench-only descriptor's
known merge), plus each mode's region mix.

    ./run_usb.sh python scripts/pcia_usb_modes_regions.py logs/pcia/modes_b0 logs/pcia/modes_b0_pw02 ...
"""

import json
import os
import sys

import numpy as np
from sklearn.metrics import normalized_mutual_info_score as nmi

REGIONS = ["seated", "in_opening", "face", "panel"]


def main(dirs):
    out = {}
    for d in dirs:
        z = np.load(os.path.join(d, "modes.npz"))
        info = json.load(open(os.path.join(d, "modes.json")))
        lab, reg = z["labels"], z["region"]
        k = lab.max() + 1
        C = np.zeros((k, 4))
        np.add.at(C, (lab, reg), 1)
        dom = C.argmax(1)
        r = dict(k=info["k"], k_runs=info["k_runs"], stability=np.round(info["stability_ari"], 3).tolist(),
                 pose_weight=info.get("pose_weight", 0.0), nmi_region=round(float(nmi(reg, lab)), 3),
                 face_modes=int((dom == 2).sum()))
        for g in range(4):
            s = reg == g
            r[f"{REGIONS[g]}_in_own_modes"] = round(float((dom[lab[s]] == g).mean()), 3)
            r[f"{REGIONS[g]}_in_face_modes"] = round(float((dom[lab[s]] == 2).mean()), 3)
        r["modes"] = [dict(mode=f"c{m}", share=round(float(C[m].sum() / len(lab)), 3),
                           mix={REGIONS[g]: round(float(C[m, g] / C[m].sum()), 3) for g in range(4)}) for m in range(k)]
        out[d] = r
        print(f"{d}: k {r['k']} (runs {r['k_runs']}), stab {r['stability']}, w {r['pose_weight']}, NMI region "
              f"{r['nmi_region']}, face modes {r['face_modes']}")
        print("   own-region modes: " + ", ".join(f"{g} {r[f'{g}_in_own_modes']:.2f}" for g in REGIONS)
              + " | in face modes: " + ", ".join(f"{g} {r[f'{g}_in_face_modes']:.2f}" for g in REGIONS))
    return out


if __name__ == "__main__":
    res = main(sys.argv[1:])
    if os.environ.get("OUT"):
        json.dump(res, open(os.environ["OUT"], "w"), indent=1)
