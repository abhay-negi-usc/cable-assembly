"""Simple online rules for a recovery controller (workstream "modes", task 4), checked on the per-row robot features of
scripts/pcia_usb_modes_robot.py --save_rows (rows.npz): what a controller could run without a learned classifier.

Rules, each against the geometric truth of the row (region from the true pose; modes from pcia_usb_modes.py):
  in-the-shell vs on-the-face:  the measured tip has dropped more than h mm below its height at the episode's first
                                detected contact (history; no socket estimate), or the registered estimate puts the
                                tip below z mm, or either;
  seated:                       the tip has dropped more than s mm since first contact, or is below z_s in the
                                registered estimate;
  which wall (in the shell):    the sign of the lateral force on the plug (plug frame, 5-step mean) along x / y,
                                against the wall mode's;
  which edge (on the face):     the sign of the torque about plug x / y (5-step mean), against the face mode's.

    ./run_usb.sh python scripts/pcia_usb_modes_rules.py --rows logs/pcia/modes_robot_all/rows.npz
"""

import argparse
import json
import os

import numpy as np


def bal(pred, y):
    return float(0.5 * ((pred[y == 1] == 1).mean() + (pred[y == 0] == 0).mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rows", default="logs/pcia/modes_robot_all/rows.npz")
    ap.add_argument("--modes_json", default=None, help="modes.json of the clustering (default: from rows' dir name)")
    a = ap.parse_args()
    z = np.load(a.rows)
    reg, lab = z["region"], z["labels"]
    y_shell = (reg <= 1).astype(int)  # seated or in the opening
    dz = z["dz_first"].astype(np.float64)
    zr = z["rel_reg"][:, 2].astype(np.float64)
    out = dict(rows=a.rows, n=int(len(reg)), detected_contact=float(np.isfinite(dz).mean()))
    print(f"{len(reg)} rows; region shares {np.round(np.bincount(reg, minlength=4) / len(reg), 3).tolist()}; "
          f"first contact detected for {np.isfinite(dz).mean():.3f}")

    r = {}
    for h in (0.3, 0.5, 0.7, 1.0, 1.5):
        p = (np.nan_to_num(dz, nan=0.0) < -h).astype(int)
        r[f"hist_drop>{h}"] = dict(acc=float((p == y_shell).mean()), bal_acc=bal(p, y_shell),
                                   recall_shell=float(p[y_shell == 1].mean()), recall_face=float(1 - p[y_shell == 0].mean()))
    for zt in (4.0, 4.5, 5.0, 5.5):
        p = (zr < zt).astype(int)
        r[f"reg_tip_z<{zt}"] = dict(acc=float((p == y_shell).mean()), bal_acc=bal(p, y_shell),
                                    recall_shell=float(p[y_shell == 1].mean()), recall_face=float(1 - p[y_shell == 0].mean()))
    for h, zt in ((0.5, 4.0), (0.7, 4.0), (0.5, 4.5)):
        p = ((np.nan_to_num(dz, nan=0.0) < -h) | (zr < zt)).astype(int)
        r[f"hist>{h}_or_reg<{zt}"] = dict(acc=float((p == y_shell).mean()), bal_acc=bal(p, y_shell),
                                          recall_shell=float(p[y_shell == 1].mean()),
                                          recall_face=float(1 - p[y_shell == 0].mean()))
    out["shell_vs_face"] = r
    print("in the shell (seated / in the opening) vs on the face / panel:")
    for k, v in r.items():
        print(f"  {k:24s} acc {v['acc']:.3f} bal {v['bal_acc']:.3f} (shell recall {v['recall_shell']:.3f}, face "
              f"recall {v['recall_face']:.3f})")

    y_seat = (reg == 0).astype(int)
    s = {}
    for d in (6.0, 8.0, 9.0, 10.0):
        p = (np.nan_to_num(dz, nan=0.0) < -d).astype(int)
        s[f"hist_drop>{d}"] = dict(acc=float((p == y_seat).mean()), bal_acc=bal(p, y_seat))
    for zt in (-2.0, -3.0, -4.0):
        p = (zr < zt).astype(int)
        s[f"reg_tip_z<{zt}"] = dict(acc=float((p == y_seat).mean()), bal_acc=bal(p, y_seat))
    out["seated"] = s
    print("seated:")
    for k, v in s.items():
        print(f"  {k:24s} acc {v['acc']:.3f} bal {v['bal_acc']:.3f}")

    # Directions: per mode, its mean lateral force (plug frame) and torque, from the true contact wrench; does the
    # robot's 5-step mean have the same sign?
    W, Wr = z["wrench"].astype(np.float64), z["plug_rob_win"].astype(np.float64)
    k = lab.max() + 1
    dirs = []
    for m in range(k):
        sm = lab == m
        fm = W[sm, :3] / np.linalg.norm(W[sm, :3], axis=1, keepdims=True)
        tm = W[sm, 3:] / np.maximum(np.linalg.norm(W[sm, 3:], axis=1, keepdims=True), 1e-12)
        f_mean, t_mean = fm.mean(0), tm.mean(0)
        ax_f = int(np.argmax(np.abs(f_mean[:2])))
        ax_t = int(np.argmax(np.abs(t_mean[:2])))
        sf, st = np.sign(f_mean[ax_f]), np.sign(t_mean[ax_t])
        e = dict(mode=f"c{m}", share=float(sm.mean()), shell_share=float(y_shell[sm].mean()),
                 lateral_force=float(f_mean[ax_f]), lateral_axis="xy"[ax_f],
                 robot_force_sign_ok=float((np.sign(Wr[sm, ax_f]) == sf).mean()),
                 true_force_sign_ok=float((np.sign(W[sm, ax_f]) == sf).mean()),
                 torque=float(t_mean[ax_t]), torque_axis="xy"[ax_t],
                 robot_torque_sign_ok=float((np.sign(Wr[sm, 3 + ax_t]) == st).mean()),
                 true_torque_sign_ok=float((np.sign(W[sm, 3 + ax_t]) == st).mean()))
        dirs.append(e)
        print(f"  c{m}: share {e['share']:.3f}, shell {e['shell_share']:.2f}; lateral force {e['lateral_force']:+.2f} "
              f"along plug {e['lateral_axis']}: sign right robot {e['robot_force_sign_ok']:.2f} (true "
              f"{e['true_force_sign_ok']:.2f}); torque {e['torque']:+.2f} about plug {e['torque_axis']}: robot "
              f"{e['robot_torque_sign_ok']:.2f} (true {e['true_torque_sign_ok']:.2f})")
    out["directions"] = dirs
    json.dump(out, open(os.path.join(os.path.dirname(a.rows), "rules.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
