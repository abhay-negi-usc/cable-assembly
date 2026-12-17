# Contact modes: pose weighting, stability, the robot's view (workstream "modes")

Owner: agent "modes". Owns `scripts/pcia_usb_modes.py`, `scripts/pcia_usb_mode_class.py` (flags only; defaults
reproduce `logs/pcia/modes_b0/`, `logs/pcia/modes_all/`), new `scripts/pcia_usb_modes_stability.py`,
`scripts/pcia_usb_modes_robot.py`. Outputs: `sim/logs/pcia/modes_*/` (new directories only). CPU-only, except the
nominal/adverse test (`pcia_usb_mode_class.py`, clearance field on the GPU, through `scripts/gpu_slot.sh`).
Started 2026-12-16. Background: `pcia_usb_report.md` section 2.

## Status / next steps (kept current)

- [x] Task 1: pose-weighted clustering (w = 0.2, 0.4; scripted sweep and pooled): separates seated from face, but
      merges the face's edge modes; see the log.
- [x] Task 2: stability of the pooled clustering: the continuum; min_samples 30 gives a stable 5 (face + 4 walls),
      `logs/pcia/modes_all_ms30/`. Not done: rows 75k / 300k (needs the 3 GB reload).
- [x] Task 3: the robot's view: transport is right, env-level noise kills the torque; face vs shell online ~0.95 from
      pose + history (+ wrench). Last run: `logs/pcia/modes_robot_all_ms30/` (against the stable 5).
- [x] Task 4: controller-facing summary: section "Controller-facing mode summary" at the end.
- Not run (stopped by request, RAM/CPU): the geometric nominal/adverse test on `modes_all_ms30` (CPU too slow, GPU
  queue busy). Not needed: the stable 5 are exact unions of the GPU-tested 9 (see the log); to run it anyway:
  `scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_mode_class.py --modes logs/pcia/modes_all_ms30` (outside
  the sandbox), or `--device cpu` (> 30 min).

Scripts added / changed (all CPU):
- `scripts/pcia_usb_modes.py`: new flags `--mcs_frac`, `--min_samples`, `--method`, `--runs`, `--no_hand` (defaults
  reproduce the old runs exactly: they call `pcia.modes.cluster`).
- `scripts/pcia_usb_mode_class.py`: new `--graph_only` (CPU: mode graph and P(seated | visited) -> mode_graph.json),
  `--device` (default cuda:0).
- `scripts/pcia_usb_modes_regions.py` (mode x region contingency), `scripts/pcia_usb_modes_stability.py` (stability
  grid on saved descriptors; `--save` re-clusters into a new modes dir; `--within m` second level; `--sweeps --rows`),
  `scripts/pcia_usb_modes_robot.py` (the robot's view), `scripts/pcia_usb_modes_rules.py` (simple online rules).

## Log of what was run

### 2026-12-16: task 1, pose-weighted clustering (`--pose_weight`, the paper's option)

Command: `logs/pcia/modes_pw/run_pw.sh` (sequential; logs `logs/pcia/modes_pw/*.log`):
`./run_usb.sh python scripts/pcia_usb_modes.py --sweeps logs/pcia/usb_sweeps --glob "scripted_s0_b0.npz" --pose_weight W --out logs/pcia/modes_b0_pwWW`
and the same with `--glob "*_b0.npz"` -> `logs/pcia/modes_all_pwWW`, W = 0.2, 0.4 (~2 min each, ~3 GB RAM pooled).
Region contingency: `./run_usb.sh python scripts/pcia_usb_modes_regions.py <dirs>` (new script).

| Run | k (runs) | Stability ARI | NMI(modes, region) | Seated rows in face modes | In-opening rows in face modes |
|---|---|---|---|---|---|
| b0, w 0 (`modes_b0`) | 7 (7, 9, 9) | 0.85-0.89 | 0.26 | 69% | 23% |
| b0, w 0.2 | 7 (7, 8, 8) | 0.91-0.97 | 0.51 | 17% | 24% |
| b0, w 0.4 | 2 (2, 2, 2) | 0.99-1.00 | 0.65 | 0% | 23% |
| pooled, w 0 (`modes_all`) | 9 (9, 5, 6) | 0.09-0.99 | 0.12 | 79% | 55% |
| pooled, w 0.2 | 2 (2, 7, 8) | 0.84-0.96 | 0.46 | 0% | 54% |
| pooled, w 0.4 | 2 (2, 2, 2) | 0.99-1.00 | - | 0% | - |

- b0 w 0.2: one face mode (85%, 94% face rows) plus six in-the-shell modes, one of them seated (c4: 98.5% seated,
  2.2% share, |F| 5.0 N, tilt 0.9 deg); the others are wall contacts (lateral force +-x, +-y; torque about plug x / y).
- w 0.4 (both) and pooled w 0.2 (run 0): face (+ panel) vs in the shell (seated + in the opening), the same split
  in every run.
- **Pose weighting does pull the seated rows out of the face modes (69-79% -> 0-17%) and stabilises the result, but
  it does so by merging the face's edge modes (long edge +-, short edge +-, flat) into one face mode**: standardised,
  the pose separates face from shell much more than the wrench separates the face's sub-modes. The panel never
  separates from the face (same unit wrench, similar tilt; only 0.7-3% of rows). "In the opening" rows partly stay
  with the face (23-55%: the tip at the lip, just below the shell top, bears like a face contact).

Nominal/adverse of the pose-weighted modes, CPU only (no GPU test needed): the pose-weighted modes are unions of the
wrench-only ones (same rows: `idx` identical). b0 w 0.2: its face mode c0 = wrench-only c0 + c1 (51% / 49%), both
adverse in `modes_b0/mode_class.json` (blocked 45-48%); its seated mode c4 = rows taken out of wrench-only c0/c1 (41% /
59%); its wall modes come from the wrench-only nominal modes c2-c6. Mode graph (`pcia_usb_mode_class.py --modes
logs/pcia/modes_b0_pw02 --graph_only`, new CPU flag -> `mode_graph.json`): P(seated | visited) face 0.18, seated mode
0.93, wall modes 0.55-0.66.

### 2026-12-16: task 3, the robot's view (`scripts/pcia_usb_modes_robot.py`, new)

Physics check first (scratch probe, scripted_s0_b0, contact rows): the hand's spring wrench, moved to the plug with
the TRUE in-hand plug pose (f_P = -R_hm^T f_H, tau_P = -R_hm^T (tau_H - p_hm x f_H)), equals the contact wrench:
force cos 1.000 (median; p10 0.998), torque cos 0.999 (p10 0.95), |F| ratio 0.98. Free-space hand wrench ~0 (-0.05 N
z): no gravity tare needed. The plug origin sits ~88 mm from the hand point (hand frame (29.8, 0, 82.5) mm), so 0.3 N
of force noise becomes ~0.03-0.04 N m of torque noise at the plug, against a median contact torque of 0.020 N m.

Command: `OMP_NUM_THREADS=8 ./run_usb.sh python scripts/pcia_usb_modes_robot.py --modes logs/pcia/modes_b0 --out logs/pcia/modes_robot_b0`
(4 min, ~1 GB). Outputs `robot.json`, `robot_classify.png`, `run.log`.

Per-row agreement with the contact wrench (scripted sweep, 150k clustered rows):

| Wrench | Force angle (median) | Torque cos median / p10 | Torque error median |
|---|---|---|---|
| plug frame, true in-hand pose, no noise | 0.3 deg | 0.999 / 0.95 | 0.0017 N m |
| plug frame, camera's in-hand pose (bias D ~2 mm, 1.5 deg), no noise | 1.8 deg | 0.92 / 0.42 | 0.0099 N m |
| the robot's: + env sensor noise and bias | 6.3 deg | 0.60 / -0.72 | 0.039 N m |
| the robot's, 5-step mean (0.25 s) | 6.1 deg | 0.63 / -0.71 | 0.027 N m |

Clustering with the paper's descriptor (neighbourhoods in the true pose), ARI against the contact-wrench modes
(b0, 7 modes): raw hand frame + noise 0.11 (`modes_b0/modes.json`), plug frame true pose no noise **0.92** (k 9),
measured pose no noise **0.80** (k 6-9), the robot's (noise) **0.05** (k 2), 5-step mean 0.07.
-> The transport is right and the camera's bias costs little; the sensor noise, amplified into torque by the 88 mm
lever arm, is what destroys the modes.

Online classification (HistGradientBoosting, balanced classes, 70/30 split by episode; balanced accuracy on held-out
episodes; b0). Targets: region (face/panel = adverse vs in the shell/seated = nominal), the modes' class from
`mode_class.json`, the 7 modes.

| Features | Region (clustered rows) | Region (all contact rows) | Mode class |
|---|---|---|---|
| raw hand wrench, 1 step / 5-step mean | 0.75 / 0.80 | 0.71 / 0.83 | 0.86 / 0.87 |
| plug-frame wrench, 1 step / 5-step mean | 0.68 / 0.77 | 0.63 / 0.80 | 0.76 / 0.81 |
| plug pose vs the env's prior estimate | 0.79 | 0.83 | 0.73 |
| plug pose vs a registered estimate (3 mm / 0.3 mm / 2.5 deg) | 0.90 | 0.94 | 0.87 |
| plug pose vs the true socket (camera bias only) | 0.95 | 0.96 | 0.95 |
| history: tip height since the first detected contact | 0.95 | 0.97 | 0.94 |
| wrench (5) + registered pose | 0.91 | 0.95 | 0.92 |
| wrench (5) + registered pose + history | **0.96** | **0.97** | **0.96** |
| upper bound: true contact wrench + true pose | 0.96 | 0.97 | 0.99 |

7 modes (multi-class, balanced acc.): robot wrench 0.53 (1 step) / 0.60 (5 steps); + registered pose 0.71; + history
0.74; + perfect pose 0.85; true wrench + perfect pose 0.93.
A plain threshold on the registered tip height does worse (bal. 0.83 at 5.0 mm): the camera's bias along the plug axis
(p_D z, 1.5 mm median) shifts the measured tip; the history feature cancels it (constant per episode).

Pooled (all five sweeps, `modes_all`'s 9 modes): `OMP_NUM_THREADS=8 ./run_usb.sh python scripts/pcia_usb_modes_robot.py
--modes logs/pcia/modes_all --out logs/pcia/modes_robot_all` (6 min). Agreement: same as b0 (force angle 0.4 / 1.8 /
6.9 / 6.3 deg; torque error 0.002 / 0.009 / 0.039 / 0.026 N m vs a 0.016 N m median contact torque). Measured
contact (|f| > 1.5 N) on 89% of the contact rows.
Clustering ARI vs `modes_all`'s labels: hand 0.00, plug true 0.04, plug measured 0.02, robot 0.00, robot 5-step 0.02,
force-only (true) 0.17 (k 2-16), force-only robot k = 1. **Not informative on pooled: the reference itself is the
unstable 9-mode run (its own runs agree at ARI 0.09); redone below against a stable pooled partition.**

| Features (pooled, balanced acc., held-out episodes) | Region (clustered rows) | Region (all contact rows, 94k) | Mode class |
|---|---|---|---|
| raw hand wrench, 1 step / 5-step mean | 0.64 / 0.66 | 0.64 / 0.69 | 0.81 / 0.82 |
| plug-frame wrench, 1 step / 5-step mean | 0.61 / 0.65 | 0.60 / 0.69 | 0.71 / 0.76 |
| force direction only, 5-step mean | 0.62 | 0.67 | 0.74 |
| plug pose vs the env's prior estimate | 0.77 | 0.81 | 0.78 |
| plug pose vs a registered estimate | 0.89 | 0.93 | 0.93 |
| plug pose vs the true socket (camera bias only) | 0.94 | 0.96 | 0.96 |
| history: tip drop since the first detected contact | 0.92 | 0.93 | 0.91 |
| wrench (5) + history | 0.93 | 0.94 | 0.92 |
| wrench (5) + registered pose | 0.90 | 0.94 | 0.93 |
| wrench (5) + registered pose + history | **0.94** (AUC 0.985) | **0.96** (AUC 0.992) | **0.94** |
| upper bound: true contact wrench + true pose | 0.96 | 0.97 | 0.98 |

9 modes (multi-class, balanced acc.): robot wrench 0.37 / 0.41 (5 steps); + registered pose 0.57; + history 0.60;
+ perfect pose 0.74; true wrench alone, per row 0.77; true wrench + perfect pose 0.84.
-> **The robot can tell face from shell online (~0.95), but from where the plug is, not from what it feels**: the
wrench adds 1-2 points on top of pose + history. Which face edge or which shell wall it bears on, it cannot tell from
its wrench (torque noise; see the noise sensitivity below).

### 2026-12-16: task 2, stability of the pooled clustering (`scripts/pcia_usb_modes_stability.py`, new)

Works on a run's saved descriptor (`modes_all/modes.npz`), no sweep reload; defaults reproduce `pcia.modes.cluster`
(checked: k 9/5/6, ARI vs ref 1.0/0.095/0.093). Reports k per run, pairwise ARI, a refinement score (max of the two
homogeneities between runs: high with low ARI = the same structure at another resolution), NMI with the region.
Grid (5 runs each): `logs/pcia/modes_stab_run.sh` -> `logs/pcia/modes_stab/all_eom_partial.log` (the grid was stopped
by request (RAM / CPU) after 42 of 45 HDBSCAN configs; k-means / leaf / b0 / pose-weight parts not run; the JSON was not
written, the log has every line). Summary (pooled, wrench only, n_sub = HDBSCAN subsample, mcs = min cluster size /
n_sub, ms = min_samples):

| Setting | k per run (5) | ARI mean (min) | Refinement |
|---|---|---|---|
| default (n_sub 30k, mcs 0.005, ms 10) | 9, 5, 6, 5, 5 | 0.63 (0.09) | 0.95 |
| ms 5 (any mcs <= 0.005) | 6-29 | 0.3-0.6 (0.03-0.46) | 0.76-0.90 |
| **ms 30, mcs 0.005-0.01, n_sub 15k-60k** | **5 in every run** (30k, 60k; 15k) | **0.98-0.99 (0.97-0.99)** | 0.96-0.97 |
| ms 30, mcs 0.0025 | 5-10 | 0.97-0.99 | 0.92-0.94 |
| ms 10, n_sub 15k or 60k, mcs 0.005 | 5-6 | 0.97 (0.95) | 0.92-0.93 |
| mcs 0.02 (ms 30) | 2 | 0.98 (n_sub 30k), 0.59 (60k) | 0.96 / 0.58 |
| mcs 0.05 | 2, 72-77% noise | 0.2-0.5 | 0.3-0.5 |

- **It is the continuum, resolved by min_samples.** min_samples 30 (HDBSCAN's density smoothing) gives the same 5
  modes in every run at every subsample size; with ms 5-10 the face's internal continuum breaks into 6-29 pieces
  differently each run. Refinement 0.92-0.97 everywhere: the fine partitions nest inside the 5-mode one; the 9-mode
  result is one resolution of it.
- The stable 5 (re-clustered with `--save`: `./run_usb.sh python scripts/pcia_usb_modes_stability.py --modes
  logs/pcia/modes_all --ms 30 --runs 5 --save logs/pcia/modes_all_ms30`; 5 runs all k 5, ARI 0.984-0.995):
  c0 face 90.1% (|F| 4.2 N, force +z, rank 1.55; regions face 77%, in opening 11%, seated 9%, panel 3%); four shell
  walls, 2-3% each, all in the opening (72-84%) or seated (16-21%): c1 force -0.27 y (socket; torque +x plug), c2
  +0.29 y (torque -x), c3 -0.18 x (torque -y), c4 +0.16 x (torque +y). Same as the 9-mode run's c5-c8.
- **Inside the face (second level)**: `--modes logs/pcia/modes_all_ms30 --within 0 --ref logs/pcia/modes_all`
  (`modes_stab/within_face.log`, `all_ms30_within_face.json`): HDBSCAN leaves 74-76% of the face rows as noise and
  finds k 4-5 (mcs 0.005-0.01) at ARI 0.73-0.81, agreeing with the 9-mode run's face modes at ARI 0.6-0.74; k-means is
  stable at k 2-4 (ARI 0.99) but not at 5 (0.74). The face sub-modes (which edge bears) are a continuum with
  consistent coarse partitions, not density-separated modes.
- Not done: rows 75k / 300k (needs the 3 GB reload; `--sweeps logs/pcia/usb_sweeps --rows N` is implemented).
- **Recommended settings**: pooled data: `--min_samples 30` (n_sub 30k, mcs 0.005; `pcia_usb_modes.py --min_samples 30`
  now exists) -> the stable 5 (face + 4 walls). For the face's sub-structure, a second level inside the face mode
  (k-means k = 4 or HDBSCAN mcs 0.01, ms 30), reported as a partition of a continuum, as the paper does for its BNC.
  Scripted sweep alone: the default (7, ARI 0.85-0.89) or pose weight 0.2 (7, ARI 0.91-0.97, seated separated).

### 2026-12-16: task 3, sensor-noise sensitivity (scripted sweep, `modes_b0`'s 7 modes)

`logs/pcia/modes_robot_noise.sh`: `pcia_usb_modes_robot.py --modes logs/pcia/modes_b0 --noise_scale S` (S x the env's
0.3 N / 0.005 N m noise and bias), S = 0.1, 0.3 -> `logs/pcia/modes_robot_b0_noise01/`, `_noise03/` (4 min each).

| Noise (x env) | Plug-frame torque error, 1 step | ARI: hand frame | ARI: plug frame 1 step / 5-step | 7 modes per row, robot wrench (bal.) | Region, wrench (5) (bal.) |
|---|---|---|---|---|---|
| 1.0 (0.3 N, 0.005 N m) | 0.039 N m | 0.15 | 0.05 / 0.07 | 0.53 | 0.77 |
| 0.3 (0.09 N, 0.0015 N m) | 0.016 N m | **0.70** | 0.06 / 0.54 | 0.75 | 0.84 |
| 0.1 (0.03 N, 0.0005 N m) | 0.011 N m | 0.72 | **0.78** | 0.82 | 0.86 |
| 0 (camera bias only) | 0.009 N m | - | 0.80 | - | - |
| 0, true in-hand pose | 0.002 N m | - | 0.92 | 0.92 (true wrench) | - |

- The modes are defined by torque (force-only descriptors: ARI 0.12 from the true contact force), so the robot needs
  torque about the plug to within ~0.01 N m. The env's model of the iiwa's wrench (0.3 N) cannot give it: moved
  88 mm down the cable to the plug, 0.3 N of force noise is 0.03-0.04 N m.
- **With ~3x less noise than the env's model (0.1 N, 0.0015 N m), clustering in the HAND frame (no transport) already
  recovers the modes (ARI 0.70)**: the hand-frame torque is not polluted by lever-arm-amplified force noise, and the
  in-hand pose varies little. With 10x less (a wrist F/T sensor class, 0.03 N), the plug frame wins (0.78).
- Face vs shell from the wrench alone improves only slowly with a better sensor (0.77 -> 0.86); pose / history stay
  the decisive features (0.95-0.97 with them, at every noise level).

### 2026-12-16: the stable 5 against the GPU-tested 9 (nominal / adverse without re-testing)

Same rows (`idx` identical). Row-normalised cross-tab: ms30 c0 (face) = 9-mode c0 26%, c1 24%, c2 22%, c3 14%, c4 13%
(all five adverse: blocked 42-79%, recovery covers 69-94%, P(seated | visited) 0.27-0.32); ms30 c1 = c6 (99%), c2 = c5
(100%), c3 = c8 (88%) + c5 (12%), c4 = c7 (98%) (all nominal: blocked 1-5%, P(seated | visited) 0.63-0.69). So
face = adverse (blocked ~0.57 share-weighted), the four walls = nominal. `pcia_usb_modes_robot.py` falls back to the
region majority for the adverse flag when `mode_class.json` is missing (same flags here).

### 2026-12-16: task 3 against the stable 5, and simple rules (task 4)

`OMP_NUM_THREADS=3 ./run_usb.sh python scripts/pcia_usb_modes_robot.py --modes logs/pcia/modes_all_ms30 --save_rows
--out logs/pcia/modes_robot_all_ms30` (4 min; adverse flags from the region majority: face adverse, walls nominal).
Binary results identical to the 9-mode run's (same rows, region target). The 5 modes per row (balanced acc., held-out
episodes): robot wrench 0.61 (1 step) / 0.67 (5-step mean); + registered pose 0.81; + history 0.83; + perfect pose
0.92; true contact wrench alone 0.96 (true + pose 0.96).

Rules (`./run_usb.sh python scripts/pcia_usb_modes_rules.py --rows logs/pcia/modes_robot_all_ms30/rows.npz` ->
`rules.json`, `rules.log`; wall rule: `wall_rule.log`), robot features only, 150k pooled contact states:
- In the shell vs on the face, from the history alone: measured tip dropped > 1.0 mm below its height at the first
  detected contact (|f| > 1.5 N for 2 steps): acc 0.92, balanced 0.92 (shell recall 0.93, face 0.92); > 0.7 mm:
  balanced 0.92 (shell 0.96, face 0.88). The registered tip height alone is worse (best 0.81 at z < 4 mm: the
  camera's 1.5 mm bias along the plug axis); OR-ing it in does not help (0.87-0.89).
- Seated: drop > 6 mm since first contact, balanced 0.96; registered tip z < -2 mm, 0.96.
- Which wall (in the shell): the largest lateral component of the robot's 5-step plug-frame force and its sign:
  4-way acc 0.71 (true force 0.82); gated on a lateral share > 0.15: acc 0.79 on 67% of wall rows (but the gate also
  fires on 33% of the non-wall in-shell rows). Per wall, the sign of the lateral force is right 85-94% and of the
  torque 86-95% (true 88-99% / 100%). On the face, the edge's torque sign is at chance (robot 0.51, true 0.58: the
  face is a continuum, its mean torque near 0).
- Lateral force share (robot, median): walls 0.21, face 0.11 (true 0.24 / 0.07).
- History rule's misses (`hist_misses.log`): 7.4% of the in-shell rows, all at the lip (true tip z 5.1-5.5 mm, just
  below the shell top 5.54: entering); its false "shell" calls on the face (8%) are half panel contacts (the panel is
  1.3 mm below the face: the plug slid off the plate's edge), which the registered lateral position (r > 10.5 mm)
  separates.

Pooled robot-view clustering against the stable 5 (`pcia_usb_modes_robot.py --modes logs/pcia/modes_all_ms30
--min_samples 30 --no_classify --out logs/pcia/modes_robot_all_ms30_clus`, 4 min -> `robot_cluster.json`), ARI vs the
stable 5: raw hand + noise 0.44 (k 2-3), plug frame true in-hand pose no noise 0.52 (k 3/5/5), measured pose no noise
0.38 (k 2-3), the robot's (noise) 0.00 (k 1), 5-step 0.00 (k 1), force-only robot k 1. On the pooled data (90% in one
mode) ARI mostly measures whether the walls come out; even the noise-free transported wrench reproduces the stable 5
only in 2 of 3 runs (the policy sweep's rows are less quasi-static: torque cos p10 0.81 vs 0.95 scripted). With the
env's noise the robot's wrench has no cluster structure at all. Use the per-row classifiers above, not clustering,
for the robot's view.

## Controller-facing mode summary (task 4)

Modes: the pooled stable partition (`logs/pcia/modes_all_ms30`, k 5, ARI 0.98-0.99), plus free and seated. Shares
are of distinct contact states in all five sweeps. Geometric class and P(seated | visited) from the GPU-tested
9-mode run (exact unions, see above). "Detect" uses only robot-observable signals: the hand's measured wrench moved to
the plug frame (5-step mean, 0.25 s), the in-hand camera's plug pose, the arm's kinematics, a registered socket
estimate (~3 mm / 0.3 mm / 2.5 deg).

| Mode | What it is | Wrench on the plug (plug frame) | Class | P(seated \| visited) | Detect online | Recovery |
|---|---|---|---|---|---|---|
| FREE | no contact | ~0 | - | - | \|f\| < 0.5 N; contact = \|f\| > 1.5 N for 2 steps (89% of true contact rows detected) | approach / descend |
| FACE (c0, 90%) | tip on the housing face (77%), the panel (3%), the lip (11%); bearing flat or on one edge of the tip (a continuum: long edge +-, short edge +-, flat) | +z (along the plug), \|F\| ~4.2 N (the push cap); torque about plug x / y from the bearing edge, ~0.02 N m | adverse (blocked 42-79%) | 0.27-0.32 | tip drop since first contact < 1 mm (bal. 0.92); classifier on wrench + registered pose + history bal. 0.94-0.96, AUC 0.985-0.99; panel: registered r > 10.5 mm | lift until ~1 mm clear (~1 mm), move onto the (registered) axis, re-descend; resume at p ~0.18 (the peck search's move; covers 69-94%). Each face contact is a registration constraint (height, tilt): feed it to `Registrar`. Which edge bears is not readable at the env's noise (torque sign at chance) |
| WALL -y / +y (c1 3.0%, c2 2.5%) | tip in the shell, on the axis, anywhere from the lip down to seated, leaning on the long (y) wall | +z with -0.27 / +0.32 along plug y (points away from the wall, toward the centre), \|F\| 2.7 N; torque +-0.8 about plug x | nominal (blocked 1-3%) | 0.66-0.69 | in the shell: drop > 1 mm and not seated; wall: sign of the lateral force (right 85-90%) / torque (86-87%) | no geometric recovery needed (the straight insertion is clear). Stalls here are friction / cable tilt: comply along the lateral force (toward the centre, sub-mm), tilt about the torque axis to relieve the edge; no progress (< 2% over a decision window) -> stall-triggered retreat (back out beta, re-approach; workstream d2-stalls) |
| WALL -x / +x (c3 2.4%, c4 2.0%) | the same on the short (x) walls | +z with -0.28 / +0.27 along plug x, \|F\| 3.5 N; torque +-0.98 about plug y | nominal (blocked 4-5%) | 0.63-0.66 | as above; sign right 94% (force) / 93-95% (torque) | as above |
| SEATED (9% of FACE's rows, 16-21% of the walls'; separated only with pose) | tip at the pocket floor (z -4.8) | +z, \|F\| ~5 N (the cap), tilt ~1 deg | goal | 0.93 (b0 pw 0.2 seated mode) | drop > 6 mm since first contact (bal. 0.96) or registered tip z < -2 mm (0.96) | stop |

Mode graph: each wall mode trades with the face-edge mode of the same torque sign (the same edge catching the lip:
9-mode c7 <-> c0, c8 <-> c1); a wall contact near the top can fall back onto the face, so near the lip keep pressing
gently rather than lifting. D2's "in the opening, not seated" failures (9%) are wall modes: the stall retreat is the
matching remedy, not a face recovery.

What the robot can and cannot tell online (env's sensor model, 0.3 N / 0.005 N m):
- Face vs shell vs seated: yes, ~0.92-0.96 balanced, from where the plug is (history; registered pose), not from what
  it feels (wrench alone 0.61-0.69 pooled, 0.77-0.80 scripted). The simplest detector: the measured tip's drop since
  the first detected contact (> 1 mm: in the shell; > 6 mm: seated); it needs no socket estimate and cancels the
  camera's per-episode bias.
- Which wall: roughly (4-way 0.71; 0.79 when the lateral share > 0.15), enough to bias a compliant correction.
- Which face edge / the fine modes: no. Mode recovery from the wrench needs ~3x less noise than the env models
  (0.1 N, 0.0015 N m; then cluster in the hand frame: ARI 0.70) or ~10x less (0.03 N; plug frame: ARI 0.78). The
  hand-to-plug lever arm (~88 mm) turns 0.3 N of force noise into 0.03-0.04 N m of torque noise at the plug, twice
  the contact torque.
- Requested of the lead (owner of `pcia/*`): nothing required. Optional: `pcia.modes.cluster` could take
  `min_samples` (the scripts carry their own copy now).
