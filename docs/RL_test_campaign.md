# RL test campaign: USB-A insertion policies on the iiwa 14

Branch `RL-hardware-testing`. It brings the sim-trained policies of `RL-sim-testing` (merged in) to the bench and
tests each variant there, against its own simulation numbers.

**Decided (2026-11-19):**

- The bench grips at the **sim's grasp**: on the cable, 45 mm behind the junction, the fingers 20° to the plug's
  axis. The policies are tested as trained; there is no grasp fine-tune.
- Trials start from a **hand-load** (`--hand-load`): you put the cable between the pads, Enter closes them, and the
  in-hand estimate measures the plug, as in the engage runs.

Background reading (from `RL-sim-testing`):

- `sim/docs/usb_cable_handoff.md`: the cable-held env, its runs and its open issues.
- `sim/docs/usb_cable_stageA_report.md`: the stage A–D history.
- `sim/docs/usb_insertion_rl_report.md`: the plug-held env.

Every command below runs today.

---

## 0. Setup (done once on this PC)

### 0.1 The USB sim env

`run_usb.sh` expects `sim/.venv-usb`. On this PC it is a symlink to `sim/.venv`, which already has the exact
versions the USB env pins (newton 1.6.1, warp 1.17.0, mujoco-warp 3.12.0, rsl-rl-lib 5.5.1). The USB USDs are built.

```bash
cd ~/abhay_ws/cable-assembly/sim
ls -l .venv-usb                                                    # -> .venv (gitignored)
./run_usb.sh python -m pytest tests/test_newton_usb.py tests/test_newton_usb_cable.py -q    # 8 pass, ~2 min
```

**GPU.** The RTX 3080 has 10 GB. Run the sim checks with no Isaac Sim, live view or SAM3 server up.

### 0.2 The checkpoints (gitignored)

They came as bare rsl_rl files (weights and iteration, **no `config.json`**). Each variant's training env is
rebuilt in `sim/src/cable_assembly_sim/newton_usb_cable/variants.py`: the env defaults at the commit its run trained
on, plus the flags the reports give.

```bash
cd ~/abhay_ws/cable-assembly/sim
# policy_<V>.pt from ~/Downloads/cable-assembly-rl-checkpoints, copied to checkpoints/usb/, then:
./run_usb.sh python scripts/newton_usb_variants.py install   # -> checkpoints/usb/<V>/model_<it>.pt + config.json
./run_usb.sh python scripts/newton_usb_variants.py check     # each env built: its input widths vs the checkpoint's
```

`check` passed for all seven on 2026-11-19: actor and critic widths match, and each loads into rsl_rl's runner. The
critic's width depends on the slip and wrench options, so this is a real check of the reconstruction.

### 0.3 Export for the robot (gitignored)

```bash
./run_usb.sh python scripts/newton_usb_export_npz.py --all   # -> configs/policies/usb_<V>.npz
```

Each `.npz` holds the actor, the observation normaliser and the variant's whole env config. The numpy actor is
checked against torch before it is written (agreement ≤ 1.5e-5).

---

## 1. The policy variants

All act at 20 Hz in delta-pose steps (≤ 1 mm, ≤ 1.5° a step) in the frame of the socket estimate, with a
constant 0.4 mm/step push down the socket axis under them.

| ID | Checkpoint (`sim/checkpoints/usb/`) | Grasp | Actor input | Peck search | Caps (force / torque) | Episode | Seated in sim, full pose error |
|---|---|---|---|---|---|---|---|
| **V0** | none: the controller alone (D2's constants, action 0) | cable | — | on | 5 N / 0.03 N·m | 40 s | 22% (25 s); 100% at zero error |
| **A4** | `A4/model_400` | cable | 192: 8 × (plug in hand, socket in hand, last action) | off | 5 N / 1 N·m | 25 s | trained at **zero error** only |
| **B4** | `B4/model_1500` | cable | 192 | on | 5 N / 1 N·m | 25 s | 45% |
| C2 | `C2/model_100` | cable + slip | 192 | on | 5 N / 0.03 N·m | 25 s | ~31% |
| **D1** | `D1/model_1500` | cable + slip | 240: + wrench in the hand | on | 5 N / 0.03 N·m | 25 s | 43–48% |
| **D2** | `D2/model_1400` | cable + slip | 240 | on | 5 N / 0.03 N·m | 40 s | **57%** |
| **P1** | `P1/model_2500` | **overmold** | 78: believed plug, wrench, velocity, last action, lead (socket frame) | learned | 15 N / 1 N·m | 25 s | **96%** |
| P2 | `P2/model_1600` | overmold + slip | 78 | learned | 15 N / 1 N·m | 25 s | ~73% (in progress) |

What the variants need from the bench:

- **The cable variants (A4–D2) observe the plug's pose in the hand every step.** In sim that is the true pose plus
  a fixed per-episode bias, with no noise and no latency. The bench runs them in one of two modes
  (`--in-hand`):
  - `frozen` (default): the in-hand estimate from before the insertion, held;
  - `tracked`: the online in-hand 6D, the medoid of the last second.
- **P1/P2 need no in-hand vision during the insertion**: their belief is forward kinematics through the grasp.
  They need the **overmold grasp** (`pickup.cable_grasp` off), which is also 20°. The wrapper sets it.
- **D1/D2 read the wrench scaled by 5 N and 0.03 N·m**, with sim noise of 0.3 N / 0.005 N·m. If M1 shows the iiwa's
  torque noise swamps that, run them with `--wrench-torque zero` as a separate row.

### Frames: how the sim maps onto the bench

These are checked in `tests/test_rl_usb_insertion.py`.

- **The sim's plug frame** is build_usb.py's seat, expressed in the 6D model's frame (the cord's STEP turned half a
  turn about z): `diag(1, −1, −1)` plus (0, PLUG_DY, 464.36 mm). It has the same y-and-z reversal as
  `pose6d.T_socket_cord_seated`. The target and the belief map through the same transform, so the policy sees zero
  error when the belief is at the target.
- **The sim's socket frame sits 1.1 mm deeper than the 6D estimate's notion of home.** The two CAD fits' seat depths
  differ by that much; it counts as socket-z error, well inside training's ±10 mm.
- **The policy's hand point lands on the bench fingertip point (0.0 mm)** at the sim's grasp, with the closing axes
  aligned. **The wrist leans to the other side of the plug**: the sim's stands over the plug's cavity face, the
  bench's over the opposite face. That is a mirror image, 40° about the closing axis. It doesn't matter to the
  cable policies:
  - the cable is clamped along the same axis, across the same closing axis;
  - the spring is isotropic;
  - the observations are taken in the sim's hand frame, rigid with the tool.

  It does move where the gripper body sits over the panel.

---

## 2. Bench measurements (no policy)

### 2.1 The grasp

`apps/usb_assembly_rl` sets the grasp from the variant (`pickup.cable_grasp` 45 mm / 20° / 0 for the cable
variants, off for P1/P2). `usb_assembly` refuses `insertion_mode: rl` at any other cable grasp
(`assembly.rl_usb.allow_other_grasp` overrides).

Two checks:

- **Joint margins.** The IK table in `usb_assembly.yaml` gives 16° at the mate, 7° at the stand-off and **none** at
  the re-aim's back-out for 20°. The wrapper refuses `--reaim`.
- **The cable is not the CAD's.** The lab cord's ribbed strain relief runs about 21 mm past the CAD's. So of the
  sim's 25 mm of free cable, only about 4 mm bends on the bench: the plug will hang stiffer than any sim cable.

Hand-load once in dry run and look at the live view: the plug drawn on the tool must sit where the real one
hangs.

```bash
python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant D2 --hand-load --dry-run
```

### 2.2 Measurements

Record every number in the [results sheet](#6-results-sheet).

| # | Measure | How | Sim value it replaces |
|---|---|---|---|
| M1 | **Wrench noise and bias at the hand** | `python -m cable_assembly.apps.wrench_noise --cell iiwa14_bench --hold-s 30 --move-mm 20 --speed-mm-s 8` with the plug held as for a run. It holds 30 s, then moves up and back; the log is at 20 Hz under the run's own admittance. The output is per-axis std, mean and drift (`data/experiments/wrench_noise_*/summary.json`). | 0.3 N / 0.005 N·m noise, same bias |
| M2 | **Socket-estimate error** | Hand-guide the plug home and record that pose as `usb_connector` in the frames file (the true socket). Then run the 6D socket estimate 10× from the stand-off (the engage app's localize) and take the error to the record per axis. | ±7 mm xy, ±10 mm z, ±7° |
| M3 | **In-hand estimate error** | Hand-load 10×; compare the in-hand estimate with a reference, e.g. the plug's tip touched on a known point. | ±3 mm, ±3° |
| M4 | **Latch force** | Plug at the opening, a slow admittance push (1 mm/s); the peak axial force before it gives. 5 trials. | 1–3 N (cable); 3–12 N (P1) |
| M5 | **Slip force in the grip** | Plug held by the cable, its tip pushed axially against a fixed stop until the cable slides in the pads. | 12–32 N at the 20 N grip |
| M6 | **The plug's sideways stiffness on its cable** | Push the tip sideways with the arm still: deflection against force. | about 60 N/m (soft) and up |
| M7 | **In-hand tracker rate and latency** | Run the online in-hand 6D through a slow move: rate, latency, frame-to-frame jitter. | sim: every step, no latency or noise |

`scale = measured error / sim full range` (from M2 and M3) is the **pose-error scale** the sim checks are read at.

---

## 3. Sim checks before the arm

Run from `~/abhay_ws/cable-assembly/sim`.

### 3.1 Parity: the robot's code against the sim env (done; rerun after any change to the runner)

```bash
for v in A4 B4 C2 D1 D2 P1 P2; do
  ./run_usb.sh python scripts/newton_usb_deploy_check.py parity --variant $v --worlds 16 --steps 300
done
```

Every world runs the robot's `UsbTaskSpace`, peck search and numpy actor alongside the env, fed the same state.
**Passed for all seven (2026-11-19):**

- observations agree to ≤ 8e-6;
- the targets the clamps produce agree to ≤ 1.5e-4 mm and 1e-4°;
- the peck search's phase never disagrees;
- actions agree to ≤ 2e-3 of a step (float64 numpy against float32 torch through the GRU).

The force and torque caps use the world's randomised spring stiffness; on the robot they use the admittance's.

### 3.2 Each variant's own numbers

The installed run directories carry a `config.json`, so the branch's evaluation scripts read them as they read a
training run:

```bash
for v in A4/model_400 B4/model_1500 C2/model_100 D1/model_1500 D2/model_1400; do
  ./run_usb.sh python scripts/newton_usb_cable_failures.py --checkpoint checkpoints/usb/$v.pt --num_envs 1024 \
      --scales 0.0 0.3 0.6 1.0
done
./run_usb.sh python scripts/newton_usb_failures.py --checkpoint checkpoints/usb/P1/model_2500.pt --scales 0.0 0.3 0.6 1.0
./run_usb.sh python scripts/newton_usb_eval.py --checkpoint checkpoints/usb/P1/model_2500.pt --video
```

Pass: within the reports' numbers (D2 about 57% at 1.0) at ±3 points. A miss means the reconstruction is off
somewhere the input widths can't show.

### 3.3 The bench's conditions: the robot's code driving the sim

```bash
./run_usb.sh python scripts/newton_usb_deploy_check.py eval --variant D2 --worlds 256 --scale <measured> \
    [--in_hand frozen] [--wrench_noise <N> <Nm> --wrench_bias <N> <Nm>] [--wrench_torque zero] [--delay 1] \
    --out logs/deploy_check/<V>_<cond>.json
```

Here the numpy actor acts on the numpy observation, computed under the given conditions. The defaults are the
training's: tracked in-hand, the trained wrench noise, no delay. The output is:

- the share truly seated at the end;
- the **seated detector's table**: for each advance threshold, the shares declared and seated, declared but not
  seated, and seated but never declared.

| Condition | Flags |
|---|---|
| nominal (as trained) | — |
| frozen in-hand | `--in_hand frozen` |
| bench wrench (M1) | `--wrench_noise … --wrench_bias …` |
| bench wrench, torque zeroed | `+ --wrench_torque zero` |
| latency | `--delay 1` |
| all of the bench's at once | everything above that applies |

**Go/no-go per variant:** a variant goes to the arm in the mode where "all of the bench's" stays within **15 points**
of its nominal at the measured scale. Otherwise it waits for a fine-tune.

**The seated threshold:** pick `seated_advance_mm` from the table, the smallest with ≤ 1% declared-but-not-seated.
Set it with `--set assembly.rl_usb.seated_advance_mm=<x>`, or in `usb_assembly.yaml`. The default of 8 mm is
a first guess.

---

## 4. The deployment code

| File | What |
|---|---|
| `sim/src/cable_assembly_sim/newton_usb_cable/variants.py` | The variant registry: each checkpoint's training env, rebuilt. |
| `sim/scripts/newton_usb_variants.py` | `install` (run directories + `config.json`), `check` (input widths, runner load). |
| `sim/scripts/newton_usb_export_npz.py` | Checkpoint to `.npz` for the robot, numpy checked against torch. |
| `sim/scripts/newton_usb_deploy_check.py` | `parity` and `eval` (above). |
| `cable_assembly/skills/rl_usb_insertion.py` | The runner: <ul><li>`UsbTaskSpace` (the `poses` and `wrench` observations, the base push, the peck search, the lead, box, tilt, torque and force clamps);</li><li>`SeatDetector`;</li><li>frames;</li><li>`run()` under the software admittance about the policy's hand point.</li></ul> Guards: measured force over `guard_force_n`, the believed plug leaving its box by `box_mm`, time. |
| `cable_assembly/apps/bnc_assembly.py` | `insertion_mode: rl` with the USB plug: loads `assembly.rl_usb.policy`, checks the grasp kind, moves to the sim's start (31 mm above the socket on its axis) and runs the policy. Each trial folder gets `rl_trace.csv` (every step: plug and target in the socket frame, push, search phase, action, wrench, observation) and `rl_run.json`. A timeout or box exit is a miss and takes the engage's recovery. |
| `cable_assembly/apps/usb_assembly.py` | Accepts `rl`; refuses a cable grasp the policies never saw. |
| `cable_assembly/apps/usb_assembly_rl.py` | The wrapper: `--variant`, `--in-hand`, `--target`, `--offset-mm/-deg`, `--wrench-torque`, `--max-s`. |
| `cable_assembly/apps/wrench_noise.py` | M1. |
| `configs/usb_assembly.yaml` | `assembly.rl_usb`, the defaults. |
| `tests/test_rl_usb_insertion.py` | Frames, clamps, peck search, seated rule, observations, the wrapper, a dry run (23 tests). |

---

## 5. Arm trials

Hand on the E-stop throughout. The live view is on. A person pulls the plug out between trials
(`campaign.reset: manual`).

**Always run the exact command with `--dry-run` first** (no motion; the live view shows the stand-off and the
start).

```bash
python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant <V> --hand-load \
    [--target taught|pose6d] [--in-hand frozen|tracked] [--offset-mm X Y Z] [--offset-deg R P Y] \
    [--wrench-torque zero] [--trials N] [--dry-run]
```

- `--target taught` uses the frames file's `usb_connector`, recorded with the plug hand-guided home (M2): no
  socket error. The default is the 6D estimate.
- The offsets move the socket the policy believes in, in its own axes: x across the plug's width, y across its
  thickness, z out of the receptacle.

### The ladder

A variant climbs only after passing the rung below it. The stop rules apply at every rung.

| Rung | Command adds | Trials | Pass |
|---|---|---|---|
| **R0: controller only** (V0, once for all) | `--variant V0 --target taught` | 5 | ≥ 4/5 seated. Push never over 6 N. The peck search behaves as in sim (touch, lift, spiral) in `rl_trace.csv`. |
| **R1: zero error** | `--target taught` | 5 | ≥ 4/5 seated |
| **R2: the real estimate** | (default `pose6d`) | 20 | report the rate against sim at the measured scale |
| **R3: injected error** | `--target taught --offset-mm 4 0 0` etc. | 5 per offset | the curve below |
| **R4: baseline** | the engage pipeline: `python -m cable_assembly.apps.usb_assembly --cell iiwa14_bench --hand-load` | 20 | the comparison |

**R3 offsets:**

- lateral 2, 4 and 7 mm: along x, then y, then diagonal;
- height ±5 mm;
- tilt 3° and 7°.

Compare each with the sim's success at the same fixed offset; that curve is the main result.

**Order of variants:**

1. **V0**
2. **P1**: no in-hand vision needed
3. **A4**, R0–R1 only: zero error is all it was trained for
4. **D2**
5. **D1**
6. **B4**
7. C2 and P2 if time allows

**Stop the variant** and replay its `rl_trace.csv` in sim before going on if any of these happen:

- a guard trips twice;
- the plug slips in the pads;
- the policy oscillates, e.g. 2 Hz or faster in the logged actions.

---

## 6. Results sheet

Bench measurements:

| # | Value | Date |
|---|---|---|
| M1 wrench noise / bias (N, N·m) | | |
| M2 socket error (mm, °) | | |
| M3 in-hand error (mm, °) | | |
| M4 latch force (N) | | |
| M5 slip force (N) | | |
| M6 sideways stiffness (N/m) | | |
| M7 tracker rate / latency / jitter | | |
| → pose-error scale | | |
| → seated_advance_mm (3.3) | | |

Per variant:

| Variant | Mode | Sim nominal @ scale | Sim bench conditions @ scale | R0 | R1 | R2 | R3 (2/4/7 mm, 3/7°) | R4 baseline | Peak force | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 | — | | | | — | — | — | | | |
| P1 | — | | | | | | | | | |
| A4 | frozen | | | | | — | — | | | |
| D2 | | | | | | | | | | |
| D1 | | | | | | | | | | |
| B4 | | | | | | | | | | |
