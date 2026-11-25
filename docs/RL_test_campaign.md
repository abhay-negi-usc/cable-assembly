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
  torque noise swamps that, run them with `--wrench-torque zero` as a separate row. `--wrench-torque synth` instead
  feeds the moment a contact at the plug's tip would make with the measured force: on the bench (P1, 2026-11-24) the
  iiwa's own moment at the plug read 10–50× the physical one in contact.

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
| M2 | **Socket-estimate error** | Teach the mate (§5.1, `--teach`): each teach run logs the taught mate against that run's 6D estimate (`teach.json`, `taught_in_run_socket_mm` / `_rpy_deg`). Run it 10× (write only one of them); the spread of those numbers is the error per axis. | ±7 mm xy, ±10 mm z, ±7° |
| M3 | **In-hand estimate error** | Hand-load 10×; compare the in-hand estimate with a reference, e.g. the plug's tip touched on a known point. | ±3 mm, ±3° |
| M4 | **Latch force** | Plug at the opening, a slow admittance push (1 mm/s); the peak axial force before it gives. 5 trials. **A gate for the cable variants:** their spring pull is capped at 5 N and the search calls "stuck" at 4 N, so a latch over about 4 N cannot be pushed through (the dry cell's guess for this receptacle is 8 N). | 1–3 N (cable); 3–12 N (P1) |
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

**Results so far (2026-11-19, D2, full pose error, 256 worlds):**

| In-hand | Seated (true plug) | Voided |
|---|---|---|
| tracked (as trained) | 56.6% | 1.2% |
| frozen | 47.3% | 7.4% |

P1 (the plug held by its overmold, no in-hand vision), same check: **96.5%** seated, 0% voided (sim: 96%).

The D2 tracked number matches the sim's 57%: the robot's code reproduces the policy. Frozen costs 9 points,
inside the 15-point rule.

P1's detector table is no better: 64% of episodes were declared seated at 8 mm before the plug was home, though
96% got there by the end. The rule fires early, while the plug is still going in. Stopping the run there would
end it short of the seat.

**The arm cannot tell "seated" for the cable policies.** At an 8 mm threshold, 35% of episodes were declared
seated when they were not. No threshold got under 7% false without missing a third of the seats. The cause: a plug
blocked on the face lets the hand go on down as the cable bends, so the believed plug advances and the real one
does not.

So the default is `verdict: operator` with `seated_advance_mm: null`: the run goes its whole episode (the sim's
episodes never end on seating either), then the app asks you whether the plug is home. The answer goes into
`rl_run.json` (`verdict`). Use the detector (`--set assembly.rl_usb.verdict=detector --set
assembly.rl_usb.seated_advance_mm=<x>`) only for a variant whose table above shows a threshold with ≤ 1%
declared-but-not-seated.

**The depth rule (2026-11-24).** Beside the verdict, the app now reads where the believed connector ended along the
target's axis and says whether that is IN by `assembly.rl_usb.min_depth_mm` (−2.5 mm, for the 6D target) or
`min_depth_taught_mm` (−1.5 mm, for `--target taught`, which is the seat). The numbers come from six engage-pipeline
hand-load runs. All six reported "INSERTED", but only three plugs were in. Against the 6D target as it then was,
those ended +2.6 to +3.2 mm and the three on the face −0.2 to −4.4 mm. That target sat about 4.3 mm short of the
seat, so it is now moved into the socket (`pose6d.target_offset_mm: [4.3, 0, 0]`, which moves the RL socket frame
too). Against it, the seated ones read about −1.7 to −1.1 mm and the face ones −4.5 mm or less. With `verdict: operator` the rule is shown in
the prompt and logged beside your answer in `rl_run.json` (`verdict.depth_mm`, `verdict.depth_rule`), with a warning
when the two disagree. With `verdict: detector` a "seated" under the bar becomes a miss (`shallow`). It reads the
believed plug, so for a cable policy whose cable bends on the face it can read too deep. Your answer still counts.

The in-hand fixes of the same day apply here too, since the wrapper runs usb_assembly's config. Until the plug is
measured, every in-hand estimate now starts from the grasp's belief. The first accepted outlier used to become the
prior for the rest, which then agreed with it. A body or overmold grasp (P1, P2) is searched ±5–15° and gated at
15° (`body_local_deg`, `body_max_axis_deg`). It is refused, and the hand load asked again, when the plug is measured
more than 10 mm along its axis from where the prompt puts it (`body_max_slide_mm`).

---

## 4. The deployment code

| File | What |
|---|---|
| `sim/src/cable_assembly_sim/newton_usb_cable/variants.py` | The variant registry: each checkpoint's training env, rebuilt. |
| `sim/scripts/newton_usb_variants.py` | `install` (run directories + `config.json`), `check` (input widths, runner load). |
| `sim/scripts/newton_usb_export_npz.py` | Checkpoint to `.npz` for the robot, numpy checked against torch. |
| `sim/scripts/newton_usb_deploy_check.py` | `parity` and `eval` (above). |
| `cable_assembly/skills/rl_usb_insertion.py` | The runner: <ul><li>`UsbTaskSpace` (the `poses` and `wrench` observations, the base push, the peck search, the lead, box, tilt, torque and force clamps);</li><li>`SeatDetector`;</li><li>frames;</li><li>`run()` under the software admittance about the policy's hand point.</li></ul> Guards: measured force over `guard_force_n`, the believed plug leaving its box by `box_mm`, time. |
| `cable_assembly/apps/bnc_assembly.py` | `insertion_mode: rl` with the USB plug: loads `assembly.rl_usb.policy`, checks the grasp kind, moves to the sim's start (31 mm above the socket on its axis) and runs the policy. Each trial folder gets `rl_trace.csv` (every step: plug and target in the socket frame, push, search phase, action, wrench, observation) and `rl_run.json` (with the operator's verdict). A not-seated verdict or a box exit is a miss and takes the engage's recovery. |
| `cable_assembly/apps/usb_assembly.py` | Accepts `rl`; refuses a cable grasp the policies never saw. |
| `cable_assembly/apps/usb_assembly_rl.py` | The wrapper: `--variant`, `--in-hand`, `--target`, `--offset-mm/-deg`, `--wrench-torque`, `--max-s`. It also sets the escape to its first leg only. |
| `cable_assembly/apps/wrench_noise.py` | M1. |
| `configs/usb_assembly.yaml` | `assembly.rl_usb`, the defaults. |
| `tests/test_rl_usb_insertion.py` | Frames, clamps, peck search, seated rule, observations, the wrapper, a dry run (23 tests). |

---

## 5. Arm trials

Hand on the E-stop throughout. The live view is on. A person pulls the plug out between trials
(`campaign.reset: manual`).

**Always run the exact command with `--dry-run` first** (no motion; the live view shows the stand-off and the
start).

A dry run checks the plumbing, not the policy: expect a **timeout** at the face. The dry cell's virtual jack has no
lead-in, a 0.25 mm entry tolerance and 8 N of insertion resistance, and the policy drifts 2–3 mm in free air as
trained. The peck spiral never lands within 0.25 mm, so the plug sits on the face pushing 6–7 N. Success rates come
from 3.3, not from a dry run.

After each run the app asks: **`[RL VERDICT] … is it SEATED? y/n`**. Look at the plug: home means the overmold is
about 1.7 mm off the face. With `--yes` and no terminal, an unanswered prompt counts as not seated.

After a seat, the escape is the release and then the open fingers 100 mm straight back off the cable, and the end
reset takes the arm home. The wrapper drops the escape's second leg (100 mm back along the connector −X): at the
20° grasp even 30 mm of it leaves the iiwa's reach (dry run, 2026-11-19). The engage pipeline at 20° would meet the
same limit.

```bash
python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --variant <V> --hand-load \
    [--target taught|pose6d] [--in-hand frozen|tracked] [--offset-mm X Y Z] [--offset-deg R P Y] \
    [--wrench-torque zero] [--trials N] [--dry-run]
```

- `--target taught` uses the frames file's `usb_connector`. It is a zero-error target only once it has been
  **taught** (§5.1). Until then it is the old fit from camera views, good to about 5 mm. The default is the 6D
  estimate.
- The offsets move the socket the policy believes in, in its own axes: x across the plug's width, y across its
  thickness, z out of the receptacle.

**Arm-side guards added after the first A4 run** (2026-11-20 18:34, which swung the wrist):

- **The admittance does not rotate.** It keeps only the sim's 1e4 N/m spring for translation. The iiwa's torque
  estimate swung by up to 1 N·m while the arm moved; the sim's 10 N·m/rad rotational spring turned that into about
  6°, which made more torque error. A5–A7 swung ±5–9° in 1.5 s, moving the plug up to 16 mm per policy step. The
  policy's rotation caps still use the sim's 10 N·m/rad.
- **The speed guard** (`max_speed_mm_s` 50, `max_speed_deg_s` 30) ends a run, as status `speed`, when the hand
  moves faster than that. The policy's own motion is about 30 mm/s.
- **The hand-offset gate** (`max_hand_off_mm` 10): a cable policy is not run when the in-hand estimate puts the
  plug more than 10 mm from where the sim holds it. That run had it 24 mm off; the policies saw at most about
  3 mm.

### 5.1 Teach the mate (before R0, R1 and R3)

```bash
python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --teach --hand-load --dry-run   # first
python -m cable_assembly.apps.usb_assembly_rl --cell iiwa14_bench --teach --hand-load
```

The run is the same as a P1 run up to the start above the socket: it localizes the receptacle, takes the
hand-load (by the overmold) and the in-hand estimate, and moves to the stand-off. Then, instead of the policy:

1. **Hand guide on.** No spring, just a damper at the plug.
   - Push the **gripper**, not the cable, gently. It follows any force over 1.5 N, at 12.5 mm/s for every 5 N
     over that.
   - It never goes faster than 15 mm/s, however hard you push.
   - Let go and it stops at once.
   - It **does not turn**: the plug keeps the 6D estimate's orientation. `--set
     assembly.rl_usb.teach_guide.free_rotation=true` lets the moment about the plug turn it, at up to 3°/s.
   - It can move at most 45 mm from the start, and it stops if the force goes over 40 N.
   - The first version had no speed cap and turned freely. On 2026-11-20 it lurched: 84 mm sideways and 17°, in
     about 1.5 s.
2. Push the plug **home** (the overmold about 1.7 mm off the face), let go, and press **Enter**. `q` + Enter
   aborts and goes to the intervention menu.
3. The app logs the taught mate against the 6D estimate this run went to. It is the measured flange times the
   in-hand belief.
4. It asks **`Write it as targets.usb_connector …? y/n`**. `y` edits
   [iiwa14_bench.frames.yaml](../configs/cells/iiwa14_bench.frames.yaml) in place: comments are kept, and the old
   value goes into a comment above the new one. Commit it.
5. Release and back off, as after a seat.

`trial_001/teach.json` holds the record. The teach is only as good as the in-hand belief: if the plug slips in
the pads while you push, teach again.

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
| → verdict (3.3: operator unless a variant's detector table passes) | | |

Per variant:

| Variant | Mode | Sim nominal @ scale | Sim bench conditions @ scale | R0 | R1 | R2 | R3 (2/4/7 mm, 3/7°) | R4 baseline | Peak force | Notes |
|---|---|---|---|---|---|---|---|---|---|---|
| V0 | — | | | | — | — | — | | | |
| P1 | — | | | | | | | | | |
| A4 | frozen | | | | | — | — | | | |
| D2 | | | | | | | | | | |
| D1 | | | | | | | | | | |
| B4 | | | | | | | | | | |
