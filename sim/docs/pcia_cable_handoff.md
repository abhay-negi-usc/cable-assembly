# Handoff: PCIA-CAD on the cable-held USB-A insertion (continue from here)

Date: 2026-12-16. Branch `RL-sim-testing`. Written so the investigation can be picked up from this branch alone.
Paused when the workstation (the "Boeing PC") was needed for robot-cell testing; all jobs were stopped, nothing runs.

Read, in this order:

1. this file;
2. `usb_cable_handoff.md` (the env, the D2 policy, its failure breakdown);
3. `pcia_usb_report.md` (results, sections 1-4, with two correction notes);
4. `pcia_notes/*.md` (one per workstream: commands, numbers, dead ends);
5. the paper, `/home/rp/abhay_ws/rcim-assembly-paper/latex/sections/methodology.tex` (its code:
   `rcim-assembly-paper/reproduce/pcia/`).

`pcia_handoff.md` is the working log kept while agents ran in parallel: workstream table, rules, the state at the pause.

## What this is

The goal is to bring the RCIM paper's method (PCIA-CAD) to the cable-held USB-A task. The method has two halves:

- **Offline:** contact sweeps, the paper's contact-mode clustering, and its nominal/adverse test.
- **Online:** locating the socket by contact.

On the online side, two things were tried:

- **Registration:** the env's 16 taps, registered against the CAD clearance field, replacing its hand-written
  plate-edge fit.
- **Active tapping:** a particle filter that chooses each tap where its hypotheses disagree.

## Results so far (simulation, full pose error unless noted)

| Controller | Seated | Notes (file) |
|---|---|---|
| Peck search alone, 40 s | 33.2% | `logs/pcia/usb_online/peck_none_x1_s7.json`, 1024 worlds |
| D2 alone, 40 s | 55.0% | `.../policy_none_x1_s7.json` |
| Env taps + env fit, fixed hand-over, 40 s | 11.5% peck, 10.6% D2 | `logs/pcia/usb_online_handoff/` |
| Env taps + registration, fixed hand-over, 40 s | 25.8% peck, 16.7% D2 | same; 43% of episodes never registered (false sink), see below |
| **Active tapping v4 + peck, 1024 worlds, 60 s** | **47.1% by 40 s**, 57.3% by 60 s (46.8% at the end) | `logs/pcia/active/v4_1024/`; lateral error 2.7 mm median, 40% < 2 mm |
| Active tapping v3 + peck, 64 worlds, 40 s | 46.9% | `logs/pcia/active/test_v3/`; 1.97 mm median |
| **Ceiling: D2 from a +-1 mm start**, 512 worlds, 60 s | **93.2%** (91.4% by 25 s) | `logs/pcia/ceiling/` |
| D2 + stall tweaks, 256 worlds, 40 s | baseline 52-55%, `sf2` 59.0%, `sf2.5` / `d2auto` 57.4% | `pcia_notes/d2_stalls.md`; not confirmed at 1024 |

Offline:

- **Contact modes (paper's method).** With `min_samples` 30, the pooled sweeps give a stable 5-mode partition: the face
  (90% of contacts, adverse) and the four shell walls (nominal). The paper's geometric test predicts the outcome:
  P(seated | visited) is 0.27-0.32 for the face modes and 0.63-0.69 for the walls.
- **Telling modes apart online.** The robot can tell face from shell at about 0.95 balanced accuracy, from where the
  plug is, not from the wrench.
- **Registration (v1).** Height error 0.2-0.4 mm, tilt 2.3 deg, lateral 2.6-3.4 mm median; episodes that are actually
  registered reach 1.05 mm.
- **The measurement model of active tapping is unbiased:** residual median +0.04 mm, IQR +-0.25 mm
  (`scripts/pcia_check_tapmodel.py`).

What matters most: D2 seats 93% from a 1 mm estimate, against 55% from the prior. The remaining lever is to localise
to about 1-2 mm within about 15-20 s, without the taps leaving the plug in a bad state.

## Setup (to run anything)

**Machine.** The Boeing PC: one RTX 4070 Ti, and about 8 GB of free RAM with swap full.

- Run from `sim/` with `./run_usb.sh python ...` (the `.venv-usb` env; see `usb_cable_handoff.md`).
- Every GPU job goes through `scripts/gpu_slot.sh`, which allows 3 concurrent jobs and waits for >= 4 GB of free RAM
  and a working `cuInit`.
- GPU commands must run outside any command sandbox, which blocks CUDA.

**Assets** (gitignored; on the Boeing PC):

- **USB USDs:** `src/cable_assembly_sim/assets/data/usb/{usb_plug,usb_socket}.usd`, built by `scripts/build_usb.py`
  from McMaster's STEP files.
- **The clearance field:** cached at `~/.cache/cable_assembly_sim/pcia/usb_fields.npz`; it rebuilds by itself in
  about 4 s on the GPU.

**D2 checkpoint:**

- The original is on the external drive, `/media/rp/Elements1/abhay_ws/cable-assembly/logs/rsl_rl/usb_cable_newton/2026-11-17_15-03-14/`
  (`model_1400.pt`, `config.json`).
- Local copy: `sim/logs/pcia/d2/`. The scripts default to it, so copy both files there, or pass `--checkpoint`.

**Data** (gitignored). It is on the Boeing PC's local disk in `sim/logs/pcia/` (about 2.3 GB). The external drive
(`/media/rp/Elements1/abhay_ws/cable-assembly/pcia/`) holds only the first sync:

- held: the sweeps, `usb_online*/`, `modes_b0`, `modes_all`, the registration evaluations;
- not yet held: the active-tapping, ceiling, agent outputs and `modes_*` variants.

Sync when the PC is free:

```
ionice -c3 rsync -a --exclude d2 sim/logs/pcia/ /media/rp/Elements1/abhay_ws/cable-assembly/pcia/
```

Do not work on the drive directly: it runs at about 0.2 MB/s. If the data is lost, regenerate it with the commands
in `pcia_usb_report.md`, "Reproduce": about 5 min per sweep batch.

**Tests:** `./run_usb.sh python -m pytest tests/test_pcia.py` (4 tests; 2 need the GPU and the USDs).

## Code map (committed)

| File | What |
|---|---|
| `src/cable_assembly_sim/pcia/contact.py` | The true contact wrench on the plug per world, from the solver's constraint forces |
| `src/cable_assembly_sim/pcia/clearance.py` | `Clearance`: CAD clearance c(T) [mm] of the plug in the socket frame; SO(3) helpers |
| `src/cable_assembly_sim/pcia/register.py` | `Registrar` (v1): multi-start registration of the socket + in-hand bias against c |
| `src/cable_assembly_sim/pcia/modes.py` | The paper's cone descriptor + HDBSCAN (`cluster(..., min_samples)`) |
| `src/cable_assembly_sim/pcia/active.py` | `HeightMap` (CAD top surface), `TapFilter` (particle filter: seeding, resample-move, mode estimate, tap choice) |
| `src/cable_assembly_sim/pcia/register_v2.py` | DRAFT, never run (item 4) |
| `scripts/pcia_usb_sweeps.py` | Contact sweeps (scripted / tap / policy) |
| `scripts/pcia_usb_modes*.py`, `pcia_usb_mode_class.py` | Mode clustering, stability, robot-view, nominal/adverse + mode graph |
| `scripts/pcia_usb_register_eval.py` | Offline registration (v1) on recorded sweeps |
| `scripts/pcia_usb_register_eval2.py` | DRAFT, never run (item 4) |
| `scripts/pcia_usb_online.py` | End to end: the env's taps + registration or the env's fit; `LiftHandoff`; `--err` (the ceiling test) |
| `scripts/pcia_usb_active.py` | Active tapping (`ActiveTapper`) + peck or D2 (fresh start at the hand-over) |
| `scripts/pcia_usb_stall.py`, `pcia_usb_stall_analysis.py` | D2 stall recovery variants and their analysis |
| `scripts/pcia_cable_sensor.py`, `pcia_cable_sensor_eval.py` | PARTIAL (item 5) |
| `scripts/pcia_trace_unseat.py` | Tracer for the seat-then-lose bug (item 2) |
| `scripts/pcia_check_tapmodel.py` | Checks active tapping's measurement model on recorded taps (CPU) |
| `scripts/pcia_bnc_sweeps.py` | UNTESTED (item 8) |
| `scripts/gpu_slot.sh` | The GPU/RAM gate |
| `docs/pcia_wip/tap_routine.patch` | NOT APPLIED: the env's tap-routine fixes + their test and tools (item 1) |

## Incomplete work: state and how to complete it

In priority order.

### 1. The env's tap routine: hand-over fix and false sink (patch, not applied)

**State.** An agent rewrote parts of `newton_usb_cable/env.py`; the work is not applied on the branch. It lives in
`docs/pcia_wip/tap_routine.patch` (894 lines; applies cleanly to the branch), which holds:

- the env diff;
- `tests/test_tap_handoff.py`;
- `scripts/pcia_tap_{bitcheck,voids,sinks}.py`.

The env changes add flags to `CableEnvCfg`, with `LEGACY_TAPS` restoring the old routine:

- `tap_handoff` (`closed_loop`): a closed-loop lift and travel hand-over, in place of the old open-loop one;
- `tap_sink` (`verified`): a "verified sink" rule;
- `tap_hold_rotation` (`True`): the policy's rotations held during taps;
- `peck_sink` (`legacy`), `peck_move` (`counted`): the same fixes for the peck search, which stays legacy by default.

**Why it matters.** Two flaws in the env's taps, both diagnosed in `pcia_notes/tap_routine.md`:

- **No lift.** The plug still presses on its last tap when the search's sideways move starts.
- **Open-loop move.** The search counts its offset down by each commanded step. After a long move, the spiral is
  centred 3-7 mm from where it meant to be.
- **False "sunk".** A drop of more than 1 mm, e.g. off the plate's 1.3 mm rim, ends tapping without a fit. This hits
  43% of tap episodes.
- **Voids.** Every through-wall void seen, with or without taps, is a plug left pressing after a false sink. It folds
  over and walks off the panel's 45 mm edge.

**To complete:**

1. Apply the patch and check bit-for-bit equality. Run from `sim/`:

   ```
   git apply docs/pcia_wip/tap_routine.patch
   git show HEAD:sim/src/cable_assembly_sim/newton_usb_cable/env.py > /tmp/env_legacy_HEAD.py
   scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_tap_bitcheck.py --legacy /tmp/env_legacy_HEAD.py --num_envs 64
   ```

   Equality must hold with `tap_localize=False` (D2's training) and with `LEGACY_TAPS`. An earlier version passed
   (0 mismatches); the final one was never re-checked.

2. Run the tests: `pytest tests/test_tap_handoff.py tests/test_newton_usb_cable.py tests/test_pcia.py`.
3. Finish the "verified sink" rule: drop > 2.5 mm, lateral < 1.5 mm, turn < 8 deg, or drop > 4 mm. Use
   `pcia_tap_voids.py --full_log` and `pcia_tap_sinks.py`; 28 "verified" sinks still ended on the panel.
4. Measure at 1024 worlds, at 40 and 60 s, with `--env_taps fixed` / `legacy`:
   `pcia_usb_online.py --mode peck --localize {tap,register} --no_lift`.
5. Decide `peck_sink` for no-tap runs. Changing it changes D2's env, so it needs a retrain, or at least an evaluation.

**Done when:** the bit-check passes, the tests pass, tap voids are about 1-2% (from 16%), and no episode ends tapping
on a false sink.

### 2. Active tapping: the seat-then-lose bug, D2 + fresh start, accuracy

**State (`pcia_notes/active_tapping.md`).** v4 (`scripts/pcia_usb_active.py` + `pcia/active.py`) seats 47.1% by
40 s with the peck search.

**Bug.** 10.5% of worlds seat (median 25 s) and then lose it: 79 of 1024 unseated by the end, 18 voided, 11 slip.

- Suspected cause: the peck search's "stuck" rule. A plug that enters cleanly first touches the floor, never "sinks"
  1 mm from that touch, pushes > 4 N, and is lifted out.
- Alternative: a tap descent seats without being read as "in the opening".

**Not run:** the D2 + fresh-start variant, the policy half of `logs/pcia/run_active_1024.sh`.

**To complete:**

1. **Trace the bug.** Run `scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_trace_unseat.py`, then fix it.
   Likely fixes:
   - when the tapper or hand-over ends with the plug below 3.9 mm in the estimate's frame, set `s_phase` 3 (done);
   - or never lift a plug whose camera-measured tip is below the shell's top;
   - this may also be fixed by item 1's `peck_sink`.
2. **Run D2 + fresh start** (`--mode policy`) at 1024 worlds, 60 s.
3. **Improve accuracy.** Ideas, from `pcia_notes/ideas.md` section 5 and the notes:
   - solve the face plane (z, roll, pitch) per particle in closed form, keeping particles over x, y, yaw only;
   - use the plug's resting tilt after the touch as a second observation;
   - treat a sink as data;
   - refine the particle filter's mode with RegistrarV2 (item 4) over all taps;
   - touch at 1-1.5 N, not up to 5 N;
   - calibrate the stop rule (`--tol_xy`, now 1.0 mm) against the ceiling curve (item 3).
4. **Speed.** The env's 5 N force cap holds the arm spring's stretch to about 0.5 mm, so the hand moves at about
   0.5 mm/step even in free air, and a tap costs about 2.4 s. Options: fewer, closer taps (the score already divides
   by the travel time), or a higher force cap during free-air moves, which is an env change.

**Done when:** active tapping + D2 seats more than D2 alone at 40 s (55%) on 1024 worlds, with the lift-out bug
gone. The target is towards the 93% ceiling.

### 3. The ceiling test (what accuracy localisation needs)

**State.** Only the D2 +-1 mm run is done: 93.2%.

**To complete:** run the rest of `logs/pcia/run_ceiling.sh` (skip the finished `policy 1`): D2 at +-2 / +-3 mm, and
the peck search at +-1 / +-2 / +-3 mm, all with

```
pcia_usb_online.py --mode {policy,peck} --localize none --episode_s 60 --num_envs 512 --err XY 0.5 3 7 0
```

That gives success against start error, which sets item 2's target accuracy and its stop rule.

### 4. Registration v2 (draft, never run)

**State.** The agent stopped before its smoke test. Its key finding, F1 in `pcia_notes/registration_v2.md`, was made
before any run.

- **The bias is 4-DOF, not 6.** The in-hand bias D is t_D = (0, g_y + 1.538 mm/deg x rot, g_z), rotation vector
  (rot, 0, roll), with g_y, g_z in +-3 mm and rot, roll in +-3 deg. So |D_y| reaches 7.5 mm.
- **v1 boxes it too tightly.** `Registrar` boxes D at +-3 mm / 3 deg, with a quadratic prior.
- **Consequence.** The true pose sits at or outside v1's box. Its prior term alone (~0.06 mm of loss) is about the
  size of the gap that the report's section 3 blamed on "ambiguity". v1's lateral misses may therefore be partly this
  model error, not missing information.

`RegistrarV2(bias="grasp", prior="box")` is written to fix it. So are a posterior over the multi-start solutions and a
gate; see the module's docstring.

**To complete:**

1. Smoke test:

   ```
   scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_register_eval2.py fit \
       --sweep logs/pcia/usb_sweeps/tap_s4_b0.npz --episodes 32 --budgets 18 --configs "v1;grasp_box" --v1_check
   ```

   `--v1_check` also runs the committed `Registrar`, to confirm the eval reproduces `pcia_usb_register_eval.py`.
2. Compare v1 and v2 on taps (18, 25 s) and pecks: median, p90, < 1 mm, < 2 mm, and the share made worse than the
   prior.
3. Run task 2 of the workstream: register D2's own contacts from `policy_s2_b0`, by failure type, at 10 / 20 / 30 /
   40 s (`fit --sweep logs/pcia/usb_sweeps/policy_s2_b0.npz --policy --budgets 10 20 30 40`). If its failures localise to under 2 mm, "D2, register, retry from the estimate" gives about 85% (ideas.md
   idea 5).
4. If v2 wins, switch `TapRegistration` (in `pcia_usb_online.py`) and active tapping's final refinement to it.

**Done when:** v2's lateral median and p90 beat v1's, its worse-than-prior share is about 0, and the D2-retry estimate
is measured.

### 5. The cable as the force sensor (partial)

**State.** Features have been computed for all five sweeps (`logs/pcia/cable_sensor/`); detection evaluation
sections A-B ran (`eval_AB.json`).

**Signal physics** (`pcia_notes/cable_sensor.md`):

- The camera's bending signal is a ~0.005-0.02 N lateral force sensor at the tip.
- The in-hand bias D cancels exactly in the relative rotation.
- Free-air noise in the tail comes from the slip model's creep, so detect on bending only.
- A straight-down face touch shows only ~1 deg of bending.

**Detection numbers, per contact row at a false-alarm rate of 1e-3:**

| Signal | Rows detected | AUC |
|---|---|---|
| Camera bending | 56-58% | 0.94-0.99 |
| Hardware-like wrench (2 N noise) | 17% | 0.79 |
| The env's wrench (0.3 N) | 90-95% | - |

**Contact onsets caught within 40 steps:**

| Signal | Caught | Notes |
|---|---|---|
| Camera | 33-41% | 78-82% for soft cables, 10-14% for stiff |
| Hardware-like wrench | 62-70% | median latency 5 steps |
| Env wrench | 99.8% | - |

**To complete:**

1. Workstream tasks 3-4: force direction from the deflection; face vs shell from the deflection.
2. Camera + wrench fusion at hardware noise.
3. Recommend the detector for `Registrar` / `ActiveTapper`. Both now use the true contact force + 0.3 N noise, which
   does not transfer to hardware: the paper's iiwa reads about 2 N in free space.

### 6. D2 stall handling

**State.** Screens at 256 worlds only. The sim is not bit-reproducible: the same configuration gave 52.3% and 55.1%,
so 256-world differences under ~5 points are noise.

**To complete:** confirm `sf2` (the search's "stuck" push 4 -> 2 N) and `sf2.5_d2auto` at 1024 worlds, with paired
seeds and success-vs-time curves:

```
pcia_usb_stall.py --variants "none;sf2;sf2.5_d2auto" --num_envs 1024
```

`search_force` is a controller parameter, so a win deploys without retraining.

### 7. Report corrections (`pcia_usb_report.md` section 4)

The end-to-end numbers mix two populations: episodes that register, and those ended by a false sink. Correction notes
are in place. Re-run section 4's table once item 1 is in, and report success-vs-time to 60 s: 40 s truncates the
payoff.

### 8. This repo's BNC (blocked)

**State.** Blocked on CAD: McMaster's STEP files 6641T31 and 4441N11 are not on the workstation.

**To complete:**

1. Put the two STEP files in `src/cable_assembly_sim/assets/data/bnc/`.
2. Run `scripts/build_bnc.py`.
3. Test `scripts/pcia_bnc_sweeps.py` on 64 worlds. It uses the push-and-twist base controller and records the collar
   angle.
4. Run the mode pipeline. `pcia_usb_modes.py` needs BNC regions and figures; the clustering itself is
   geometry-agnostic.

### 9. Later: train D2 with an improving estimate (plan milestone M4)

Fine-tune D2 from `model_1400` with episodes whose socket estimate jumps mid-episode to an error drawn from the
localiser's residuals. These are the paper's "pose update" sweeps applied to RL.

- This needs the GPU for hours, so run it overnight when the machine is free.
- The ceiling test (item 3) sizes the gain.

## Pitfalls

- **CUDA init fails under memory pressure.** With swap full, a ~200 MB host allocation before CUDA's first
  initialisation made `cuInit` fail with error 3. At times `cuInit` failed outright for ~20 min. Initialise CUDA
  first: `torch.zeros(1, device=...)`, as `Clearance` does. Use `gpu_slot.sh`, and run one heavy job at a time.
- **Not reproducible.** The simulation is not bit-reproducible across runs. Use >= 1024 worlds, the same seed, and
  report standard errors.
- **Measure to 60 s.** Report success by 25 / 30 / 40 / 60 s; recorded seat times give the curve.
- **"Seated at the end" can be below "ever seated".** Report both (item 2's bug).
- **Inference mode.** The env's tensors are inference tensors. Run env code under `torch.inference_mode()`, and
  autograd (registration) under `torch.inference_mode(False)` on clones.
- **Through-wall voids** come from false sinks (item 1), not from tapping as such.
- **The drive is slow:** ~0.2 MB/s. Work on local disk and rsync.
