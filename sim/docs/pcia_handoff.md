# PCIA on the cable task: handoff (start here)

Living document: whoever works on this updates it as they go, so that another agent can pick up. Last update: see
the "Log" at the end. Results so far are in `pcia_usb_report.md`; the method is the RCIM paper's
(`/home/rp/abhay_ws/rcim-assembly-paper/latex/sections/methodology.tex`); the env is described in
`usb_cable_handoff.md` (read it first if you have not). The plan is the Claude Doc "PCIA-CAD for cable assembly:
implementation plan" (https://claude.ai/artifact/NHAEsDbuSnB9VznAnUK3tN).

## Where things stand (2026-12-16)

- Contact sweeps (5.7 M steps), the paper's contact-mode analysis, nominal/adverse test and mode graph: done
  (report sections 1-2).
- Idea 1, contact registration of the socket against the CAD clearance (`pcia/register.py`): solves height and tilt,
  halves the lateral error (to ~3 mm median, 27% < 1 mm); the misses are missing information, not the optimiser.
- End to end (`scripts/pcia_usb_online.py`, 40 s, 1024 worlds): with the hand-over fixed, taps + registration seat
  25.8% (peck search) / 16.7% (D2) against 11.5% / 10.6% for the env's tap fit, but no tapping at all seats 33% / 55%.
  Taps cost ~24 s and void 8-17% of episodes (simulation artifacts).
- The env's tap-to-search hand-over is broken (no lift; open-loop `s_off` in `_peck`); fixed only in
  `pcia_usb_online.py`'s `LiftHandoff`, not yet in the env.

## Rules for working here (all agents)

- **GPU jobs only through `scripts/gpu_slot.sh`** (2 slots): `scripts/gpu_slot.sh ./run_usb.sh python ...`. One 12 GB
  GPU, ~8 GB free RAM, swap full: three simulation processes at once ran the machine out of memory.
- **Run GPU commands outside the command sandbox** (the sandbox blocks CUDA: "CUDA driver initialization failed",
  Warp "CUDA error 3"). Initialise CUDA before any large host allocation (`torch.zeros(1, device="cuda:0")` first;
  `pcia.clearance.Clearance` does it).
- Use `.venv-usb` via `./run_usb.sh` (run from `sim/`). Small runs first (64 worlds) before 512-1024.
- Data and outputs: `sim/logs/pcia/<topic>/` (local disk, gitignored). The external drive
  (`/media/rp/Elements1/abhay_ws/cable-assembly/pcia/`) is very slow (~0.2 MB/s): do not work on it; the lead syncs
  it with rsync at the end.
- Do not commit (the user commits). Do not edit files another workstream owns (table below); add new files instead.
- Write your notes in `docs/pcia_notes/<your topic>.md` as you go: what you ran (exact command), what came out (numbers),
  what you concluded, what is next. Keep them so another agent could continue from them alone.

## PAUSED 2026-12-16 ~16:45: the machine was handed back for robot-cell testing

All PCIA jobs and agents were stopped at the user's request (nothing of ours runs; GPU free). Committed on
`RL-sim-testing` (2026-12-16): the `pcia` package (not `register_v2.py`), the scripts that produced the reported results,
`gpu_slot.sh`, `tests/test_pcia.py`, these docs and notes; checked to import and pass the CPU tests against the
committed `env.py`. **Left uncommitted** (unverified or unfinished): `newton_usb_cable/env.py` (tap-routine's +193
lines) with `tests/test_tap_handoff.py` and `scripts/pcia_tap_{bitcheck,voids,sinks}.py`; `pcia/register_v2.py`,
`scripts/pcia_usb_register_eval2.py`, `scripts/pcia_cable_sensor*.py` (drafts, never run); `scripts/pcia_bnc_sweeps.py`
(untested: the BNC CAD is missing). `pcia_usb_online.py` works with or without the uncommitted env flags.
Data since the first sync is only local in `sim/logs/pcia/` (not yet rsynced to the external drive: run
`ionice -c3 rsync -a --exclude d2 sim/logs/pcia/ /media/rp/Elements1/abhay_ws/cable-assembly/pcia/` when the PC is
free). Where each workstream stopped, and how to resume:

| Workstream | State at the stop | Resume with |
|---|---|---|
| Active tapping (lead) | v4 done at 1024 worlds, peck, 60 s: seated by 40 s 47.1% (peck alone 33.2%, D2 55.0%), lateral 2.7 mm median. v4 with D2 + fresh start NOT run. Open bug: 10.5% of worlds seat and then lose it (79/1024 unseated by the end); trace script written (scratch, below), not run | `pcia_notes/active_tapping.md` (last two entries); rerun the trace `logs/pcia/active/trace_active.py` (the tap-model check: `logs/pcia/active/check_tapmodel.py`), then `logs/pcia/run_active_1024.sh` (policy half) |
| Ceiling (lead) | D2 from +-1 mm: 93.2% (by 25 s 91.4%). +-2 / +-3 mm and the peck-search rows NOT run | `logs/pcia/run_ceiling.sh` (skip the finished `policy 1`) |
| tap-routine (agent) | **Uncommitted edits in `newton_usb_cable/env.py` (+193 lines): `tap_handoff`, `tap_sink`, `tap_hold_rotation` flags, `LEGACY_TAPS`; compiles; the final form is NOT re-verified.** Findings: every through-wall void, with or without taps, is a plug left pressing after a FALSE sink, which folds over and walks off the panel's 45 mm edge; a "verified sink" rule (drop > 2.5 mm, lateral < 1.5 mm, turn < 8 deg, or > 4 mm) was being tested | `pcia_notes/tap_routine.md` sections 1-3.4; before ANY training run: `scripts/pcia_tap_bitcheck.py` (tap_localize=False must be bit-identical to HEAD; note the sim is not bit-reproducible across runs on the GPU, see d2_stalls) and `pytest tests/test_tap_handoff.py tests/test_newton_usb_cable.py`; or revert with `git diff`/`git checkout` of that file |
| d2-stalls (agent) | Screen 1/2 at 256 worlds, 40 s: baseline 52.3/55.1% (two repeats: **the sim is not bit-reproducible; 256-world differences under ~5 points are noise**); d2auto (retreat, resume the spiral if depth < 3 mm) 57.4%; sf2.5 (the search's "stuck" push 4 -> 2.5 N) 57.4%; sf2 59.0%. Not run at 1024 | `pcia_notes/d2_stalls.md`; `scripts/pcia_usb_stall.py --variants "none;sf2;sf2.5_d2auto" --num_envs 1024` |
| modes (agent) | Done (stable 5-mode partition with min_samples 30; face vs shell online ~0.95 from position) | - |
| ideas (agent) | Done (`pcia_notes/ideas.md`) | - |
| cable-sensor (agent) | Just started (data loading / script skeleton `scripts/pcia_cable_sensor*.py`); no results | its brief: `pcia_notes/cable_sensor.md` header |
| registration-v2 (agent) | Started: `pcia/register_v2.py`, `scripts/pcia_usb_register_eval2.py` written, not smoke-tested | `pcia_notes/registration_v2.md` |

Machine notes: GPU jobs through `scripts/gpu_slot.sh` (3 slots, waits for >= 4 GB free RAM and a working cuInit);
with swap full, CUDA's initialisation failed for ~20 min at a time this afternoon.

## Workstreams

| Topic | Owner | Owns (may edit) | Notes |
|---|---|---|---|
| Active tapping: choose taps where registration's candidates disagree (plan idea 5) | lead | `src/cable_assembly_sim/pcia/*`, `scripts/pcia_usb_active.py`, `scripts/pcia_usb_online.py` | `pcia_notes/active_tapping.md` |
| The env's tap routine: hand-over fix into the env, why tapping voids episodes | agent "tap-routine" | `src/cable_assembly_sim/newton_usb_cable/env.py` (tap / peck code), new tests | `pcia_notes/tap_routine.md` |
| D2's failures and a stall-triggered retreat around D2 (no retraining) | agent "d2-stalls" | new `scripts/pcia_usb_stall.py` | `pcia_notes/d2_stalls.md` |
| Modes: pose-weighted clustering, the robot's wrench moved to the plug frame | agent "modes" (done) | `scripts/pcia_usb_modes.py`, `scripts/pcia_usb_mode_class.py` | `pcia_notes/modes.md` |
| Independent review and new ideas | agent "ideas" (done) | nothing (read-only) | `pcia_notes/ideas.md` |
| The cable's deflection (in-hand camera) as the contact / force sensor, vs the wrench at env and hardware noise | agent "cable-sensor" | new `scripts/pcia_cable_sensor*.py` | `pcia_notes/cable_sensor.md` |
| Robust registration (posterior mean, gate) and registering D2's own failed contacts for a retry | agent "registration-v2" | new `pcia/register_v2.py`, `scripts/pcia_usb_register_eval2.py` | `pcia_notes/registration_v2.md` |

## Key files

| File | What |
|---|---|
| `src/cable_assembly_sim/pcia/contact.py` | True contact wrench on the plug per world (solver constraint forces) |
| `src/cable_assembly_sim/pcia/clearance.py` | CAD clearance c(T) of the plug in the socket frame [mm]; SO(3) helpers |
| `src/cable_assembly_sim/pcia/register.py` | `Registrar`: multi-start registration of socket + in-hand bias against c |
| `src/cable_assembly_sim/pcia/modes.py` | The paper's cone descriptor + HDBSCAN |
| `scripts/pcia_usb_sweeps.py` | Contact sweeps (scripted / tap / policy) |
| `scripts/pcia_usb_modes.py`, `pcia_usb_mode_class.py` | Mode clustering; nominal/adverse, recovery, mode graph |
| `scripts/pcia_usb_register_eval.py` | Registration on recorded sweeps, offline |
| `scripts/pcia_usb_online.py` | End to end: taps + registration (or the env's fit) + peck / D2; `LiftHandoff` |
| `sim/logs/pcia/usb_sweeps/*.npz` | Sweeps: `rows` (columns in `cols`), per-episode `ep_*` |
| `sim/logs/pcia/d2/model_1400.pt` | D2 (local copy) |

## Log

- 2026-12-16, lead: sweeps, modes, registration, end-to-end comparison, hand-over bug found and fixed in the script
  (report sections 1-4). Agents launched for the workstreams above.
- 2026-12-16, ideas: review + 14 ranked ideas + next-5-experiment order in `pcia_notes/ideas.md`. Key finding (CPU
  re-analysis of `usb_online_handoff/*.npz`): 43% of tap episodes end the taps on a false "sunk" (estimate unchanged,
  search ended) and cause 100% of the tap voids; the registered 54% have median 1.05 mm lateral error and 0 voids.
- 2026-12-16 ~15:45, lead: forwarded the false-sink finding (and "zero D2's rotations during taps") to tap-routine,
  which owns the fix in env.py. Started the "ceiling" test (`logs/pcia/run_ceiling.sh` -> `logs/pcia/ceiling/`): D2 and
  the peck search, 512 worlds, 60 s, starting errors shaped like registration's residual (`pcia_usb_online.py --err
  XY 0.5 3 7 0`, XY = 1, 2, 3 mm): what accuracy the localisation actually needs. Active tapping: measurement model
  validated; v1 filter (mean estimate, no seeding) stayed spread (4.3 mm median); v2 (first tap seeds the particles'
  height, resample-move with Metropolis on all taps, mode estimate, sink-seeking tap choice) on test
  (`pcia_notes/active_tapping.md`). Report section 4 carries a correction note pointing at the ideas re-analysis.
- 2026-12-16 ~16:30, modes: done (`pcia_notes/modes.md`, all CPU). Pose weight 0.2-0.4 takes the seated rows out of
  the face modes but merges the face's edge modes. The pooled instability is the face's continuum: `min_samples` 30 gives
  a stable 5 (face 90% + four shell walls, ARI 0.98-0.99, `logs/pcia/modes_all_ms30`). The hand wrench moved to the plug
  is exact without noise (force cos 1.000, torque 0.999), but at the env's 0.3 N noise the 88 mm lever arm buries the
  torque (no clusters, k = 1). Online, face vs shell reaches ~0.95 balanced from pose and history (tip drop since first
  contact > 1 mm alone: 0.92); the wrench adds 1-2 points. Controller-facing table at the end of the notes.
- 2026-12-16 ~16:50, lead: active tapping v3 (64 worlds, 40 s, peck) seats 46.9% (peck alone 33.2%); v4 at 1024 worlds
  running (`logs/pcia/active/v4_1024/`). GPU wrapper: 3 slots + a >= 4 GB free-RAM gate. modes agent done (stable
  5-mode pooled partition with min_samples 30; face vs shell detectable online at ~0.95 from position, not wrench);
  `pcia.modes.cluster` now takes min_samples / mcs_frac. Launched agents cable-sensor and registration-v2.
