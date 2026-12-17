# Tap routine workstream: notes (agent "tap-routine")

Living notes; newest results at the end of each section. Scope (from `../pcia_handoff.md`): port the tap-to-search
hand-over fix into the env (`src/cable_assembly_sim/newton_usb_cable/env.py`), validate it end to end, find why
tapping voids episodes, add a test.

Outputs: `sim/logs/pcia/tap_routine/` (local). All GPU jobs through `scripts/gpu_slot.sh`, outside the sandbox.

## Status

- [ ] 1. Hand-over fix in the env, behind `CableEnvCfg.tap_handoff`; optional closed-loop peck move behind a flag.
- [ ] 2. Validation with `pcia_usb_online.py --no_lift` (tap / register), env fix vs legacy.
- [ ] 3. Void diagnosis.
- [ ] 4. Test `tests/test_tap_handoff.py`.

## 1. The hand-over fix in the env (done, code)

Files: `src/cable_assembly_sim/newton_usb_cable/env.py` (backup of the version before: `logs/pcia/tap_routine/env_legacy_HEAD.py`,
= git HEAD 48a41fc).

New `CableEnvCfg` fields:

| Field | Default | What |
|---|---|---|
| `tap_handoff` | `"closed_loop"` | `"legacy"` = the old hand-over exactly. Only used with `tap_localize=True`. |
| `handoff_lift_steps`, `handoff_lift` | 7, 0.6 mm/step (net of the base push) | the lift (= LiftHandoff's effective 7 x +0.6 mm) |
| `handoff_tol`, `handoff_max` | 0.3 mm, 80 steps | travel ends when the believed plug is within tol of the estimate's axis |
| `peck_move` | `"counted"` | `"measured"`: every peck move closed loop (see below). D1/D2 trained with "counted". |
| `peck_tol`, `peck_move_max` | 0.5 mm, 30 steps | arrival for "measured" moves |

How it works:
- `_tap` marks the worlds it solved this step in `t_solved` (after `_tap_solve` -- or whatever replaced it, e.g.
  `TapRegistration.solve` -- has set the estimate). `_search` then calls `_handoff_start(t_solved)` (closed_loop
  only) *after* `_peck` ran, so the hand-over starts next step (this step's action was the last tap's dwell).
- `_handoff_start`: `s_phase = 4` (new: hand-over lift), `s_hand = True`, `s_cnt = s_k = s_contact = 0`.
- `_peck`, phase 4: lateral action 0, z action `+handoff_lift` (replaces base push + policy), for `handoff_lift_steps`
  steps; then phase 2 (move) with `s_hand`.
- `_peck`, phase 2 with `s_hand` (or any move with `peck_move="measured"`): the target is steered to the probe point
  (`step = clamp(goal - target_xy, 1 mm)`, no overshoot from the 3 mm lead), z held; the move ends when the believed
  plug `p_bel` is within tol of the goal (or the step cap); `s_off` = the plug's measured offset. The hand-over's lateral
  action replaces the policy's; a "measured" peck move adds to it (residual, as "counted").
- After the hand-over the spiral starts at k=0 from the measured offset (as LiftHandoff).
- A tap that sinks into the opening (`_tap`'s `sunk`) is unchanged: s_phase 3, push on. (Checked in section 3 whether
  those are really in the opening.)

Differences from `LiftHandoff` (script): the translation is overridden inside the env (rotations: see
`tap_hold_rotation` below); the travel commands the *target* toward the goal (LiftHandoff
commanded `-p_bel` offset per axis, which overshoots by the target's lead); the step is norm-clamped, not per axis.

### 1b. False "sunk", rotations (added after the ideas agent's finding, docs/pcia_notes/ideas.md 1.1)

The ideas agent found (CPU, from the lead's npz) that 43% of peck+registration episodes end their taps on a FALSE
"sunk" (`_tap`'s dwell: the hand-derived believed plug drops > 1 mm -> t_phase 4, s_phase 3, no fit), and that path
holds 100% of the tap voids; `_peck` has the same test (fires falsely in ~17.5% of D2's no-tap episodes per
d2-stalls). Things that read as a 1 mm drop: the plate's rim (plate z 4.90-6.20 in build_usb.py: a **1.3 mm** step to
the panel), a plug tilting on the face, the cable buckling (z_b is the *hand's* belief, not the plug). Real opening:
6.2 -> 3.4 mm (the latch tops) = 2.8 mm of free sinking, then the latch (1-3 N) under a 5 N cap.

New flags (all in `CableEnvCfg`):

| Field | Default | What |
|---|---|---|
| `tap_sink` | `"verified"` | in the opening only if the in-hand camera's plug (tip face's lowest corner, `_meas_tip`) drops > `sink_depth` (2.0 mm) with its axis within `sink_tilt` (8 deg) of the touch; a 1-2 mm drop extends the dwell by up to `sink_window` (10) steps; otherwise the tap is read normally (the next tap follows). `"legacy"`: as before. |
| `tap_hold_rotation` | True | zero the policy's rotation actions during the taps and the closed-loop hand-over (D2's passed through) |
| `peck_sink` | `"legacy"` | `"verified"`: the same test in `_peck` (a smaller drop: the probe goes on to "stuck", next point) |
| `peck_probe_max` | 0 (off) | > 0: a touched probe whose measured plug has not gone 0.3 mm deeper for this many steps counts as stuck |

`env.LEGACY_TAPS = dict(tap_handoff="legacy", tap_sink="legacy", tap_hold_rotation=False)` gives the old tap routine.
`t_falses` counts drops read as taps (verified mode).

`scripts/pcia_usb_online.py` (lead's file; minimal change, marked with a comment): `--env_taps {fixed,legacy}`
(default: `legacy` = `LEGACY_TAPS` when the script's own `LiftHandoff` runs, i.e. without `--no_lift`, so the old
commands reproduce the old numbers and the two hand-overs never both act; `fixed` = the env's defaults with
`--no_lift`), and `--env_set key=value ...` (any CableEnvCfg override, e.g. `peck_sink='verified'`). The result JSON
records `env_taps`, `env_set`, `env_tap`.

Bit-for-bit check: `scripts/pcia_tap_bitcheck.py` runs the env and, every step, the old (`env_legacy_HEAD.py`) and new
`_search` on the same snapshot of state, and compares actions and state (independent of simulation determinism).

## Log (chronological)

- 2026-12-16: read the handoff docs, env code, `pcia_usb_online.py` (`LiftHandoff`, `TapRegistration`).
- Hand-over in the env (section 1). Bit-for-bit check of that version (64 worlds x 700 steps, half the steps with a
  random residual action): `tap_localize=False` -> 0 action / state mismatches; `tap_localize=True, tap_handoff=legacy`
  -> 0 mismatches. (`logs/pcia/tap_routine/bitcheck.log.raw`)
- Coordinator relayed the ideas agent's false-sink finding; added section 1b (verified sink, probe timeout, rotations
  held). Re-run of the bit-check pending for the final code.

## 3. Void diagnosis

Script: `scripts/pcia_tap_voids.py` (peck search or `--policy`; `--localize none|tap|register`; `--taps fixed|legacy`;
`--set key=value` overrides). A hook on `env._artifacts` (inside `step`, after the physics, before the reset) keeps a
40-step ring buffer per world (tap / peck phase, the true tip pose in the true socket frame, tilt, spring force, true
contact force on the plug, target jumps, speeds, cable bend) and saves it when a world voids. It also logs every tap
"sink" exit with where the plug really was. Outputs: `logs/pcia/tap_routine/voids/*.json|npz`, logs in
`logs/pcia/tap_routine/logs/`.

### 3.1 Legacy tap routine (`--taps legacy`, peck, 256 worlds, 40 s, seed 7)

`scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_tap_voids.py --num_envs 256 --localize tap --taps legacy`

Seated 7.8%, voided 17.2%, slip 4.3% (cf. the lead's 1024-world 6.5 / 16.9 / 4%).

- **Tap "sink" exits: 109 of 256 worlds (43%); only 18 were really in the opening.** At the sink the plug was on the
  panel in 79, straddling the plate's edge in 11, on the plate in 1. The panel ones are mostly the cable's give (the
  hand-derived height drops > 1 mm under the dwell's push), not the rim. Outcomes: opening -> 17 seated; panel ->
  40 void, 38 timeout; edge -> 3 void, 8 timeout.
- **Voids: 44 = 40 "through wall" + 3 non-finite + 1 kicked; 43 of 44 after a false sink** (the 3 non-finite rows
  show the post-heal state, so their phase "tap-descend" is the restarted episode; their history before shows the
  same pattern). All in s_phase 3 ("done": the base push on, nothing else).
- **What the voids are:** not SDF artifacts. Pressed indefinitely on the panel through 25 mm of cable, the plug folds
  over: tilt 40-60 deg (cable bend 35-40 deg), and its tip walks outward from ~14 mm (where it sank) to 47-55 mm,
  past the panel's outer edge (PANEL_R[1] = 45 mm), and tips over it: tip z 4.2-4.5 mm < the 4.5 mm "through wall"
  threshold (which assumes the plug is over the pocket). The non-finite ones flipped past 90 deg (tilt 91-102 deg)
  before blowing up; the kicked one pressed at 4.2 N at r 32 mm with 26 deg tilt until a 13.6 N contact spike.
  Sink -> void took 1.5-28 s.
- Of the worlds whose taps ran to the fit (54%): seated 2.2% (the broken hand-over), voided 0.7%.

### 3.2 New tap routine, first cut (`--taps fixed`: closed-loop hand-over, verified sink at 2.0 mm, rotations held)

Same 256 worlds (seed 7): **seated 19.5%** (legacy 7.8%), **voided 9.8%** (17.2%), slip 3.5%; taps ran to the fit in
78% (54%); of those, seated 15.6% (2.2%: the hand-over), voided 1.0%. 81 drops were read as taps instead of sinks.
But 28 "verified" sinks still ended on the panel (tip 0.1-0.8 mm above it, r 13.5-18 mm), mostly the same worlds at
the same steps as legacy, and they gave 22 of the 25 voids (same fold-over pattern). A drop of > 2 mm of the
camera-measured lowest corner means the touch registered ~1 mm *above* the plate's top: something other than the
plug's face touched first (the plug's side on the rim's corner? the cable?) and the plug then slid down the rim's
side onto the panel. Being checked with a full per-step log (`--full_log`, `scripts/pcia_tap_sinks.py`).

### 3.3 No taps (peck search, 256 worlds, 40 s, seed 7)

Seated 39.1%, voided 1.6%, slip 4.7%. All 4 voids: `_peck`'s own false sink (s_phase 3 on the panel), then the same
fold-over off the panel's outer edge (tilt 40-50 deg, tip r 48-51 mm). **So every through-wall void seen, with or
without taps, is a plug left pressing after a false sink that folds over and walks off the 45 mm panel.** The
`_artifacts` "through wall" test (tip z < 4.5 mm, tip r > 1.2 mm) was meant for the pocket; it also fires for a plug
hanging over the panel's outer edge. These are task failures, not simulation artifacts (suggestion for the base env's
owner: add `tip_r < PANEL_R[0]` to through-wall, and count the rest as failures).

### 3.4 What a false sink looks like (full per-step log of 3.2's run; `scripts/pcia_tap_sinks.py`)

`scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_tap_voids.py --num_envs 256 --localize tap --taps fixed --full_log --tag _full`
then `./run_usb.sh python scripts/pcia_tap_sinks.py logs/pcia/tap_routine/voids/peck_tap_fixed_40s_full_s7_full.npz`.

47 sink exits: 20 into the opening (19 seated), 27 on the panel (21 voided, 5 timed out, 1 slip).
- **False ("panel"):** at the touch the plug straddles the plate's rim (its corners at r 8-20 mm, true lowest corner
  6.0-6.6 mm: on the rim), then slides off onto the panel: true drop 0.7-1.8 mm, but the camera-measured drop along
  the (tilted) estimate's axis reads 2.0-2.4 mm, past the 2.0 mm threshold. The true tip moves **1.1 / 2.4 / 4.0 mm
  sideways** (p10 / 50 / 90) between the touch and the exit; the tilt changes by ~1.4 deg (not a usable signal).
  15 steps later the measured drop is at most 3.6 mm (p90 3.0).
- **Real ("opening"):** the tip moves **0.01 / 0.05 / 0.98 mm** sideways; the measured drop 15 steps after the exit is
  3.4-7.6 mm (p10 4.0). They go down ~0.25 mm a step (1.1-2.8 mm by the dwell's 6th step).
- Threshold scan (verified within 21 dwell steps): drop > 2.5 mm with the tip's lateral motion since the touch
  < 1.5 mm: 20/20 real, **0/27 false**; depth alone needs > 3.5 mm and loses 2/20 real.

Revised `tap_sink` / `peck_sink` "verified": `drop > sink_depth (2.5 mm) and lateral < sink_lateral (1.5 mm) and turn <
sink_tilt (8 deg)`, or `drop > sink_sure (4 mm)` whatever else (nothing but the opening is 4 mm below a touch; this
also keeps a seated plug from ever being treated as a probe). The dwell is extended (up to 15 steps) once the drop
passes `sink_pend` (0.5 mm) while it may still verify. Lateral = the camera-measured tip face centre in the estimate
frame (the bias is constant, so differences are true).
