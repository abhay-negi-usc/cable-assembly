# Active tapping (lead's workstream)

Goal: locate the socket laterally to < 1 mm in ~10 s with a few taps, each where the current hypotheses disagree
(the plan's idea 5), then hand over (lift, travel, spiral) as `LiftHandoff` does. Today's tap routine + registration:
~24 s, 2.6-3.4 mm median lateral, 27% < 1 mm (report sections 3-4).

## Design (2026-12-16)

- **Belief: a particle filter** over X, the measured plug's pose when the true plug is seated (socket x in-hand bias D),
  6 DOF, K particles per world, prior uniform about the env's believed socket (+-10 mm x y, +-12 mm z, +-10 deg).
- **Measurement model: a tap** = the plug descending vertically (world z) at its measured xy and orientation until the
  measured contact force (true contact force + 0.3 N noise + bias) passes 1.5 N for 2 steps; the observation is the
  measured plug origin's world z at the touch. Prediction under a particle: the socket's **top-surface heightmap**
  H(u, v) (from the clearance grids: the highest point of receptacle + panel under each (u, v), socket frame), the plug's
  tip-region points moved into the particle's socket frame: z_pred = max_j (H(p_j,xy) - p_j,z). Small-tilt approximation
  (descent along the socket z, no lateral drift); Gaussian likelihood, sigma 0.35 mm.
- **Tap choice:** candidates on a grid about the weighted mean; score = the weighted variance of the predicted contact
  height across particles (heights clipped 4 mm below the highest), i.e. where plate / panel / face / opening
  hypotheses disagree.
- **Stop:** the tip's lateral spread (weighted std) < 0.35 mm and height < 0.2 mm, or 8 taps, or the plug sank into the
  opening. Then the weighted mean (optionally refined by `Registrar` on the taps) -> `set_socket_estimate` ->
  `LiftHandoff`.
- Code: `src/cable_assembly_sim/pcia/active.py` (heightmap, particle filter), `scripts/pcia_usb_active.py` (the tap
  state machine in the env loop, evaluation like `pcia_usb_online.py`).

## Log

(results below as they come)
- **Measurement model checked** (CPU, `HeightMap` + `TapFilter.predict` at the TRUE pose, 4000 tap-phase contact rows
  of `logs/pcia/usb_sweeps/tap_s4_b0.npz` with 1.5-6 N): measured height minus predicted, median +0.02 mm; IQR
  -0.25..+0.26 mm overall, -0.16..+0.20 on the face, -0.41..+0.38 on the panel, -0.27..+0.42 in the opening; 93%
  within 1 mm (97% face, 88% panel / opening). Unbiased, but tails: the likelihood is a Gaussian (sigma 0.35) mixed
  with a 5% uniform outlier term over 20 mm (`TapFilter.update`). Script: scratch `check_tapmodel.py` (same logic is
  easy to redo: reset a K=1 filter at (R_D, p_D) from `ep_D`, predict at `meas_*`).
- Machine: from ~14:40 on 2026-12-16 cuInit fails (error 3) whenever free RAM is low; `scripts/gpu_slot.sh` now waits
  for a working cuInit before running a job.
- **v1 result** (64 worlds, 40 s, peck, K=1024, 8 taps max; `pcia_usb_active.py`): seated 25%, voided 1.6% (env
  taps: 16%), localised by 21 s median, 6.7 taps, lateral error 4.26 mm median (11% < 1 mm): worse than registration.
  Diagnosis: no world got "pinned" (lateral spread 1-7 mm after 8 taps), several estimates ended FARTHER than the prior
  (13-18 mm): the weighted mean of a multimodal posterior; particle depletion (a 6-D +-12 mm-height prior for 1024
  particles); 3 worlds never touched on the first descent (40 mm limit < start height + 10 mm socket z error).
- **v2** (`TapFilter.update` / `estimate` / `select` rewritten): the first tap SEEDS each particle's height from the
  observation (removes the +-12 mm height dimension); resample-move (systematic resampling when ESS < K/2, then 2
  Metropolis moves on the likelihood of ALL taps); the estimate is the posterior's MODE (densest tip-xy cluster,
  bandwidth 0.7 mm, then the mean within 1.5 mm) with the cluster's mass; tap choice = height variance + 4 x
  P(sink) (a Bayesian peck search), on a coarse 9x9 (+-10 mm) plus a fine 5x5 (+-1.5 mm) grid about the mode; stop when
  the mode's lateral std < 0.35 mm, height std < 0.2, mass > 0.8, or 10 taps; first descent up to 140 steps; per-phase
  step counts reported. Test: `logs/pcia/active/test_v2/` (log `logs/pcia/active_v2_test.log`).
- Inputs from the ideas review (`ideas.md` section 5) for v3: the needed accuracy is probably ~2 mm (D2 seats 89% from
  < 2 mm), so stop earlier; use the plug's resting tilt after the touch as a second observation; a sink is data, not a
  stop; solve the face plane (z, roll, pitch) per particle in closed form; touch at 1-1.5 N.
- **v2 result** (64 worlds, 40 s, peck; `logs/pcia/active/test_v2/`): seated 31.3%, lateral error median 2.12 mm (27% <
  1 mm, 48% < 2 mm), 8.1 taps, localised by 26.4 s, engaged while tapping 45%, voided 6%. Two problems: (1) a false
  "in the opening": the threshold (1.5 mm below the face: tip 4.7 mm) is the panel's level, so panel taps ended
  tapping (the env's false-sink trap again); (2) slow: per world 179 steps descending, 78 lifting, 230 moving (a move
  rarely met its 0.3 mm arrival tolerance before its 40-step cap) -> ~3 s a tap.
- **v3** (same file): in-opening only when the tip touches below 3.9 mm (1 mm under the panel); safe height = the
  particles' 98th weighted percentile of the surface + 1 mm (was: their max); two-speed descent (1.5 mm/step above
  the expected surface + 1.5 mm, 0.5 below; the first tap fast to the highest plate the prior allows); moves 2 mm/step,
  arrival within 1 mm (the touch's MEASURED xy is what the filter uses); stop at lateral std 1.0 mm (the ~2 mm
  target). **Result (64 worlds, 40 s): seated 46.9%** (peck search alone 33.2%, env taps + registration 25.8%), voided
  1.6%, slip 6%, lateral error 1.97 mm median (25% < 1, 51% < 2), 8.5 taps, localised by 23.7 s. Moves still 28 steps
  each: the env's 5 N force cap holds the arm spring's stretch to ~0.5 mm, so the hand moves ~0.5 mm/step in free air.
- **v4**: tap choice = information per step (score / (15 + distance / 0.5 mm)), candidate grid +-8 mm (7x7) + fine 5x5;
  the mode search batched over worlds; defaults K=512, 96 points; D2 mode resets its GRU and observation history when
  the hand-over ends ("fresh start", ideas.md idea 2); success by 25/30/40/50/60 s reported from the seat times.
  Running at 1024 worlds, 60 s, peck and D2: `logs/pcia/run_active_1024.sh` -> `logs/pcia/active/v4_1024/`.
- **v4 at scale** (1024 worlds, 60 s, peck; `logs/pcia/active/v4_1024/`): seated by 25 / 30 / 40 / 50 / 60 s: 22.9 /
  32.9 / 47.1 / 53.2 / 57.3% (seated at the end 46.8%); voided 7.9%, slip 7.6%; 8.6 taps, localised by 18.7 s median
  (v3 23.7), lateral error 2.73 mm median (19% < 1 mm, 40% < 2 mm; v3 on 64 worlds: 1.97 / 25% / 51%): the distance
  penalty trades accuracy for time. Peck alone at 40 s: 33.2%; D2 alone: 55.0%.
- **Ceiling** (`logs/pcia/ceiling/`, D2 from a +-1 mm / 0.5 mm / 3 deg / 7 deg-yaw start, no grasp bias, 512 worlds,
  60 s): **93.2% seated** (91.4% by 25 s, median 6.2 s to seat). An accurate estimate is worth ~38 points over D2's 55%.
- **Bug found**: 108 of 1024 v4 worlds seated (median 25 s) and lost it (79 unseated by the end, 18 voided, 11 slip).
  Suspect: the peck search's "stuck" rule on a plug that entered cleanly (its first touch is the floor, so it never
  "sinks" from it, pushes > 4 N, is judged stuck and lifted out), or a tap that seats without being recognised.
  Tracing: scratch `trace_active.py` -> `logs/pcia/active/trace_unseat.log`.
