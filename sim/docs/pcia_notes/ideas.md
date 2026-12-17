# Independent review and new ideas (workstream "ideas")

Owner: agent "ideas" (read-only on code; this file only). Date: 2026-12-16, written against the working tree at ~16:00
(env.py already carries the tap-routine agent's `tap_handoff` changes) and the four other notes in this folder.
**No simulation was run.** Section 1's numbers are CPU re-analyses of result files that already exist
(`sim/logs/pcia/usb_online*/*.npz`, the offline `register_eval/*.json`, D2's 2048-episode failure JSON). The snippet
that reproduces them is at the end of section 1.

## 0. Summary

**Critique, the five points that change conclusions**

1. **Tapping splits into two populations, and the report mixes them.** In 43% of the peck+registration episodes, the
   taps end early on a false "sunk" reading. That path never registers anything (the estimate is unchanged in 100% of
   them), stops the search, and leaves the plug pressing at the cap. It produces **all** of the tapping voids
   (164 of 164). The other 54% are registered: **median 1.05 mm, 48% under 1 mm, 0 voids**, but they finish at a median
   28.8 s. The report's "3.1 mm, 28% < 1 mm" and "taps provoke simulation artefacts" both come from this mix (C1).
2. **The 40 s budget truncates the estimate's payoff.** Registered estimates under 1 mm seat 73-75% when they arrive
   before 30 s, 37% at 30-35 s and 2% at 35-40 s. Every condition's P(seated by t) is still rising at 40 s (C2).
3. **"D2 + registration = 16.7%" measures the protocol, not the estimate.** D2's rotation actions pass through the taps
   unmasked, its GRU carries 24 s of out-of-distribution history, and the socket estimate jumps mid-episode, which
   never happened in training. With the same taps, D2's estimates are worse than the peck search's (1.51 vs 1.05 mm),
   and 22% of D2 episodes never finish tapping (2.7% with the peck). When D2 starts fresh with a prior error under
   2 mm, it seats 89% (C3).
4. **Registration has heavy tails.** Offline, its lateral p90 (11-13.5 mm) is worse than the prior's (9.0 mm). Online,
   14-25% of registered estimates end up worse than the prior. The min-loss pick of an ambiguous fit is arbitrary, and
   nothing gates it (C5).
5. **The sensing is optimistic for hardware.** Contact flags come from the true plug contact force with 0.3 N noise.
   The paper's own iiwa reads about 2 N in free space after compensation, and the paper cuts at 4 N. The camera is
   noise-free with no lag, and the clearance field is the simulator's own mesh (C8-C10).

**Ideas, top 5** (section 3 has all 14)

1. **Fix the false-sink exit** in the taps and the peck search. Expected: tapping voids 16% -> ~0; +40% of tap
   episodes registered; D2's no-tap baseline gains too.
2. **Fresh-start hand-over to D2**, plus an "estimate ceiling" evaluation. Expected: D2 ~75-80% from today's
   registered estimates, against 55%. This is the paper's 73.6 -> 88.1 analogue.
3. **The cable as the force sensor.** The in-hand camera's deflection (bias-free relative to the free-hanging pose)
   detects contact at about 0.1-0.3 N and gives the force direction. It replaces the iiwa wrench, which won't detect
   1 N on hardware.
4. **Lateral information in under 8 s.** One face tap, then radial "rim scans" below the face level (the plate's side
   wall plus free space), then a tilted-plug corner stylus on the opening's walls (fine stage, referenced to the
   opening).
5. **D2 fine-tuned with mid-episode estimate jumps** drawn from registration's residuals (the paper's sweep trick
   applied to RL). Before that, cheaply test **registration on D2's own failed contacts + retry**: maybe no taps at all.

## 1. New evidence from the existing result files

### 1.1 How the taps end (peck + registration, fixed hand-over; `usb_online_handoff/peck_register_x1_s7.npz`, 1024 worlds, 40 s)

| Group | Share | Localised at p10 / 50 / 90 | Seated | Voided | Timed out | Lateral error |
|---|---|---|---|---|---|---|
| Tap "sunk" exit (estimate unchanged) | 42.9% | 4.8 / 10.7 / 22.3 s | 13.9% | 37.4% (= **100% of all voids**) | 45.8% | the prior's (5.9 mm median) |
| Registered (all 16 taps) | 54.4% | 22.0 / 28.8 / 36.0 s | 36.4% | **0.0%** | 61.2% | median **1.05 mm**, p25 0.47, p75 2.68, p90 7.68; 48% < 1 mm, 69% < 2 mm; 13.8% worse than the prior by > 0.5 mm |
| Never finished | 2.7% | - | 0 | 0 | (96% slipped) | - |

The same split for **D2 + registration** (`policy_register_x1_s7.npz`): sink exit 39.2% (96% of the voids), registered
39.2% (median 1.51 mm, 37% < 1 mm, **25% worse than the prior**), never finished **21.7%**.

The mechanism is `UsbCableEnv._tap`'s sink branch (env.py, `sunk = dw & (self.t_h0 - z_b > cfg.search_sink)`, then
`ph = 4` and `s_phase = 3`, ~l.551-556). A 1 mm drop during the dwell ends the localisation **without**
`_tap_solve` and marks the peck search done. Two things read as a 1 mm drop:
- the plate's rim (the panel is 1.3 mm lower; the rays bisect for exactly that edge);
- a plug tilting or buckling on the face under the dwell's push to the 5 N cap (d2-stalls measured 0.9-2.1 mm of
  false depth on the face).

After that, the plug presses wherever it is for the rest of the episode, and the void detector (`_artifacts`: through
the wall, floor, or kicked) eventually fires. Only 13.9% of these episodes are truly in the opening. The peck search
has the same branch (`_peck`, `sunk = probe & s_touched & (s_h0 - z_b > search_sink)`, ~l.684-687). d2-stalls found it
fires falsely in **17.5% of D2's no-tap episodes** (face_done 9.9%, off the plate 7.6%).

### 1.2 The budget truncates the payoff

| Registered, estimate < 1 mm, localised at | n | Seated by 40 s |
|---|---|---|
| < 25 s | 63 | 73% |
| 25-30 s | 92 | 75% |
| 30-35 s | 71 | 37% |
| 35-40 s | 43 | 2% |

Seating follows localisation by a median 5.1 s (p90 7.8 s). P(seated by t) for the no-tap baselines:

| t [s] | 10 | 15 | 20 | 25 | 30 | 40 |
|---|---|---|---|---|---|---|
| D2 | 21% | 34% | 42% | 47% | 51% | 55% |
| Peck search | 6% | 12% | 18% | 21% | 25% | 33% |

Both are still rising at 40 s. The 70 s run (legacy hand-over) has voids rising 16% -> 23%: that is time spent pressing
after a false sink.

### 1.3 What an estimate is worth: the no-tap runs binned by the prior's lateral tip error

All runs use seed 7, so the error draws are identical across runs (identical bin counts) and the comparisons are paired.

| Prior lateral error | n | D2 seated | Peck seated |
|---|---|---|---|
| 0-2 mm | 63 | **89%** | 83% |
| 2-4 mm | 173 | 65% | 71% |
| 4-6 mm | 298 | 56% | 41% |
| 6-8 mm | 277 | 55% | 13% |
| > 8 mm | 213 | 35% | 3% |

Applied to the registered episodes' error distribution (69% / 13% / 5% / 4% / 9% in these bins), a **fresh 40 s
start** from the estimate would give roughly **D2 78%, peck 69%**, against 55% / 33% today. This is rough:
- the bins carry full z and tilt error, which registration also removes, so it is probably conservative;
- the 0-2 mm bin is small (SE ~4 pts);
- the error is not independent of the episode's other draws.

This is the cable-task analogue of the paper's RL 73.6% -> 88.1% with its estimate.

### 1.4 D2 after the same taps does worse than the peck search

| After the taps: estimate < 1 mm, localised at 15-30 s | Peck seated | D2 seated |
|---|---|---|
| | 72-75% | 54-56% |

D2's registered estimates are worse too (1.51 vs 1.05 mm; 25% vs 14% made worse than the prior), from the same tap
routine. The difference: D2's rotation actions act during the taps. The base `_apply_action` applies `a[:, 3:6]`;
`_tap` overwrites only `a[:, 0:3]`; and `pcia_usb_online.py` calls `policy(obs)` every step (~l.261). The tap-routine
agent's new env hand-over also keeps "the policy's rotation residual".

### 1.5 Which errors D2 cares about

From D2's 2048-episode failure JSON (`.../2026-11-17_15-03-14/model_1400_failures_n2048.json`), success by thirds of
each error, low / mid / high:

| Error | Low | Mid | High |
|---|---|---|---|
| sock_y | 66.5 | 57.4 | 45.7 |
| sock_pitch | 63.7 | 59.7 | 46.6 |
| sock_x | 61.9 | 58.7 | 50.1 |
| sock_z | 60.2 | 59.4 | 49.8 |
| sock_yaw | 59.5 | 55.3 | 55.1 |
| sock_roll | 56.7 | 59.9 | 53.4 |
| grasp_* | 54-59 throughout | | |

So y and pitch matter most (the 5 mm-wide opening; pitch tilts the 12 mm-long axis by 1.5 mm at 7 deg). Yaw and roll
are absorbed by the cable's compliance.

### 1.6 Registration's tails, offline (`usb_sweeps/register_eval/tap_s4_b0.json`, 256 episodes)

- Lateral p90 is 11.4 mm (12 s) and 13.5 mm (18 s), against the prior's 9.0 mm.
- Lateral mean is 5.3 / 4.9 mm, against the prior's 5.7 mm.
- |z| p90 at 12 s is **17.9 mm**, against the prior's 9.8 mm (1 N single-step contact threshold; 1.5 N x 2 steps gives
  1.5 mm).
- The median got worse from 18 s to 25 s (2.84 -> 3.42 mm): more data should not hurt.

### Reproduce (CPU, seconds)

```
cd sim/logs/pcia && ../../.venv-usb/bin/python - <<'EOF'
import numpy as np
d = np.load('usb_online_handoff/peck_register_x1_s7.npz')   # outcome: 0 timeout, 1 seated, 2 slip, 3 void
o, lt, el, e0, ts = d['outcome'], d['loc_t'], d['err_loc'], d['err0'], d['t_seat']
loc = lt > 0; sink = loc & (abs(el - e0) < 0.05); reg = loc & ~sink
for name, m in (('sink exit', sink), ('registered', reg)):
    print(name, m.mean(), [(o[m] == k).mean() for k in (1, 2, 3, 0)], np.percentile(el[m], [25, 50, 75, 90]))
EOF
```

## 2. Critique

| # | What is weak or wrong | Evidence | Consequence | Fix |
|---|---|---|---|---|
| C1 | **False-sink exit** in `_tap` (and `_peck`): any 1 mm drop = "in the opening", localisation and search over, then press at the cap. The rim's 1.3 mm step, the shell recess (0.66 mm), tilt and buckling all trigger it. | §1.1: 43% of tap episodes; 100% of tap voids; 13.9% seat. d2-stalls: 17.5% of D2 no-tap episodes. | "Taps void 8-17%" is a logic path, not a physics artefact. Registration was evaluated on 54% of episodes, reported over 100%. The no-tap baselines are also depressed. | Idea 1. |
| C2 | **Single 40 s budget** (D2's training length) for methods with very different time profiles. | §1.2. The payoff of registration is cut off for the 42% of sub-mm estimates arriving after 30 s. | Rankings flip with the budget; "below no tapping" is a budget statement. | Report P(seated <= t) to 90-120 s and success at equal cycle time; define the real objective (success within T_max, or E[time]/P with retries). |
| C3 | **D2 + taps is confounded**: rotation actions unmasked during taps; GRU/history/last action full of tap steps; the socket estimate jumps mid-episode (never in training); `pos_bounds` +-30 vs the trained +-16 mm. | §1.4; 22% never finish taps (2.7% peck); the policy's estimate quality is worse with the same taps. | The 16.7% says nothing about the estimate's value to D2 (§1.3 says ~78%). | Idea 2 (fresh start) and idea 7 (train with jumps). Zero `a[:, 3:6]` while `t_phase < 4` and during the hand-over. |
| C4 | **The error metric is lateral tip error only.** Yaw is never reported. The plate is circular, so face and rim carry *no* yaw information, and its 180-deg symmetric opening gives mirror-ambiguous wall contacts. Pitch is not in the headline but matters as much as y (§1.5). | `pcia_usb_register_eval.py` has `yaw_error` but the report shows only lateral, z, tilt. | An estimate can be "< 1 mm" and still not insertable, or vice versa. | Report per-DOF errors in the socket frame. Add an *insertability* metric: the paper's own nominal/adverse test applied to the estimate (from the estimated pre-insertion pose, is the straight insertion clear in the true clearance field?). Then success of an oracle controller at that error. |
| C5 | **Registration has no consistency gate, and its aggregation is arbitrary in ambiguous cases.** `Registrar.fit` keeps the min-loss guess (register.py l.110). Guesses roam to 1.5x the bounds (l.106). The quadratic prior (`w_prior=0.02`) is too weak to hold an uninformed fit near the prior. 48 contact rows are subsampled uniformly in time, which dilutes the few informative rows. | §1.6: p90 worse than the prior; the 18 s -> 25 s regression; 14-25% online made worse; the trim result (dropping rows hurt). | The tail lands the spiral or D2 10+ mm away, and those episodes fail (5-8 mm bin: 6-13% seat). | Idea 6: posterior mean over near-best guesses (the paper's hook step), a gate (keep the prior when the candidates disagree), all rows or information-weighted rows, clamp to the prior's support. |
| C6 | **"Estimates under 1 mm seat 52%"** understates; **"3.1 mm median"** overstates the error. | §1.1-1.2: registered median 1.05 mm; sub-mm seats 73-75% with time left. | The plan's next step ("make taps cheap") is right, but the target accuracy and the value are mis-set. | Re-state the report's section 4 with the split. |
| C7 | **The mode-analysis claim "D2's in-the-opening failures (9%) are nominal stalls"**: d2-stalls found only 2.5% are in the opening; 6.3% are off the plate (tilted, above the failures script's 5.0 mm panel cut), mostly after a false sink. | `d2_stalls.md`, task 1 table. | The "stall-triggered retreat" remedy targets ~2.5%, not 9%. The false sink is the bigger lever (C1). | Fix `newton_usb_cable_failures.py`'s panel classification (use the tip's radius > 11.6 mm, not height). |
| C8 | **The wrench sensor is ~7x optimistic.** The env uses 0.3 N noise + 0.3 N bias. The paper's own iiwa "still reads about 2 N in free space" after load compensation, so the paper zeroes wrenches under 4 N (methodology, "Wrench augmentation"). Here touch is 1 N, contact 1.5 N, stuck 4 N, cap 5 N. Also, the registration's contact flag uses the **true plug contact force** (`pcia_usb_online.py` l.68, `PlugContactWrench`), not the hand's wrench: cable-on-panel contacts and hand inertia are excluded by construction. | | On the iiwa's joint torques, the touch/stuck logic and the contact labels would not work as specified. | Idea 3 (camera deflection) or a wrist F/T sensor. Re-run the key comparisons with wrench noise 1 N, bias 2 N. |
| C9 | **The camera is ideal**: constant bias, no per-frame noise, no latency, no occlusion. On hardware the bias varies with the plug's pose in view, and 50-100 ms latency at 8-16 mm/s descent is 0.4-1.6 mm. | `_observe_poses` adds only R_D, p_D. | Registration's ~0.1 mm loss floor and "contact rows at c = 0 +- 0.03 mm" are sim-only. | Offline: add 0.2 mm / 0.3 deg noise and a 2-step lag to the sweeps' `meas_*` and re-run `register_eval`. |
| C10 | **Zero model error**: the clearance field is built from the same meshes the simulator collides with (`clearance.build_fields`). On hardware: plate radius tolerance, rim chamfer, plate-to-opening concentricity (a panel-mount housing vs its connector: likely +-0.2-0.5 mm). | | The rim locates the *plate*, not the opening, so rim-based accuracy is capped by concentricity. | Register against a perturbed field (plate r +0.2 mm, plate offset 0.3 mm, face +0.2 mm). Make the fine stage opening-referenced (idea 4b). |
| C11 | **Taps press to the 5 N cap** (`_tap` dwell `-0.5`, "to the 5 N cap: through a latch"). Along the cable the pads hold 2 mu N = 5.4 N at mu 0.15, N 18 N, so a 5 N tap at low mu is ~93% of the holding force, 16 times. | `UsbCableEnv._slip` / `grasp_load` (along-cable cap 2 mu N), `CableDomainCfg.pad_mu` (0.15-0.8), `grip_force` 18-22 N. | Slip risk per tap on hardware (camera-measured plug keeps registration right, but 6 mm cumulative slip fails the episode). | Taps at 1-1.5 N (the latch is irrelevant on the face); the camera's conformance shows the touch earlier (idea 3). |
| C12 | **Underpowered or odd evaluations**: in-hand bias estimation judged on 32 episodes (SE of a median ~0.5 mm); the offline eval's "rows before the plug first engages the opening" uses true state (a mild oracle); a single error scale (x1.0, a uniform box: many corner cases). | Report section 3 bullets; `register_eval` docstring. | Decisions made on noise; "tapping loses" may hold only at full error. | >= 256 episodes for ablations. Evaluate at scales 0.5 / 0.75 / 1.0 and find where tapping breaks even. Use McNemar on the paired seed-7 draws. |

Things that look right and should be kept: the clearance-field formulation (both directions, fine grid); estimating
the in-hand bias D with the socket (the paper's own suggested extension); the multi-start; the closed-loop hand-over
(`LiftHandoff`, now in the env); the CAD-only nominal/adverse test (it predicted the outcome: 27-32% vs 63-69%).

## 3. Ideas, ranked

Ranking is by expected gain per GPU-hour, given what the other workstreams already own.

| Rank | Idea | Mechanism in one line | Expected gain | Cost | Overlaps |
|---|---|---|---|---|---|
| 1 | False-sink fix + pressing timeout | A drop is an observation, not "done"; confirm sinks; never press > 2 s without progress | Tap voids 16% -> ~1%; +43% of tap episodes registered; D2 no-tap +3-8 pts | Small code, 2-3 runs x 10 min | tap-routine (env), d2-stalls |
| 2 | Fresh-start hand-over to D2 + estimate-ceiling eval | Taps with D2 off; then reset GRU/history/timer; D2 gets its trained conditions | D2 after taps 17% -> ~70-78% (49-64 s total) | No training; ~3 runs | lead (online script) |
| 3 | Cable deflection as the contact/force sensor | Camera: in-hand pose minus its free-hanging pose = cable load; bias-free; direction = force direction | Realistic contact sensing at ~0.1-0.3 N; faster descents; lateral info from contact direction | Offline analysis first (CPU) | modes (ARI test) |
| 4 | Lateral info fast: (a) rim scans below the face, (b) corner stylus on the opening, (c) tilt-insert | Contacts whose normals are lateral; continuous instead of 1 bit per tap | Lateral < 0.5-0.7 mm in ~6-8 s | New scripted routine; 128-world prototypes | lead (active tapping) |
| 5 | Registration on D2's own failed contacts + retry | D2 stalls at ~10-12 s and idles ~30 s in contact; register that, restart fresh | If failures localise < 2 mm in half: +20-30 pts over 2 attempts, no taps | Offline eval on `policy_s2_b0` (GPU-light) | d2-stalls |
| 6 | Registration hardening: posterior mean, gate, all/weighted rows, clamp | Ambiguity handled by averaging and gating, not an arbitrary min | Cut the tail (p90 7.7 -> < 4 mm); median -15-25% | Offline only | lead (register.py) |
| 7 | D2 fine-tuned with mid-episode estimate jumps (+ uncertainty input) | The paper's sweeps "replace the error by a smaller one partway", applied to RL training | Removes the jump OOD; uses improving estimates; toward the ~80-89% ceiling | ~10-14 h training, whole GPU | needs an env hook |
| 8 | First landing = free tilt and height | Register the first 1-3 landings (z 0.3-0.5 mm, tilt ~3 deg), re-align the plug's tilt, continue | Pitch is D2's #2 error (63.7 -> 46.6%); +3-6 pts, no extra time | Small | d2-stalls |
| 9 | Estimate-informed stall recovery | On stall: lift, re-orient to the registered axis (failures end 7.8 deg vs 1.2 deg seated), dither, re-descend; time-based stall instead of the 4 N rule D2 never reaches | Part of 18.7% face-probe stalls + 2.5% in-opening | Wrapper, no training | d2-stalls |
| 10 | Speed: fast guarded descent, short dwells, anytime stop | Camera touch detection allows 1-2 mm/step descents; dwell 6 -> 2; stop when hypotheses agree | Same taps 24 s -> ~14 s; with 6-8 active taps ~6-8 s | Small | tap-routine, lead |
| 11 | Coarse-to-fine symmetry breaking | Rim -> unambiguous coarse x, y (no yaw); opening walls -> fine, mirror-ambiguous; tongue/latch side and cable twist conformance -> yaw | Avoids mirror flips and yaw blind spots in the fine stage | Design rule | lead |
| 12 | Realistic-sensor robustness suite | Wrench 1 N/2 N bias, camera noise + lag, perturbed CAD field | Tells what transfers before hardware | Offline + 2 runs | all |
| 13 | Amortised (learned) estimator | Network over the 5.7 M swept rows: observation set -> socket posterior; ms per update | Makes registration-in-the-loop RL training possible | 1-2 days | - |
| 14 | Plan the insertion as PCIA does, with D2 as a residual | Registration + scripted trajectory + recovery as the base; D2 adds residual corrections | The paper's +7 pts from controller over policy | Medium | later |

### Idea 1. False-sink fix and a pressing timeout

- **Mechanism.** A drop during a tap or peck dwell counts as "in the opening" only if all four hold:
  - (a) depth > 1.8 mm below the touch: beyond the rim's 1.3 mm and the recess's 0.66-0.89 mm;
  - (b) the plug stays upright (camera tilt change < 3 deg since the touch: sliding off a rim or buckling tilts it);
  - (c) depth keeps increasing over 3-4 steps under push;
  - (d) after any registration, the believed tip is within ~3 mm of the estimate's axis.

  Otherwise:
  - record the drop as an observation (a drop is an edge: the single most informative event a tap can produce);
  - lift;
  - continue the taps or the spiral.

  Add a pressing timeout for `s_phase == 3`: if depth < 9 mm (d2-stalls' "seated-mode" proxy) and no new depth record
  > 0.3 mm for 2 s, resume the search.
- **Why.** §1.1: 43% of tap episodes exit this way and produce 100% of tap voids. d2-stalls: 17.5% of D2's no-tap
  episodes end after a false sink, and D2 then idles ~30 s.
- **Experiment.** Peck none, D2 none, peck + register (env hand-over), 1024 worlds, 60 s, the same seed 7 for paired
  comparison, record t_seat. Implement as a config flag (`sink_confirm`) in env.py (tap-routine's file), or subclass in
  a new script.
- **Metrics.** Seated (paired McNemar against the current runs); voids; share registered; P(seated <= t).
- **Expected.** Tap voids 16% -> ~1%. Peck + register at 40 s 25.8% -> ~35-40%, higher at 60 s. D2 none 55% -> 58-63%.
- **Risk.** Low. Watch for true slow sinks: d2-stalls notes 10% of good probes take > 3 s to slide in, so "confirm"
  must wait, not lift immediately.

### Idea 2. Fresh-start hand-over to D2, and the ceiling evaluation

- **Ceiling first (no taps, no code beyond a config override).** Evaluate D2 and the peck search with the reset-time
  error box shaped like registration's residual:
  - socket xy uniform +-1 / +-2 / +-3 mm;
  - z +-0.5 mm, tilt +-3 deg, yaw +-7 deg (unobserved);
  - grasp knowledge errors 0 (registration estimates X = X_s D jointly; keep a +-1 deg residual tilt).

  Mechanics: `dataclasses.replace(cfg, errors=CableErrorCfg(...))` after `build_cfg` in a copy of
  `newton_usb_cable_failures.py` (new script, e.g. `pcia_usb_ceiling.py`); 1024 worlds per condition, 40 s, record
  t_seat.
  - **This sets the accuracy target for active tapping.** If +-2 mm gives > 85%, the lead's 0.35 mm stop rule can be
    relaxed and taps shortened.
  - **Prediction** from §1.3: +-1 mm ~90%, +-2 mm ~85%, +-3 mm ~75% for D2.
- **Fresh start, end to end.**
  - Run taps (env or active) with the policy **not called** (or its actions zeroed).
  - At the hand-over, for the localised worlds:
    - reset the GRU hidden state (RSL-RL recurrent `reset(dones)`);
    - re-initialise `env.hist_pose[ids]` with the current frame, as `_observe_poses` does at reset;
    - set `env.actions[ids] = 0`;
    - restart `episode_length_buf[ids]` so D2 gets its 40 s.
  - Use D2's trained `pos_bounds` (+-16 mm) from the hand-over on.
  - Report total time and P(seated <= t) against D2 none.
- **Expected.** ~70-78% of all episodes within 40 s after localisation (49-64 s total), against 55%. Combine with
  idea 1 so the 43% sink exits are also registered.
- **Cost / risk.** 3-4 runs x 10-15 min. The per-world GRU reset needs the policy wrapper from `newton_usb_eval.load`
  to expose it. Check that before running.

### Idea 3. The cable as the force sensor (in-hand camera deflection)

- **Mechanism.** The in-hand camera measures the plug in the hand. Its change from the free-hanging pose, recorded in
  the air before each tap, is the cable's elastic deflection. The per-episode bias D cancels in the difference.

  | Quantity | Formula | Value |
  |---|---|---|
  | Lateral stiffness at the cable end | 3EI/L^3, L = 25 mm, EI 3e-4..3e-3 N m^2 | 58-576 N/m (the env doc's ~60 N/m) |
  | Rotational compliance | L/EI | 8-83 rad/(N m) |
  | Deflection at 0.1 N lateral | | 0.17-1.7 mm |
  | Rotation from a 1 N contact 6 mm off-axis | | 3-30 deg |

  So the camera sees contact at ~0.1-0.3 N, and the lateral direction of the deflection is the lateral direction of
  the contact force. That is the paper's wrench augmentation, but through a sensor that actually works at these forces
  (the hand wrench carried none of the modes: ARI 0.00-0.11).
- **Offline experiment (CPU, existing sweeps).** `rows` has `hand_*`, `meas_*`, the true contact wrench `w*`, and the
  hand wrench `hw*`. Compute the in-hand pose (hand^-1 x meas), subtract its value over the episode's first free
  rows, then measure:
  - (i) ROC for contact (true |F| > 0.3 / 0.5 N), against the hand wrench with 0.3 N and with 2 N noise;
  - (ii) the angle between the deflection's lateral direction and the true contact force's, binned by mode;
  - (iii) ARI of the modes clustered on deflection features (ask the modes agent: `pcia_usb_modes_robot.py`);
  - (iv) the same with camera noise 0.2 mm / 0.3 deg and a 2-step lag.
- **Then.** A direction term in registration: the clearance gradient's lateral direction at a contact row should
  align with the measured deflection direction (cosine loss, weight like the paper's lambda_w). It only helps on rows
  with lateral normals: rim, opening, walls. That is exactly where lateral information lives.
- **Expected.** Contact detection that transfers. Faster descents (idea 10). Lateral information from rim/opening
  contacts that today's binary labels throw away.
- **Risk.**
  - Cable hysteresis/plasticity: re-zero in the air before every tap.
  - Hand acceleration and gravity sag change with hand orientation: small for a ~5 g plug.
  - Real camera noise.

### Idea 4. Lateral information fast: rim scans, corner stylus, tilt-insert

Why the current taps are slow: a flat plug on a flat face has no lateral information. A bisection tap gives at most
1 bit. From a +-7 mm box to 0.5 mm is (14/0.5)^2 = 784 cells, which is >= 10 bits, so >= 10 binary taps. Continuous
measurements on features with lateral normals beat that.

- **(a) Rim scans below the face** (coarse, unambiguous).
  1. One tap at the estimate gives the face plane: registration gives z 0.3 mm, tilt ~2-3 deg.
  2. Move the plug off the plate (r ~ 16 mm along a ray) at **face - 0.65 mm** in the registered plane: the panel is
     at -1.3 mm. The 2.3 deg tilt error is +-0.47 mm at r = 11.6 mm, inside the 1.3 mm step.
  3. Move radially inward at ~5 mm/s in closed loop on the measured plug. The plug meets the plate's cylindrical side
     wall (radial normal), so the camera sees deflection or a climb. Every free step before it is a free-space row
     ("no plate here") for the registration.
  4. Three rays 120 deg apart give the circle's centre.

  Time: ~1-1.5 s a ray + the first tap (1-4 s) = **~6-8 s**. Expected: x, y to ~0.3-0.7 mm, limited by the plane
  error and the cable lag that the camera measures. Plug orientation: long axis tangential (stiffer contact, cleaner
  edge).
- **(b) Corner stylus on the opening** (fine, opening-referenced, so immune to the rim's concentricity: C10).
  1. Tilt the plug ~12-14 deg about its footprint's diagonal (`max_tilt_deg` = 14 relative to the *corrected* socket
     axis), so one corner leads by 6.4 mm x sin 14 deg = 1.55 mm.
  2. Over the opening (12.5 x 5.1 mm), the corner drops >= 0.66 mm (shell top) or 0.89 mm (tongue top). Detectable.
     - P(hit) for a random probe in the +-7 mm prior: ~64/196 = 0.33, against ~0.2% for the flat plug's +-0.3 mm
       capture.
     - After (a), P(hit) is ~1.
  3. With the corner in, slide +x until it meets the wall (lateral contact, deflection-detected), then +y. Two wall
     contacts plus the known opening size give x, y to ~0.2 mm.
     - The 180-deg symmetric outline makes a single wall contact mirror-ambiguous: (a)'s coarse centre resolves it.

  Corner torque is ~1 N x 6.4 mm = 0.006 N m, under the 0.03 N m cap.
- **(c) Tilt-insert.** From (b)'s state, rotate upright while pushing lightly: the classic tilted peg-in-hole
  insertion. It widens the capture from the 0.25-0.3 mm clearance to roughly the plug's half-size. The soft cable acts
  as the remote-centre compliance. Use it as the insertion primitive and as D2's face-stall recovery.
- **Experiment.**
  - Scripted routines in a new script (e.g. `pcia_usb_features.py`), 128 worlds first: per-ray and per-probe time,
    hit rate, false-detection rate, registration error on the rows.
  - Then 1024 worlds end to end, with the peck and the fresh-start D2.
  - Feed the rows to `Registrar` (it already explains rim and opening contacts through the clearance field).
- **Risk.**
  - The soft cable may let the plug ride up over the rim instead of stopping. That is still informative (the climb
    location), but noisier.
  - Contact chatter on SDF edges in the sim.
  - Hand rotations through the cable.

### Idea 5. Registration on D2's own contacts, and retry

- **Mechanism.** D2's failures stall early (d2-stalls: ~10-12 s) and then sit in contact for ~30 s. Its contacts may
  already locate the socket.
- **Offline experiment (GPU-light, no sim).** Run `pcia_usb_register_eval.py --sweep logs/pcia/usb_sweeps/policy_s2_b0.npz
  --budgets 10 20 30 40` and split the results by `ep_seated_end`. The peck search's own contacts gave 4.05 mm at 25 s
  (report table 3); D2 explores differently, so this is untested.
- **Decision rule.** If >= 40% of failing episodes reach < 2 mm, implement a retry: at a detected stall (d2-stalls'
  detectors), register, lift, and run a fresh D2 attempt (idea 2's reset). The two-attempt success is then
  ~0.55 + 0.45 x (0.4 x 0.89 + 0.6 x 0.5) ~= 85% in ~80 s.
- **Risk.** D2's contacts may be as uninformative as the peck's (face only). Then the answer is idea 4.

### Idea 6. Registration hardening (offline, the lead's `register.py`)

- **Aggregation.** Replace the argmin with the posterior mean of guesses within epsilon of the best loss (the paper's
  hook "posterior-mean step"). For a flat, ambiguous region, the mean of the consistent set halves the expected error
  relative to an arbitrary member.
- **Gate.** If the near-best guesses' lateral spread is > 2 mm, keep the prior's x, y (z and tilt are still taken),
  or shrink toward it.
- **Clamp.** Keep guesses inside the prior's support (+-7 mm plus the in-hand bias's reach), not 1.5x the bounds.
- **Rows.** Keep the settled last dwell row of every tap and every non-face row (rows whose tilt or height departs
  from the face plane) rather than 48 spread uniformly. Or use all rows: ~2 s/world on the GPU, fine offline.
- **Experiment.** `pcia_usb_register_eval.py` on `tap_s4_b0` and `scripted_s0_b0`, 256 episodes, budgets 12/18/25 s.
  Report median, p90, the share worse than the prior, and the 18 -> 25 s monotonicity.
- **Expected.** p90 halved; no regression with more data.

### Idea 7. D2 fine-tuned with estimate jumps (the paper's 73.6 -> 88.1, done properly)

- **Mechanism.** In 50% of training episodes, at a random t_u in [3, 30] s, replace the observed socket (`R_obs`,
  `p_obs`, also turning `R_tgt` as `set_socket_estimate` does) by truth x residual, where the residual is a 6-DOF draw
  from registration's empirical residuals. Dump them from `register_eval` as an npz; condition on the number of taps.
  Optionally add the estimate's spread (idea 6's candidate std) as an observation. This is the paper's
  simulated-sweep device ("a share of the sweeps replaces this error by a smaller one partway along the trajectory").
- **Why.** §1.3 says the estimate is worth ~+20-30 pts to D2. §1.4 says the jump plus OOD history costs most of it.
  The paper's augmented RL was trained on true-pose observations; D2's curriculum already covers small errors, but not
  a mid-episode jump.
- **Experiment.** `newton_usb_train.py --init_from <D2>/model_1400.pt` with the D2 flags (handoff) plus the new env
  flag; 600-1000 iterations (~7-11 h at 2048 envs, 7.3 GB). Evaluate:
  - with the real registration in the loop (taps or idea 5's background registration);
  - with no update (check for regressions).
- **Cost / risk.** Most expensive item: the whole GPU overnight. Do it after ideas 2 and 5 say how big the gap is.

### Ideas 8-14, briefly

- **8. First landing = free tilt and height.** The peck's first probes give z 0.55 mm and tilt 4.4 deg at 10 s; taps
  give 3.1 deg at 12 s. Register after the first 1-3 landings, rotate the plug to the registered axis, and continue.
  Pitch is D2's second-largest error effect (§1.5). Test: peck and D2 with a one-shot tilt correction at the second
  landing; 1024 worlds.
- **9. Estimate-informed stall recovery** (for d2-stalls).
  - D2 holds 1.6-2.7 N and so never meets the peck's 4 N "stuck" test (18.7% dwell ~30 s on one probe). Use a
    time-based stall (no sink in 2 s) when D2 drives.
  - On stall: lift 1-2 mm, re-orient to the registered axis (failures end at 7.8 deg, seated at 1.2 deg), add the
    paper's smooth exploration noise (+-0.3 mm, +-1 deg) to break the fixed point, then re-descend.
- **10. Speed.**

  | Phase | Now | Fix |
  |---|---|---|
  | First descent | 8-32 mm at 0.4 mm/step (1-4 s) | 1.5-2 mm/step until 5 mm above the highest face the belief allows, guarded by idea 3 |
  | Dwell | 6 steps a tap | 2 steps |
  | Lateral moves | 2 mm/step | 3 mm/step (the 3 mm lead) |
  | Stopping | fixed 16 taps | stop when the hypotheses agree (registration ran ~1 s a call batched; run it during the lift and move) |

  16 taps: ~24 s -> ~14 s; 6-8 informative taps ~6-8 s.
- **11. Symmetry breaking.**
  - The plate is fully rotationally symmetric: no yaw, coarse x, y only.
  - The opening's outline is 180-deg symmetric (mirror ambiguity of single wall contacts).
  - The tongue (PLUG_DY 0.456 mm offset) and the latch side break the 180 deg.
  - Yaw is best left to compliance plus conformance: the soft twist (GJ/L) lets the plug align in the lead-in, and the
    camera then reads the aligned yaw = the socket's yaw.
  - D2 shows yaw barely matters (§1.5), so do not spend taps on it.
- **12. Robustness suite.** Rerun the decisive comparisons with:
  - wrench noise 1 N + bias 2 N;
  - camera 0.2 mm / 0.3 deg noise + 2-step lag;
  - registration against a perturbed field (C10).

  Add these to the env as flags (camera noise does not exist there today).
- **13. Amortised estimator.** A set-encoder over (measured pose, deflection, contact) rows, trained on the 5.7 M
  swept rows with the true socket as the label, outputting a Gaussian mixture. ms per update, so registration can run
  every step for 2048 envs in RL training (the paper's "learned representation of the manifold"), and it yields the
  uncertainty the paper lists as missing.
- **14. PCIA controller as the base, D2 as a residual.** The paper's last +7 pts came from its controller over the
  policy. Here: registration + scripted insertion (idea 4c) + stall recovery as the base, D2 trained as a bounded
  residual. Later, if ideas 2/7 plateau below ~85%.

## 4. Recommended order of the next 5 experiments (1 x 12 GB GPU, 2 simulation slots)

| # | Experiment | Slot / cost | Decides |
|---|---|---|---|
| 1 | **Ceiling eval** (idea 2, first part): D2 and peck at registration-shaped errors (xy +-1 / +-2 / +-3 mm, z +-0.5, tilt +-3 deg, yaw +-7, grasp 0), 1024 worlds each, 40 s, curves. In parallel on the CPU: idea 3's deflection analysis on the sweeps (no slot). | Slot A, 6 runs x ~8-10 min | The accuracy target for active tapping (0.35 mm, or 1-2 mm?). Whether chasing the estimate is worth +25-35 pts. |
| 2 | **False-sink fix** (idea 1) with the env hand-over: peck none, D2 none, peck + register; 1024 worlds, 60 s, seed 7 (paired). | Slot B, 3 runs x ~12 min (coordinate with tap-routine, who owns env.py) | Whether voids vanish; new baselines that every later comparison must use. |
| 3 | **Registration on D2's contacts + registration hardening**, offline (ideas 5, 6): `register_eval` on `policy_s2_b0` split by outcome; posterior mean / gate / rows on `tap_s4_b0`. | Slot A, GPU-light, ~1 h total | Retry-without-taps viable? Registrar defaults for everything after. |
| 4 | **Fresh-start D2 after taps** (idea 2, second part), on top of exp 2's fix, with the best registrar from exp 3. 1024 worlds; report total time and P(seated <= t) to 90 s. Also run the retry variant if exp 3 says so. | Slot B, 2-3 runs x ~15 min | Whether today's taps + registration + D2 already beat 55%, and by how much per second spent. |
| 5 | **Fast lateral features prototype** (idea 4a + 4b, scripted, with the deflection detector from exp 1's analysis), 128 worlds, then 1024 end to end with the winner of exp 4. | Both slots, ~1 day incl. code | Whether < 8 s lateral localisation is achievable. If yes, it replaces the 16 bisection taps. |

Then, overnight with the whole GPU: **idea 7** (D2 fine-tuned with estimate jumps), sized by the gap between exp 1's
ceiling and exp 4's result.

Rules of thumb for all of them:
- always the same seed for paired comparisons;
- always record `t_seat` and report curves, not just one budget;
- split outcomes by how localisation ended (§1.1's snippet);
- 1024 worlds for end-to-end (SE ~1.5 pts), >= 256 episodes for offline ablations.

## 5. Notes for the lead's active-tapping design (`active_tapping.md`)

- **Use the plug's resting orientation, not just the touch height.** On the soft cable, the plug conforms. A rim
  straddle tilts it by up to ~atan(1.3/2.25) ~= 30 deg (soft EI), and an opening straddle rolls it toward the hole.
  That is 2 extra continuous numbers per tap, carrying exactly the lateral information heights lack. The heightmap
  model predicts only the first-contact height.
- **Add plug yaw and tilt to the tap's action space.**
  - At the rim, the long axis radial turns the straddle band from +-2.25 mm into +-6 mm of continuous overhang.
  - Corner-down taps (idea 4b) make the opening a 33%-a-probe target.
- **A tap that "sinks" is the most informative tap** (an edge or the opening). It must update the filter and continue,
  never end it (C1).
- **Belief.** 6-D particles are wasteful for this structure. On the face, (z, roll, pitch) are linear given (x, y, yaw)
  (the face plane), so Rao-Blackwellise: particles or a 0.25 mm grid over (x, y) (3136 cells over +-7 mm) x coarse
  yaw, with the plane solved by weighted least squares per particle. Yaw is nearly unobservable from face and rim;
  marginalise it.
- **Stop rule.** 0.35 mm may be stricter than needed. Experiment 1 will say what accuracy buys what success
  (§1.3 suggests < 2 mm already gives D2 ~89%). Time is the other half of the objective.
- **Force.** Tap at 1-1.5 N, not to the 5 N cap (C11). Detect the touch by camera deflection (idea 3), not by the 1.5 N
  wrench threshold that hardware cannot deliver (C8).

## Log

- 2026-12-16, ideas: read the paper (problem formulation, methodology, limitations, conclusion, RL sections), the
  task handoffs, the report, the four workstream notes and the code. Re-analysed the existing online npz / offline
  json / D2 failure json on the CPU (section 1). Wrote sections 0-5. No simulations run, no code edited.
