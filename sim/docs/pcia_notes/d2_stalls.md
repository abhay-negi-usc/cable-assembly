# D2's failures and a stall-triggered recovery around D2 (workstream "d2-stalls")

Owner: agent "d2-stalls". Owns `scripts/pcia_usb_stall.py` (recovery wrapper + eval) and
`scripts/pcia_usb_stall_analysis.py` (offline failure characterisation on the policy sweep). Outputs:
`sim/logs/pcia/d2_stalls/`. Started 2026-12-16.

Goal: (1) characterise where / when / why D2 (`logs/pcia/d2/model_1400.pt`) fails, from the policy sweep
`logs/pcia/usb_sweeps/policy_s2_b0.npz`, and what a robot-observable stall detector would see; (2) wrap D2 (no
retraining) in a stall-triggered recovery (the RCIM paper's "Assembly Execution": progress < 2% between decisions and
not seated -> back out by beta and re-approach; exploration noise); (3) evaluate against the baseline
(`logs/pcia/usb_online/policy_none_x1_s7.json`: 1024 worlds, full error, 40 s, seed 7: seated 54.98%, slip 7.42%,
voided 1.56%).

## Status / next steps

(kept current at the top; details below)

- [ ] Task 1: failure characterisation (offline)
- [ ] Task 2: `pcia_usb_stall.py`
- [ ] Task 3: evaluation

## Log of what was run

### 2026-12-16: task 1, offline characterisation (policy sweep, ep 0 of each of 2048 worlds, 40 s)

Commands (CPU only, < 1 min): `./run_usb.sh python scripts/pcia_usb_stall_analysis.py densify` (-> 
`logs/pcia/d2_stalls/series.npz`, per-world time series of ep 0: true tip / tilt / contact force, hand wrench in the
estimate frame, the camera-measured plug in the estimate frame, the search phase; 336 MB) then the exploration below
(scratch scripts folded into `pcia_usb_stall_analysis.py analyse`).

**End states, refined.** The failures script's "in the opening, not seated" class is mostly NOT in the opening: of
179 such episodes only 51 (2.5% of all) have the tip inside the opening's footprint (|x| < 6.6, |y - 0.456| < 3 mm);
128 (6.3%) are on the panel, 13-23 mm off the axis, tip 5.05-5.46 mm high (tilted, so above the failures script's
5.0 mm panel cut). Split of all 2048 ep-0 episodes:

| Group | Share | What |
|---|---|---|
| seated | 51.9% | |
| face, search still probing | 18.7% | 262/382 end in ONE probe that has dwelt a median 30 s: touched, never sank 1 mm, never "stuck" (needs push > 4 N for 4 steps; D2 holds ~1.6-2.7 N, pulsing) |
| face, search ended | 9.9% | the search's "sunk" (> 1 mm below the probe's touch) fired on the face (measured depth below the highest touch 0.9-2.1 mm), then D2 + base push sit there |
| off the plate (panel) | 7.6% | the spiral (centred on the estimate, est. error 5-9 mm) stepped off the plate's edge: the 1.3-2.6 mm drop read as "sunk", search ended, plug sits on the panel 13-22 mm off axis |
| in the opening, stalled | 2.5% | the nominal-mode stalls: depth 1-10 mm, tilt 3.8 deg median (seated 1.1) |
| ended early (slip / void) | 9.6% | median at 9 s |

- **When**: failures stall early. The final probe stall starts ~10 s in; face_done / off-plate searches end at a
  median 11-12 s. That leaves ~30 s of idle time for a recovery. Successes seat at a median 12.5 s (90th pct 29.5 s).
- **Force**: during stalls the hand pushes 1.5-1.7 N (median, last 10 s), at > 4.5 N only 5-9% of the time: NOT
  saturated at the 5 N cap, below the search's 4 N "stuck" threshold. Lateral hand force 0.1-0.2 N (not pushing
  into a wall). The push jitters (|dF| 0.3-0.5 N a step, sign changes 45% of steps: noise-like, no clean
  oscillation). Seated plugs are held at 1.45 N.
- **Tilt** (true, last 10 s): face_done 8.3 deg, face_searching 5.4, in-opening 4.4, off-plate 4.0; seated 1.2.
- **Robot-observable progress**: depth = (highest camera-measured tip height at a contact, push > 1 N 2 steps, in
  the estimate frame) - (current measured tip height). At the end: seated 10.6-12.4 mm (10-90th pct), face 0-1.2,
  face_done 0.2-3.1, off-plate 1.2-2.8, in-opening 1.1-10.5. So "depth >= 9-10 mm" is the robot's "seated mode"
  (the paper's "estimate outside the seated mode"); the prior estimate's z (+-10 mm) cannot tell it.
- **Detectors (offline, no intervention, robot signals only; sensor noise 0.3 N + 0.3 N bias)**:
  - D1 "probe stall": search probing, touched, no sink for Wp s. Wp = 2 s fires on 61% of face-probing
    failures, 67% face_done (earlier probes), 45% off-plate; but also on 20% of eventually seated episodes before
    they seat: 10% of the probes that sink into the opening took > 3 s (caught on the lip, slide in slowly) -> D1's
    response must not abandon the spot (retreat and re-probe the same point first, then move on).
  - D2 "post-search stall": search ended, depth < 9 mm, no new depth record > 0.3 mm in W s. W = 2 s: fires on 99%
    of face_done, 57% of off-plate, 31% of in-opening stalls, 2 s after the search ended (median); 9% of seated
    episodes fire before seating (they pause partway, then go in).

Reproduce the numbers above: `./run_usb.sh python scripts/pcia_usb_stall_analysis.py analyse` ->
`logs/pcia/d2_stalls/analysis.json` (groups, per-group depth / lateral / timing / force / tilt, probe dwell
distributions, the offline detector table for (wp, w) = (1,1), (2,2), (3,3) s). ~3 min CPU.

### 2026-12-16: task 2, `scripts/pcia_usb_stall.py` (the wrapper)

Structure as `pcia_usb_online.py` (env from D2's config.json via `build_cfg`, `newton_usb_eval.load`, one episode
per world frozen at its first end, outcome 1 seated / 2 slip / 3 void), plus:
- several variants in one process (`--variants "none;full;..."`, `;`-separated, overrides as `full:wp=3,lift=1.5`),
  each from the RNG state saved after the policy load (the same worlds; = pcia_usb_online's state before its reset);
- the end state of every world (seated / slip / void / face / inside / off_plate) -> the failure-mode shift;
- per world: D1 / D2 firings, the first firing time, what each recovery did (`n_then`).
`StallRecovery` (robot signals only): measured tip = camera plug (true x bias D) in the estimate frame; push =
`env.meas_push` (the base env's noisy, biased push along the estimated axis, computed every step); the search state
`env.s_phase / s_touched / s_k` (the robot's own controller). Overrides: the retreat is `a = (0,0,1,0,0,0)` (+0.6 mm a
step over the base push) for ceil(lift / 0.6) steps, then `hold` steps at `a_z = base_push` (holds height), with
`s_phase = 3` meanwhile so the peck search adds nothing (as `LiftHandoff`). D2's actor runs every step on its own
observations (GRU state consistent; its observed last action is the one applied). After the retreat: re-probe
(s_phase 0, untouched), next point / resume (s_k + 1, s_phase 2, `s_off` = the believed plug's offset, as LiftHandoff:
the search's open-loop offset drifts with the policy's lateral moves), or straight (s_phase 3: D2 + base push).

Smoke test (64 worlds, 10 s, `--tag _smoke`): runs; ~70 s a variant. Caveat found: one world without any recovery
ended differently between variants (none: running; full: slip) -> the simulation is not bit-reproducible run to run
(contact ordering / healing donors); the 256-world screen repeats `none` to measure that spread.

Figure: `logs/pcia/d2_stalls/regions_over_time.png` (`analyse --fig_only`): per end-state group, the share of its
episodes free / in the opening / on the face / on the panel / seated over the 40 s. Face failures are on the face
from ~5 s to the end (the ~35% "free" is the pulsing push dipping under 0.75 N, not lifts); off-plate ones move from
the face onto the panel between 5 and 35 s; the "inside" ones sit on the face and enter the opening late (> 30 s for
half of them): slow, not stuck long in the opening.

**Run-to-run spread (important for every comparison here).** `none` twice in one process, 256 worlds, seed 7, same
RNG state: 52.3% vs 55.1% seated, 33 of 256 worlds flip (13%). The simulation is not bit-reproducible (GPU contact
ordering, NaN-healing donors), so "the same worlds" only pairs the initial conditions; a difference between two
variants has an SD of ~2.3 points at 256 worlds and ~1.1 at 1024 (from the 13% discordance). Screen at 256 only for
effects > ~5 points; confirm at 1024 with `none` re-run in the same process.

### 2026-12-16: task 3, screen 1 (256 worlds, 40 s, full error, seed 7)

`scripts/gpu_slot.sh ./run_usb.sh python scripts/pcia_usb_stall.py --variants "none;none;d1next;d1retry;d2straight;d2auto;full;full_tilt;full_noise" --num_envs 256 --tag _screen1`
(log `logs/pcia/d2_stalls/screen1.log`; ~6.5 min a variant with the GPU shared; table:
`./run_usb.sh python scripts/pcia_usb_stall_analysis.py compare --glob "stall_*_n256_s7_screen1"`).

- none 52.3% / none_rep2 55.1% (the spread above).
- d1next (probe timeout 2 s -> the env's next-point move): 54.3%: no effect. D1 fired in 86/256 worlds; in those
  ending on the face it fired 8.2 times each: every new probe stalls too (D2 holds ~2 N on the face, below the
  search's 4 N "stuck"), so the spiral advances one point per ~3 s instead of ~0.5 s. Off-plate ends fell (18 -> 8
  of the 86), face ends did not. -> lower the search's stuck push itself (`search_force` 2-2.5 N): variants
  `sf2.5`, `sf2`, `sf2.5_d2auto`, `sf2.5_full` added.
- d1retry (retreat 2.4 mm, re-probe the same point once, then move on): 52.7%: no effect (same cause).
- d2straight (the paper's retreat + straight re-approach after a post-search stall): 54.3%. Fired in 60 worlds,
  9.1 times each: the plug returns to the same stall (false sinks on the face / panel are not in the opening,
  re-approaching straight lands on the same spot); end states of those worlds unchanged vs none.
- d2auto (retreat; resume the spiral at the next point if the depth record < 3 mm, else straight): 57.4% (+5.1 /
  +2.3 vs the two none runs): best so far but inside the noise; fired in 61 worlds, 3.3 times each (119 straight,
  82 search); 23 of them seated vs 20 / 22 without. The resumed spiral's probes stall again (the same 4 N issue).
- full / full_tilt / full_noise: not run (screen stopped after d2auto: they build on D1, which does not help);
  to re-test on top of the lowered stuck push.

Screen 2: `--variants "sf2.5;sf2;sf2.5_d2auto;sf2.5_full" --num_envs 256 --tag _screen2` (log `screen2.log`).

### 2026-12-16: the key finding: D2's face / off-plate failures are search-COVERAGE failures, not fixed points

- sf2.5 (the search's stuck push 4 -> 2.5 N, no recovery): 57.4% (256 worlds), the face share unchanged (28%).
  With it the spiral keeps going (face worlds reach s_k ~53 by 40 s, vs probes stalling) but still never finds
  the opening.
- Offline (`series.npz`, the no-recovery sweep): in 96-100% of face / off-plate failures NO probe in contact ever
  came within 1 mm of the opening's centre (true frame); closest probe median 3.3 mm (face, still probing), 4.7 mm
  (face, search ended), 8.2 mm (off-plate); 78% of successes had one within 1 mm. The true tilt at the closest probe
  is the same in failures and successes (~5 deg): they do not pass over the opening and fail to drop in (no
  tilt jam); they never get there.
- Why: the probes do NOT follow the planned spiral. `logs/pcia/d2_stalls/probe_paths.png` (measured tip in the
  estimate frame, 6 random worlds each of seated / face_probing / face_done; orange = the planned Vogel spiral, red x
  = the true opening): D2's lateral residual moves the plug wherever it likes (it rides on top of the search's
  moves); in successes it walks toward the opening (8-10 mm, faster than the spiral would), in failures it walks
  the wrong way or circles one region for the whole episode (a fixed point of the policy's search, not of the
  contact mechanics). The required radius (the opening in the measured estimate frame) is reached or exceeded by
  the farthest probe in > half the face failures; the disc inside is just not covered. Success vs required radius:
  77% (0-2 mm), 68% (2-4), 63% (4-6), 57% (6-8), 43% (8-10), 26% (> 10).
- Consequence for the recovery: retreats / timeouts / lower thresholds do not help much, because after them the
  next probe goes wherever D2 sends it. The matching remedy is a COVERAGE TAKEOVER on a detected stall: retreat,
  then the controller (D2 masked) visits the spiral points no contact has visited yet (D2's own contacts count),
  closed loop on the believed plug, with the env's pecks; once a probe sinks, D2 inserts. Implemented as
  `takeover=True` (variants `take`, `take_t12` = also at 12 s if still searching, `take_rot` = D2's rotation kept).
