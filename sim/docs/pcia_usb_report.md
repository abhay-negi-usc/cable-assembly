# PCIA-CAD on the cable-held USB-A insertion: contact modes and contact registration

**To continue this work, start with `pcia_cable_handoff.md`.**

Date: 2026-12-16. Branch `RL-sim-testing`. The plan this follows is the "PCIA-CAD for cable assembly" reference doc
(claude.ai); the method is the RCIM paper's (`rcim-assembly-paper/latex/sections/methodology.tex`, its reproduce
package `reproduce/pcia/`). Read `usb_cable_handoff.md` first for the env.

## Summary

- **Contact modes, the paper's method on 5.7 M simulated steps.** A stable 7-mode result on the scripted sweep, and a
  9-mode continuum on all sweeps (flat on the face, the tip's four edges on the face, the four shell walls). The
  paper's CAD-only nominal/adverse test predicts the outcome: adverse (face) modes ended seated in 27-32% of the
  episodes that visited them, nominal (in the shell) ones in 63-69%. D2's "in the opening" failures are nominal modes:
  stalls, not geometry. The hand's wrench, measured through the cable, does not carry the modes (ARI 0.00-0.11).
- **Idea 1, the estimator.** Registering the contacts against the CAD clearance solves height (~5 -> 0.2-0.4 mm) and
  tilt (~6 -> 2.3 deg), and halves the lateral error (5.5-5.9 -> 2.6-3.4 mm median, 24-28% under 1 mm). The env's tap
  fit makes the lateral error worse. The remaining lateral error is missing information, not a failed search: the
  taps do not sample the edges well.
- **Idea 1, end to end.** With the tap-to-search hand-over fixed (a flaw found here, in the env), registration more
  than doubles the tap fit's success (25.8% vs 11.5% with the peck search, 16.7% vs 10.6% with D2). Estimates under
  1 mm seat 52%. Tapping as the env does it still loses to not tapping at all (33% / 55%): 24 s of taps, and
  simulation artifacts. The next lever is the taps, not the estimator.

## What was done

1. **Simulated contact sweeps** (paper Sec. 5.3), in the Newton cable env rather than a quasi-static penalty model:
   `scripts/pcia_usb_sweeps.py`.
2. **Contact modes** by the paper's wrench-direction cone descriptor and HDBSCAN (Sec. 5.4), unchanged:
   `src/cable_assembly_sim/pcia/modes.py`, `scripts/pcia_usb_modes.py`.
3. **Nominal / adverse modes, recovery, the mode graph** (Sec. 5.4, 3.2): `scripts/pcia_usb_mode_class.py`.
4. **Idea 1: contact registration of the socket** in place of `tap_localize`'s plate-edge fit, checked offline
   (`scripts/pcia_usb_register_eval.py`) and end to end in the env (`scripts/pcia_usb_online.py`).

Shared pieces in `src/cable_assembly_sim/pcia/`:

| File | What it is |
|---|---|
| `contact.py` | `PlugContactWrench`: the true contact wrench on the plug per world, from MuJoCo-Warp's constraint forces (`SolverMuJoCo.update_contacts` into a `Contacts` with `force`). Checked: a seated plug under the 5 N cap reads +4.9 to +5.3 N against the hand's -5.0 N. |
| `clearance.py` | `Clearance`: the CAD clearance c(T) [mm] of the plug at a pose in the socket frame, both directions (plug points in the receptacle + panel field, receptacle points in the plug's field), from signed-distance grids (0.04 mm round the opening). 1.3e9 point lookups a second. Recorded contact samples sit at c = 0 +- 0.03 mm. |
| `modes.py` | The paper's descriptor and clustering (its `contact_cone_modes.py`), plus its pose-weight option. |
| `register.py` | `Registrar`: multi-start registration of the socket and the in-hand camera's bias against the clearance field. |

Data: `sim/logs/pcia/` (local; the external drive was too slow to work on, ~0.2 MB/s), copied to
`/media/rp/Elements1/abhay_ws/cable-assembly/pcia/` at the end.

## Results

### 1. Sweeps

D2's env config (`config.json` of `2026-11-17_15-03-14`), full pose error unless noted, 2048 worlds each.

| File (`sim/logs/pcia/usb_sweeps/`) | Controller | Rows | Contact rows | Seated at the end |
|---|---|---|---|---|
| `scripted_s0_b0`, `scripted_s3_b0` | Peck search + smooth exploration noise (70% of worlds), 30% with the error cut to 0-30% partway, 25 s | 1.02 M each | 52% | 20% |
| `scripted_half_s1_b0` | The same at half error | 1.02 M | 64% | 61% |
| `tap_s4_b0` | `tap_localize` then the peck search, no update, 25 s | 1.02 M | 35% | 4% |
| `policy_s2_b0` | D2 `model_1400`, 40 s | 1.64 M | 65% | 56% |

The peck-only rate (20% at 25 s) matches the handoff's 22%, and D2's (56%) its 57%.

### 2. Contact modes

The paper's settings: unit screw [f, tau/l], l = the median |tau|/|F| (5.2 mm here), 30 nearest contact rows in pose
at 0.52 mm/deg, HDBSCAN (min cluster max(30, 0.5%), min samples 10) on 30k of 150k contact rows, the rest by kNN,
stability as the ARI between three subsamples. Two changes, both forced by the data: the deadband is 0.75 N (the
paper's 3-4 N is above most of this task's contacts), and repeated states are de-duplicated on a 0.1 mm / 0.1 deg /
0.05 grid first (the peck search dwells and seated plugs press for seconds; the paper's sweeps move continuously).

**Scripted sweep (`scripted_s0_b0`): 7 modes, stable** (runs 7, 9, 9; ARI 0.85-0.89, the paper's BNC and hook
0.82-0.91). **All five sweeps pooled (5.7 M rows): 9 modes in the first run, but unstable** (runs 9, 5, 6; ARI
0.09-0.99): as for the paper's BNC and hook, the contacts form a continuum and the count is a matter of resolution.
The 9 are physically clear:

| Mode | Share | What | Force on the plug (socket frame) | Blocked | Class | Recovery covers | P(seated \| visited) |
|---|---|---|---|---|---|---|---|
| c0, c1 | 23%, 22% | On the face, a long edge of the tip bearing (torque about plug y, +-) | +z | 42-43% | adverse | 74-80% | 0.31-0.32 |
| c2, c4 | 20%, 12% | On the face, a short edge bearing (torque about plug x, +-) | +z | 62-73% | adverse | 69-81% | 0.30-0.32 |
| c3 | 13% | Flat on the face (rank 2) | +z | 79% | adverse | 94% | 0.27 |
| c5, c6 | 3%, 3% | In the shell, leaning on a +-y wall | +-0.25 y | 1-3% | nominal | - | 0.66-0.69 |
| c7, c8 | 2%, 2% | In the shell, leaning on a +-x wall | +-0.14 x | 4-5% | nominal | - | 0.63-0.66 |

Constraint rank: 1 in 49% of contact rows, 2 in 51%. Figures: `sim/logs/pcia/modes_all/{modes_tsne,modes_cards,mode_class}.png`
(and `modes_b0/` for the 7-mode result).

- **Update (modes workstream, `docs/pcia_notes/modes.md`):** the pooled instability is HDBSCAN's `min_samples` 10
  resolving the face's continuum. With `min_samples` 30 the pooled sweeps give the same **5 modes** in every run
  (ARI 0.98-0.99): the face (90%, adverse; all of c0-c4 above) and the four shell walls (nominal). The 9 modes above
  are a nested refinement. A pose weight of 0.2 pulls the seated rows out of the face modes. Online, the robot can
  tell face from shell at ~0.95 balanced accuracy, from where the plug is (its drop since first contact, its pose
  against a registered estimate), not from the wrench: at the env's 0.3 N noise, the 88 mm lever from the hand turns
  force noise into torque noise larger than the contact torques.
- **The CAD-only geometric test predicts the outcome.** "Blocked" is the paper's test (400 samples a mode, pushed out
  to 0.2 mm clearance, the straight move 5% further along the insertion clear?), from the clearance field alone. Every
  adverse mode ended seated in 27-32% of the sweep episodes that visited it, every nominal one in 63-69%.
- **The face is the one adverse region**, as the paper's BNC's "plug on top of the socket". Its recovery (lift until
  1 mm clear, move onto the axis, resume at p ~ 0.18) is what the peck search already does.
- **D2's "in the opening, not seated" failures (9%) are geometrically nominal**: the straight insertion is clear from
  there. They are friction / cable-tilt stalls, so the paper's stall-triggered retreat (back out by beta along the
  trajectory, re-approach) is the matching remedy, not a mode-specific recovery.
- **Mode graph** (transitions between consecutive contact rows): the face modes trade among themselves; each wall mode
  in the shell trades with the face-edge mode of the same torque sign (c7 <-> c0, c8 <-> c1): the same edge catching
  the lip.
- **Limits of the wrench-only descriptor** (the paper's method 1a): a plug pressing flat on the face, on the panel or
  on the pocket floor has the same unit wrench, so the seated rows (8-26% of some modes) fall into the face modes.
  The paper's `--pose_weight` option (here `pcia_usb_modes.py --pose_weight`) separates them.
- **What the robot measures does not carry the modes.** Clustering the hand's wrench (through the cable, with the
  env's 0.3 N noise and bias) instead of the contact wrench agrees with the modes at ARI 0.11 (scripted sweep) and
  0.00 (pooled). Through the cable and at 1-5 N, the wrench is for detecting contact, not for telling modes apart.

### 3. Idea 1, offline: registration on recorded contacts

`pcia_usb_register_eval.py`: per episode (no mid-episode update), the measured plug pose (true x the camera's bias D)
and a contact flag from the true contact force with the env's sensor model (0.3 N noise, 0.3 N bias); contact above
1.5 N for 2 steps, free below 0.5 N; rows before the plug first engages the opening; 48 contact + 48 free rows.
Error = where the true tip goes when the measured plug is driven to the estimate. 256 episodes a row; medians.

| Observations | Budget | Lateral tip error: prior / env tap fit / registration | < 1 mm (reg.) | Height: prior / reg. | Tilt: prior / reg. |
|---|---|---|---|---|---|
| Peck search | 10 s | 5.95 / - / 5.77 mm | 11% | 4.97 / 0.55 mm | 5.6 / 4.4 deg |
| Peck search | 25 s | 5.95 / - / 4.05 mm | 24% | 4.97 / 0.42 mm | 5.6 / 3.9 deg |
| Taps | 12 s | 5.47 / 5.47 / 4.18 mm | 16% | 5.47 / 0.35 mm | 5.9 / 3.1 deg |
| Taps | 18 s | 5.47 / 5.47 / 2.84 mm | 24% | 5.47 / 0.29 mm | 5.9 / 2.4 deg |
| Taps | 25 s | 5.47 / 5.84 / 3.42 mm | 27% | 5.47 / 0.32 mm | 5.9 / 2.3 deg |

(The peck and 12-25 s tap rows used a 1.0 N single-step contact threshold; with 1.5 N x 2 steps the 18 s tap row
reads 2.90 mm, 19% < 1 mm, 0.23 mm, 2.3 deg on 128 episodes. The env's tap fit at 25 s: height 4.70 mm, tilt 5.6
deg.)

- **Height and tilt are solved; lateral is halved, not solved.** Registration takes the height error from ~5 mm to
  0.2-0.4 mm and the tilt from ~6 to 2.3 deg; the hand-written tap fit makes the lateral error worse (5.5 -> 5.8 mm,
  as the handoff found) and barely touches height and tilt.
- **The misses are not the optimiser's.** For the episodes missed by more than 2 mm, the true socket scores worse than
  the pose found in 92-95% of them (loss at the truth 0.10-0.12 mm, found 0.05-0.07 mm): the observations fit a
  laterally wrong pose as well as the right one, to within the model's own error (~0.1 mm: soft-contact penetration,
  grid interpolation). A flat face says nothing about x, y; the env's taps bisect for the plate's edge with their own
  height-based on/off call, which the tilt confuses, so they often do not straddle the edge.
- **Next: choose the taps** (the plan's idea 5). Multi-start registration yields the candidate poses; tap where they
  disagree most (e.g. the predicted contact heights differ by more than 1 mm), stop when they agree.
- Estimating the camera's bias D with the socket is the right model (without it a plug lying flat on a level face
  reads as tilted, and no socket pose explains both), but it made no measurable difference on 32 tap episodes
  (tilt 3.60 vs 3.66 deg, lateral 3.60 vs 3.48 mm). Kept on (`Registrar(estimate_bias=True)`).
- A trimmed contact loss (dropping the worst 20%) made it worse (3.59 mm): the few informative taps are the ones it
  drops. Off by default (`Registrar(trim=1.0)`).

### 4. Idea 1, end to end: the env's taps, registered (`pcia_usb_online.py`)

The env's tap routine (`tap_localize`: one tap at the estimate, then 3 rays x 5 bisections for the plate's edge) with
its fit (`_tap_solve`) replaced by the registration of the taps' measured poses and forces; then the peck search, or
D2 `model_1400`, from the corrected estimate. 1024 worlds, full pose error, one 40 s episode each (D2's length).

**A flaw in the env's tap-to-search hand-over, found here** (it affects `tap_localize` as it is, too). Worlds
localised to < 1 mm mostly never seated (124 of 142 still searching 40 s later). Traced:
1. *No lift:* the plug still presses on its last tap (often on the panel by the plate's edge) when the search's
   sideways move starts, so it is dragged in contact toward the 1.3 mm edge.
2. *An open-loop move:* the peck search counts its offset `s_off` down by each commanded 1 mm step, but the target may
   lead the plug by only 3 mm (`max_lead`) and the plug trails through the cable. After the long move from the last
   tap (up to 28 mm), `s_off` reads 0 with the plug still 3-7 mm from the estimated centre, and the spiral searches
   round the wrong place: a world with a 0.08 mm estimate ended its spiral 7 mm off. Normal pecks move 1.5 mm, so
   this never showed before.

`LiftHandoff` in `pcia_usb_online.py` fixes both: lift 8 steps (+0.6 mm each), steer the believed plug to the estimate's
axis in closed loop at height, then hand the spiral its measured offset. Traced again, well-localised worlds go
straight in on the first probe. The env's `_tap_solve` / `_peck` should get the same fix before tapping is trained on.

| Controller | Localisation | Hand-over | Seated | Voided | Slip | Lateral error after localising: median, < 1 mm |
|---|---|---|---|---|---|---|
| Peck search | none | - | **33.2%** | 2.6% | - | 5.9 mm (prior) |
| Peck search | tap fit | env's | 6.5% | 16.9% | 4% | 7.1 mm, 3% |
| Peck search | registration | env's | 8.4% | 15.9% | 5% | 3.1 mm, 28% |
| Peck search | tap fit | fixed | 11.5% | 16.1% | 4% | 7.1 mm, 3% |
| Peck search | registration | fixed | **25.8%** | 16.0% | 5% | 3.1 mm, 28% |
| D2 | none | - | **55.0%** | 1.6% | - | 5.9 mm (prior) |
| D2 | tap fit | env's | 10.3% | 8.6% | 10% | 7.2 mm, 1% |
| D2 | registration | env's | 13.2% | 9.2% | 10% | 4.0 mm, 18% |
| D2 | registration | fixed | 16.7% | 7.8% | 10% | 4.0 mm, 19% |
| D2 | tap fit | fixed | 10.6% | 8.3% | 9% | 7.3 mm, 1% |

(SE about 1-1.5 points. Localisation ends at a median 24 s in every tap run: 10th-90th percentile 7-35 s. D2 was
trained without taps and with +-16 mm target bounds; the tap runs need +-30 mm.)

- **Correction (independent re-analysis, `docs/pcia_notes/ideas.md` section 1; to be confirmed by the tap-routine
  workstream):** the tap runs mix two populations. In 43% of the peck + registration episodes the taps end early on a
  false "sunk" (`_tap`: any drop > 1 mm, e.g. off the plate's 1.3 mm rim, ends localisation without a fit), so those
  keep the prior estimate and account for all the tap voids. The 54% actually registered have a median lateral error
  of 1.05 mm (48% < 1 mm, 69% < 2 mm) and no voids. The "3.1 mm, 28% < 1 mm" and "taps provoke artifacts" above are
  that mixture. Also, D2's rotation actions pass through during the taps (only translation is overridden), which
  confounds the D2 + tap rows.
- **Registration more than doubles the tap fit's success at equal cost** (25.8% vs 11.5% with the peck search; 16.7%
  vs 10.6% with D2), from
  8x as many estimates under 1 mm (276 vs 34 of 1024) and far fewer over 3 mm (506 vs 837).
- **The estimate decides the outcome.** Peck search with registration, fixed hand-over: estimates under 1 mm seat 52%,
  1-3 mm 38%, over 3 mm 8%; seating follows localisation by a median 5 s.
- **Tapping as the env does it still costs more than it gives**: no localisation seats 33% (peck search) and 55% (D2)
  in the same 40 s. The 16 taps take ~24 s, and they provoke simulation artifacts (voided episodes 8-17% against 2-3%).
  D2 also slips more after tapping (10%).
- Next, in order: fix the hand-over in the env; make tapping cheap and informative (a few taps, each where the
  multi-start candidates disagree, ~10 s; idea 5 of the plan); find what the taps do that voids episodes; then retrain
  D2 with the registered estimate in its observation (milestone M4).

## BNC (this repo's, not the paper's)

`scripts/pcia_bnc_sweeps.py` is written for `newton_bnc` (the push-and-twist base controller, plug and collar as the
held part, contact readout by body), but untested. The BNC USDs need McMaster's STEP files 6641T31 and 4441N11 in
`src/cable_assembly_sim/assets/data/bnc/` (then `scripts/build_bnc.py`); they were not on this machine. After that,
`pcia_usb_modes.py`'s clustering applies unchanged (its USB-specific regions and figures need a BNC variant), and the
collar's misclocking angle is recorded per row.

## Reproduce

```
./run_usb.sh python scripts/pcia_usb_sweeps.py --mode scripted --batches 1 --episode_s 25 --seed 0 --out logs/pcia/usb_sweeps
./run_usb.sh python scripts/pcia_usb_sweeps.py --mode scripted --tap --update_share 0 --episode_s 25 --seed 4 --tag tap --out logs/pcia/usb_sweeps
./run_usb.sh python scripts/pcia_usb_sweeps.py --mode policy --checkpoint <D2>/model_1400.pt --seed 2 --out logs/pcia/usb_sweeps
./run_usb.sh python scripts/pcia_usb_modes.py --sweeps logs/pcia/usb_sweeps --glob "*_b0.npz" --out logs/pcia/modes_all
./run_usb.sh python scripts/pcia_usb_mode_class.py --modes logs/pcia/modes_all
./run_usb.sh python scripts/pcia_usb_register_eval.py --sweep logs/pcia/usb_sweeps/tap_s4_b0.npz --budgets 12 18 25
./run_usb.sh python scripts/pcia_usb_online.py --mode peck --localize register --episode_s 40 --checkpoint <D2>/model_1400.pt
./run_usb.sh python -m pytest tests/test_pcia.py      # 4 tests, GPU, ~5 s
```

Run GPU jobs outside the command sandbox, and one memory-heavy job at a time: with the workstation's swap full, CUDA's
first initialisation failed after large host allocations (now avoided in `Clearance`).
