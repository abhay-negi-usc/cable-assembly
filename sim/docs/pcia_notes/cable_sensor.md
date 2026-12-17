# The cable as the force sensor (workstream "cable-sensor")

Owner: agent "cable-sensor". Owns new `scripts/pcia_cable_sensor*.py` only. Outputs: `sim/logs/pcia/cable_sensor/`.
CPU-only analysis of the recorded sweeps (`sim/logs/pcia/usb_sweeps/*.npz`, not regenerated). Started 2026-12-16.
Background: `ideas.md` idea 3 and critique C8; `modes.md` task 3 (the hand wrench at 0.3 N carries no mode
information: the 88 mm lever turns force noise into torque noise).

Question: the in-hand camera measures the plug relative to the hand (biased by a constant per-episode D). Its change
from the free-hanging pose is the cable's elastic deflection. Does it detect contact earlier / more reliably than the
hand wrench (env noise 0.3 N, hardware ~2 N), and does it give the contact force's direction?

## Status / next steps (kept current)

- [ ] Task 1: deflection signal (in-hand measured pose minus a robot-observable free-hanging reference)
- [ ] Task 2: contact-detection ROC + latency, deflection vs hand wrench (env / hardware noise), by EI thirds
- [ ] Task 3: force direction from the deflection; online stiffness estimate
- [ ] Task 4: face vs shell from deflection; replace the wrench in registration / active tapping; recommended detector
- [ ] Camera-noise sensitivity (0.1-0.3 mm, 0.2-0.5 deg per frame; lag)

## Log

### 2026-12-16: probes on `scripted_s3_b0` (scratch, CPU, seconds each)

Physics of the signal (cantilever L = 25 mm free cable + the 48 mm rigid plug from the cable's end to the tip, EI 3e-4..3e-3):
lateral tip compliance = (L^3/3 + L^2 a + L a^2)/EI = 9.3e-5/EI m/N -> **3-31 N/m at the tip** (31 N/m stiff, 8 N/m mid,
3 N/m soft: the 58-576 N/m in the ideas note is at the cable's end, without the plug's lever); plug rotation per
lateral tip force (L^2/2 + L a)/EI = 1.5e-3/EI rad/N -> 0.01 N lateral = 0.3-3 deg. So the camera is a ~0.005-0.02 N
lateral force sensor. The cable is axially rigid (angular joints only): an AXIAL push shows only through the bending it
causes (edge torque, friction, buckling).

- D cancels: the left-relative in-hand rotation R_hm(t) R_hm(ref)^T equals the true one to 3e-5 deg (checked).
- Free air (before any contact), deflection vs the episode's first step: rotation p50 0.22 / p99 5.3 / max 14.6 deg;
  tip 0.22 / 4.2 mm. **The tail is the slip model's creep** (low pad mu, ~4% of episodes): the plug ROLLS about the
  cable axis (up to 12 deg) and slides ALONG it (up to 5.6 mm) in free air. Split into bending (rotation across the
  plug axis, the tip's lateral displacement) and twist / axial: bending p50 0.20 / p99 0.66 / p99.9 1.05 deg, lateral
  tip 0.23 / 0.82 / 1.44 mm; twist and axial carry the creep. -> **detect on the bending part only.**
- Bending and lateral tip displacement are 0.92-0.97 correlated (one cantilever mode).
- Gravity sag (hand tilt changes of 0-4 deg in the sweeps) explains only 13% of the free-air bending variance
  (fit c = -7.4e-5 rad EI per unit change of the gravity direction; the beam estimate is ~1.1e-4); compensating it
  moves p99 0.66 -> 0.63 deg. Not worth it at sweep tilts. The rest is hand-motion dynamics (~0.2 deg).
- Contact rows in the shell with ncon > 0 and |F| ~ 0.05 N show 4-5 deg / 5 mm of deflection (the walls hold the tip
  while the hand is off-axis): the camera sees forces far below the 0.5 N truth threshold. Truth negatives must be
  ncon == 0, not |F| < 0.5.
- After a release, the plug can swing / be kicked (true tip z jumping 7 mm a step after a 40-deg bend in the shell is
  released): deflection of 5-40 deg in free air for 1-20 steps. Rare (76 of 120k free rows in s0), but they set
  the FAR-1e-3 threshold if counted -> negatives exclude a 5-step release guard (`RELEASE_GUARD`), and release
  transients are reported separately.

### 2026-12-16: `scripts/pcia_cable_sensor.py` (new), per-file features

`OMP_NUM_THREADS=4 ./run_usb.sh python scripts/pcia_cable_sensor.py` (all five sweeps, ~15-30 s each, peak ~1.4 GB)
-> `logs/pcia/cable_sensor/<tag>_{rows,onsets,contact}.npz`, `<tag>_summary.json`, log `run_all.log`. See its
docstring for the definitions (deflection in the reference plug frame; R1 = first-5-step reference, R2 = + EMA offset
while quiet; statistics bend / lat / comb / *_m3 / rate3; cameras c0 (ideal), c1 (0.1 mm, 0.2 deg), c2 (0.2 mm,
0.35 deg), c3 (0.3 mm, 0.5 deg) per frame per axis, c2L2 (c2 + 2-step delay); wrench env 0.3 N and hw 2 N per step +
per-episode bias of the same size, raw / tared on the first 5 steps; plug_* = true contact force + noise as
register / ActiveTapper use).

First look (scripted_s0_b0, onsets = first ncon > 0 after >= 5 free steps; scripted descent pushes to ~4.5 N within 2-3
steps of the touch): median comb (deg + mm) after the touch 0.12 / 0.42 / 0.80 / 1.0 at +2 / +3 / +4 / +5 steps,
against the env wrench 1.8 / 3.8 / 4.4 N. Per onset, the 10-step max of c0 comb: q10/25/50 = 0.63 / 0.87 / 1.28, by
EI third soft 1.26 / 1.9 / 2.5, mid 0.71 / 0.96 / 1.24, stiff 0.49 / 0.65 / 0.86 (pre-touch 10-step max p50 0.12,
p99 1.34). **A face touch is an axial push: the camera sees only the ~1 deg of bending it causes**, not the 4.5 N.
