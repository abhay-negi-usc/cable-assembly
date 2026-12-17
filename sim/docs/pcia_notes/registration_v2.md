# Registration v2: robust registration, and registration on D2's own contacts (workstream "registration-v2")

Owner: agent "registration-v2". Owns (new files only): `src/cable_assembly_sim/pcia/register_v2.py`
(`RegistrarV2`), `scripts/pcia_usb_register_eval2.py` (offline eval: fit + analyse). Outputs:
`sim/logs/pcia/registration_v2/`. Started 2026-12-16. Offline only (recorded sweeps), GPU-light, every GPU run through
`scripts/gpu_slot.sh`.

Tasks: (1) make registration robust (posterior over the multi-start candidates, a gate, the prior's support, better
rows), measured on `tap_s4_b0` (18, 25 s) and `scripted_s0_b0` (pecks); (2) ideas.md idea 5: register D2's own
contacts (`policy_s2_b0`) at 10/20/30/40 s, by failure type, and the implied two-attempt success; (3) recommend the
registration for `pcia_usb_online.py`'s `TapRegistration` and a retry around D2.

## Status / next steps (kept current)

- [ ] smoke test of `register_v2.py` + `eval2 fit`
- [ ] task 1 on taps, pecks
- [ ] task 2 on the D2 sweep
- [ ] recommendation

## Findings

### F1. The in-hand bias D is 4-DOF, and v1's bounds cut off its real range (found before any run)

The sweeps' episode tables give D (`ep_D`) and the grasp's knowledge error (`ep_err[:, :4]` x (3 mm, 3 mm, 0.052 rad,
0.052 rad)). A linear fit over the 2539 episodes of `tap_s4_b0` is exact to < 0.1 mm:

    D_x = 0, D_y = g_y + 1.538 mm/deg x rot (lever 88.1 mm), D_z = g_z, D_rotvec = (rot, 0, roll)
    g_y, g_z in +-3 mm; rot, roll in +-3 deg (uniform)

So |D_y| reaches 7.5 mm (p90 5.2 mm), but v1 (`Registrar`) models D as 6 free DOF bounded at 3 mm / 3 deg (iterates
clamped at 1.5x = 4.5 mm) with a quadratic prior `0.02 (d/b)^2` on them. The true pose is then outside or at the edge of
v1's box, and its prior term alone is ~0.02 x (5/3)^2 = 0.06 mm of loss: the size of the whole "truth scores worse
than the found pose by ~0.05 mm" gap in the v1 diagnosis (report section 3). Also, the socket's prior is uniform in a
box (env `CableErrorCfg`: +-7 mm x, y, +-10 mm z, +-7 deg each), so a quadratic pull to the centre biases the estimate
toward the prior. `RegistrarV2(bias="grasp", prior="box")` models both as the env draws them.

## Log of what was run
