"""The PCIA-CAD pieces for the cable-held USB-A task (src/cable_assembly_sim/pcia): the CAD clearance at known poses,
the rotation helpers, the paper's mode clustering on a synthetic two-contact set, and registration recovering a
known socket offset. GPU; the clearance needs the USDs from scripts/build_usb.py (McMaster's CAD, gitignored).

    ./run_usb.sh python -m pytest tests/test_pcia.py
"""

import math

import numpy as np
import pytest
import torch

from cable_assembly_sim.newton_usb.model import PLUG_USD, SOCKET_USD

needs_cad = pytest.mark.skipif(not (PLUG_USD.exists() and SOCKET_USD.exists()) or not torch.cuda.is_available(),
                               reason="needs CUDA and scripts/build_usb.py's USDs (McMaster CAD)")


@pytest.fixture(scope="module")
def clearance():
    from cable_assembly_sim.pcia.clearance import Clearance

    return Clearance("cuda:0", n_plug=3000, n_sock=3000)


def _c(C, p, rot_deg=(0.0, 0.0, 0.0)):
    from cable_assembly_sim.pcia.clearance import so3_exp

    R = so3_exp(torch.tensor([rot_deg], device="cuda:0") * math.pi / 180)
    return C(R, torch.tensor([p], device="cuda:0", dtype=torch.float32)).item()


@needs_cad
def test_clearance_known_poses(clearance):
    assert abs(_c(clearance, (0, 0, 0))) < 0.03  # seated: on the pocket floor
    assert 0.08 < _c(clearance, (0, 0, 2)) < 0.2  # in the shell: its side clearance (0.125 mm)
    assert _c(clearance, (0, 0, 15)) > 3.0  # 15 mm up: clear of everything
    assert _c(clearance, (3, 0, 0)) < -2.0  # pushed sideways into the walls
    assert abs(_c(clearance, (19, 0, 9.74))) < 0.05  # resting on the panel beside the plate
    assert _c(clearance, (0, 0, 0), (0, 2, 0)) < -0.1  # seated and tilted: into the shell


def test_so3_round_trip():
    from cable_assembly_sim.pcia.clearance import so3_exp, so3_log

    w = torch.randn(64, 3) * 0.8
    assert torch.allclose(so3_log(so3_exp(w)), w, atol=1e-5)


def test_modes_two_contacts():
    """Two contact families with opposite force directions at nearby poses: two modes, stable."""
    from cable_assembly_sim.pcia.modes import cluster, descriptors

    rng = np.random.default_rng(0)
    n = 3000
    P = np.c_[rng.uniform(-5, 5, (2 * n, 2)), rng.uniform(0, 1, (2 * n, 1)), rng.normal(0, 1, (2 * n, 3))]
    P[n:, 0] += 12.0  # the second family sits apart in pose
    W = np.zeros((2 * n, 6))
    W[:n, 0], W[n:, 0] = 1.0, -1.0  # pushed +x / -x
    W[:, 2] = 0.3
    W[:, :3] += rng.normal(0, 0.05, (2 * n, 3))
    W[:, 3:] = rng.normal(0, 1e-3, (2 * n, 3))
    D, rank, ell = descriptors(P, W)
    lab, k, noise, _, stab = cluster(D, n_sub=4000)
    assert k == 2 and min(stab) > 0.9
    assert (lab[:n] == lab[0]).mean() > 0.95 and (lab[n:] != lab[0]).mean() > 0.95


@needs_cad
def test_registration_recovers_offset(clearance):
    """Synthetic taps on the face, on the clearance field's zero set, seen through a socket off by (1.5, -1, 0.5) mm
    and 1.7 deg: the estimate's tip height is within 0.3 mm (a flat face pins the height and tilt; it constrains x, y
    little, so laterally only within 3 mm)."""
    from cable_assembly_sim.pcia.clearance import so3_exp
    from cable_assembly_sim.pcia.register import Registrar

    dev = "cuda:0"
    g = torch.Generator(device=dev).manual_seed(0)
    # True relative poses in contact: a sweep down the axis (in the shell, c ~ 0.1) and spots on the face.
    xs = torch.linspace(-9, 9, 13, device=dev)
    face = torch.stack(torch.meshgrid(xs, torch.tensor([-6.0, 6.0], device=dev), indexing="ij"), -1).reshape(-1, 2)
    t_face = torch.cat((face, torch.zeros(len(face), 1, device=dev)), -1)
    lo, hi = torch.zeros(len(t_face), device=dev), torch.full((len(t_face),), 20.0, device=dev)
    I = torch.eye(3, device=dev).expand(len(t_face), 3, 3)
    for _ in range(30):  # bisect each spot's height onto the clearance's zero set
        mid = (lo + hi) / 2
        c = clearance(I, t_face + torch.stack((torch.zeros_like(mid), torch.zeros_like(mid), mid), -1))
        hi, lo = torch.where(c > 0, mid, hi), torch.where(c > 0, lo, mid)
    t_face[:, 2] = hi
    T_s = so3_exp(torch.tensor([0.0, 0.03, 0.0], device=dev))  # the true socket: 1.7 deg, (1.5, -1, 0.5) mm
    p_s = torch.tensor([1.5, -1.0, 0.5], device=dev)
    Ri = (T_s @ I)[None]
    ti = ((T_s @ t_face[..., None])[..., 0] + p_s)[None]
    con = torch.ones(1, len(t_face), dtype=torch.bool, device=dev)
    free = torch.zeros_like(con)
    reg = Registrar(clearance, guesses=16, iters=80, estimate_bias=False, bounds=(3.0, 3.0, 3.0, 3.0), seed=0)
    R, t, *_ = reg.fit(torch.eye(3, device=dev)[None], torch.zeros(1, 3, device=dev), Ri, ti, con, free)
    tip = torch.tensor([0.0, 0.0, -4.837], device=dev)
    err = (R[0] @ tip + t[0]) - (T_s @ tip + p_s)
    assert torch.linalg.vector_norm(err[2:]) < 0.3  # height: well constrained by the face
    assert torch.linalg.vector_norm(err[:2]) < 3.0  # lateral: a flat face alone constrains it little
