# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A coupling that states its own operator, against Lindblad references in numpy.

The process is the two-photon exchange g (a^2 b^dagger + h.c.) of a storage
mode a and a lossy buffer mode b, both linear (an ``OscillatorModel`` with
no anharmonicity), the buffer losing photons at kappa_b = 1 / T1. The
reference integrates the same Lindblad equation, built here from the
ladder operators and exponentiated through the eigenvectors of its
superoperator, in the qudits' rotating references: with f_b = 2 f_a the
term is static; with f_b = 2 f_a + delta it turns at delta, and the
reference is taken where it is static, H' = 2 pi delta n_b + H, and turned
back. Across truncations the simulated state converges to the untruncated
one. With kappa_b much larger than g the buffer can be eliminated, which
leaves two-photon loss at kappa_2 = 4 g^2 / kappa_b: that limit, a numpy
model inside these tests only, is checked against the full model with its
error bound.
"""

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit

from tests.physics._sim import PASSES, cycles

F_STORAGE_HZ = 4.0e9


def two_photon(a, b):
    """g (a^2 b^dagger + h.c.): the simulator adds the conjugate."""
    return a @ a @ b.conj().T


def _system(g_hz, kappa_b, delta_hz=0.0, operator=two_photon):
    """Storage (qudit 0, no loss) and buffer (qudit 1, T1 = 1 / kappa_b ns)."""
    t1_us = 1.0e-3 / kappa_b
    return pulse.quantum_system(
        name="two-photon",
        qudits={
            0: PhysicalQudit(0, F_STORAGE_HZ, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(
                1, 2 * F_STORAGE_HZ + delta_hz, t1_us, 2 * t1_us, anharmonicity_hz=None
            ),
        },
        couplings=[Coupling((0, 1), g_hz, operator=operator)],
        model=OscillatorModel(),
    )


def _idle(duration):
    @pulse.kernel
    def idle(s, b):
        ds = get_drive_line(s)
        db = get_drive_line(b)
        wait(ds, duration)
        wait(db, duration)

    return idle


def _simulated(qs, t_ns, ds, db, psi0, **options):
    lowered = pulse.compile(_idle(cycles(t_ns)), passes=PASSES).lower(*qs.qudits)
    return pulse.simulate(
        lowered, levels={0: ds, 1: db}, initial_state=psi0, **options
    ).density_matrix


def _ladder(d):
    return np.diag(np.sqrt(np.arange(1, d, dtype=float)), 1).astype(complex)


def _coherent(alpha, d):
    psi = np.zeros(d, dtype=complex)
    psi[0] = 1.0
    for n in range(1, d):
        psi[n] = psi[n - 1] * alpha / math.sqrt(n)
    return psi / np.linalg.norm(psi)


def _start(storage, db):
    """The storage state *storage* with the buffer in vacuum, storage the
    fastest digit (the library's order)."""
    vacuum = np.zeros(db, dtype=complex)
    vacuum[0] = 1.0
    return np.kron(vacuum, storage)


def _lindblad(h, jumps, rho0, t):
    """rho(t) under -i [h, rho] + sum_c (c rho c^+ - {c^+ c, rho} / 2), by the
    eigenvectors of the superoperator (row-major vectorization)."""
    n = h.shape[0]
    eye = np.eye(n)
    lv = -1j * (np.kron(h, eye) - np.kron(eye, h.T))
    for c in jumps:
        cc = c.conj().T @ c
        lv += np.kron(c, c.conj()) - 0.5 * (np.kron(cc, eye) + np.kron(eye, cc.T))
    values, vectors = np.linalg.eig(lv)
    weights = np.linalg.solve(vectors, rho0.reshape(-1))
    return (vectors @ (np.exp(values * t) * weights)).reshape(n, n)


def _reference(g_hz, kappa_b, delta_hz, ds, db, storage, t_ns):
    """The two-photon exchange with a lossy buffer at *ds* x *db* levels, in
    the qudits' rotating references, at *t_ns*."""
    a = np.kron(np.eye(db), _ladder(ds))
    b = np.kron(_ladder(db), np.eye(ds))
    g = 2 * math.pi * g_hz * 1e-9
    w = 2 * math.pi * delta_hz * 1e-9
    o = a @ a @ b.conj().T
    nb = b.conj().T @ b
    h = g * (o + o.conj().T) + w * nb
    psi = _start(storage, db)
    rho = _lindblad(h, [math.sqrt(kappa_b) * b], np.outer(psi, psi.conj()), t_ns)
    # Back from the reference that turns with the buffer: entries between
    # buffer levels m and m' turn by exp(i w t (m - m')).
    levels_b = np.repeat(np.arange(db), ds)
    return rho * np.exp(1j * w * t_ns * (levels_b[:, None] - levels_b[None, :]))


G_HZ = 2.0e6
KAPPA_B = 0.1  # 1 / ns
ALPHA = 1.5
T_NS = 200.0


@pytest.mark.parametrize(
    ("ds", "db"),
    [
        (8, 3),
        pytest.param(10, 3, marks=pytest.mark.level2),
        pytest.param(12, 4, marks=pytest.mark.level2),
    ],
)
def test_the_two_photon_exchange_with_a_lossy_buffer_is_the_lindblad_reference(ds, db):
    qs = _system(G_HZ, KAPPA_B)
    psi0 = _start(_coherent(ALPHA, ds), db)
    rho = _simulated(qs, T_NS, ds, db, psi0)
    expected = _reference(G_HZ, KAPPA_B, 0.0, ds, db, _coherent(ALPHA, ds), T_NS)
    error = float(np.abs(rho - expected).max())
    assert error < 1e-8, error
    # Photons were lost: the term is not left out.
    n = np.diag(np.kron(np.eye(db), np.diag(np.arange(ds)))).real
    assert float(np.real(np.trace(rho))) == pytest.approx(1.0, abs=1e-10)
    assert float(np.real(np.diag(rho)) @ n) < ALPHA**2 - 0.3


def _storage(rho, ds, db, keep):
    """The storage's reduced state, at its first *keep* levels."""
    full = np.trace(rho.reshape(db, ds, db, ds), axis1=0, axis2=2)
    return full[:keep, :keep]


@pytest.mark.level2
def test_the_simulated_state_converges_with_the_truncation():
    """The storage's state on its first six levels, simulated at 8, 10, 12
    and 14 levels: each step of two levels moves it by a tenth or less of
    the one before (6e-4, 4e-5, 2e-6), the last by less than 1e-5; the
    buffer at 3, 4 and 5 levels (storage at 12) the same (6e-4, 2e-5)."""
    qs = _system(G_HZ, KAPPA_B)
    states = []
    for ds in (8, 10, 12, 14):
        rho = _simulated(qs, T_NS, ds, 3, _start(_coherent(ALPHA, ds), 3))
        states.append(_storage(rho, ds, 3, 6))
    steps = [float(np.abs(x - y).max()) for x, y in zip(states, states[1:], strict=False)]
    assert steps[1] < steps[0] / 10 and steps[2] < steps[1] / 10, steps
    assert steps[2] < 1e-5, steps
    buffers = [
        _storage(_simulated(qs, T_NS, 12, db, _start(_coherent(ALPHA, 12), db)), 12, db, 6)
        for db in (3, 4, 5)
    ]
    first, second = (float(np.abs(x - y).max()) for x, y in zip(buffers, buffers[1:], strict=False))
    assert second < first / 10 and second < 1e-4, (first, second)


@pytest.mark.parametrize("delta_hz", [3.0e6, -5.0e6])
def test_a_detuned_operator_turns_at_its_detuning(delta_hz):
    """f_b = 2 f_a + delta: a^2 b^dagger turns at delta in the qudits'
    references; the simulator gives it a cosine and a sine, as an exchange
    of detuned qudits."""
    ds, db = 8, 3
    qs = _system(G_HZ, KAPPA_B, delta_hz)
    psi0 = _start(_coherent(ALPHA, ds), db)
    rho = _simulated(qs, T_NS, ds, db, psi0)
    expected = _reference(G_HZ, KAPPA_B, delta_hz, ds, db, _coherent(ALPHA, ds), T_NS)
    assert float(np.abs(rho - expected).max()) < 1e-7
    resonant = _reference(G_HZ, KAPPA_B, 0.0, ds, db, _coherent(ALPHA, ds), T_NS)
    assert float(np.abs(rho - resonant).max()) > 1e-3


def test_the_operator_and_its_conjugate_give_one_term():
    ds, db = 6, 3
    psi0 = _start(_coherent(ALPHA, ds), db)
    given = _simulated(_system(G_HZ, KAPPA_B, 2.0e6), 100.0, ds, db, psi0)
    conjugate = _simulated(
        _system(G_HZ, KAPPA_B, 2.0e6, operator=lambda a, b: b @ a.conj().T @ a.conj().T),
        100.0,
        ds,
        db,
        psi0,
    )
    assert float(np.abs(given - conjugate).max()) < 1e-10


def test_an_exchange_given_as_an_operator_is_the_models_exchange():
    """Two detuned transmons of three levels: operator=a^dagger b gives the
    state the model's exchange gives (its term g (a^dagger b + h.c.))."""

    def pair(operator):
        coupling = (
            Coupling((0, 1), 12.0e6)
            if operator is None
            else Coupling((0, 1), 12.0e6, operator=operator)
        )
        return pulse.quantum_system(
            name="pair",
            qudits={
                0: PhysicalQudit(0, 5.0e9, 40.0, 30.0, anharmonicity_hz=-2.0e8),
                1: PhysicalQudit(1, 5.15e9, 40.0, 30.0, anharmonicity_hz=-2.2e8),
            },
            couplings=[coupling],
        )

    from cudaq_pulse.runtime.simulate import _default_step

    psi0 = np.zeros(9, dtype=complex)
    psi0[1] = psi0[3] = 1 / math.sqrt(2)
    plain, operated = pair(None), pair(lambda a, b: a.conj().T @ b)
    model = _simulated(plain, 60.0, 3, 3, psi0)
    given = _simulated(operated, 60.0, 3, 3, psi0)
    assert float(np.abs(model - given).max()) < 1e-9
    assert abs(model[1, 3]) > 0.1
    # The default step holds the operator's rotation as it holds the
    # exchange's: the qudits' detuning.
    steps = []
    for qs in (plain, operated):
        lowered = pulse.compile(_idle(cycles(60.0)), passes=PASSES).lower(*qs.qudits)
        steps.append(_default_step(lowered, qs._description, 3))
    assert steps[0] == steps[1]


def _fock(n, d):
    psi = np.zeros(d, dtype=complex)
    psi[n] = 1.0
    return psi


def _two_photons_left(g_hz, kappa_b, t_ns):
    """The population of |2, 0> from |2, 0>, exactly: the evolution without
    a jump stays in {|2, 0>, |0, 1>}, coupled by sqrt(2) g, with |0, 1>
    decaying at kappa_b (amplitude at kappa_b / 2); the jump leaves it."""
    g = 2 * math.pi * g_hz * 1e-9
    m = np.array([[0.0, math.sqrt(2) * g], [math.sqrt(2) * g, -0.5j * kappa_b]])
    values, vectors = np.linalg.eig(m)
    c = vectors @ (np.exp(-1j * values * t_ns) * np.linalg.solve(vectors, [1.0, 0.0]))
    return float(abs(c[0]) ** 2)


@pytest.mark.parametrize("kappa_b", [0.4, 0.8, pytest.param(1.6, marks=pytest.mark.level2)])
def test_the_eliminated_limit_is_two_photon_loss_within_its_bound(kappa_b):
    """With the buffer eliminated (kappa_b >> g), |2> decays to |0> at
    2 kappa_2, kappa_2 = 4 g^2 / kappa_b. Exactly, the amplitude of |2, 0>
    has a slow pole at kappa_b / 4 (1 - sqrt(1 - eps)) = kappa_2 (1 + eps / 4
    + ...), eps = 32 g^2 / kappa_b^2, of weight 1 + eps / 4 + ..., and a
    fast one that is gone after a few 1 / kappa_b: to first order in eps
    the population is (1 + eps / 2) exp(-x (1 + eps / 4)), x = 2 kappa_2 t,
    and the eliminated exp(-x) misses it by exp(-x) |eps / 2 - x eps / 4|,
    at most eps / 2. Checked: the full Lindblad model against the closed
    form, the library against both, and the error of the limit (0.40, 0.45
    and 0.47 of eps at the three kappa_b) under its bound."""
    g = 2 * math.pi * G_HZ * 1e-9
    eps = 32 * g**2 / kappa_b**2
    assert eps < 0.1
    kappa_2 = 4 * g**2 / kappa_b
    ds, db = 4, 3
    psi0 = _start(_fock(2, ds), db)
    n2 = np.kron(np.eye(db), np.diag(_fock(2, ds).real))
    qs = _system(G_HZ, kappa_b)
    worst = 0.0
    for t_ns in (50.0, 150.0, 400.0):
        full = _reference(G_HZ, kappa_b, 0.0, ds, db, _fock(2, ds), t_ns)
        p_full = float(np.real(np.trace(full @ n2)))
        assert p_full == pytest.approx(_two_photons_left(G_HZ, kappa_b, t_ns), abs=1e-10)
        simulated = _simulated(qs, t_ns, ds, db, psi0)
        assert float(np.real(np.trace(simulated @ n2))) == pytest.approx(p_full, abs=1e-8)
        worst = max(worst, abs(p_full - math.exp(-2 * kappa_2 * t_ns)))
    assert worst <= eps / 2, (worst, eps)
    # The error is of the order of eps: not much below it either.
    assert worst > eps / 5, (worst, eps)


def test_a_part_of_several_products_keeps_every_product():
    """O = n_a n_b + n_a^2 is static and, as a matrix of the two qudits, of
    rank two (n (x) n + n^2 (x) 1): both products act. A cross-Kerr and a
    self-Kerr turn the coherences of two coherent states; against the
    unitary exp(-i 2 g O t) in numpy."""
    ds, db = 5, 4
    qs = pulse.quantum_system(
        name="kerr",
        qudits={
            0: PhysicalQudit(0, 4.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, 7.0e9, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[
            Coupling(
                (0, 1),
                1.0e6,
                operator=lambda a, b: (
                    a.conj().T @ a @ b.conj().T @ b + a.conj().T @ a @ a.conj().T @ a
                ),
            )
        ],
        model=OscillatorModel(),
    )
    psi0 = np.kron(_coherent(0.8, db), _coherent(0.9, ds))
    rho = _simulated(qs, 80.0, ds, db, psi0)
    na = np.kron(np.eye(db), np.diag(np.arange(ds, dtype=float)))
    nb = np.kron(np.diag(np.arange(db, dtype=float)), np.eye(ds))
    energy = 2 * (2 * math.pi * 1.0e6 * 1e-9) * np.diag(na @ nb + na @ na)
    psi = np.exp(-1j * energy * 80.0) * psi0
    assert float(np.abs(rho - np.outer(psi, psi.conj())).max()) < 1e-8
