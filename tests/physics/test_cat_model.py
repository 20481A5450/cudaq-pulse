# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A cat held by the two-photon exchange under ``CatModel``.

- The pump and the buffer drive take the storage from vacuum to
  ``|alpha|^2 = eps_d / g2`` photons, and keep its parity but for
  single-photon loss.
- ``result.code_state`` gives the cat in ``|+alpha>``, ``|-alpha>``.
- ``buffer="eliminated"`` is the numpy Lindblad equation of the storage
  alone with the jump operator ``sqrt(kappa_2) (a^2 - alpha^2)``, and agrees
  with the buffer modeled where the buffer is fast.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems.cat import CatModel

_G2_HZ, _DRIVE_HZ = 1.0e6, 10.0e6  # cat_chain's: g2 at pump 1, eps at amplitude 1


@pulse.kernel
def _hold(storage, buffer, pump: float, buffer_drive: float, duration):
    storage_line, buffer_line = get_drive_line(storage), get_drive_line(buffer)  # noqa: F821
    pump_line = get_coupling_line(storage, buffer)  # noqa: F821
    sync(storage_line, buffer_line, pump_line)  # noqa: F821
    drive(pump_line, square(duration, pump), tone=pump_line.tone)  # noqa: F821
    drive(buffer_line, square(duration, buffer_drive))  # noqa: F821


def _cat(photons=2.0, buffer="modeled", buffer_t1_us=0.016, levels=(16, 4)):
    one = pulse.quantum_system("cat_chain:1")
    qudits = dict(one.physical_qudits)
    qudits[1] = qudits[1].replace(t1_us=buffer_t1_us, t2_star_us=2 * buffer_t1_us)
    return one.replace(
        qudits=qudits,
        model=CatModel(
            cats={0: 1}, photons=photons, levels={0: levels[0], 1: levels[1]}, buffer=buffer
        ),
    )


def _storage(result):
    from cudaq_pulse.runtime._expectations import _reduced

    rho = _reduced(np.asarray(result.density_matrix), result.dims, (result.qudits.index(0),))
    n = rho.shape[0]
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    photons = float(np.real(np.trace(rho @ a.conj().T @ a)))
    parity = float(np.real(np.trace(rho @ np.diag((-1.0) ** np.arange(n)))))
    return rho, photons, parity


def _held(qs, photons, duration_ns):
    return pulse.simulate(
        _hold,
        qs.qudit("C0"),
        qs.qudit("B0"),
        1.0,
        -photons * _G2_HZ / _DRIVE_HZ,
        duration_ns * pulse.ns,
    )


@pytest.mark.level2
def test_the_hold_brings_the_storage_to_eps_d_over_g2_and_keeps_its_parity():
    qs = _cat(photons=2.0)
    result = _held(qs, 2.0, 1000)
    _, photons, parity = _storage(result)
    # kappa_b / g2 = 10: the buffer's own photons hold back a few per cent,
    # and 1 us is a few times the time the cat takes to grow.
    assert photons == pytest.approx(2.0, abs=0.12)
    # Single-photon loss alone flips the parity: at most 2 kappa_1 |alpha|^2 t.
    kappa_1 = 1.0 / (qs.physical_qudits[0].t1_us * 1e3)  # per ns
    assert 1.0 >= parity >= math.exp(-2 * kappa_1 * 2.0 * 1000) - 0.01
    state = result.code_state(qs.qudit("C0"))
    assert state.leakage < 0.01
    # The even cat: an equal superposition, its coherence the parity's half.
    assert state.density_matrix[0, 0].real == pytest.approx(0.5, abs=0.01)
    assert state.density_matrix[0, 1].real == pytest.approx(parity / 2, abs=0.02)


@pytest.mark.level2
def test_the_pump_alone_or_the_buffer_drive_alone_leaves_the_storage_empty():
    qs = _cat()
    c0, b0 = qs.qudit("C0"), qs.qudit("B0")
    for pump, buffer_drive in ((1.0, 0.0), (0.0, -0.2)):
        result = pulse.simulate(_hold, c0, b0, pump, buffer_drive, 200 * pulse.ns)
        assert _storage(result)[1] < 1e-9


def _lindblad_reference(qs, photons, duration_ns, steps):
    """The storage alone, in numpy: L_2 = sqrt(kappa_2) (a^2 - alpha^2),
    its single-photon loss and its Kerr, from vacuum, by RK4."""
    storage, buffer = qs.physical_qudits[0], qs.physical_qudits[1]
    n = qs.model.levels_of(0)
    a = np.diag(np.sqrt(np.arange(1, n)), 1).astype(complex)
    kappa_b = 1.0 / (buffer.t1_us * 1e3)  # rad/ns
    g2 = 2 * math.pi * _G2_HZ * 1e-9
    kappa_2 = 4 * g2**2 / kappa_b
    kappa_1 = 1.0 / (storage.t1_us * 1e3)
    kerr = 2 * math.pi * storage.anharmonicity_hz * 1e-9
    number = np.arange(n)
    h = np.diag(kerr / 2 * number * (number - 1)).astype(complex)
    # T2* holds single-photon loss and pure dephasing, which turns the
    # coherence of levels m and k at gamma_phi (m - k)^2.
    gamma_phi = 1.0 / (storage.t2_star_us * 1e3) - kappa_1 / 2
    jumps = [
        math.sqrt(kappa_2) * (a @ a - photons * np.eye(n)),
        math.sqrt(kappa_1) * a,
        math.sqrt(2 * gamma_phi) * np.diag(number).astype(complex),
    ]
    rho = np.zeros((n, n), complex)
    rho[0, 0] = 1.0

    def lindblad(r):
        out = -1j * (h @ r - r @ h)
        for c in jumps:
            cd = c.conj().T
            out += c @ r @ cd - 0.5 * (cd @ c @ r + r @ cd @ c)
        return out

    dt = duration_ns / steps
    for _ in range(steps):
        k1 = lindblad(rho)
        k2 = lindblad(rho + 0.5 * dt * k1)
        k3 = lindblad(rho + 0.5 * dt * k2)
        k4 = lindblad(rho + dt * k3)
        rho = rho + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return rho


@pytest.mark.level1
def test_the_buffer_left_out_is_the_two_photon_loss_of_the_storage_alone():
    qs = _cat(photons=2.0, buffer="eliminated")
    result = _held(qs, 2.0, 600)
    assert result.qudits == (0,) and result.dims == (16,)
    rho = np.asarray(result.density_matrix)
    reference = _lindblad_reference(qs, 2.0, 600, 6000)
    assert np.allclose(rho, reference, atol=1e-6)


@pytest.mark.level2
def test_the_buffer_left_out_agrees_with_the_buffer_modeled_where_it_is_fast():
    # kappa_b / g2 = 10: what the elimination leaves out is of order
    # (g2 |alpha| / kappa_b)^2, a few in a hundred.
    full = _cat(photons=2.0)
    reduced = _cat(photons=2.0, buffer="eliminated")
    modeled = _held(full, 2.0, 600)
    eliminated = _held(reduced, 2.0, 600)
    rho_m, photons_m, parity_m = _storage(modeled)
    rho_e, photons_e, parity_e = _storage(eliminated)
    assert photons_e == pytest.approx(photons_m, abs=0.05)
    assert parity_e == pytest.approx(parity_m, abs=0.005)
    assert np.abs(rho_e - rho_m).max() < 0.02
    cs_m = modeled.code_state(full.qudit("C0"))
    cs_e = eliminated.code_state(reduced.qudit("C0"))
    assert np.abs(cs_e.density_matrix - cs_m.density_matrix).max() < 0.01
    assert cs_e.leakage == pytest.approx(cs_m.leakage, abs=0.005)


def test_the_buffer_left_out_refuses_what_it_does_not_simulate():
    qs = _cat(buffer="eliminated")
    c0, b0 = qs.qudit("C0"), qs.qudit("B0")
    with pytest.raises(pulse.UnsupportedError, match="shots"):
        pulse.simulate(_hold, c0, b0, 1.0, -0.2, 100 * pulse.ns, shots_count=10)
