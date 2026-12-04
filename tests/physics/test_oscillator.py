# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit with no anharmonicity and many levels, against closed forms.

Such a qudit is a harmonic oscillator truncated at its levels: its drive is
a displacement, its T1 is single-photon loss, an exchange coupling to a
transmon gives the dispersive shift, a residual ZZ to a two-level ancilla
reads its photon-number parity, and a resonant exchange with a qubit is the
vacuum Rabi oscillation of the Jaynes-Cummings ladder.
"""

import cmath
import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Coupling, MicrowaveDrive, PhysicalQudit, ResidualZZ

from tests.physics._sim import PASSES, cycles
from tests.physics.conftest import ref


def _system(qudits, couplings=(), residual_zz=()):
    """Qudits given as (frequency_hz, anharmonicity_hz, t1_us, t2_us)."""
    return pulse.quantum_system(
        name="oscillator",
        qudits={
            i: PhysicalQudit(
                i,
                f,
                t1,
                t2,
                anharmonicity_hz=a,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i, (f, a, t1, t2) in enumerate(qudits)
        },
        couplings=[Coupling((i, j), g) for i, j, g in couplings],
        residual_zz=[ResidualZZ((i, j), z) for i, j, z in residual_zz],
    )


def _simulate(qs, kernel, **options):
    lowered = pulse.compile(kernel, passes=PASSES).lower(*qs.qudits)
    return pulse.simulate(lowered, **options)


def _idle(duration, qudits):
    if qudits == 1:

        @pulse.kernel
        def idle_one(q):
            wait(get_drive_line(q), duration)

        return idle_one

    @pulse.kernel
    def idle_two(q0, q1):
        d0 = get_drive_line(q0)
        d1 = get_drive_line(q1)
        wait(d0, duration)
        wait(d1, duration)

    return idle_two


def _ladder(levels):
    return np.diag(np.sqrt(np.arange(1, levels)), 1)


def _coherent(beta, levels):
    amplitudes = np.zeros(levels, dtype=complex)
    amplitudes[0] = 1.0
    for n in range(1, levels):
        amplitudes[n] = amplitudes[n - 1] * beta / math.sqrt(n)
    return amplitudes / np.linalg.norm(amplitudes)


def _cats(beta, levels):
    """The even cat, the odd cat and the coherent state of amplitude *beta*."""
    plus, minus = _coherent(beta, levels), _coherent(-beta, levels)
    even, odd = plus + minus, plus - minus
    return even / np.linalg.norm(even), odd / np.linalg.norm(odd), plus


def test_a_resonant_drive_displaces_the_vacuum_into_a_coherent_state():
    entry = ref("oscillator_displacement")
    p, expected, tolerance = entry["params"], entry["expected"], entry["tolerance"]
    levels = p["levels"]
    qs = _system([(p["f_q_hz"], 0.0, 0.0, 0.0)])
    duration, amplitude = cycles(p["T_ns"]), p["A"]

    @pulse.kernel
    def displace(q):
        drive(get_drive_line(q), square(duration, amplitude))

    rho = _simulate(qs, displace, levels=levels).density_matrix
    mean = expected["mean_photons"]
    poisson = [math.exp(-mean) * mean**n / math.factorial(n) for n in range(levels)]
    assert np.real(np.diag(rho)) == pytest.approx(poisson, abs=tolerance["abs"])
    a = np.trace(rho @ _ladder(levels))
    assert (a.real, a.imag) == pytest.approx(
        (expected["a_re"], expected["a_im"]), abs=tolerance["abs"]
    )
    assert np.real(np.trace(rho @ rho)) == pytest.approx(expected["purity"], abs=tolerance["abs"])


def test_single_photon_loss_keeps_a_coherent_state_pure_and_coherent():
    entry = ref("oscillator_single_photon_loss")
    p, expected, tolerance = entry["params"], entry["expected"], entry["tolerance"]
    levels = p["levels"]
    qs = _system([(p["f_q_hz"], 0.0, p["T1_us"], p["T2_us"])])
    rho = _simulate(
        qs,
        _idle(cycles(p["T_ns"]), 1),
        levels=levels,
        initial_state=_coherent(p["beta"], levels),
        dt_ns=tolerance["dt_ns"],
    ).density_matrix
    mean = np.real(np.trace(rho @ np.diag(np.arange(levels))))
    assert mean == pytest.approx(expected["mean_photons"], rel=tolerance["rel"])
    a = np.trace(rho @ _ladder(levels))
    assert a.real == pytest.approx(expected["a_re"], rel=tolerance["rel"])
    assert a.imag == pytest.approx(expected["a_im"], abs=tolerance["purity_abs"])
    assert np.real(np.trace(rho @ rho)) == pytest.approx(
        expected["purity"], abs=tolerance["purity_abs"]
    )


def test_dispersive_shift_of_a_resonator_by_a_transmon():
    """A Ramsey of the resonator (qudit 1) with the transmon (qudit 0) in
    |0> and in |1>: the resonator's 0-1 coherence turns faster or slower by
    2 chi, the dispersive shift of the exchange coupling."""
    entry = ref("dispersive_shift_chi")
    p, expected, tolerance = entry["params"], entry["expected"], entry["tolerance"]
    nq, nr = p["transmon_levels"], p["resonator_levels"]
    qs = _system(
        [(p["fq_GHz"] * 1e9, p["alpha_MHz"] * 1e6, 0.0, 0.0), (p["fr_GHz"] * 1e9, 0.0, 0.0, 0.0)],
        couplings=[(0, 1, p["g_MHz"] * 1e6)],
    )
    phases = []
    for k in (0, 1):
        psi = np.zeros(nq * nr, dtype=complex)
        psi[k] = psi[k + nq] = 1.0 / math.sqrt(2.0)
        rho = _simulate(
            qs, _idle(cycles(p["T_ns"]), 2), levels={0: nq, 1: nr}, initial_state=psi
        ).density_matrix
        phases.append(cmath.phase(rho[k, k + nq]))
    conditional = (phases[1] - phases[0] + math.pi) % (2 * math.pi) - math.pi
    assert conditional == pytest.approx(
        expected["conditional_phase_500ns_rad"], abs=tolerance["conditional_phase_abs_rad"]
    )
    # The phase has turned more than once: count the turns from chi_ED.
    turns = round(
        (2 * math.pi * 2 * expected["chi_ED_MHz"] * 1e-3 * p["T_ns"] - conditional) / (2 * math.pi)
    )
    chi_mhz = (conditional + 2 * math.pi * turns) / (2 * math.pi * p["T_ns"]) / 2 * 1e3
    assert chi_mhz == pytest.approx(expected["chi_ED_MHz"], rel=tolerance["ramsey_vs_ED_rel"])
    assert chi_mhz == pytest.approx(expected["chi_formula_MHz"], rel=tolerance["formula_vs_ED_rel"])


def _excited(rho, levels):
    """The qubit's (qudit 0, two levels) excited population."""
    return sum(rho[1 + 2 * n, 1 + 2 * n].real for n in range(levels))


def test_vacuum_rabi_oscillation_follows_the_jaynes_cummings_ladder():
    """A qubit resonant with a mode of 12 levels, from |e, n>: the qubit's
    population oscillates at the splitting 2 g times sqrt(n + 1)."""
    entry = ref("vacuum_rabi_wallraff2004")
    p, expected, tolerance = entry["params"], entry["expected"], entry["tolerance"]
    nr = p["resonator_levels"]
    f_hz = p["nu_r_GHz"] * 1e9
    g_hz = expected["splitting_MHz"] / 2 * 1e6
    assert g_hz == pytest.approx(expected["g_over_2pi_MHz"] * 1e6)
    qs = _system([(f_hz, 0.0, 0.0, 0.0), (f_hz, 0.0, 0.0, 0.0)], couplings=[(0, 1, g_hz)])
    for n, row in zip(p["photons"], expected["P_e_by_photons"], strict=True):
        psi = np.zeros(2 * nr, dtype=complex)
        psi[1 + 2 * n] = 1.0
        for t_ns, p_e in zip(p["T_ns"], row, strict=True):
            rho = _simulate(
                qs, _idle(cycles(t_ns), 2), levels={0: p["qubit_levels"], 1: nr}, initial_state=psi
            ).density_matrix
            assert _excited(rho, nr) == pytest.approx(p_e, abs=tolerance["P_e_abs"]), (n, t_ns)
            closed_form = math.cos(2 * math.pi * g_hz * 1e-9 * math.sqrt(n + 1) * t_ns) ** 2
            assert p_e == pytest.approx(closed_form, abs=1e-12)


def test_vacuum_rabi_oscillation_decays_at_the_mean_of_the_two_rates():
    entry = ref("vacuum_rabi_wallraff2004")
    p, expected, tolerance = entry["params"], entry["expected"], entry["tolerance"]
    nr = p["resonator_levels"]
    f_hz = p["nu_r_GHz"] * 1e9
    t1_qubit_us = 1.0 / (2 * math.pi * p["gamma_over_2pi_MHz"])
    t1_resonator_us = 1.0 / (2 * math.pi * p["kappa_over_2pi_MHz"])
    qs = _system(
        [
            (f_hz, 0.0, t1_qubit_us, 2 * t1_qubit_us),
            (f_hz, 0.0, t1_resonator_us, 2 * t1_resonator_us),
        ],
        couplings=[(0, 1, expected["g_over_2pi_MHz"] * 1e6)],
    )
    psi = np.zeros(2 * nr, dtype=complex)
    psi[1] = 1.0
    for t_ns, p_e in zip(p["T_ns"], expected["P_e_with_decay"], strict=True):
        rho = _simulate(
            qs, _idle(cycles(t_ns), 2), levels={0: p["qubit_levels"], 1: nr}, initial_state=psi
        ).density_matrix
        assert _excited(rho, nr) == pytest.approx(p_e, abs=tolerance["P_e_abs"]), t_ns
        assert np.real(np.trace(rho)) == pytest.approx(1.0, abs=1e-9)


def _parity(pulse_ns, wait_ns):
    duration, pause = cycles(pulse_ns), cycles(wait_ns)
    amplitude = (math.pi / 2) / pulse_ns

    @pulse.kernel
    def parity(mode, ancilla):
        s = get_drive_line(mode)
        d = get_drive_line(ancilla)
        r = get_readout_line(ancilla)
        drive(d, square(duration, amplitude))
        wait(d, pause)
        drive(d, square(duration, amplitude))
        sync(d, r, s)
        return readout(r, square(200, 0.05))

    return parity


def _ancilla_reads_one(entry, pulse_ns, wait_ns, dt_ns):
    p = entry["params"]
    n_mode = p["mode_levels"]
    qs = _system(
        [(p["f_mode_hz"], 0.0, 0.0, 0.0), (p["f_ancilla_hz"], p["alpha_ancilla_hz"], 0.0, 0.0)],
        residual_zz=[(0, 1, p["zeta_hz"])],
    )
    kernel = _parity(pulse_ns, wait_ns)
    ground = np.array([1.0, 0.0], dtype=complex)
    out = []
    for state in _cats(p["beta"], n_mode):
        result = _simulate(
            qs,
            kernel,
            levels={0: n_mode, 1: p["ancilla_levels"]},
            initial_state=np.kron(ground, state),
            dt_ns=dt_ns,
        )
        out.append(sum(b.probability for b in result.branches if b.levels[0] == 1))
    return out


def test_photon_number_parity_read_through_an_ancilla():
    """Short pulses and a wait of 1 / (2 zeta): the ancilla reads the mode's
    photon-number parity, 1 for an even cat, 0 for an odd one, and
    (1 + e^{-2 |beta|^2}) / 2 for a coherent state. It reads the exact
    evolution with those pulses, which differs from the ideal by the shift
    acting during the pulses."""
    entry = ref("parity_through_dispersive_ancilla")
    p = entry["params"]
    read = _ancilla_reads_one(
        entry, p["short_pulse_ns"], p["short_wait_ns"], entry["tolerance"]["short_pulses_dt_ns"]
    )
    assert read == pytest.approx(
        entry["expected"]["P1_short_pulses"], abs=entry["tolerance"]["short_pulses_abs"]
    )
    assert read == pytest.approx(
        entry["expected"]["P1_ideal"], abs=entry["tolerance"]["short_pulses_vs_ideal_abs"]
    )
    beta = p["beta"]
    assert entry["expected"]["P1_ideal"][2] == pytest.approx(
        0.5 * (1.0 + math.exp(-2.0 * beta * beta))
    )


def test_photon_number_parity_with_pulses_the_shift_acts_during():
    """With 20 ns pulses the shift acts during them; the result is the
    sum over photon numbers of a two-level evolution each."""
    entry = ref("parity_through_dispersive_ancilla")
    p = entry["params"]
    read = _ancilla_reads_one(entry, p["pulse_ns"], p["wait_ns"], entry["tolerance"]["dt_ns"])
    assert read == pytest.approx(entry["expected"]["P1"], abs=entry["tolerance"]["abs"])
