# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Pulses on coupling lines, simulated, against a reference.

The REFERENCE is a small numpy model written here, independent of the
simulator and of the components' own maps: the transmon circuit of
``transmon_model.TransmonCircuit`` for a flux-tuned qudit (not
``FluxTuning``'s own spectrum), a linear interpolation of the declared table
for an exchange control, and ``expm`` of the Hamiltonian, rotating with
the qudits' tones, for the evolution (by its eigenvectors).
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.transmon_model import TransmonCircuit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_EC, _EJ, _D, _IDLE = 1.65e8, 2.6e10, 0.47, 0.5
_TUNING = FluxTuning(ec_hz=_EC, ej_max_hz=_EJ, asymmetry=_D, idle_flux=_IDLE)
_CIRCUIT = TransmonCircuit(_EC, _EJ, _D)
_F0 = _CIRCUIT.f01_hz(_IDLE)
_A0 = _CIRCUIT.anharmonicity_hz(_IDLE)
_EXCHANGE = ExchangeControl(
    unit="volt", amplitudes=(-0.2, 0.0, 0.2), exchange_hz=(1.0e6, 1.0e6, 21.0e6)
)


def _evolved(h, t):
    """exp(-i h t) of a Hermitian *h*."""
    energies, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * energies * t)) @ vectors.conj().T


def _tuned(tuning=_TUNING):
    return pulse.quantum_system(
        name="tuned",
        qudits={0: PhysicalQudit(0, _F0, 0.0, 0.0, anharmonicity_hz=_A0, tuning=tuning)},
    )


def _pair(detuning_hz=0.0, control=_EXCHANGE):
    return pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(i, f, 0.0, 0.0, anharmonicity_hz=-2.0e8)
            for i, f in enumerate((5.0e9 + detuning_hz, 5.0e9))
        },
        couplings=[Coupling((0, 1), strength_hz=1.0e6, control=control)],
    )


@pulse.kernel
def detune(q, amplitude, length):
    get_drive_line(q)
    drive(get_coupling_line(q), square(length, amplitude))


@pulse.kernel
def detune_by(q, amplitude: float, length: int):
    get_drive_line(q)
    drive(get_coupling_line(q), square(length, amplitude))


@pulse.kernel
def ramp(q, amplitude, length):
    get_drive_line(q)
    drive(get_coupling_line(q), gaussian(length, amplitude, length / 5))


@pulse.kernel
def exchange(a, b, amplitude, length):
    get_drive_line(a)
    get_drive_line(b)
    drive(get_coupling_line(a, b), square(length, amplitude))


def _reference_shifts(amplitude):
    """The qudit's frequency and anharmonicity shifts (Hz) at a flux offset,
    from the reference circuit."""
    flux = _IDLE + amplitude
    return _CIRCUIT.f01_hz(flux) - _F0, _CIRCUIT.anharmonicity_hz(flux) - _A0


def _reference_qutrit(amplitudes, dt_ns, psi):
    """The state after the qudit's levels are shifted by each of
    *amplitudes* for *dt_ns*, rotating at the idle frequency: there its
    second level keeps the idle anharmonicity."""
    n = np.diag([0.0, 1.0, 2.0])
    pairs = np.diag([0.0, 0.0, 1.0])  # n (n - 1) / 2
    for amplitude in amplitudes:
        shift, anharmonic = _reference_shifts(amplitude)
        h = 2.0 * math.pi * 1.0e-9 * (shift * n + (_A0 + anharmonic) * pairs)
        psi = _evolved(h, dt_ns) @ psi
    return np.outer(psi, psi.conj())


def test_a_square_pulse_on_a_tuning_line_detunes_the_qudit_by_the_circuits_shift():
    qs = _tuned()
    psi = np.array([1.0, 1.0, 1.0], dtype=complex) / math.sqrt(3.0)
    amplitude, length = -0.12, 80
    shift, _ = _reference_shifts(amplitude)
    assert 1.0e8 < abs(shift) < 2.0e9  # a real detuning, many turns in 40 ns
    duration_ns = length / qs.clock_ghz
    assert duration_ns == 40.0
    rho = pulse.simulate(
        detune, qs.qudits[0], amplitude, length, levels=3, initial_state=psi
    ).density_matrix
    reference = _reference_qutrit([amplitude], duration_ns, psi)
    np.testing.assert_allclose(rho, reference, atol=2e-6)
    # The same with the amplitude a float argument of the kernel.
    again = pulse.simulate(
        detune_by, qs.qudits[0], amplitude, length, levels=3, initial_state=psi
    ).density_matrix
    np.testing.assert_allclose(again, reference, atol=2e-6)
    # Two levels: the frequency shift alone.
    two = pulse.simulate(
        detune, qs.qudits[0], amplitude, length, levels=2, initial_state=psi[:2] * math.sqrt(1.5)
    ).density_matrix
    np.testing.assert_allclose(two, reference[:2, :2] * 1.5, atol=2e-6)


def test_a_shaped_pulse_on_a_tuning_line_follows_the_circuit_at_every_cycle():
    qs = _tuned()
    psi = np.array([1.0, 1.0, 0.0], dtype=complex) / math.sqrt(2.0)
    amplitude, length = -0.1, 120
    # The amplitude at the middle of each program cycle.
    centers = np.arange(length) + 0.5
    sigma = length / 5
    envelope = amplitude * np.exp(-0.5 * ((centers - length / 2) / sigma) ** 2)
    lowered = ramp.lower(qs.qudits[0], amplitude, length)
    rho = pulse.simulate(lowered, levels=3, initial_state=psi).density_matrix
    reference = _reference_qutrit(envelope, 1.0 / qs.clock_ghz, psi)
    np.testing.assert_allclose(rho, reference, atol=5e-5)


def test_no_pulse_and_a_zero_pulse_leave_the_state():
    qs = _tuned()
    psi = np.array([1.0, 1.0j, 0.0]) / math.sqrt(2.0)
    rho = pulse.simulate(detune, qs.qudits[0], 0.0, 40, levels=3, initial_state=psi).density_matrix
    np.testing.assert_allclose(rho, np.outer(psi, psi.conj()), atol=1e-9)


@pytest.mark.parametrize("detuning_hz", [0.0, 15.0e6])
def test_an_exchange_control_turns_the_pairs_exchange_on(detuning_hz):
    qs = _pair(detuning_hz)
    amplitude, length = 0.15, 20
    j_hz = float(np.interp(amplitude, _EXCHANGE.amplitudes, _EXCHANGE.exchange_hz))
    assert j_hz == pytest.approx(16.0e6)
    psi = np.zeros(4, dtype=complex)
    psi[1] = 1.0  # |1, 0>: qudit 0 the least significant digit
    rho = pulse.simulate(
        exchange,
        qs.qudits[0],
        qs.qudits[1],
        amplitude,
        length,
        levels=2,
        initial_state=psi,
        dt_ns=0.01,
    ).density_matrix
    # Reference: the one-excitation subspace {|1,0>, |0,1>} rotating with
    # qudit 1, where qudit 0 is detuned by D: H = [[D, g], [g, 0]].
    g = 2.0 * math.pi * 1.0e-9 * j_hz
    d = 2.0 * math.pi * 1.0e-9 * detuning_hz
    u = _evolved(np.array([[d, g], [g, 0.0]]), length / qs.clock_ghz)
    swapped = abs(u[1, 0]) ** 2
    assert 0.05 < swapped < 0.999
    assert rho[2, 2].real == pytest.approx(swapped, abs=2e-6)
    assert rho[1, 1].real == pytest.approx(1.0 - swapped, abs=2e-6)


@pulse.kernel
def twice_in_a_loop(q, amplitude, length):
    get_drive_line(q)
    line = get_coupling_line(q)
    for _ in range(3):
        drive(line, square(length, amplitude))
        wait(line, 10)
    drive(line, square(length, -amplitude))


def test_pulses_in_a_loop_and_after_it_each_act_for_their_time():
    qs = _tuned()
    psi = np.array([1.0, 1.0, 1.0], dtype=complex) / math.sqrt(3.0)
    amplitude, length = -0.08, 24
    rho = pulse.simulate(
        twice_in_a_loop, qs.qudits[0], amplitude, length, levels=3, initial_state=psi
    ).density_matrix
    cycle = 1.0 / qs.clock_ghz
    driven = ([amplitude] * length + [0.0] * 10) * 3 + [-amplitude] * length
    np.testing.assert_allclose(rho, _reference_qutrit(driven, cycle, psi), atol=5e-6)


@pulse.kernel
def exchange_later(a, b, amplitude, length, idle):
    get_drive_line(a)
    get_drive_line(b)
    pair = get_coupling_line(a, b)
    wait(pair, idle)
    drive(pair, square(length, amplitude))


def test_an_exchange_pulse_that_starts_later_keeps_its_phase():
    # The pair is detuned, so the exchange turns at the detuning from the
    # program's start: the reference evolves both stretches rotating with
    # qudit 1 throughout.
    detuning_hz = 15.0e6
    qs = _pair(detuning_hz)
    amplitude, length, idle = 0.15, 20, 37
    psi = np.zeros(4, dtype=complex)
    psi[1] = psi[2] = 1.0 / math.sqrt(2.0)  # (|1,0> + |0,1>) / sqrt(2)
    rho = pulse.simulate(
        exchange_later,
        qs.qudits[0],
        qs.qudits[1],
        amplitude,
        length,
        idle,
        levels=2,
        initial_state=psi,
        dt_ns=0.01,
    ).density_matrix
    radians = 2.0 * math.pi * 1.0e-9
    d = radians * detuning_hz
    g0 = radians * 1.0e6
    g1 = radians * float(np.interp(amplitude, _EXCHANGE.amplitudes, _EXCHANGE.exchange_hz))
    t0, t1 = idle / qs.clock_ghz, length / qs.clock_ghz
    # Rotating with qudit 1: H = [[D, g], [g, 0]] on {|1,0>, |0,1>}; the
    # simulator, rotating with each qudit, turns |1,0> back by D t.
    state = np.array([1.0, 1.0], dtype=complex) / math.sqrt(2.0)
    state = _evolved(np.array([[d, g0], [g0, 0.0]]), t0) @ state
    state = _evolved(np.array([[d, g1], [g1, 0.0]]), t1) @ state
    state = state * np.array([np.exp(1j * d * (t0 + t1)), 1.0])
    reference = np.outer(state, state.conj())
    np.testing.assert_allclose(rho[1:3, 1:3], reference, atol=5e-6)


def test_a_system_without_the_tuning_or_the_control_says_so():
    psi = np.array([1.0, 0.0, 0.0], dtype=complex)
    # On a system that says nothing of the qudit's tuning.
    lowered = detune.lower(_tuned().qudits[0], -0.1, 40)
    bare = pulse.quantum_system(
        name="tuned", qudits={0: PhysicalQudit(0, _F0, 0.0, 0.0, anharmonicity_hz=_A0)}
    )
    with pytest.raises(pulse.NotFoundError, match="qudit 0 has no tuning in quantum system"):
        pulse.simulate(lowered, quantum_system=bare, levels=3, initial_state=psi)
    # A pair whose control the simulated system does not declare.
    lowered = exchange.lower(*_pair().qudits, 0.1, 20)
    plain = pulse.quantum_system(
        name="pair",
        qudits={i: PhysicalQudit(i, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8) for i in range(2)},
        couplings=[Coupling((0, 1), strength_hz=1.0e6)],
    )
    with pytest.raises(pulse.NotFoundError, match="qudits 0 and 1 of quantum system 'pair' has no"):
        pulse.simulate(lowered, quantum_system=plain, levels=2)


def test_a_tuning_and_a_control_do_the_same_whatever_the_frequencies_are_measured_from():
    """What a pulse on a coupling line does is a difference from the idle
    point: the same on a system whose qudits give their frequencies in Hz,
    as offsets from a shared reference, or not at all."""
    from cudaq_pulse.quantum_systems import Offset

    def system(frequencies, tuning=None, **more):
        return pulse.quantum_system(
            name="measured",
            qudits={
                i: PhysicalQudit(
                    i,
                    frequency,
                    50.0,
                    30.0,
                    anharmonicity_hz=-3.0e8,
                    tuning=tuning if i == 0 else None,
                )
                for i, frequency in enumerate(frequencies)
            },
            **more,
        )

    psi = np.array([1.0, 1.0, 0.5], dtype=complex)
    psi /= np.linalg.norm(psi)

    def tuned(frequencies, amplitude=0.05):
        qs = system(frequencies, _TUNING)
        lowered = pulse.compile(detune_by, quantum_system=qs).lower(qs.qudits[0], amplitude, 40)
        return pulse.simulate(lowered, levels=3, initial_state=psi).density_matrix

    stated = tuned((5.0e9,))
    # The pulse does something, and the reference of the frequencies nothing.
    assert np.max(np.abs(stated - tuned((5.0e9,), 0.0))) > 0.05
    np.testing.assert_allclose(tuned((Offset(0.0),)), stated, atol=1e-12)
    np.testing.assert_allclose(tuned((None,)), stated, atol=1e-12)

    one = np.zeros(4, dtype=complex)
    one[1] = 1.0

    def exchanged(frequencies, amplitude=0.15, **more):
        qs = system(
            frequencies,
            couplings=[Coupling((0, 1), 1.0e6, control=_EXCHANGE)],
            **more,
        )
        lowered = pulse.compile(exchange, quantum_system=qs).lower(*qs.qudits, amplitude, 60)
        return pulse.simulate(lowered, levels=2, initial_state=one).density_matrix

    stated = exchanged((5.0e9, 5.02e9))
    assert np.max(np.abs(stated - exchanged((5.0e9, 5.02e9), 0.0))) > 0.05
    offsets = (Offset(0.0), Offset(2.0e7))
    np.testing.assert_allclose(exchanged(offsets), stated, atol=1e-12)
    # Bare frames carry through too, on either kind of system.
    bare = exchanged((5.0e9, 5.02e9), frames="bare")
    np.testing.assert_allclose(exchanged(offsets, frames="bare"), bare, atol=1e-12)


def test_the_mapping_backend_is_made_by_the_simulate_function_itself(monkeypatch):
    # The coupled simulation once ran a copy of _simulate_compiled with its
    # own globals; on free-threaded Python the copy, sharing the code object
    # of the original, sometimes read a wrong global under load (#628). The
    # backend is passed in instead: the code that makes it runs with the
    # module's globals, in the module's function.
    import sys

    from cudaq_pulse.runtime import _coupled
    from cudaq_pulse.runtime import simulate as simulate_module

    callers = []

    class Seen(_coupled._MappingBackend):
        def __init__(self, *args, **kwargs):
            caller = sys._getframe(1)
            callers.append((caller.f_code, caller.f_globals))
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(_coupled, "_MappingBackend", Seen)
    qs = _tuned()
    psi = np.array([1.0, 1.0j, 0.0]) / math.sqrt(2.0)
    rho = pulse.simulate(detune, qs.qudits[0], 0.0, 40, levels=3, initial_state=psi).density_matrix
    np.testing.assert_allclose(rho, np.outer(psi, psi.conj()), atol=1e-9)
    assert len(callers) == 1
    code, names = callers[0]
    assert code is simulate_module._simulate_compiled.__code__
    assert names is vars(simulate_module)


@pulse.kernel
def measured_rounds(a, b, amplitude: float, bend: float):
    # Two kept rounds: under asap the first is peeled off the loop, and with
    # the values in place the loop of the one round left folds into its body.
    da = get_drive_line(a)
    r = get_readout_line(b)
    p = get_coupling_line(a, b)
    drive(da, gaussian(16, bend, 4.0))
    for _ in range(2):
        drive(p, square(60, amplitude))
        if readout(r, square(64, 0.05)):
            drive(p, square(20, 0.5 * amplitude))
            drive(da, gaussian(16, bend, 4.0))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_kept_loop_with_a_measured_arm_simulates_as_its_rounds_written_out(schedule):
    qs = _pair(control=_EXCHANGE)
    psi = np.zeros(9, dtype=complex)
    psi[[0, 1, 3, 4]] = [0.6, 0.48j, 0.48, 0.42]
    psi /= np.linalg.norm(psi)
    results = []
    for threshold in (0, 1_000_000):
        lowered = pulse.compile(
            measured_rounds, quantum_system=qs, schedule=schedule, unroll_threshold=threshold
        ).lower(*qs.qudits, 0.15, 0.3)
        results.append(pulse.simulate(lowered, levels=3, initial_state=psi))
    kept, written = results
    assert len(kept.measurements) == len(written.measurements) == 2
    assert [(m.qudit, m.start_ns, m.end_ns) for m in kept.measurements] == [
        (m.qudit, m.start_ns, m.end_ns) for m in written.measurements
    ]
    assert [b.levels for b in kept.branches] == [b.levels for b in written.branches]
    np.testing.assert_allclose(
        [b.probability for b in kept.branches],
        [b.probability for b in written.branches],
        atol=1e-12,
    )
    np.testing.assert_allclose(kept.density_matrix, written.density_matrix, atol=1e-12)


@pulse.kernel
def nested_rounds(a, b, amplitude: float):
    r = get_readout_line(b)
    p = get_coupling_line(a, b)
    for _ in range(1):
        for _ in range(2):
            readout(r, square(64, 0.05))
        drive(p, square(60, amplitude))


@pulse.kernel
def nested_rounds_written_in(a, b):
    amplitude = 0.15
    r = get_readout_line(b)
    p = get_coupling_line(a, b)
    for _ in range(1):
        for _ in range(2):
            readout(r, square(64, 0.05))
        drive(p, square(60, amplitude))


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_a_loop_of_one_round_keeps_its_place_in_the_measurements_iteration(schedule):
    # With the value put in, the loop of one round folds into its body; the
    # measurements still carry its iteration, as with the value written in.
    qs = _pair(control=_EXCHANGE)
    numbers = []
    for kernel, args in ((nested_rounds, (0.15,)), (nested_rounds_written_in, ())):
        lowered = pulse.compile(
            kernel, quantum_system=qs, schedule=schedule, unroll_threshold=0
        ).lower(*qs.qudits, *args)
        result = pulse.simulate(lowered, levels=2)
        numbers.append([(m.readout, m.iteration) for m in result.measurements])
    assert numbers[0] == numbers[1] == [(0, (0, 0)), (0, (0, 1))]


@pulse.kernel
def arm_then_round(a, b, amplitude: float, bend: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    r = get_readout_line(b)
    ra = get_readout_line(a)
    p = get_coupling_line(a, b)
    if readout(ra, square(32, 0.05)):
        for _ in range(0):
            readout(r, square(64, 0.05))
            drive(p, square(40, amplitude))
    drive(db, gaussian(16, bend, 4.0))
    for _ in range(1):
        drive(p, square(60, amplitude))
        sync(p, da, db)


@pulse.kernel
def arm_then_round_written_in(a, b):
    amplitude = 0.15
    bend = 0.3
    da = get_drive_line(a)
    db = get_drive_line(b)
    r = get_readout_line(b)
    ra = get_readout_line(a)
    p = get_coupling_line(a, b)
    if readout(ra, square(32, 0.05)):
        for _ in range(0):
            readout(r, square(64, 0.05))
            drive(p, square(40, amplitude))
    drive(db, gaussian(16, bend, 4.0))
    for _ in range(1):
        drive(p, square(60, amplitude))
        sync(p, da, db)


@pytest.mark.parametrize("schedule", ["asap", "alap", "alap_rcp"])
def test_float_values_play_the_pulses_at_the_times_the_program_was_compiled_with(schedule):
    # The values fold the loop of one round into its body; the simulation
    # still plays the program as compiled: its readout where the schedule put
    # it, its end where the schedule ends, and the state the same program
    # with the values written in gives.
    qs = _pair(control=_EXCHANGE)
    psi = np.array([0.6, 0.48j, 0.48, 0.42], dtype=complex)
    psi /= np.linalg.norm(psi)
    compiled = pulse.compile(
        arm_then_round, quantum_system=qs, schedule=schedule, unroll_threshold=0
    ).lower(*qs.qudits, 0.15, 0.3)
    written = pulse.compile(
        arm_then_round_written_in, quantum_system=qs, schedule=schedule, unroll_threshold=0
    ).lower(*qs.qudits)
    floats = pulse.simulate(compiled, levels=2, initial_state=psi)
    constants = pulse.simulate(written, levels=2, initial_state=psi)
    readouts = [
        (e.start_cycles / qs.clock_ghz, (e.start_cycles + e.duration_cycles) / qs.clock_ghz)
        for e in compiled.schedule
        if e.kind == "readout"
    ]
    end = max(e.start_cycles + e.duration_cycles for e in compiled.schedule) / qs.clock_ghz
    assert [(m.start_ns, m.end_ns) for m in floats.measurements] == readouts
    assert floats.times_ns[-1] == pytest.approx(end)
    assert [(m.readout, m.iteration, m.start_ns) for m in floats.measurements] == [
        (m.readout, m.iteration, m.start_ns) for m in constants.measurements
    ]
    assert floats.times_ns[-1] == pytest.approx(constants.times_ns[-1])
    np.testing.assert_allclose(
        [b.probability for b in floats.branches],
        [b.probability for b in constants.branches],
        atol=1e-9,
    )
    np.testing.assert_allclose(floats.density_matrix, constants.density_matrix, atol=1e-9)
