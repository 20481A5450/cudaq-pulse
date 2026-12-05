# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tone on coupling lines (cat step 5): ``line.tone`` of a coupling line
of two qudits whose operator turns, ``drive(line, waveform, tone=line.tone)``
at it, its phase and frequency changes, and its automatic following of the
qudits' drive tones (a virtual Z on a qudit turns it, scaled by the level
change the operator makes).

What the lowering hands the simulator for such a pulse is checked here
field by field (exec/CAT-step5.INTERFACE.md: what 4 and 5 of the mapped
samples), and end to end through a rotating-wave map of those fields
written in this file, against a numpy REFERENCE independent of the library:
``exp(-i H T)`` of ``2 pi g (e^{i phi} O + h.c.)`` with ``O = a^2 b^dagger``,
the rotating-wave term of a pump on resonance (6 x 3 levels, g = 2 MHz,
200 ns: |0, 1> = 0.160879, the phase of <0, 1|psi> pi/2 + phi, as exec/probes/cat5/rwa.py prints).
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse._errors import CompilationError, UnsupportedError
from cudaq_pulse.quantum_systems import Coupling, OscillatorModel, PhysicalQudit
from cudaq_pulse.runtime import _coupled

_DS, _DB = 6, 3
_HEADER = 10
_DISPLACE = 6


def two_photon(a, b):
    return a @ a @ b.conj().T


def cross_kerr(a, b):
    return a.conj().T @ a @ b.conj().T @ b


def two_parts(a, b):
    return a @ b.conj().T + a @ a @ b.conj().T


def pump(amplitude):
    return 2.0e6 * amplitude


def _system(operator=two_photon, fb=8.0e9, control=pump):
    return pulse.quantum_system(
        name="cat_pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=None),
            1: PhysicalQudit(1, fb, 0.0, 0.0, anharmonicity_hz=None),
        },
        couplings=[Coupling((0, 1), 0.0, operator=operator, control=control)],
        model=OscillatorModel(levels={0: _DS, 1: _DB}),
    )


def _exchange_system():
    return pulse.quantum_system(
        name="pair",
        qudits={
            0: PhysicalQudit(0, 5.0e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
            1: PhysicalQudit(1, 5.3e9, 0.0, 0.0, anharmonicity_hz=-2.0e8),
        },
        couplings=[Coupling((0, 1), 0.0, control=pump)],
    )


@pulse.kernel
def pumped(s, b, phi: float, amplitude, length: int):
    get_drive_line(s)
    get_drive_line(b)
    p = get_coupling_line(s, b)
    shift_phase(p.tone, phi)
    drive(p, square(length, amplitude), tone=p.tone)


@pulse.kernel
def gauged(s, b, theta: float, ramp_hz: float, undone: float):
    # A virtual Z on the storage before everything: unobservable when the
    # pump follows it (the start is a Fock state, and every later pulse turns
    # with it). *undone* takes the following back by hand.
    ds = get_drive_line(s)
    get_drive_line(b)
    shift_phase(ds.tone, theta)
    drive(ds, square(_DISPLACE, 1.0))
    p = get_coupling_line(s, b)
    shift_phase(p.tone, undone)
    shift_frequency(p.tone, ramp_hz)
    drive(p, square(400, 1.0), tone=p.tone)
    drive(ds, square(_DISPLACE, 1.0j))


def _fock(s, b):
    psi = np.zeros(_DS * _DB, complex)
    psi[s + _DS * b] = 1.0
    return psi


def _rwa_map(params):
    """The rotating-wave map of exec/CAT-step5.INTERFACE.md, for a pulse
    whose control's change has one phase over the pulse (a square): the
    term's coefficient K Re_q[P(t) e^{i rate t}] as one kind-7 callback."""
    head = list(params[:_HEADER])
    what, sign, count = int(params[_HEADER]), params[_HEADER + 1], int(params[_HEADER + 2])
    qudits = [int(q) for q in params[_HEADER + 3 : _HEADER + 3 + count]]
    at = _HEADER + 3 + count
    tone_hz, phase = params[at] / (2.0e-9 * math.pi), params[at + 1]
    pairs = np.asarray(params[at + 2 :], dtype=float).reshape(-1, 2)
    amplitudes = pairs[:, 0] + 1j * pairs[:, 1]
    control = _MAPPED["system"]._description.coupling(*qudits).control
    change = np.asarray([control(a) - control(0.0) for a in amplitudes], dtype=complex)
    assert np.allclose(np.angle(change[np.abs(change) > 0]), np.angle(change[0]))
    start, rate = head[0], head[9]
    turn = 2.0 * math.pi * tone_hz * 1.0e-9
    radians = 2.0 * math.pi * 1.0e-9
    k = radians if what == 4 else 0.5 * sign * radians
    if rate < 0:
        # conj(dG) e^{i Phi(t)} e^{i rate t}
        new_rate = rate + turn
        new_phase = rate * start + phase - turn * 0.0 - np.angle(change[0])
    else:
        new_rate = rate - turn
        new_phase = rate * start - phase + np.angle(change[0])
    if rate == 0.0:
        samples = np.zeros(len(change))
    else:
        samples = 2.0 * k * np.abs(change)
    head[7], head[9] = new_phase + new_rate * 0.0, new_rate
    # The callback's angle is phase + rate (t - start): at t = start it is
    # the phase of P e^{i rate t} there.
    _MAPPED["calls"].append((what, tone_hz, phase, qudits, amplitudes))
    return [*head, *samples.tolist()]


_MAPPED: dict = {}


@pytest.fixture
def rwa(monkeypatch):
    """Simulation with the rotating-wave map above in place of the one the
    simulator lane builds."""
    _MAPPED.clear()
    _MAPPED["calls"] = []

    def mapped(self, params):
        _MAPPED["system"] = self._target
        return _rwa_map(params)

    monkeypatch.setattr(_coupled._Mapping, "_pumped", mapped)
    return _MAPPED


def _run(kernel, qs, *args, psi0):
    s, b = qs.qudits[0], qs.qudits[1]
    lowered = pulse.compile(kernel, quantum_system=qs).lower(s, b, *args)
    rho = pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj())).density_matrix
    return np.asarray(rho)


def _reference(phi, g=2.0e6, t_ns=200.0):
    a = np.kron(np.eye(_DB), np.diag(np.sqrt(np.arange(1, _DS)), 1))
    b = np.kron(np.diag(np.sqrt(np.arange(1, _DB)), 1), np.eye(_DS))
    o = a @ a @ b.conj().T
    h = 2.0 * math.pi * 1.0e-9 * g * (np.exp(1j * phi) * o + np.exp(-1j * phi) * o.conj().T)
    energies, vectors = np.linalg.eigh(h)
    return (vectors * np.exp(-1j * energies * t_ns)) @ (vectors.conj().T @ _fock(2, 0))


def test_the_tone_of_a_two_photon_line_is_at_the_operators_frequency():
    qs = _system()
    lowered = pulse.compile(pumped, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.0, 1.0, 40
    )
    text = lowered.mlir()
    # |-2 f_s + f_b| = 2 GHz; a virtual Z x on the storage turns it by 2 x,
    # on the buffer by -x (the level changes of a^2 b^dagger, oriented as
    # the part that turns at +2 GHz).
    assert "pulse.tone %" in text and "pulse.coupling_tone = array<i64: 0, 2, 1, -1>" in text
    assert "2.000000e+09" in text
    assert "pulse.drive %" in text and "!pulse.coupling_line, !pulse.waveform, !pulse.tone" in text
    with pytest.raises(UnsupportedError, match=r"export"):
        lowered.export_to_controller()


@pytest.mark.parametrize("phi", [0.0, 0.3])
def test_a_pump_on_resonance_converts_as_the_reference(rwa, phi):
    rho = _run(pumped, _system(), phi, 1.0, 400, psi0=_fock(2, 0))
    psi = _reference(phi)
    assert rho[_DS, _DS].real == pytest.approx(0.160879, abs=1e-6)
    assert rho[_DS, _DS].real == pytest.approx(abs(psi[_DS]) ** 2, abs=1e-9)
    # The phase the conversion takes: the reference's, which turns with phi.
    assert rho[_DS, 2] == pytest.approx(psi[_DS] * psi[2].conj(), abs=1e-6)
    assert np.angle(psi[_DS]) == pytest.approx(math.pi / 2 + phi, abs=1e-9)
    # One call per term of the operator (its four Hermitian parts).
    assert rwa["calls"] and len(rwa["calls"]) % 4 == 0
    what, tone_hz, phase, qudits, amplitudes = rwa["calls"][0]
    assert (what, qudits) == (4, [0, 1])
    assert tone_hz == pytest.approx(2.0e9, rel=1e-12)
    assert phase == pytest.approx(phi)
    assert np.allclose(amplitudes, 1.0)


def test_a_complex_envelope_reaches_the_control_and_turns_the_other_way(rwa):
    # control(A) takes the complex amplitude (decision 1777); its phase
    # enters as a drive line's envelope phase does, against the tone's.
    rho = _run(pumped, _system(), 0.0, complex(np.exp(0.3j)), 400, psi0=_fock(2, 0))
    assert rho[_DS, _DS].real == pytest.approx(0.160879, abs=1e-6)
    psi = _reference(-0.3)
    assert rho[_DS, 2] == pytest.approx(psi[_DS] * psi[2].conj(), abs=1e-6)
    assert np.allclose(rwa["calls"][0][4], np.exp(0.3j))


@pytest.mark.parametrize("ramp_hz", [0.0, 2.0e5])
def test_a_virtual_z_on_the_storage_is_followed_by_the_pump(rwa, ramp_hz):
    qs = _system()
    plain = _run(gauged, qs, 0.0, ramp_hz, 0.0, psi0=_fock(0, 0))
    turned = _run(gauged, qs, 0.7, ramp_hz, 0.0, psi0=_fock(0, 0))
    unfollowed = _run(gauged, qs, 0.7, ramp_hz, -1.4, psi0=_fock(0, 0))
    # Every pulse after the turn is the plain program's in the storage's
    # turned reference: the state is the plain one turned by e^{-i 0.7 n_s}
    # (the drive's convention: shift_phase(x) multiplies its envelope by
    # e^{-i x}), when the pump turned with the storage's tone.
    n_s = np.tile(np.arange(_DS), _DB)
    turn = np.exp(-0.7j * n_s)
    expected = turn[:, None] * plain * turn.conj()[None, :]
    assert np.abs(turned - expected).max() < 1e-9
    # Not following (the pump's copy of the turn, 2 x 0.7, taken back by
    # hand) is no turn of the plain state.
    assert np.abs(unfollowed - expected).max() > 1e-3
    assert abs(plain[_DS, _DS]) > 1e-4


def test_set_phase_and_set_frequency_on_a_followed_tone_are_refused_by_name():
    qs = _system()

    @pulse.kernel
    def absolute(s, b):
        p = get_coupling_line(s, b)
        drive(p, square(40, 0.5), tone=p.tone)
        set_phase(get_drive_line(s).tone, 0.1)

    @pulse.kernel
    def absolute_frequency(s, b):
        p = get_coupling_line(s, b)
        set_frequency(get_drive_line(b).tone, 8.1e9)
        drive(p, square(40, 0.5), tone=p.tone)

    with pytest.raises(
        CompilationError,
        match=r"set_phase\(\) on the drive tone of qudit 0, .*"
        r"coupling line of qudits 0 and 1 follows; write it as shift_phase",
    ):
        pulse.compile(absolute, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])
    with pytest.raises(CompilationError, match=r"set_frequency\(\) on the drive tone of qudit 1"):
        pulse.compile(absolute_frequency, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])


def test_lines_with_no_tone_are_refused_by_name():
    @pulse.kernel
    def toned(s, b):
        get_drive_line(s)
        drive(get_coupling_line(s, b), square(40, 0.5), tone=get_coupling_line(s, b).tone)

    for operator, message in (
        (cross_kerr, r"does not turn in its qudits' references, so its coupling line has no tone"),
        (two_parts, r"turns at 2 GHz and 3 GHz; a coupling line's tone is at one frequency"),
    ):
        qs = _system(operator)
        with pytest.raises(CompilationError, match=message):
            pulse.compile(toned, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])

    @pulse.kernel
    def other_tone(s, b):
        ds = get_drive_line(s)
        drive(get_coupling_line(s, b), square(40, 0.5), tone=ds.tone)

    qs = _system()
    with pytest.raises(CompilationError, match=r"or at the line's own tone"):
        pulse.compile(other_tone, quantum_system=qs).lower(qs.qudits[0], qs.qudits[1])


def test_simulating_a_pump_waits_for_the_simulator_and_says_so():
    qs = _system()
    with pytest.raises(
        UnsupportedError, match=r"drive at a coupling line's tone, .* is not simulated yet"
    ):
        _run(pumped, qs, 0.0, 1.0, 40, psi0=_fock(2, 0))


def test_the_exchange_line_has_a_tone_at_the_detuning(rwa):
    qs = _exchange_system()
    lowered = pulse.compile(pumped, quantum_system=qs).lower(
        qs.qudits[0], qs.qudits[1], 0.0, 0.5, 40
    )
    assert "pulse.coupling_tone = array<i64: 0, -1, 1, 1>" in lowered.mlir()
    psi0 = np.zeros(9, complex)
    psi0[1] = 1.0
    pulse.simulate(lowered, initial_state=np.outer(psi0, psi0.conj()))
    assert {call[0] for call in rwa["calls"]} == {5}
    assert rwa["calls"][0][1] == pytest.approx(3.0e8)
