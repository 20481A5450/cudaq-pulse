# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The statement ``expectation(qudit, operator)``: where it stands in time,
what a simulation gives for it, and what refuses it.

Values are checked against closed forms (a displaced vacuum, a Rabi
oscillation); placement against the same programs without the statement,
generated at random, under each schedule policy.
"""

from __future__ import annotations

import math
import pickle

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Pass
from cudaq_pulse.ops import (
    drive,
    expectation,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    wait,
)
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit
from hypothesis import given, settings
from hypothesis import strategies as st

from tests.property_settings import examples


def _system(anharmonicity_hz, count=1):
    return pulse.quantum_system(
        name="expectation",
        qudits={
            i: PhysicalQudit(
                i,
                4.0e9 + 0.3e9 * i,
                0.0,
                0.0,
                anharmonicity_hz=anharmonicity_hz,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for i in range(count)
        },
    )


def number(a):
    return a.conj().T @ a


def lowering(a):
    return a


def z(a):
    return np.eye(len(a)) - 2 * a.conj().T @ a


OSCILLATOR = _system(0.0)
QUBIT = _system(-2.0e8)
CLOCK = OSCILLATOR.clock_ghz


def _cycles(ns):
    return int(round(ns * CLOCK))


def test_the_photon_number_of_a_displaced_vacuum_at_two_times():
    # A resonant drive of Rabi rate A for a time t on a mode with no
    # anharmonicity displaces the vacuum to beta = -i A t / 2 (Glauber 1963):
    # <n> = |beta|^2, <a> = beta.
    amplitude, half = 0.1, _cycles(20.0)

    @pulse.kernel
    def displaced(q):
        d = get_drive_line(q)
        drive(d, square(half, amplitude))
        n1 = expectation(q, number)
        a1 = expectation(q, lowering)
        drive(d, square(half, amplitude))
        n2 = expectation(q, number)
        return {"n1": n1, "a1": a1, "n2": n2}

    got = pulse.simulate(displaced, OSCILLATOR.qudits[0], levels=30).returned
    assert got["n1"] == pytest.approx(1.0, abs=2e-3)
    assert got["n2"] == pytest.approx(4.0, abs=2e-3)
    assert isinstance(got["n1"], float) and isinstance(got["n2"], float)
    # Not Hermitian: a complex number.
    assert isinstance(got["a1"], complex)
    assert (got["a1"].real, got["a1"].imag) == pytest.approx((0.0, -1.0), abs=2e-3)


@pytest.mark.parametrize("quarters", [1, 2, 3])
def test_z_follows_a_rabi_oscillation(quarters):
    # A resonant pi pulse of 40 ns turns the qubit by A t: <Z> = cos(A t).
    rate = math.pi / 40.0
    step = _cycles(10.0)

    @pulse.kernel
    def rabi(q):
        d = get_drive_line(q)
        for _ in range(quarters):
            drive(d, square(step, rate))
        taken = expectation(q, z)
        drive(d, square(step, rate))
        return taken

    got = pulse.simulate(rabi, QUBIT.qudits[0], levels=2).returned
    assert got == pytest.approx(math.cos(rate * 10.0 * quarters), abs=2e-3)


def test_an_expectation_leaves_the_final_state_as_it_was():
    @pulse.kernel
    def first(q):
        drive(get_drive_line(q), square(40, 0.05))

    @pulse.kernel
    def plain(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        drive(d, square(40, 0.03))

    @pulse.kernel
    def taken(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        n = expectation(q, number)
        drive(d, square(40, 0.03))
        return n

    q, levels = OSCILLATOR.qudits[0], 12
    result = pulse.simulate(taken, q, levels=levels)
    assert np.allclose(
        result.density_matrix, pulse.simulate(plain, q, levels=levels).density_matrix, atol=1e-9
    )
    halfway = pulse.simulate(first, q, levels=levels).density_matrix
    a = np.diag(np.sqrt(np.arange(1, levels)), 1)
    assert result.returned == pytest.approx(float(np.real(np.trace(number(a) @ halfway))), abs=1e-9)


@pytest.mark.level0
def test_shots_repeat_numbers_and_keep_the_value():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        return expectation(q, number), 3

    got = pulse.simulate(k, OSCILLATOR.qudits[0], levels=6, shots_count=5).returned
    value, three = got
    assert isinstance(value, float)
    assert three.tolist() == [3] * 5


@pytest.mark.level0
def test_the_statement_is_an_op_that_takes_and_gives_back_the_lines():
    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        get_readout_line(q)
        drive(d, square(40, 0.1))
        n = expectation(q, number)
        drive(d, square(20, 0.1))
        return n

    text = pulse.compile(k).lower(QUBIT.qudits[0]).mlir()
    line = next(x for x in text.splitlines() if "simulation.expectation" in x)
    assert "number = 0" in line
    assert 'operator_name = "number__0"' in line
    assert "duration_cycles = 0" in line
    assert "start_cycles = 40" in line


# ── Placement: no pulse moves ────────────────────────────────────────


def _events(lowered):
    return sorted((e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in lowered.schedule)


_STEP = st.tuples(
    st.sampled_from(
        ["drive0", "drive1", "wait0", "wait1", "readout0", "readout1", "sync", "phase0"]
    ),
    st.integers(min_value=1, max_value=12),
)


def _source(steps, at):
    lines = [
        "def k(q0, q1):",
        "    d0, d1 = get_drive_line(q0), get_drive_line(q1)",
        "    r0, r1 = get_readout_line(q0), get_readout_line(q1)",
        "    taken = []",
    ]
    for index, (kind, size) in enumerate(steps):
        if at is not None and index in at:
            lines.append(f"    taken.append(expectation(q{at[index]}, number))")
        lines.append(
            {
                "drive0": f"    drive(d0, square({4 * size}, 0.1))",
                "drive1": f"    drive(d1, square({4 * size}, 0.1))",
                "wait0": f"    wait(d0, {4 * size})",
                "wait1": f"    wait(d1, {4 * size})",
                "readout0": f"    readout(r0, square({8 * size}, 0.05))",
                "readout1": f"    readout(r1, square({8 * size}, 0.05))",
                "sync": "    sync(d0, d1, r0, r1)",
                "phase0": f"    shift_phase(d0.tone, {0.1 * size})",
            }[kind]
        )
    lines.append("    return taken")
    return "\n".join(lines)


def _kernel(text):
    names = {
        "drive": drive,
        "wait": wait,
        "readout": readout,
        "sync": sync,
        "square": square,
        "shift_phase": shift_phase,
        "get_drive_line": get_drive_line,
        "get_readout_line": get_readout_line,
        "expectation": expectation,
        "number": number,
    }
    exec(compile(text, "<generated>", "exec"), names)
    return pulse.kernel(names["k"])


_PASSES = [p for p in pulse.compiler.DEFAULT_PASSES if p is not Pass.FUSE_PULSES]


@given(
    steps=st.lists(_STEP, min_size=1, max_size=10),
    places=st.lists(st.tuples(st.integers(0, 9), st.integers(0, 1)), min_size=1, max_size=3),
    policy=st.sampled_from(["asap", "alap"]),
)
@settings(max_examples=examples(40), deadline=None)
def test_a_program_schedules_as_without_its_expectations(steps, places, policy):
    at = {i: q for i, q in places if i < len(steps)}
    if not at:
        return
    system = _system(-2.0e8, 2)
    options = {"passes": _PASSES, "schedule": policy, "quantum_system": system}
    plain = pulse.compile(_kernel(_source(steps, None)), **options).lower(*system.qudits)
    taken = pulse.compile(_kernel(_source(steps, at)), **options).lower(*system.qudits)
    assert _events(taken) == _events(plain)


# ── Refused by name, until built ─────────────────────────────────────


def _refused(kernel, *args, match, error=pulse.CompilationError):
    with pytest.raises(error, match=match):
        pulse.compile(kernel).lower(*args)


@pytest.mark.level0
def test_an_expectation_in_a_loop_or_an_if_is_refused():
    q = QUBIT.qudits[0]

    @pulse.kernel
    def written_out(q):
        d = get_drive_line(q)
        for _ in range(2):
            drive(d, square(16, 0.1))
            n = expectation(q, z)
        return n

    _refused(written_out, q, match="expectation in a loop")

    @pulse.kernel(unroll_threshold=0)
    def kept(q):
        d = get_drive_line(q)
        for _ in range(3):
            drive(d, square(16, 0.1))
            n = expectation(q, z)
        return n

    _refused(kept, q, match="not built yet")

    @pulse.kernel
    def in_an_arm(q):
        d, r = get_drive_line(q), get_readout_line(q)
        m = readout(r, square(32, 0.05))
        sync(d, r)
        if m:
            drive(d, square(16, 0.1))
            return expectation(q, z)
        return 0.0

    _refused(in_an_arm, q, match="not built yet")


def test_other_uses_are_refused():
    q = QUBIT.qudits[0]

    @pulse.kernel
    def pair(q0, q1):
        get_drive_line(q0)
        get_drive_line(q1)
        return expectation((q0, q1), number)

    _refused(pair, *_system(-2.0e8, 2).qudits, match="of several qudits is not built yet")

    @pulse.kernel
    def no_line(q):
        return expectation(q, z)

    _refused(no_line, q, match="fetch one first")

    @pulse.kernel
    def matrix(q):
        get_drive_line(q)
        return expectation(q, np.eye(2))

    _refused(matrix, q, match="function of the qudit's lowering operator")

    @pulse.kernel
    def computed(q):
        get_drive_line(q)
        return expectation(q, z) + 1.0

    _refused(computed, q, match="only a simulation has")


def test_a_program_with_an_expectation_runs_only_in_a_simulation():
    q = QUBIT.qudits[0]

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.1))
        return expectation(q, z)

    lowered = pulse.compile(k).lower(q)
    with pytest.raises(NotImplementedError, match="only a\\s+simulation runs"):
        lowered.export_to_controller()

    @pulse.kernel
    def plain(q):
        drive(get_drive_line(q), square(40, 0.1))

    # An emulator of the controllers runs the pulses only: it takes the
    # program as it takes the program without the statement.
    assert lowered.export_to_emulator() == pulse.compile(plain).lower(q).export_to_emulator()
    with pytest.raises(pulse.CompilationError, match="only a simulation has"):
        k(q)
    with pytest.raises(pulse.UnsupportedError, match="readout='model'"):
        pulse.simulate(lowered, readout="model")
    # A pickle drops what holds a lambda; one of a module-level function
    # keeps it.
    again = pickle.loads(pickle.dumps(lowered))
    assert pulse.simulate(again, levels=2).returned == pytest.approx(
        pulse.simulate(lowered, levels=2).returned
    )


def test_a_program_that_measures_is_refused_by_the_simulation():
    @pulse.kernel
    def k(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.1))
        n = expectation(q, z)
        sync(d, r)
        readout(r, square(32, 0.05))
        return n

    with pytest.raises(pulse.UnsupportedError, match="in a program that measures"):
        pulse.simulate(k, QUBIT.qudits[0], levels=2)


# ── A dialect of its own, loaded where a program holds one ───────────


def _photons():
    @pulse.kernel
    def photons(q):
        d = get_drive_line(q)
        drive(d, square(40, 0.05))
        return expectation(q, number)

    return photons


def _plain():
    @pulse.kernel
    def plain(q):
        drive(get_drive_line(q), square(40, 0.05))

    return plain


_TAKEN = """
module {
  func.func @taken(%q: !pulse.qudit) attributes {
      pulse.schedule_state = #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.05 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2 = simulation.expectation %d1 <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        {number = 0 : i64, operator_name = "number__0"} : !pulse.drive_line -> !pulse.drive_line
    return
  }
}
"""


@pytest.mark.level0
def test_a_program_that_takes_an_expectation_is_read_back_on_every_path():
    from cudaq_pulse._native._cudaq_pulse_native import MLIRPipeline

    q = OSCILLATOR.qudits[0]
    lowered = pulse.compile(_photons()).lower(q)
    want = pulse.simulate(lowered, levels=6).returned
    # Bytecode: a pickle holds the module so.
    again = pickle.loads(pickle.dumps(lowered))
    assert pulse.simulate(again, levels=6).returned == pytest.approx(want)
    # Text, parsed on its own.
    text = lowered.mlir()
    assert "simulation.expectation" in MLIRPipeline().parse_to_module(text).print()
    # Text loaded as another compiler's module (a function of its qudits):
    # the program holds the op, but not the operator, which only a kernel
    # gives.
    loaded = pulse.load(_TAKEN, entry="taken", qudits=[q])
    assert "simulation.expectation" in loaded.mlir()
    with pytest.raises(pulse.UnsupportedError, match="does not hold its operator"):
        pulse.simulate(loaded, levels=6)


def test_the_lowerings_to_the_simulators_dialects_refuse_it_by_name():
    lowered = pulse.compile(_photons()).lower(OSCILLATOR.qudits[0])
    for level in ("qop", "cudm", "llvm"):
        with pytest.raises(RuntimeError, match="takes an expectation .*not built yet"):
            lowered.mlir(level)


def test_programs_with_and_without_one_compile_side_by_side_in_threads():
    import concurrent.futures

    q = OSCILLATOR.qudits[0]

    def one(i):
        lowered = pulse.compile(_photons() if i % 2 else _plain()).lower(q)
        return lowered.mlir(), [(e.kind, e.start_cycles) for e in lowered.schedule]

    serial = [one(i) for i in range(16)]
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        assert list(pool.map(one, range(16))) == serial
    assert all("simulation." in text for text, _ in serial[1::2])
    assert not any("simulation." in text for text, _ in serial[0::2])


def test_the_statement_stands_at_the_latest_of_its_lines():
    @pulse.kernel
    def k(q):
        d, r = get_drive_line(q), get_readout_line(q)
        drive(d, square(40, 0.1))
        readout(r, square(64, 0.05))
        n = expectation(q, number)
        drive(d, square(20, 0.1))
        return n

    text = pulse.compile(k, schedule="asap").lower(QUBIT.qudits[0]).mlir()
    line = next(x for x in text.splitlines() if "simulation.expectation" in x)
    # The drive line comes free at 40, the readout line at 64.
    assert "start_cycles = 64" in line
