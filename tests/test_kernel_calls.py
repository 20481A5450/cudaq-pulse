# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``call(name, *qudits, **values)``: a kernel runs a calibration definition
of its quantum system by name.

A kernel that calls the definitions gives the program ``pulse.load`` gives
for the module that calls them by hand: the same schedule, export and
simulation, under every policy, in loops and in arms of a branch on a
measurement, on control systems with limits, line delays and qudits without
a drive line. A number a call gives is the program's value
``<qudits>.<definition>.<value>``; a float argument of the kernel keeps its
name."""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import CompilationError, InvalidValueError
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.ops import call, drive, get_drive_line, get_readout_line, readout, square, sync

from tests.test_calibration_definitions import (
    _ALIASES,
    _READ_1,
    _TIMED,
    MR,
    SHOT,
    VALUES,
    X,
    block,
    with_block,
)

POLICIES = ("asap", "alap", "rcp", "alap_rcp")


@pytest.fixture(scope="module")
def plain():
    return pulse.quantum_system("transmon_surface17")


@pytest.fixture(scope="module")
def system(plain):
    return pulse.QuantumSystem.from_dict(with_block(plain, block()))


def events(program):
    return [(e.kind, e.qudit, e.start_cycles, e.duration_cycles) for e in program.schedule]


def exported(program):
    out = program.export_to_controller()
    out.pop("metadata", None)
    return out


def same_program(kernel_program, loaded_program):
    assert events(kernel_program) == events(loaded_program)
    assert exported(kernel_program) == exported(loaded_program)


# The shot of tests/test_calibration_definitions.py as a kernel: three rounds
# of x on qudit 0, cx from 0 to 1 and mz on 1, whose record decides an x on
# qudit 0.
@pulse.kernel
def shot(q0, q1, a: float, b: float, ro: float):
    for _ in range(3):
        call("x", q0, amp=a)
        call("cx", q0, q1, amp=b)
        m = call("mz", q1, amp=ro)
        if m:
            call("x", q0, amp=a)


@pytest.mark.level0
@pytest.mark.parametrize("policy", ["asap", "alap_rcp"])
def test_a_kernel_that_calls_definitions_is_the_shot_that_calls_them_by_hand(system, policy):
    """A rolled loop of calls, and a call in an arm of a branch on the
    measurement a call returns, under each policy."""
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule=policy).lower(q0, q1, *VALUES.values())
    loaded = pulse.load(SHOT, entry="shot", qudits=[q0, q1], schedule=policy, values=VALUES)
    same_program(kernel, loaded)
    other = {"q0.x_amplitude": 0.31, "q0.cx_amplitude": 0.17, "q1.readout_amplitude": 0.08}
    same_program(kernel.rebind({"a": 0.31, "b": 0.17, "ro": 0.08}), loaded.rebind(other))


@pytest.mark.parametrize("policy", ["alap", "rcp"])
def test_the_shot_under_the_other_policies(system, policy):
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule=policy).lower(q0, q1, *VALUES.values())
    loaded = pulse.load(SHOT, entry="shot", qudits=[q0, q1], schedule=policy, values=VALUES)
    same_program(kernel, loaded)


@pulse.kernel
def gates(a, b):
    call("x", a, amp=0.25)
    call("cx", a, b, amp=0.2)
    return call("mz", b, amp=0.1)


@pytest.mark.level0
def test_a_number_a_call_gives_is_a_value_named_after_its_qudits(system):
    q0, q1 = system.qudits[0], system.qudits[1]
    program = pulse.compile(gates).lower(q0, q1)
    assert program.generic.parameters == ("D1.x.amp", "D1__D2.cx.amp", "D2.mz.amp")
    assert program.arguments == (0.25, 0.2, 0.1)
    stronger = program.rebind({"D1__D2.cx.amp": 0.3})
    assert stronger.arguments == (0.25, 0.3, 0.1)
    assert [e.start_cycles for e in stronger.schedule] == [e.start_cycles for e in program.schedule]
    # The program a kernel that takes the number as its argument gives.

    @pulse.kernel
    def given(a, b, amp: float):
        call("x", a, amp=0.25)
        call("cx", a, b, amp=amp)
        return call("mz", b, amp=0.1)

    argument = pulse.compile(given).lower(q0, q1, 0.3)
    assert argument.generic.parameters == ("amp", "D1.x.amp", "D2.mz.amp")
    assert exported(argument) == exported(stronger)
    assert exported(argument.rebind({"D1.x.amp": 0.2})) == exported(
        stronger.rebind({"D1.x.amp": 0.2})
    )


def test_two_calls_that_give_one_name_the_same_number_share_it(system):
    @pulse.kernel
    def twice(a):
        call("x", a, amp=0.25)
        call("x", a, amp=0.25)

    program = pulse.compile(twice).lower(system.qudits[0])
    assert program.generic.parameters == ("D1.x.amp",)
    assert [e.start_cycles for e in program.rebind({"D1.x.amp": 0.3}).schedule] == [0, 40]


def test_two_calls_that_give_one_name_two_numbers_are_refused(system):
    @pulse.kernel
    def two(a):
        call("x", a, amp=0.25)
        call("x", a, amp=0.3)

    with pytest.raises(CompilationError) as refused:
        pulse.compile(two).lower(system.qudits[0])
    message = str(refused.value)
    assert "D1.x.amp is 0.25 in the call at line" in message
    assert "and 0.3 in the call at line" in message


# A gate whose length is a value: a drive of `width` cycles.
WIDE = (
    _ALIASES
    + """module {
  func.func @wide(%amp: f64, %width: i64, %q: !pulse.qudit) TIMED {
    %zero = arith.constant 0.0 : f64
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %w = pulse.square %width, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !pulse.waveform, !t -> !d, !t
    return
  }
}""".replace("TIMED", _TIMED)
)

WIDE_SHOT = (
    _ALIASES
    + """module attributes {pulse.param_names = ["D1.wide.amp", "D1.wide.width"]} {
  func.func @shot(%amp: f64, %width: i64, %q: !pulse.qudit) {
    %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
    %d1, %t1 = pulse.call @wide(%amp, %width, %d, %t) : (f64, i64, !d, !t) -> (!d, !t)
    %d2, %t2 = pulse.call @x(%amp, %d1, %t1) : (f64, !d, !t) -> (!d, !t)
    return
  }
}"""
)


@pytest.fixture(scope="module")
def wide(plain):
    return pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X, "wide": WIDE})))


@pulse.kernel
def wide_then_x(q, amp: float):
    call("wide", q, amp=amp, width=56)
    call("x", q, amp=amp)


@pytest.mark.level0
def test_a_length_a_call_gives_is_put_in_and_rebound_by_compiling_again(wide):
    q = wide.qudits[0]
    program = pulse.compile(wide_then_x, schedule="asap").lower(q, 0.2)
    loaded = pulse.load(
        WIDE_SHOT,
        entry="shot",
        qudits=[q],
        schedule="asap",
        values={"D1.wide.amp": 0.2, "D1.wide.width": 56},
    )
    same_program(program, loaded)
    assert [e.duration_cycles for e in program.schedule] == [56, 40]
    longer = program.rebind({"D1.wide.width": 72})
    fresh = pulse.load(
        WIDE_SHOT,
        entry="shot",
        qudits=[q],
        schedule="asap",
        values={"D1.wide.amp": 0.2, "D1.wide.width": 72},
    )
    same_program(longer, fresh)
    assert [(e.start_cycles, e.duration_cycles) for e in longer.schedule] == [(0, 72), (72, 40)]
    # Its float values are rebound with it, and stay rebindable.
    both = program.rebind({"D1.wide.width": 72, "amp": 0.3})
    assert exported(both) == exported(fresh.rebind({"D1.wide.amp": 0.3}))
    assert exported(both.rebind({"D1.wide.width": 56, "amp": 0.2})) == exported(program)


def test_returned_measurements_are_their_columns_of_the_records(system):
    @pulse.kernel
    def read_three(q):
        m0 = readout(get_readout_line(q), square(64, 0.1))
        m1 = call("mz", q, amp=0.1)
        m2 = readout(get_readout_line(q), square(64, 0.1))
        return m0, m1, m2

    program = pulse.compile(read_three).lower(system.qudits[0])
    result = pulse.simulate(program, levels=2, shots_count=40, seed=3)
    for k in range(3):
        assert list(result.returned[k]) == list(result.records[:, k])
    # The readouts the kernel writes in place give the same records.

    @pulse.kernel
    def in_place(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m0 = readout(r, square(64, 0.1))
        sync(d, r)
        m1 = readout(r, square(64, 0.1))
        sync(d, r)
        m2 = readout(r, square(64, 0.1))
        return m0, m1, m2

    written = pulse.compile(in_place).lower(system.qudits[0])
    assert [e[2:] for e in events(program)] == [e[2:] for e in events(written)]


def test_a_call_that_reads_out_in_a_numbered_kernel_numbers_its_readouts(system):
    """A readout in a loop numbers the kernel's readouts: the call's take
    their places among them."""

    @pulse.kernel
    def numbered(q):
        r = get_readout_line(q)
        for _ in range(2):
            readout(r, square(64, 0.1))
        m = call("mz", q, amp=0.1)
        last = readout(r, square(64, 0.1))
        return m, last

    program = pulse.compile(numbered).lower(system.qudits[0])
    result = pulse.simulate(program, levels=2, shots_count=40, seed=5)
    records = np.asarray(result.records)
    assert records.shape[1] == 4
    assert list(result.returned[0]) == list(records[:, 2])
    assert list(result.returned[1]) == list(records[:, 3])


def test_qudits_bound_at_each_call_run_the_definitions(system):
    """A kernel whose qudits are bound at each call runs the definitions as
    the same kernel with them written in place does."""

    @pulse.kernel
    def bound(a: pulse.Qudit, b: pulse.Qudit, amp: float):
        call("x", a, amp=amp)
        call("cx", a, b, amp=0.2)

    @pulse.kernel
    def in_place(a: pulse.Qudit, b: pulse.Qudit, amp: float):
        da = get_drive_line(a)
        db = get_drive_line(b)
        drive(da, square(40, amp))
        sync(da, db)
        drive(da, square(96, 0.2))
        drive(db, square(96, 0.2))
        sync(da, db)

    called = pulse.compile(bound, schedule="asap")
    written = pulse.compile(in_place, schedule="asap")
    for first, second in ((0, 1), (2, 3)):
        a, b = system.qudits[first], system.qudits[second]
        program = called.lower(a, b, 0.25)
        assert events(program) == events(written.lower(a, b, 0.25))
        # Each kernel's program is its own (program_id, a digest of its trace).
        ours, theirs = exported(program), exported(written.lower(a, b, 0.25))
        assert ours.pop("program_id") != theirs.pop("program_id")
        assert ours == theirs


@pytest.mark.parametrize("drives", [1, 2])
def test_calls_under_resource_limits(system, drives):
    machine = pulse.ControlSystem(max_concurrent_drives=drives, max_concurrent_readouts=1)
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule="rcp", control_system=machine).lower(
        q0, q1, *VALUES.values()
    )
    loaded = pulse.load(
        SHOT,
        entry="shot",
        qudits=[q0, q1],
        schedule="rcp",
        values=VALUES,
        control_system=machine,
    )
    same_program(kernel, loaded)


def test_calls_on_delayed_lines(system):
    machine = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                drive_lines=[DriveLine(0, delay_ns=4.0), DriveLine(1)],
                readout_lines=[ReadoutLine(0), ReadoutLine(1, delay_ns=2.5)],
            )
        ]
    )
    q0, q1 = system.qudits[0], system.qudits[1]
    kernel = pulse.compile(shot, schedule="asap", control_system=machine).lower(
        q0, q1, *VALUES.values()
    )
    loaded = pulse.load(
        SHOT,
        entry="shot",
        qudits=[q0, q1],
        schedule="asap",
        values=VALUES,
        control_system=machine,
    )
    same_program(kernel, loaded)
    assert kernel.fine_delays == loaded.fine_delays


def test_a_qudit_without_a_drive_line_takes_its_readout_line_alone(plain):
    readout_system = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X, "mr": MR})))
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(drive_lines=[0], readout_lines=[0, 1])]
    )
    q0, q1 = readout_system.qudits[0], readout_system.qudits[1]

    @pulse.kernel
    def read_1(a, b, amp: float, ro: float):
        call("x", a, amp=amp)
        return call("mr", b, amp=ro)

    program = pulse.compile(read_1, schedule="asap", control_system=machine).lower(
        q0, q1, 0.25, 0.1
    )
    loaded = pulse.load(
        _READ_1,
        entry="shot",
        qudits=[q0, q1],
        values={"ro": 0.1, "amp": 0.25},
        control_system=machine,
        schedule="asap",
    )
    assert [(e.kind, e.qudit) for e in program.schedule] == [("drive", 0), ("readout", 1)]
    same_program(program, loaded)

    @pulse.kernel
    def drives_1(a, b):
        call("x", b, amp=0.25)

    with pytest.raises(
        CompilationError, match="drives its qudit 0, whose controller has no drive line"
    ):
        pulse.compile(drives_1, schedule="asap", control_system=machine).lower(q0, q1)


def test_a_compiled_kernel_runs_the_definitions_of_the_system_of_its_qudits(plain):
    """Two systems that differ in their definitions alone share a
    fingerprint: each compiles the kernel for its own definitions."""
    once = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": X})))
    longer = X.replace("40 : i64", "48 : i64").replace("constant 40", "constant 48")
    twice = pulse.QuantumSystem.from_dict(with_block(plain, block({"x": longer})))
    assert once.fingerprint == twice.fingerprint and once != twice

    @pulse.kernel
    def one(q, amp: float):
        call("x", q, amp=amp)

    @pulse.kernel
    def slotted(q: pulse.Qudit, amp: float):
        call("x", q, amp=amp)

    for kernel in (one, slotted):
        compiled = pulse.compile(kernel)
        assert [e.duration_cycles for e in compiled.lower(once.qudits[0], 0.2).schedule] == [40]
        assert [e.duration_cycles for e in compiled.lower(twice.qudits[0], 0.2).schedule] == [48]
        assert [e.duration_cycles for e in compiled.lower(once.qudits[0], 0.2).schedule] == [40]


def test_a_kernel_without_a_call_compiles_as_before(system, plain):
    @pulse.kernel
    def plain_x(q, amp: float):
        drive(get_drive_line(q), square(40, amp))

    with_definitions = pulse.compile(plain_x).lower(system.qudits[0], 0.2)
    without = pulse.compile(plain_x).lower(plain.qudits[0], 0.2)
    assert with_definitions.mlir() == without.mlir()
    assert type(with_definitions.generic) is type(without.generic)


# Every refusal names what is wrong.
REFUSED = {
    "an unknown definition": (
        lambda a, b: call("cy", a, b, amp=0.2),
        "quantum system 'transmon_surface17' has no definition 'cy' (its definitions: cx, mz, x)",
    ),
    "too few qudits": (
        lambda a, b: call("cx", a, amp=0.2),
        "the definition cx takes 2 qudits, got 1",
    ),
    "too many qudits": (
        lambda a, b: call("x", a, b, amp=0.2),
        "the definition x takes 1 qudit, got 2",
    ),
    "the same qudit twice": (lambda a, b: call("cx", a, a, amp=0.2), "cx got the same qudit twice"),
    "a missing value": (
        lambda a, b: call("x", a),
        "the definition x needs the value 'amp' (its values: amp)",
    ),
    "an unknown value": (
        lambda a, b: call("x", a, amp=0.2, width=4),
        "the definition x takes no value 'width' (its values: amp)",
    ),
    "a line for a qudit": (
        lambda a, b: call("x", get_drive_line(a), amp=0.2),
        "argument 2 of x must be a qudit, got a drive line",
    ),
    "a name that is not a string": (
        lambda a, b: call(a, amp=0.2),
        "takes the definition's name first",
    ),
    "a bool": (lambda a, b: call("x", a, amp=True), "amp of x is a number, got bool True"),
    "a string": (lambda a, b: call("x", a, amp="high"), "amp of x is a number, got str 'high'"),
    "a NaN": (
        lambda a, b: call("x", a, amp=math.nan),
        "amp of x is nan; a value is a finite number",
    ),
}


@pytest.mark.parametrize("case", sorted(REFUSED))
def test_every_refusal_names_what_is_wrong(system, case):
    body, message = REFUSED[case]

    @pulse.kernel
    def refused(a, b):
        body(a, b)

    with pytest.raises(CompilationError) as error:
        pulse.compile(refused).lower(system.qudits[0], system.qudits[1])
    assert message in str(error.value)


def test_a_float_for_a_length_is_refused(wide):
    @pulse.kernel
    def half(q):
        call("wide", q, amp=0.2, width=56.5)

    with pytest.raises(
        CompilationError, match=r"width of wide is an i64, a whole number, got float 56.5"
    ):
        pulse.compile(half).lower(wide.qudits[0])


def test_a_rebind_of_a_name_the_program_does_not_have_is_refused(system):
    program = pulse.compile(gates).lower(system.qudits[0], system.qudits[1])
    with pytest.raises(InvalidValueError, match="no value named 'D1.x.amplitude'"):
        program.rebind({"D1.x.amplitude": 0.3})


def test_call_outside_a_kernel_is_refused():
    with pytest.raises(CompilationError, match=r"call\(\) must be called inside"):
        call("x", 0, amp=0.2)
