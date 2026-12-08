# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A float that sets a waveform's length in a compiled kernel stays a value
of the module: a new length is scheduled again, not compiled again.

Each case sweeps lengths under every schedule policy and compares the
program a call with that length gives (``rebind``, ``lower`` and
``generic.bind``) with the program a kernel that has the number written in
gives: the same schedule, export, duration and operations; the module's
constants and value names may differ. The programs: each waveform whose length is an
operand of its op, gaussian_square's flat top too, loops kept as loops or
written out, a pulse in an arm of an if on a measurement, a control system
with resource limits, one with line delays, and a flux pulse on a coupling
line.
"""

from __future__ import annotations

import math
import pickle
import re
import warnings

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import ControllerLimitError, DriveLine, ReadoutLine
from cudaq_pulse.ops import (
    cosine,
    drag,
    drive,
    gaussian,
    gaussian_square,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    shift_phase,
    square,
    sync,
    tanh_ramp,
    wait,
)

from tests._handles import Q

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Lengths in ns, on the 2 GHz clock of the systems below: whole cycles.
LENGTHS = (9.0, 20.0, 32.5, 68.0, 136.0)


def _ops(program) -> list[str]:
    """The module's operations in order, without its constants and with its
    value names left out: a module with the length a value keeps the
    constants that substituting the value leaves, in their own order. A
    wait whose length a float sets keeps its marks of one."""
    return [
        re.sub(r"%[\w#:]+", "%", re.sub(r" \{[^{}]*pulse\.variable_wait\}", "", line))
        for line in program.mlir().splitlines()
        if "arith.constant" not in line
    ]


def assert_same(program, fresh, exported: bool = True) -> None:
    """*program*, a call with a length, is the program *fresh* (the kernel
    with that number written in) is."""
    assert list(program.schedule) == list(fresh.schedule)
    # A program that holds a coupling line has no export.
    if exported:
        assert program.export_to_controller() == fresh.export_to_controller()
    assert program.duration == fresh.duration
    assert _ops(program) == _ops(fresh)
    assert program.arguments == fresh.arguments
    assert program.generic.parameters == fresh.generic.parameters
    assert program.options.schedule == fresh.options.schedule


def _shaped(shape: str, n: float | None = None):
    """A drive on qudit a whose *shape* waveform lasts ``length`` ns (or *n*
    ns, written in), synced to a readout of qudit b after it."""

    @pulse.kernel
    def shot(a, b, length: float, amplitude: float):
        t = (length if n is None else n) * pulse.ns
        d = get_drive_line(a)
        r = get_readout_line(b)
        drive(d, drag(40, 0.3, 10, 0.0))
        if shape == "square":
            drive(d, square(t, amplitude))
        elif shape == "gaussian":
            drive(d, gaussian(t, amplitude, 6.0))
        elif shape == "drag":
            drive(d, drag(t, amplitude, 6.0, 0.4))
        elif shape == "cosine":
            drive(d, cosine(t, amplitude))
        elif shape == "tanh_ramp":
            drive(d, tanh_ramp(t, amplitude, 3.0))
        else:
            drive(d, gaussian_square(t, amplitude, 3.0, 8 * pulse.ns))
        sync(d, r)
        readout(r, square(100, 0.05))
        drive(d, drag(40, 0.3, 10, 0.0))

    return shot


SHAPES = ("square", "gaussian", "drag", "cosine", "tanh_ramp", "gaussian_square")


@pytest.mark.parametrize("shape", SHAPES)
@pytest.mark.parametrize("policy", POLICIES)
def test_a_waveform_length_is_scheduled_again_as_a_fresh_compile(policy, shape):
    a, b = Q[0], Q[1]
    compiled = pulse.compile(_shaped(shape), schedule=policy)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        call = compiled.lower(a, b, 20.0, 0.25)
    assert call.generic.parameters == ("length", "amplitude")
    assert call.rescheduled
    # gaussian_square's two edges are equal: its length less its flat top
    # of 16 cycles is even.
    for n in LENGTHS if shape != "gaussian_square" else (9.0, 20.0, 33.0, 68.0, 136.0):
        fresh = pulse.compile(_shaped(shape, n), schedule=policy).lower(a, b, n, 0.25)
        assert_same(call.rebind({"length": n}), fresh)
        assert_same(compiled.lower(a, b, n, 0.25), fresh)
        assert_same(call.generic.bind([n, 0.25]), fresh)
        # Other amplitudes at that length: the second takes the schedule the
        # first made, the third the module kept for that length.
        rebound = call.rebind({"length": n})
        for amplitude in (0.3, -0.125, 0.3):
            again = pulse.compile(_shaped(shape, n), schedule=policy).lower(a, b, n, amplitude)
            assert_same(rebound.rebind({"amplitude": amplitude}), again)
        assert max(e.duration_cycles for e in fresh.schedule) >= 2 * n
    # One compile for every length.
    assert compiled.cache_info().compiled == 1


@pulse.kernel
def _flat_top(a, length: float, top: float):
    d = get_drive_line(a)
    drive(d, gaussian_square(length * pulse.ns, 0.2, 3.0, top * pulse.ns))
    drive(d, square(40, 0.1))


def _flat_top_fixed(n: float, w: float):
    @pulse.kernel
    def _flat_top(a, length: float, top: float):
        d = get_drive_line(a)
        drive(d, gaussian_square(n * pulse.ns, 0.2, 3.0, w * pulse.ns))
        drive(d, square(40, 0.1))

    return _flat_top


@pytest.mark.parametrize("policy", POLICIES)
def test_a_flat_top_and_its_length_are_both_values(policy):
    compiled = pulse.compile(_flat_top, schedule=policy)
    call = compiled.lower(Q[0], 20.0, 4.0)
    assert call.generic.parameters == ("length", "top")
    for n, w in ((20.0, 0.0), (20.0, 19.0), (64.0, 8.0), (136.5, 100.5)):
        fresh = pulse.compile(_flat_top_fixed(n, w), schedule=policy).lower(Q[0], n, w)
        assert_same(call.rebind({"length": n, "top": w}), fresh)
    assert compiled.cache_info().compiled == 1


@pytest.mark.parametrize(
    ("length", "top", "message"),
    [
        (20.0, 20.0, "is 40 clock cycles and its flat top top \\* 2.0 = 40; the flat top must"),
        (20.0, 30.0, "is 40 clock cycles and its flat top top \\* 2.0 = 60; the flat top must"),
        (20.0, 0.5, "is 40 clock cycles and its flat top top \\* 2.0 = 1; their difference"),
        (20.0, -2.0, "flat top top \\* 2.0 = -4.0 clock cycles; a flat top cannot be negative"),
        (20.0, 0.25, "flat top top \\* 2.0 = 0.5 clock cycles; a waveform lasts a whole number"),
    ],
)
def test_a_flat_top_a_call_cannot_have_is_refused_naming_it(length, top, message):
    call = pulse.compile(_flat_top).lower(Q[0], 20.0, 4.0)
    with pytest.raises(pulse.InvalidValueError, match=message):
        call.rebind({"length": length, "top": top})
    # So is it with the number written in, when the kernel compiles.
    with pytest.raises(pulse.CompilationError):
        pulse.compile(_flat_top_fixed(length, top)).lower(Q[0], length, top)


@pytest.mark.parametrize(
    ("length", "message"),
    [
        (
            0.0,
            "_shot\\(\\): the square length length \\* 2.0 = 0.0 clock cycles; a waveform "
            "lasts at least 1 cycle",
        ),
        (-4.0, "= -8.0 clock cycles; a waveform lasts at least 1 cycle"),
        (20.25, "= 40.5 clock cycles; a waveform lasts a whole number of cycles"),
        (2.0**60, "clock cycles; a waveform lasts at most 2\\*\\*53 cycles"),
    ],
)
def test_a_length_a_call_cannot_have_is_refused_naming_it(length, message):
    @pulse.kernel
    def _shot(a, length: float):
        d = get_drive_line(a)
        drive(d, square(length * pulse.ns, 0.1))

    compiled = pulse.compile(_shot)
    call = compiled.lower(Q[0], 20.0)
    with pytest.raises(pulse.InvalidValueError, match=message):
        call.rebind({"length": length})
    with pytest.raises(pulse.InvalidValueError, match=message):
        compiled.lower(Q[0], length)
    # The refused value leaves the call as it was.
    assert [e.duration_cycles for e in call.schedule] == [40]


def _rounds(kept: bool, n: float | None = None):
    """Three rounds of a flux-like pulse on qudit a and a readout of qudit b
    after it: kept as a loop (``range``) or written out."""
    trips = range(3) if kept else tuple(range(3))

    @pulse.kernel
    def rounds(a, b, length: float, amplitude: float):
        for _ in trips:
            d = get_drive_line(a)
            r = get_readout_line(b)
            drive(d, square((length if n is None else n) * pulse.ns, amplitude))
            sync(d, r)
            readout(r, square(100, 0.05))

    return rounds


@pytest.mark.parametrize("kept", (True, False), ids=("kept_loop", "written_out"))
@pytest.mark.parametrize("policy", POLICIES)
def test_rounds_follow_a_new_waveform_length(policy, kept):
    a, b = Q[0], Q[1]
    compiled = pulse.compile(_rounds(kept), schedule=policy)
    call = compiled.lower(a, b, 20.0, 0.25)
    assert ("scf.for" in call.mlir()) == kept
    for n in (4.0, 60.0, 400.0):
        fresh = pulse.compile(_rounds(kept, n), schedule=policy).lower(a, b, n, 0.25)
        assert_same(call.rebind({"length": n}), fresh)
    assert call.rebind({"length": 400.0}).duration > call.duration


def _measured(n: float | None = None):
    """A readout of qudit b, then on qudit a a pulse of ``length`` ns if it
    reads 1 and a fixed one if not, then a pulse after the if."""

    @pulse.kernel
    def measured(a, b, length: float):
        d = get_drive_line(a)
        r = get_readout_line(b)
        m = readout(r, square(100, 0.05))
        sync(r, d)
        if m:
            drive(d, square((length if n is None else n) * pulse.ns, 0.2))
        else:
            drive(d, gaussian(40, 0.2, 8.0))
        drive(d, drag(40, 0.3, 10, 0.0))

    return measured


@pytest.mark.parametrize("policy", POLICIES)
def test_a_length_in_an_arm_of_a_measured_if_is_scheduled_again(policy):
    a, b = Q[0], Q[1]
    call = pulse.compile(_measured(), schedule=policy).lower(a, b, 20.0)
    assert call.generic.parameters == ("length",)
    # Shorter and longer than the other arm.
    for n in (4.0, 20.0, 60.0, 300.0):
        fresh = pulse.compile(_measured(n), schedule=policy).lower(a, b, n)
        assert_same(call.rebind({"length": n}), fresh)


def _two(wait_length: bool, n: float | None = None):
    """Drives on qudits a and b at once, a's after a waveform or a wait of
    ``length`` ns (or *n* ns, written in)."""

    @pulse.kernel
    def two(a, b, length: float):
        t = (length if n is None else n) * pulse.ns
        da = get_drive_line(a)
        db = get_drive_line(b)
        if wait_length:
            wait(da, t)
            drive(da, square(20, 0.1))
        else:
            drive(da, square(t, 0.1))
        drive(db, square(30, 0.1))

    return two


@pytest.mark.parametrize("wait_length", (False, True), ids=("waveform", "wait"))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_past_a_limit_is_placed_by_the_limits_as_a_fresh_compile(policy, wait_length):
    """One drive at once: a call that asap or alap place past it is placed
    as rcp or alap_rcp places it, as compile() places the program with that
    number; one they keep to the limit stays as they place it."""
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(clock_ghz=2.0)], max_concurrent_drives=1
    )
    compiled = pulse.compile(_two(wait_length), schedule=policy, control_system=machine)
    call = compiled.lower(Q[0], Q[2], 20.0)
    placed = set()
    for n in (2.0, 20.0, 48.0, 2.0, 60.0):
        fresh = pulse.compile(_two(wait_length, n), schedule=policy, control_system=machine)
        fresh = fresh.lower(Q[0], Q[2], n)
        for rebound in (call.rebind({"length": n}), compiled.lower(Q[0], Q[2], n)):
            assert_same(rebound, fresh)
            assert rebound.controller_usage == fresh.controller_usage
            placed.add(rebound.options.schedule)
    assert call.generic.options.schedule == policy
    if policy in ("asap", "alap"):
        # Some lengths at least take the drives past the limit as asap or
        # alap place them.
        assert {"asap": "rcp", "alap": "alap_rcp"}[policy] in placed
        assert placed <= {policy, {"asap": "rcp", "alap": "alap_rcp"}[policy]}


@pytest.mark.parametrize("wait_length", (False, True), ids=("waveform", "wait"))
def test_a_call_past_the_longest_program_is_refused_as_a_compile_of_it(wait_length):
    """A call whose schedule outlasts the controller's longest program is an
    InvalidValueError, in the sentence compile() gives."""
    machine = pulse.ControlSystem(
        controllers=[pulse.Controller(max_program_duration=300 * pulse.ns)]
    )
    compiled = pulse.compile(_two(wait_length), control_system=machine)
    call = compiled.lower(Q[0], Q[2], 20.0)
    lasts = 820 if wait_length else 820 - 20
    message = (
        f"kernel 'two' lasts {lasts} cycles, more than controllers[0]'s max_program_duration "
        "of 300 ns (600 cycles)"
    )
    for refused in (
        lambda: compiled.lower(Q[0], Q[2], 400.0),
        lambda: call.rebind({"length": 400.0}),
    ):
        with pytest.raises(pulse.InvalidValueError) as raised:
            refused().schedule  # noqa: B018
        assert str(raised.value).startswith(message)
    with pytest.raises(pulse.CompilationError) as fresh:
        pulse.compile(_two(wait_length, 400.0), control_system=machine).lower(Q[0], Q[2], 400.0)
    assert fresh.value.code == pulse.ErrorCode.LIMIT_EXCEEDED
    assert "max_program_duration" in str(fresh.value)


def test_a_limit_a_length_breaks_is_refused_as_a_fresh_compile_refuses_it():
    machine = pulse.ControlSystem(controllers=[pulse.Controller(waveform_memory_samples=400)])
    call = pulse.compile(_shaped("square"), control_system=machine).lower(Q[0], Q[1], 20.0, 0.1)
    fresh = pulse.compile(_shaped("square", 60.0), control_system=machine)
    assert_same(call.rebind({"length": 60.0}), fresh.lower(Q[0], Q[1], 60.0, 0.1))
    message = "its waveforms take 440 samples; the controller's waveform memory holds 400"
    with pytest.raises(ControllerLimitError, match=message):
        call.rebind({"length": 200.0})
    with pytest.raises(ControllerLimitError, match=message):
        pulse.compile(_shaped("square", 200.0), control_system=machine).lower(
            Q[0], Q[1], 200.0, 0.1
        )


def _delayed():
    box = pulse.Controller(
        drive_lines=[DriveLine(q, delay_ns=1.5 if q == 0 else 0.0) for q in range(4)],
        readout_lines=[ReadoutLine(q, delay_ns=2.0 if q == 1 else 0.0) for q in range(4)],
    )
    return pulse.ControlSystem(controllers=[box])


@pytest.mark.parametrize("policy", POLICIES)
def test_lines_with_delays_are_scheduled_again_as_a_fresh_compile(policy):
    machine = _delayed()
    call = pulse.compile(_shaped("drag"), schedule=policy, control_system=machine).lower(
        Q[0], Q[1], 20.0, 0.25
    )
    for n in (9.0, 68.0):
        fresh = pulse.compile(_shaped("drag", n), schedule=policy, control_system=machine)
        assert_same(call.rebind({"length": n}), fresh.lower(Q[0], Q[1], n, 0.25))


def _flux(n: float | None = None):
    @pulse.kernel
    def flux(a, length: float, amplitude: float):
        d = get_drive_line(a)
        c = get_coupling_line(a)
        drive(d, gaussian(40, 0.1, 10.0))
        sync(d, c)
        drive(c, square((length if n is None else n) * pulse.ns, amplitude))
        sync(d, c)
        drive(d, gaussian(40, 0.1, 10.0))

    return flux


@pytest.mark.parametrize("policy", POLICIES)
def test_a_flux_pulse_length_on_a_coupling_line_is_scheduled_again(policy):
    from cudaq_pulse import Controller
    from cudaq_pulse.controller import CouplingLine

    from tests.test_coupling_lines_control_system import _system

    box = Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)]
    )
    system = _system(box, clock_ghz=2.0)
    a = system.qudits[0]
    call = pulse.compile(_flux(), quantum_system=system, schedule=policy).lower(a, 30.0, 0.3)
    for n in (10.0, 30.0, 32.0, 68.0):
        fresh = pulse.compile(_flux(n), quantum_system=system, schedule=policy).lower(a, n, 0.3)
        rebound = call.rebind({"length": n})
        assert_same(rebound, fresh, exported=False)
        # The pulse on the drive line after the flux pulse moves with it.
        assert max(e.start_cycles for e in rebound.schedule) == 40 + int(2 * n)


def test_a_float_wait_on_a_coupling_line_is_checked_per_call():
    """The check of each call's limits walks a coupling line with its own
    check, as compiling does (it used to raise the export's refusal)."""
    from cudaq_pulse import Controller
    from cudaq_pulse.controller import CouplingLine

    from tests.test_coupling_lines_control_system import _system

    box = Controller(drive_lines=[0, 1], readout_lines=[0, 1]).with_coupling_lines(
        [CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0)]
    )
    system = _system(box, clock_ghz=2.0)

    @pulse.kernel
    def flux_wait(a, tau: float):
        d = get_drive_line(a)
        c = get_coupling_line(a)
        drive(d, gaussian(40, 0.1, 10.0))
        sync(d, c)
        drive(c, square(40, 0.3))
        wait(c, tau * pulse.ns)
        sync(d, c)
        drive(d, gaussian(40, 0.1, 10.0))

    call = pulse.compile(flux_wait, quantum_system=system).lower(system.qudits[0], 30.0)
    last = [(e.start_cycles, e.duration_cycles) for e in call.schedule][-2:]
    assert last == [(80, 60), (140, 40)]
    with pytest.raises(ControllerLimitError, match="max_volts"):
        pulse.compile(_flux(), quantum_system=system).lower(system.qudits[0], 30.0, 2.0)


def test_a_pickled_call_takes_a_new_length():
    call = pulse.compile(_shaped("cosine")).lower(Q[0], Q[1], 20.0, 0.25)
    again = pickle.loads(pickle.dumps(call))
    fresh = pulse.compile(_shaped("cosine", 68.0)).lower(Q[0], Q[1], 68.0, 0.25)
    assert_same(again.rebind({"length": 68.0}), fresh)
    with pytest.raises(pulse.InvalidValueError, match="a waveform lasts at least 1 cycle"):
        again.rebind({"length": 0.0})


def _flat(t: float) -> float:
    return 0.1


@pulse.kernel
def _sampled(a, length: float):
    d = get_drive_line(a)
    drive(d, pulse.ops.custom(length * pulse.ns, _flat))


@pulse.kernel
def _sampled_int(a, length: int):
    d = get_drive_line(a)
    drive(d, pulse.ops.custom(length * pulse.ns, _flat))


def test_a_custom_waveform_takes_its_length_while_tracing_as_before():
    # Its samples are made while tracing: a float length is refused, and an
    # int argument compiles the kernel for each value.
    with pytest.raises(pulse.CompilationError, match="custom\\(\\): the duration must be known"):
        pulse.compile(_sampled).lower(Q[0], 8.0)
    compiled = pulse.compile(_sampled_int)
    compiled.lower(Q[0], 8)
    assert re.search(r"duration_cycles = 24\b", compiled.lower(Q[0], 12).mlir())
    assert compiled.cache_info().compiled == 2


@pulse.kernel
def _scaled(a, b, length: float, amplitude: float):
    """Amplitudes computed from the value: their folds and the length's
    interleave in a module specialized in one step."""
    d = get_drive_line(a)
    drive(d, gaussian(40, amplitude * 0.5, 10.0))
    drive(d, square(length * pulse.ns, amplitude))
    drive(d, gaussian(40, 2.0 * amplitude + 0.1, 10.0))


def _folding(waveform: bool):
    """Values that, put in before the schedule, would fold: three drives of
    one amplitude, zero at 0.1; a phase change, zero at 0 and a whole turn
    at 2*pi / 10, on a line with nothing else; a drive on a third line."""

    @pulse.kernel
    def folding(a, b, c, length: float, value: float):
        da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
        if waveform:
            drive(da, square(length * pulse.ns, 0.2))
        else:
            wait(da, length * pulse.ns)
        for _ in tuple(range(3)):
            drive(da, square(26, 0.5 * value - 0.05))
        drive(dc, square(40, -value))
        shift_phase(db.tone, value * 10.0)

    return folding


# Values each case is called with: equal to the last, an amplitude of zero
# (0.5 * 0.1 - 0.05), zero of both signs, and a phase of a whole turn.
_VALUES = (0.3, -0.125, 0.3, 0.1, 0.0, -0.0, math.tau / 10.0, 0.3)


def _reused_cases():
    """(name, kernel, compile options, the call's leading arguments) of
    programs whose float values set a length and an amplitude."""
    from tests.test_rebind_lengths import _echo
    from tests.test_rebind_lengths import _rounds as _wait_rounds

    pair = (Q[0], Q[1])
    cases = [(shape, _shaped(shape), {}, pair) for shape in SHAPES]
    for kept in (True, False):
        cases.append((f"rounds, kept {kept}", _rounds(kept), {}, pair))
        cases.append((f"wait rounds, kept {kept}", _wait_rounds(kept), {}, pair))
    cases.append(("echo", _echo, {}, (Q[0],)))
    cases.append(("drag, delayed lines", _shaped("drag"), {"control_system": _delayed()}, pair))
    cases.append(("scaled amplitudes", _scaled, {}, pair))
    for waveform in (True, False):
        cases.append((f"folding, waveform {waveform}", _folding(waveform), {}, (*pair, Q[2])))
    return cases


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize("case", range(len(SHAPES) + 9))
def test_a_call_that_keeps_the_schedule_has_the_text_of_one_that_makes_it(case, policy):
    """A call with the lengths of an earlier call takes the module kept for
    them; its text, schedule and export are those of the same call made
    first, on a fresh compile. What the program holds, its ops, lines and
    times, is the same for every value: equal, zero of either sign, a whole
    turn."""
    name, kernel, options, lead = _reused_cases()[case]
    length = 68.0
    compiled = pulse.compile(kernel, schedule=policy, **options)
    shape = _events(compiled.lower(*lead, length, 0.25))
    for value in _VALUES:
        kept = compiled.lower(*lead, length, value)
        first = pulse.compile(kernel, schedule=policy, **options).lower(*lead, length, value)
        assert kept.mlir() == first.mlir(), (name, value)
        assert _events(kept) == _events(first) == shape, (name, value)
        assert kept.export_to_controller() == first.export_to_controller(), (name, value)


def _events(program):
    return [(e.kind, e.line, e.start_cycles, e.duration_cycles) for e in program.schedule]


def test_a_call_with_the_lengths_of_an_earlier_call_is_not_scheduled_again():
    """A call is scheduled with its lengths, its other values put in after:
    the module scheduled for a length is kept once a second call comes with
    it, and a later call with that length and another amplitude takes it,
    also after calls with another length, and is the program a fresh
    compile of that length gives."""
    compiled = pulse.compile(_shaped("square"))
    first = compiled.lower(Q[0], Q[1], 68.0, 0.25)
    assert first.rescheduled
    second = compiled.lower(Q[0], Q[1], 68.0, 0.3)
    assert second._module is first._module
    other = compiled.lower(Q[0], Q[1], 70.0, 0.25)
    assert other._module is compiled.lower(Q[0], Q[1], 70.0, 0.1)._module
    kept = compiled.lower(Q[0], Q[1], 68.0, -0.125)
    assert kept.rescheduled
    assert kept._module is first._module is compiled.lower(Q[0], Q[1], 68.0, 0.4)._module
    fresh = pulse.compile(_shaped("square", 68.0)).lower(Q[0], Q[1], 68.0, -0.125)
    assert_same(kept, fresh)


def test_a_value_a_limit_bounds_is_checked_at_every_call_with_kept_lengths():
    """A limit on amplitudes depends on the values: each call with the kept
    lengths is checked, and one past the limit is refused."""
    machine = pulse.ControlSystem(controllers=[pulse.Controller(max_amplitude=0.5)])
    compiled = pulse.compile(_shaped("square"), control_system=machine)
    for amplitude in (0.1, 0.2, 0.3):
        compiled.lower(Q[0], Q[1], 68.0, amplitude).schedule  # noqa: B018
    with pytest.raises(ControllerLimitError, match="max_amplitude"):
        compiled.lower(Q[0], Q[1], 68.0, 0.9)


def test_a_controller_that_spaces_updates_compiles_a_waveform_length_per_value():
    from cudaq_pulse.controller import UpdateBus

    spaced = pulse.ControlSystem(
        controllers=[
            pulse.Controller(
                update_buses=[UpdateBus(drive_lines=[0, 1, 2], cycles_per_update=8)],
                space_updates=True,
            )
        ]
    )

    @pulse.kernel
    def turned(a, b, c, length: float):
        lines = [get_drive_line(q) for q in (a, b, c)]
        for line in lines:
            drive(line, square(length * pulse.ns, 0.1))
        for index, line in enumerate(lines):
            shift_phase(line.tone, 0.5 + index)
            wait(line, 20)
            drive(line, square(40, 0.1))

    compiled = pulse.compile(turned, schedule="asap", control_system=spaced)
    with pytest.warns(RuntimeWarning, match="float argument 'length'"):
        program = compiled.lower(Q[0], Q[1], Q[2], 20.0)
    assert [(e.start_cycles, e.duration_cycles) for e in program.schedule][3:6] == [
        (40, 20),
        (60, 40),
        (40, 20),
    ]
    compiled.lower(Q[0], Q[1], Q[2], 24.0)
    assert compiled.cache_info().compiled == 2


@pytest.mark.parametrize(
    ("length", "accepted"),
    [(20.0 + 2e-10, True), (20.0 + 1e-6, False), (500000000000.25, False)],
)
def test_a_length_within_a_billionth_of_a_cycle_is_that_cycle(length, accepted):
    """At 2 GHz: 2e-10 ns is 4e-10 of a cycle off a whole number, accepted;
    a millionth of a ns is not; and 5e11 ns plus a quarter is 1e12 cycles and
    a half, refused however large."""

    @pulse.kernel
    def _shot(a, length: float):
        d = get_drive_line(a)
        drive(d, square(length * pulse.ns, 0.1))

    call = pulse.compile(_shot).lower(Q[0], 20.0)
    if accepted:
        assert [e.duration_cycles for e in call.rebind({"length": length}).schedule] == [40]
    else:
        with pytest.raises(pulse.InvalidValueError, match="a whole number of cycles"):
            call.rebind({"length": length})


@pulse.kernel
def _top_only(a, top: float, amplitude: float):
    d = get_drive_line(a)
    drive(d, gaussian_square(40 * pulse.ns, amplitude, 3.0, top * pulse.ns))


def test_a_flat_top_is_checked_at_every_call_after_kept_calls():
    """A flat top a float sets is a length: a call with another one is
    checked, even after calls that took the kept module."""
    compiled = pulse.compile(_top_only)
    for amplitude in (0.1, 0.2, 0.3):
        compiled.lower(Q[0], 8.0, amplitude)
    kept = compiled.lower(Q[0], 8.0, 0.4)
    assert kept._module is compiled.lower(Q[0], 8.0, 0.5)._module
    with pytest.raises(pulse.InvalidValueError, match="the flat top must be shorter"):
        compiled.lower(Q[0], 40.0, 0.4)
    with pytest.raises(pulse.InvalidValueError, match="their difference must be even"):
        compiled.lower(Q[0], 8.5, 0.4)


@pulse.kernel
def _two_lines(q, r, gap: float, amplitude: float):
    """#752's after_a_wait with a float amplitude: a gap shorter than the
    drive on r puts two drives at once."""
    a, b = get_drive_line(q), get_drive_line(r)
    wait(a, gap * pulse.ns)
    drive(a, square(40, amplitude))
    drive(b, square(40, 0.1))


def _call(compiled, first, way, gap, amplitude):
    if way == "lower":
        return compiled.lower(Q[0], Q[1], gap, amplitude)
    if way == "rebind":
        return first.rebind({"gap": gap, "amplitude": amplitude})
    return first.generic.bind([gap, amplitude])


@pytest.mark.parametrize("way", ["lower", "rebind", "bind"])
@pytest.mark.parametrize("policy", POLICIES)
def test_calls_on_a_control_system_without_controllers_are_those_of_a_fresh_compile(policy, way):
    """Lanes without a controller: calls that take kept modules, past the
    lanes or within them, are placed and checked as a fresh compile's."""
    system = pulse.ControlSystem(max_concurrent_drives=1)
    compiled = pulse.compile(_two_lines, control_system=system, schedule=policy)
    first = compiled.lower(Q[0], Q[1], 40.0, 0.05)
    for gap in (10.0, 40.0):
        for amplitude in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            call = _call(compiled, first, way, gap, amplitude)
            fresh = pulse.compile(_two_lines, control_system=system, schedule=policy).lower(
                Q[0], Q[1], gap, amplitude
            )
            assert_same(call, fresh)


@pytest.mark.parametrize("policy", ["asap", "alap"])
def test_lanes_place_kept_calls_alike_with_a_controller_and_without(policy):
    placed = []
    for system in (
        pulse.ControlSystem(max_concurrent_drives=1),
        pulse.ControlSystem(controllers=[pulse.Controller()], max_concurrent_drives=1),
    ):
        compiled = pulse.compile(_two_lines, control_system=system, schedule=policy)
        calls = []
        for gap, amplitude in ((40.0, 0.1), (10.0, 0.2), (40.0, 0.3), *((10.0, a) for a in _AMPS)):
            call = compiled.lower(Q[0], Q[1], gap, amplitude)
            calls.append((call.options.schedule, _events(call)))
        placed.append(calls)
    assert placed[0] == placed[1]
    assert placed[0][1][0] == ("rcp" if policy == "asap" else "alap_rcp")


_AMPS = (0.4, 0.5, 0.6, 0.7, 0.8)


@pytest.mark.parametrize("waveform", [True, False])
def test_a_call_that_took_a_kept_module_pickles_with_its_schedule(waveform):
    """Loaded from a pickle, a call has the schedule, duration and export it
    had; a loaded module takes kept modules again."""
    kernel = _folding(waveform)
    compiled = pulse.compile(kernel)
    lead = (Q[0], Q[1], Q[2])
    for value in (0.1, 0.2, 0.3):
        call = compiled.lower(*lead, 20.0, value)
    loaded = pickle.loads(pickle.dumps(call))
    assert _events(loaded) == _events(call)
    assert loaded.duration == call.duration
    assert loaded.rescheduled == call.rescheduled
    assert loaded.export_to_controller() == call.export_to_controller()
    generic = pickle.loads(pickle.dumps(call.generic))
    again = generic.bind([20.0, 0.4])
    assert again._module is generic.bind([20.0, 0.5])._module
    assert _events(again) == _events(call)


@pytest.mark.parametrize("waveform", [True, False])
def test_new_lengths_under_a_limit_that_reads_values_are_those_of_a_fresh_compile(waveform):
    """Under max_amplitude every call's values are checked, and a call with
    new lengths is scheduled in one step with them: its program is a fresh
    compile's, for each new length."""
    system = pulse.ControlSystem(controllers=[pulse.Controller(max_amplitude=0.9)])
    kernel = _folding(waveform)
    compiled = pulse.compile(kernel, control_system=system)
    lead = (Q[0], Q[1], Q[2])
    for length in (20.0, 24.0, 30.0, 36.0, 24.0, 44.0, 52.0):
        call = compiled.lower(*lead, length, 0.3)
        fresh = pulse.compile(kernel, control_system=system).lower(*lead, length, 0.3)
        assert_same(call, fresh)


def _offset_kernel(waveform: bool):
    """A phase change by a value in an arm of a measured if, with lengths
    (of a waveform, or of waits) set by floats too: the READ1 repro."""

    @pulse.kernel
    def shifted(a, b, c, first: float, second: float, amp: float):
        da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
        r = get_readout_line(b)
        if waveform:
            drive(da, square(first * pulse.ns, amp))
        else:
            drive(da, square(32, amp))
            wait(da, first * pulse.ns)
        wait(db, second * pulse.ns)
        shift_phase(dc.tone, amp)
        sync(r, da, db)
        m = readout(r, square(80, 0.05))
        sync(r, da, db)
        if m:
            drive(db, square(16, amp - 0.1))
        else:
            shift_phase(dc.tone, amp)
        if waveform:
            drive(dc, square((first + second) * pulse.ns, 0.2))
        else:
            wait(dc, (first + second) * pulse.ns)
            drive(dc, square(32, 0.2))

    return shifted


@pytest.mark.parametrize("waveform", [True, False], ids=["waveform", "wait"])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_frequency_offset_past_the_limit_is_refused_every_way(policy, waveform):
    """Under max_frequency_offset_hz, a call whose values take a tone past it
    is refused by lower, rebind, generic.bind and a fresh compile alike, as
    the kernel with those numbers written in is."""
    from tests._handles import ladder_target

    target = ladder_target(8)
    system = pulse.ControlSystem(controllers=[pulse.Controller(max_frequency_offset_hz=2e7)])
    kernel = _offset_kernel(waveform)
    qudits = target.qudits[:3]

    def compiled():
        return pulse.compile(kernel, quantum_system=target, control_system=system, schedule=policy)

    shared = compiled()
    first = shared.lower(*qudits, 12.0, 10.0, 0.0)
    for _ in range(4):
        # Calls with the first lengths, which keep a module for them.
        shared.lower(*qudits, 12.0, 10.0, 0.0)
    past = (60.0, 24.0, 0.45)
    ways = {
        "lower": lambda: shared.lower(*qudits, *past),
        "rebind": lambda: first.rebind(dict(zip(("first", "second", "amp"), past, strict=True))),
        "generic.bind": lambda: first.generic.bind(list(past)),
        "fresh lower": lambda: compiled().lower(*qudits, *past),
    }
    for way, call in ways.items():
        with pytest.raises(ControllerLimitError, match="max_frequency_offset_hz"):
            call().schedule  # noqa: B018
            pytest.fail(way)
    # The same lengths with a value within the limit are accepted every way.
    for _ in range(5):
        assert shared.lower(*qudits, 60.0, 24.0, 0.0).schedule
