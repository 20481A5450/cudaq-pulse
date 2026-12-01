# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A wait whose length is an answer of a classical call carries its kernel
line, and what a pass, the schedule or a controller says of a point where a
program's timing can move is an error in the terms of the kernel.
"""

from __future__ import annotations

import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError, Controller, ControlSystem, TimingError
from cudaq_pulse.controller import ControllerLimitError

from tests._handles import Q

LINKS = {"fb": pulse.Link(fixed_ns=4, feedback_ns=8)}
SYSTEM = ControlSystem(links=LINKS)
_SOURCE = Path(__file__).read_text(encoding="utf-8").splitlines()


def _line(mark: str) -> int:
    """The line of this file that ends with the comment *mark*."""
    (found,) = [n for n, text in enumerate(_SOURCE, start=1) if text.rstrip().endswith(f"# {mark}")]
    return found


@pulse.classical(link="fb", max_latency_ns=200)
def next_wait(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def decide_blocking(bits: pulse.Bits) -> bool:
    return bool(bits[0])


def _lowered(kernel, *values, system=SYSTEM, **options):
    return pulse.compile(kernel, control_system=system, **options).lower(Q[0], Q[1], *values)


def _sites(scheduled) -> list[int]:
    return [int(n) for n in re.findall(r"pulse\.break_site = (\d+) : i64", scheduled.mlir())]


# ── The kernel line rides on the op ─────────────────────────────────────────


@pulse.kernel
def two_answer_waits(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    drive(db, square(40 * pulse.ns, 0.2))
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))


def test_each_wait_whose_length_is_an_answer_carries_its_own_site():
    assert _sites(_lowered(two_answer_waits)) == [0, 1]


@pulse.kernel
def answer_wait_in_rounds(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(400 * pulse.ns, 0.05))
        t = next_wait.submit([m]).result()
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
        sync(db, rb)


@pytest.mark.parametrize("threshold", [0, 1000])
def test_the_rounds_of_a_loop_share_the_site_of_their_line(threshold):
    scheduled = _lowered(answer_wait_in_rounds, 3, unroll_threshold=threshold)
    assert set(_sites(scheduled)) == {0}


@pulse.kernel
def fixed_and_bound_waits(a, b, tau: float):
    da = get_drive_line(a)
    db = get_drive_line(b)
    wait(da, 100 * pulse.ns)
    wait(db, tau * pulse.ns, bounds=(10 * pulse.ns, 300 * pulse.ns))
    sync(da, db)
    drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def bounded_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    amplitude = next_wait.submit([m]).result()
    sync(db, rb)
    drive(db, square(40 * pulse.ns, amplitude / 1000))


def test_a_program_whose_timing_cannot_move_carries_no_site():
    assert "pulse.break_site" not in _lowered(fixed_and_bound_waits, 100.0).mlir()
    assert "pulse.break_site" not in _lowered(bounded_answer).mlir()


# ── A point a pass refuses ──────────────────────────────────────────────────


@pulse.kernel
def answer_wait_in_a_branch(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    sync(db, rb)
    if m:
        wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # wait in a branch
    drive(db, square(40 * pulse.ns, 0.2))


def _refused(kernel) -> CompilationError:
    with pytest.raises(CompilationError) as info:
        _lowered(kernel)
    text = str(info.value)
    assert "loc(unknown)" not in text and "note:" not in text and "scf.if" not in text
    assert "pulse.schedule_block" not in text and '"pulse.wait"' not in text
    return info.value


def test_a_wait_whose_length_is_an_answer_in_a_branch_names_its_line():
    error = _refused(answer_wait_in_a_branch)
    assert error.code == "runtime_value"
    (problem,) = error.problems
    assert (problem.file, problem.line) == (__file__, _line("wait in a branch"))
    assert problem.source.startswith("wait(db, t * pulse.ns")
    assert str(error) == (
        "kernel 'answer_wait_in_a_branch' cannot be scheduled:\n"
        f"  {__file__}:{_line('wait in a branch')}: a wait whose length is an answer cannot be "
        "inside one arm of a branch taken while the program runs: its arms would end at times "
        "known only then; wait after the branch, and let the answer be 0 where no wait is wanted"
    )


@pulse.kernel
def blocking_answer_in_a_branch(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    sync(db, rb)
    if m:
        m2 = readout(rb, square(400 * pulse.ns, 0.05))
        flip = decide_blocking.submit([m2]).result()
        sync(db, rb)
        if flip:
            drive(db, square(40 * pulse.ns, 0.2))


def test_an_answer_waited_for_in_a_branch_names_its_function():
    error = _refused(blocking_answer_in_a_branch)
    assert error.code == "runtime_value"
    assert str(error) == (
        "kernel 'blocking_answer_in_a_branch' cannot be scheduled:\n"
        "  the answer of decide_blocking is waited for as long as it takes, which cannot be "
        "inside one arm of a branch taken while the program runs; take it before or after "
        "the branch"
    )


@pulse.kernel(schedule="asap")
def block_with_an_answer_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))  # wait in a block
    drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def calls_the_block_with_an_answer_wait(a, b):
    block_with_an_answer_wait(a, b)


def test_a_wait_whose_length_is_an_answer_in_a_kernel_with_its_own_schedule_names_its_line():
    error = _refused(calls_the_block_with_an_answer_wait)
    assert error.code == "schedule_block"
    (problem,) = error.problems
    assert (problem.file, problem.line) == (__file__, _line("wait in a block"))
    assert problem.message == (
        "a wait whose length is an answer cannot be inside a kernel called with its own "
        "schedule=, whose length is fixed"
    )
    assert problem.fix == "call the kernel without schedule=, or move the wait out of it"


@pulse.kernel
def calls_the_block_with_an_answer_wait_twice(a, b):
    block_with_an_answer_wait(a, b)
    block_with_an_answer_wait(a, b)


def test_a_kernel_line_refused_more_than_once_is_one_problem():
    error = _refused(calls_the_block_with_an_answer_wait_twice)
    assert error.code == "schedule_block"
    (problem,) = error.problems
    assert (problem.file, problem.line) == (__file__, _line("wait in a block"))


@pulse.kernel(schedule="asap")
def block_with_a_blocking_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide_blocking.submit([m]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))


@pulse.kernel
def calls_the_block_with_a_blocking_answer(a, b):
    block_with_a_blocking_answer(a, b)


def test_an_answer_waited_for_in_a_kernel_with_its_own_schedule_names_its_function():
    error = _refused(calls_the_block_with_a_blocking_answer)
    assert error.code == "schedule_block"
    (problem,) = error.problems
    assert problem.message.startswith("the answer of decide_blocking is waited for as long as")
    assert problem.fix.startswith("return the future from the kernel")


@pulse.kernel
def misuses_a_frame(a, b):
    db = get_drive_line(b)
    drive(db, square(40 * pulse.ns, 0.2))


def test_another_failure_of_the_passes_stays_as_it_is():
    from cudaq_pulse._break_errors import refused_error

    class Builder:
        classical = ()
        break_sites = None

    text = (
        "MLIR pass pipeline failed\n  loc(unknown): some other fault\n"
        "    note: see current operation: %0 = op"
    )
    assert refused_error(text, "k", Builder()) is None
    assert refused_error("pulse scheduling failed\n  loc(unknown): x", "k", Builder()) is None
    text = "a variable wait cannot be inside a pulse.schedule_block"
    assert refused_error(text, "k", Builder()) is None
    assert _lowered(misuses_a_frame) is not None


def test_a_pass_that_cannot_run_fails_a_kernel_with_float_parameters(monkeypatch):
    # What fails before the schedule is no failure of the schedule: a kernel
    # with float parameters, which may be scheduled with its values, must
    # not take it for one.
    from cudaq_pulse import compiler

    monkeypatch.setitem(compiler._PASS_MAP, pulse.Pass.VERIFY, "no-such-pass")
    with pytest.raises(RuntimeError, match="Unknown pass: no-such-pass"):
        _lowered(fixed_and_bound_waits, 100.0)


# ── The same point, refused by the schedule when no pass ran ────────────────


def test_the_schedule_refuses_a_wait_in_a_kernel_with_its_own_schedule_by_its_line():
    with pytest.raises(CompilationError) as info:
        _lowered(calls_the_block_with_an_answer_wait, passes=())
    assert info.value.code == "schedule_block"
    assert str(info.value) == (
        "kernel 'calls_the_block_with_an_answer_wait' cannot be scheduled:\n"
        f"  {__file__}:{_line('wait in a block')}: a wait whose length is an answer cannot be "
        "inside a kernel called with its own schedule=, whose length is fixed; call the kernel "
        "without schedule=, or move the wait out of it"
    )


def test_the_schedule_refuses_an_answer_waited_for_in_a_kernel_with_its_own_schedule():
    with pytest.raises(CompilationError) as info:
        _lowered(calls_the_block_with_a_blocking_answer, passes=())
    assert info.value.code == "schedule_block"
    assert str(info.value) == (
        "kernel 'calls_the_block_with_a_blocking_answer' cannot be scheduled:\n"
        "  the answer of decide_blocking is waited for as long as it takes, which cannot be "
        "inside a kernel called with its own schedule=, whose length is fixed; return the "
        "future from the kernel and take the answer after it returns, or call the kernel "
        "without schedule="
    )


# ── A wait that nothing bounds, under a limit ───────────────────────────────


@pulse.kernel
def unbounded_answer_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)  # unbounded wait
    drive(db, square(40 * pulse.ns, 0.2))


def test_an_unbounded_wait_under_a_longest_program_names_its_line():
    controller = Controller(
        drive_lines=[0, 1], readout_lines=[0, 1], max_program_duration=1 * pulse.ms
    )
    system = ControlSystem(controllers=[controller], links=LINKS)
    with pytest.raises(CompilationError) as info:
        _lowered(unbounded_answer_wait, system=system)
    assert info.value.code == "limit_exceeded"
    assert str(info.value) == (
        "kernel 'unbounded_answer_wait' runs under controllers[0]'s max_program_duration of "
        f"1e+06 ns, but the wait at {__file__}:{_line('unbounded wait')} has no highest length; "
        "bound it with wait(..., bounds=(lowest, highest)), or drop max_program_duration"
    )


def _budgeted_unbounded_wait(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    t = next_wait.submit([m]).result()
    wait(db, t * pulse.ns)  # unbounded wait in a budget
    drive(db, square(40 * pulse.ns, 0.2))


def test_an_unbounded_wait_in_a_duration_budget_names_its_line():
    kernel = pulse.kernel(max_duration_cycles=4000)(_budgeted_unbounded_wait)
    with pytest.raises(TimingError) as info:
        _lowered(kernel)
    (problem,) = info.value.problems
    assert (problem.file, problem.line) == (__file__, _line("unbounded wait in a budget"))
    assert "this wait in it has no highest length" in problem.message


# ── A capability a controller lacks is reported once ────────────────────────


@pulse.kernel
def branches_on_a_blocking_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400 * pulse.ns, 0.05))
    flip = decide_blocking.submit([m]).result()
    sync(db, rb)
    if flip:
        drive(db, square(40 * pulse.ns, 0.2))


def test_an_answer_a_branch_tests_is_reported_once_with_its_declared_name():
    supports = ["play", "readout", "wait", "sync", "call", "branch", "loop"]
    controller = Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=supports)
    system = ControlSystem(controllers=[controller], links=LINKS)
    with pytest.raises(ControllerLimitError) as info:
        _lowered(branches_on_a_blocking_answer, system=system)
    lines = [line for line in str(info.value).splitlines() if "needs 'answer'" in line]
    assert len(lines) == 1
    assert "the answer of decide_blocking at cycle" in lines[0]
