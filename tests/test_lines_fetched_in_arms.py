# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A line first fetched in an arm of an if is fetched before the if.

Fetched first in an arm, by ``get_drive_line``, ``get_readout_line``,
``get_coupling_line`` or a call that takes the line, the line is fetched
before the if, which is traced again (kernel/_arm_lines.py): the program is
the one whose kernel fetches the line before the if itself. A qudit made
inside the if has no line before it: its line fetched again after the if is
refused, saying to fetch the line before the if."""

from __future__ import annotations

import importlib
import re
from types import SimpleNamespace

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import CompilationError
from cudaq_pulse.ops import (
    call,
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
)

from tests._coupling_definition_cases import Definition, control_system_of, system_of
from tests.test_kernel_calls import events, lengths, plain  # noqa: F401
from tests.test_qudit_handles_in_kernels import CS

REFUSED = (
    r"the line was first fetched in an arm of an if, which holds it for that arm only; "
    r"fetch it before the if"
)
POLICIES = ("asap", "alap")


def program(kernel, *args, **options):
    """The kernel's module as text, its name left out."""
    text = pulse.compile(kernel, **options).lower(*args).mlir()
    return re.sub(r"^module @\w+", "module", text, count=1)


@pulse.kernel
def rz_in_an_arm_then_mix(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    call("mix", a, b, n1=24, amp=0.1, n2=32)


@pulse.kernel
def rz_in_an_arm_then_mix_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    call("mix", a, b, n1=24, amp=0.1, n2=32)


@pulse.kernel
def drive_in_an_arm_then_rz(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        drive(get_drive_line(b), square(16, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def drive_in_an_arm_then_rz_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    d = get_drive_line(b)
    if m:
        drive(d, square(16, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_both_arms_then_drive(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    else:
        drive(get_drive_line(b), square(16, 0.1))
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_both_arms_then_drive_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    d = get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    else:
        drive(d, square(16, 0.1))
    drive(d, square(16, 0.1))


@pulse.kernel
def rz_in_a_nested_arm_then_rz(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    if m:
        if n:
            call("rz", b, phi=0.5)
        call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_a_nested_arm_then_rz_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        if n:
            call("rz", b, phi=0.5)
        call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)


@pulse.kernel
def readout_line_in_an_elif_chain_then_again(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    elif n:
        readout(get_readout_line(b), square(64, 0.1))
    readout(get_readout_line(b), square(64, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def readout_line_in_an_elif_chain_then_again_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    get_drive_line(b)
    get_readout_line(b)
    if m:
        call("rz", b, phi=0.5)
    elif n:
        readout(get_readout_line(b), square(64, 0.1))
    readout(get_readout_line(b), square(64, 0.1))
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_two_ifs(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    if m:
        call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_two_ifs_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        call("rz", b, phi=0.5)
    if m:
        call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_an_arm_then_mix_in_a_loop(a, b):
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        if m:
            call("rz", b, phi=0.5)
        call("mix", a, b, n1=24, amp=0.1, n2=32)
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_an_arm_then_mix_in_a_loop_fetched_before(a, b):
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        get_drive_line(b)
        if m:
            call("rz", b, phi=0.5)
        call("mix", a, b, n1=24, amp=0.1, n2=32)
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_an_arm_in_a_loop_of_lists(a, b):
    outcomes = []
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        outcomes.append(m)
        if m:
            call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)
    return outcomes


@pulse.kernel
def rz_in_an_arm_in_a_loop_of_lists_fetched_before(a, b):
    outcomes = []
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        outcomes.append(m)
        get_drive_line(b)
        if m:
            call("rz", b, phi=0.5)
    call("rz", b, phi=0.5)
    return outcomes


@pulse.kernel
def rz_under_a_loop_and_an_if_in_an_arm(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        for _ in range(2):
            n = call("mz", a, amp=0.1)
            if n:
                call("rz", b, phi=0.5)
            else:
                drive(get_drive_line(a), square(16, 0.1))
            call("rz", a, phi=0.25)
    call("rz", b, phi=0.5)


@pulse.kernel
def rz_under_a_loop_and_an_if_in_an_arm_fetched_before(a, b):
    m = call("mz", a, amp=0.1)
    get_drive_line(b)
    if m:
        for _ in range(2):
            n = call("mz", a, amp=0.1)
            if n:
                call("rz", b, phi=0.5)
            else:
                drive(get_drive_line(a), square(16, 0.1))
            call("rz", a, phi=0.25)
    call("rz", b, phi=0.5)


PAIRS = [
    (rz_in_an_arm_then_mix, rz_in_an_arm_then_mix_fetched_before),
    (drive_in_an_arm_then_rz, drive_in_an_arm_then_rz_fetched_before),
    (rz_in_both_arms_then_drive, rz_in_both_arms_then_drive_fetched_before),
    (rz_in_a_nested_arm_then_rz, rz_in_a_nested_arm_then_rz_fetched_before),
    (
        readout_line_in_an_elif_chain_then_again,
        readout_line_in_an_elif_chain_then_again_fetched_before,
    ),
    (rz_in_two_ifs, rz_in_two_ifs_fetched_before),
    (rz_in_an_arm_then_mix_in_a_loop, rz_in_an_arm_then_mix_in_a_loop_fetched_before),
    (rz_in_an_arm_in_a_loop_of_lists, rz_in_an_arm_in_a_loop_of_lists_fetched_before),
    (rz_under_a_loop_and_an_if_in_an_arm, rz_under_a_loop_and_an_if_in_an_arm_fetched_before),
]


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(("kernel", "fetched_before"), PAIRS, ids=[k.__name__ for k, _ in PAIRS])
def test_a_line_first_fetched_in_an_arm_is_fetched_before_the_if(
    lengths,  # noqa: F811
    kernel,
    fetched_before,
    policy,
):
    """By a call or get_drive_line / get_readout_line, in one arm, both
    arms, a nested if, an elif chain, two ifs, or an if in a loop: the
    program is the one that fetches the line before the if, and it is
    scheduled."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    assert program(kernel, a, b, schedule=policy) == program(fetched_before, a, b, schedule=policy)
    assert events(pulse.compile(kernel, schedule=policy).lower(a, b))


@pytest.mark.parametrize(("kernel", "fetched_before"), PAIRS, ids=[k.__name__ for k, _ in PAIRS])
def test_an_if_traced_again_leaves_nothing_of_its_first_trace(
    lengths,  # noqa: F811
    kernel,
    fetched_before,
):
    """The first trace of the if, under nested ifs and loops, is undone
    whole: the builder counts the ops of the kernel that fetches the line
    before the if, and the trace holds its acquisitions."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    traced = [pulse.compile(k).lower(a, b) for k in (kernel, fetched_before)]
    assert traced[0].metrics.op_count == traced[1].metrics.op_count


@pytest.mark.parametrize(
    "fetched_before", [k for _, k in PAIRS], ids=[k.__name__ for _, k in PAIRS]
)
def test_a_kernel_whose_arms_fetch_no_line_first_traces_each_if_once(
    lengths,  # noqa: F811
    fetched_before,
    monkeypatch,
):
    """Ifs, nested and in loops, whose arms take lines fetched before them:
    nothing is noted with them and no if is traced again."""
    arm_lines = importlib.import_module("cudaq_pulse.kernel._arm_lines")

    def traced_again(*args):
        raise AssertionError("an if was traced again")

    monkeypatch.setattr(arm_lines, "fetch_before", traced_again)
    a, b = lengths.qudits[0], lengths.qudits[1]
    assert events(pulse.compile(fetched_before).lower(a, b))


@pulse.kernel
def coupling_line_in_an_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def coupling_line_fetched_before_the_if(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    c = get_coupling_line(a, b)
    if m:
        drive(c, square(16, 0.1))
    drive(c, square(16, 0.1))


@pulse.kernel
def coupling_line_in_a_loop_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        for _ in range(2):
            drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pulse.kernel
def coupling_line_before_a_loop_in_an_arm(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    c = get_coupling_line(a, b)
    if m:
        for _ in range(2):
            drive(c, square(16, 0.1))
    drive(c, square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    ("kernel", "fetched_before"),
    [
        (coupling_line_in_an_arm_then_again, coupling_line_fetched_before_the_if),
        (coupling_line_in_a_loop_in_an_arm, coupling_line_before_a_loop_in_an_arm),
    ],
)
def test_a_coupling_line_first_fetched_in_an_arm_is_fetched_before_the_if(
    kernel, fetched_before, policy
):
    assert program(kernel, *CS.qudits, schedule=policy) == program(
        fetched_before, *CS.qudits, schedule=policy
    )


# A definition that fetches the coupling line of its two qudits and drives
# it at baseband (tests/_coupling_definition_cases.py).
CZ = Definition("cz", 2, [False, False], [(0, 1)], [(("c", 0), "bb", 0, 16, 0)], 1)
COUPLED = system_of(
    control_system_of(
        {"coupling": [((0, 1), 0.0, None)], "ddel": [0.0, 0.0, 0.0], "two": False, "limit": None}
    ),
    {"cz": CZ.text()},
)


@pulse.kernel
def cz_in_an_arm_then_cz(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        call("cz", a, b, p0=0.1)
    call("cz", a, b, p0=0.1)


@pulse.kernel
def cz_in_an_arm_then_cz_fetched_before(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    get_coupling_line(a, b)
    if m:
        call("cz", a, b, p0=0.1)
    call("cz", a, b, p0=0.1)


@pytest.mark.parametrize("policy", POLICIES)
def test_a_definition_that_takes_a_coupling_line_in_an_arm_takes_it_from_before_the_if(policy):
    a, b = COUPLED.qudits[0], COUPLED.qudits[1]
    assert program(cz_in_an_arm_then_cz, a, b, schedule=policy) == program(
        cz_in_an_arm_then_cz_fetched_before, a, b, schedule=policy
    )
    assert events(pulse.compile(cz_in_an_arm_then_cz, schedule=policy).lower(a, b))


def test_a_line_of_a_qudit_made_in_the_arm_fetched_again_after_the_if_is_refused():
    """A qudit made inside the if has no line before it: its line is not
    fetched before the if, and fetched again after the if it is refused. A
    kernel's qudits (its arguments, handles it reads, a named line's) are
    values made before any if, so the trace is stood in for here."""
    first_fetch = importlib.import_module("cudaq_pulse.kernel._arm_lines").first_fetch
    # The outermost if tests the value 5: a qudit made after it is made in the if.
    arm = {"cached": 0, "if": (SimpleNamespace(vid=5),), "mark": object()}
    builder = SimpleNamespace(_regions=[arm], _arm_lines={})
    emitter = SimpleNamespace(b=builder, _lines=SimpleNamespace(log=[]))
    made, before = SimpleNamespace(vid=7), SimpleNamespace(vid=3)
    for qudit in (made, before):
        emitter._lines.log.append(("get_drive_line", qudit))
        first_fetch(emitter, (qudit.vid, "get_drive_line"), "get_drive_line")
    # The qudit from before the if is noted to be fetched before it.
    mark, tested, logged, fetches = builder._arm_lines[None]
    assert (mark, tested, logged) == (arm["mark"], arm["if"][0], 0)
    assert fetches == {(3, "get_drive_line"): ("get_drive_line", [before])}
    builder._regions = []
    emitter._lines.log.append(("get_drive_line", made))
    with pytest.raises(CompilationError, match=REFUSED) as refused:
        first_fetch(emitter, (7, "get_drive_line"), "get_drive_line")
    assert refused.value.code == "unsupported_construct"
