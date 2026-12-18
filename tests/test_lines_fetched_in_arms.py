# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A line first fetched in an arm of an if is that arm's own.

Fetched again after the if, by ``get_drive_line``, ``get_readout_line``,
``get_coupling_line`` or a call that takes the line, the kernel is refused
as it is traced, saying to fetch the line before the if; fetched there, it
compiles. The other arm of the same if may fetch the line again, and a kept
loop fetches its body's lines once, before it."""

from __future__ import annotations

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

from tests.test_kernel_calls import events, lengths, plain  # noqa: F401
from tests.test_qudit_handles_in_kernels import CS

REFUSED = r"first fetched in an arm of an if, which holds it for that arm only; fetch it before"
POLICIES = ("asap", "alap")


@pulse.kernel
def rz_in_an_arm_then_mix(a, b):
    m = call("mz", a, amp=0.1)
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
def rz_in_an_arm_then_drive(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    drive(get_drive_line(b), square(16, 0.1))


@pulse.kernel
def rz_in_a_nested_arm_then_rz(a, b):
    m = call("mz", a, amp=0.1)
    n = call("mz", a, amp=0.1)
    if m:
        if n:
            call("rz", b, phi=0.5)
        call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_two_ifs(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    if m:
        call("rz", b, phi=0.5)


@pulse.kernel
def coupling_line_in_an_arm_then_again(a, b):
    m = readout(get_readout_line(a), square(64, 0.1))
    if m:
        drive(get_coupling_line(a, b), square(16, 0.1))
    drive(get_coupling_line(a, b), square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel",
    [
        rz_in_an_arm_then_mix,
        drive_in_an_arm_then_rz,
        rz_in_an_arm_then_drive,
        rz_in_a_nested_arm_then_rz,
        rz_in_two_ifs,
    ],
)
def test_a_drive_line_fetched_again_after_the_if_is_refused(lengths, kernel, policy):  # noqa: F811
    a, b = lengths.qudits[0], lengths.qudits[1]
    with pytest.raises(CompilationError, match=REFUSED) as refused:
        pulse.compile(kernel, schedule=policy).lower(a, b)
    assert refused.value.code == "unsupported_construct"


@pytest.mark.parametrize("policy", POLICIES)
def test_a_coupling_line_fetched_again_after_the_if_is_refused(policy):
    with pytest.raises(CompilationError, match=REFUSED):
        pulse.compile(coupling_line_in_an_arm_then_again, schedule=policy).lower(*CS.qudits)


@pulse.kernel
def drive_line_before_the_if(a, b):
    get_drive_line(b)
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    call("mix", a, b, n1=24, amp=0.1, n2=32)


@pulse.kernel
def rz_in_both_arms(a, b):
    m = call("mz", a, amp=0.1)
    if m:
        call("rz", b, phi=0.5)
    else:
        call("rz", b, phi=0.5)


@pulse.kernel
def rz_in_an_arm_then_mix_in_a_loop(a, b):
    for _ in range(3):
        m = call("mz", a, amp=0.1)
        if m:
            call("rz", b, phi=0.5)
        call("mix", a, b, n1=24, amp=0.1, n2=32)
    drive(get_drive_line(b), square(16, 0.1))


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "kernel", [drive_line_before_the_if, rz_in_both_arms, rz_in_an_arm_then_mix_in_a_loop]
)
def test_a_line_fetched_once_compiles(lengths, kernel, policy):  # noqa: F811
    """Fetched before the if, in each arm of one if, or in an arm and after
    it inside a kept loop (which fetches the line once, before it, the
    fetches its body made first undone with the body's first trace): the
    program compiles."""
    a, b = lengths.qudits[0], lengths.qudits[1]
    assert events(pulse.compile(kernel, schedule=policy).lower(a, b))
