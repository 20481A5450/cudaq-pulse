# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kernel names a qudit by a handle it reads from a global or a closure,
and reads a dict keyed by qudit handles with one of its own qudits."""

from __future__ import annotations

import re

import cudaq_pulse as pulse
import pytest

from tests._handles import Q, ladder_target

OTHER = Q[2]
NEXT = {Q[0]: Q[2], Q[1]: Q[2]}
LEVELS = {Q[0]: 3}
ELSEWHERE = ladder_target(4).qudits[1]


def _program(kernel, *args):
    """The kernel's module, its name left out."""
    text = pulse.compile(kernel).lower(*args).mlir()
    return re.sub(r"^module @\w+", "module", text, count=1)


@pulse.kernel
def given(q, o):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(o), square(80, 0.2))


@pulse.kernel
def from_a_global(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(OTHER), square(80, 0.2))


@pulse.kernel
def from_a_dict(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(NEXT[q]), square(80, 0.2))


@pytest.mark.level0
def test_a_handle_read_from_a_global_is_that_qudit():
    assert _program(from_a_global, Q[0]) == _program(given, Q[0], Q[2])


def test_a_handle_read_from_a_closure_is_that_qudit():
    other = Q[2]

    @pulse.kernel
    def from_a_closure(q):
        drive(get_drive_line(q), square(40, 0.1))
        drive(get_drive_line(other), square(80, 0.2))

    assert _program(from_a_closure, Q[0]) == _program(given, Q[0], Q[2])


@pytest.mark.level0
def test_a_dict_keyed_by_handles_is_read_with_the_kernels_qudit():
    assert _program(from_a_dict, Q[0]) == _program(given, Q[0], Q[2])
    assert _program(from_a_dict, Q[1]) == _program(given, Q[1], Q[2])


@pulse.kernel
def own_qudit(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(Q[0]), square(80, 0.2))


@pulse.kernel
def one_line(q):
    line = get_drive_line(q)
    drive(line, square(40, 0.1))
    drive(line, square(80, 0.2))


def test_a_handle_of_the_kernels_own_qudit_gives_its_line():
    assert _program(own_qudit, Q[0]) == _program(one_line, Q[0])


@pulse.kernel
def pulse_on(q):
    drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def calls_with_a_handle(q):
    pulse_on(q)
    pulse_on(OTHER)


@pulse.kernel
def calls_with_both(q, o):
    pulse_on(q)
    pulse_on(o)


def test_a_handle_passed_to_a_called_kernel_is_that_qudit():
    assert _program(calls_with_a_handle, Q[0]) == _program(calls_with_both, Q[0], Q[2])


@pulse.kernel
def global_in_a_loop(q, n: int):
    for _ in range(n):
        drive(get_drive_line(OTHER), square(40, 0.1))
        drive(get_drive_line(q), square(40, 0.1))


@pulse.kernel
def given_in_a_loop(q, o, n: int):
    for _ in range(n):
        drive(get_drive_line(o), square(40, 0.1))
        drive(get_drive_line(q), square(40, 0.1))


@pytest.mark.parametrize("unroll", [0, 64])
def test_a_handle_in_a_loop_is_that_qudit_in_every_round(unroll):
    def program(kernel, *args):
        text = pulse.compile(kernel, unroll_threshold=unroll).lower(*args).mlir()
        return re.sub(r"^module @\w+", "module", text, count=1)

    assert program(global_in_a_loop, Q[0], 8) == program(given_in_a_loop, Q[0], Q[2], 8)


@pulse.kernel
def reads_out_a_global(q):
    readout(get_readout_line(OTHER), square(40, 0.1))


@pulse.kernel
def reads_out_given(q, o):
    readout(get_readout_line(o), square(40, 0.1))


def test_a_handle_gives_its_readout_line_too():
    assert _program(reads_out_a_global, Q[0]) == _program(reads_out_given, Q[0], Q[2])


# -- What stays refused ---------------------------------------------------------


@pulse.kernel
def from_another_system(q):
    drive(get_drive_line(ELSEWHERE), square(40, 0.1))


def test_a_handle_of_another_quantum_system_is_refused():
    with pytest.raises(pulse.CompilationError, match=r"qudit 1 of ladder:4, and the kernel"):
        pulse.compile(from_another_system).lower(Q[0])


@pulse.kernel
def bound_with_a_global(q: pulse.Qudit):
    drive(get_drive_line(OTHER), square(40, 0.1))


@pulse.kernel
def bound_with_a_dict(q: pulse.Qudit):
    drive(get_drive_line(NEXT[q]), square(40, 0.1))


@pytest.mark.parametrize("kernel", [bound_with_a_global, bound_with_a_dict])
def test_a_kernel_that_binds_its_qudits_at_each_call_names_them_by_parameters(kernel):
    with pytest.raises(pulse.CompilationError, match="binds its qudits at each call"):
        pulse.compile(kernel).lower(Q[0])


def test_a_dict_without_the_qudits_key_is_refused():
    with pytest.raises(pulse.CompilationError, match=r"read with qudit 2 of ladder:\d+ has no key"):
        pulse.compile(from_a_dict).lower(Q[2])


@pulse.kernel
def a_number_as_a_qudit(q):
    drive(get_drive_line(LEVELS[q]), square(40, 0.1))


def test_a_value_that_is_not_a_qudit_is_refused_as_before():
    with pytest.raises(pulse.CompilationError, match=r"argument 1 must be a qudit, got int 3"):
        pulse.compile(a_number_as_a_qudit).lower(Q[0])


@pulse.kernel
def a_list_read_with_a_qudit(q):
    drive(get_drive_line([OTHER][q]), square(40, 0.1))


def test_only_a_dict_is_read_with_a_qudit():
    with pytest.raises(pulse.CompilationError, match=r"list\[qudit\]: a qudit is not an index"):
        pulse.compile(a_list_read_with_a_qudit).lower(Q[0])
