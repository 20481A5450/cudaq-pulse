# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A subclass of ClassicalFunction in a kernel: one that keeps the parent's
submit() sends a request as its parent does; one whose submit() is
overridden is refused, and ClassicalFunction.submit(function, ...) sends
the request for it."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import ClassicalFunction
from cudaq_pulse.kernel.ir_builder import CompilationError

from tests._handles import Q


def _fix(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


_TIMED = {"latency_mode": "timeout", "timeout_ns": 250}


class Mine(ClassicalFunction):
    pass


class Grandchild(Mine):
    pass


class OwnSubmit(ClassicalFunction):
    def submit(self, *args, **kwargs):
        return super().submit(*args, **kwargs)


class ParentsSubmit(OwnSubmit):
    pass


class _Mixin:
    def submit(self, *args, **kwargs):
        return "mixin"


class MixinSubmit(_Mixin, ClassicalFunction):
    pass


def _function(cls, **options):
    return cls(_fix, name="fix", max_latency_ns=400, **options)


def _mlir(function, timed=False):
    if timed:

        @pulse.kernel
        def k(q):
            d = get_drive_line(q)
            r = get_readout_line(q)
            m = readout(r, square(200, 0.05))
            ok, fix = function.submit([m]).result()
            if ok:
                if fix[0]:
                    drive(d, square(40, 0.1))

    else:

        @pulse.kernel
        def k(q):
            d = get_drive_line(q)
            r = get_readout_line(q)
            m = readout(r, square(200, 0.05))
            fix = function.submit([m]).result()
            if fix[0]:
                drive(d, square(40, 0.1))

    return pulse.compile(k).lower(Q[0]).mlir()


@pytest.mark.parametrize("cls", [Mine, Grandchild])
@pytest.mark.parametrize("options", [{}, _TIMED], ids=["plain", "timed"])
def test_a_subclass_that_keeps_submit_sends_a_request_as_its_parent_does(cls, options):
    timed = bool(options)
    text = _mlir(_function(cls, **options), timed)
    assert "classical" in text
    assert text == _mlir(_function(ClassicalFunction, **options), timed)


@pytest.mark.parametrize("cls", [OwnSubmit, ParentsSubmit, MixinSubmit])
def test_a_subclass_whose_submit_is_overridden_is_refused_in_a_kernel(cls):
    with pytest.raises(CompilationError, match=f"{cls.__name__} overrides submit()") as raised:
        _mlir(_function(cls))
    assert "ClassicalFunction.submit(fix, ...)" in str(raised.value)


@pytest.mark.parametrize("cls", [ClassicalFunction, Mine, OwnSubmit, MixinSubmit])
def test_classical_function_submit_sends_the_request_for_any_class(cls):
    function = _function(cls)

    @pulse.kernel
    def k(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        m = readout(r, square(200, 0.05))
        fix = ClassicalFunction.submit(function, [m]).result()
        if fix[0]:
            drive(d, square(40, 0.1))

    assert pulse.compile(k).lower(Q[0]).mlir() == _mlir(_function(ClassicalFunction))


@pytest.mark.parametrize("cls", [ClassicalFunction, Mine, OwnSubmit])
def test_calling_a_classical_function_directly_in_a_kernel_is_refused(cls):
    function = _function(cls)

    @pulse.kernel
    def k(q):
        r = get_readout_line(q)
        m = readout(r, square(200, 0.05))
        function([m])

    with pytest.raises(CompilationError, match=r"call fix\.submit\(\.\.\.\)"):
        pulse.compile(k).lower(Q[0])


def test_outside_a_kernel_a_subclass_answers_as_before():
    assert _function(Mine).submit([1]).result() == [1]
    assert _function(Mine, **_TIMED).submit([1]).result() == (True, [1])
    assert _function(OwnSubmit).submit([1]).result() == [1]
    assert _function(MixinSubmit).submit([1]) == "mixin"
    assert type(_function(Mine, **_TIMED)) is Mine
