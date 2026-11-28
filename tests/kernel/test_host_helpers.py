# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Python helper called in a rolled loop: one that is known to change
nothing keeps the loop; any other unrolls it, from the state before it."""

from __future__ import annotations

import math
import random

import numpy as np
import pytest
from cudaq_pulse.kernel._host_state import changes_nothing
from cudaq_pulse.kernel.bytecode_bridge import compile_kernel_bytecode
from cudaq_pulse.ops import drive, get_drive_line, square

from tests._handles import Q

CAL = {"amp": 0.125, "levels": [1, 2, 4]}
SCALE = np.float64(0.5)
COUNT = {"n": 0}
SEEN: list[int] = []
STEP = 0


class _Counter:
    def __init__(self):
        self.n = 0

    def bump(self):
        self.n += 1
        return self.n / 4


COUNTER = _Counter()


def _arithmetic(i):
    return 0.1 + 0.01 * i


def _math_and_numpy(i):
    return float(np.sqrt(0.25 + i)) * math.cos(0.0) * float(np.linalg.norm([0.6, 0.8]))


def _reads_a_dict(i):
    return CAL["amp"] * (2 + i) * float(SCALE)


def _reads_a_list(i):
    return max([level * 0.1 for level in CAL["levels"]]) + i


def _builds_its_own(n):
    total = 0
    made = []
    for j in range(n + 3):
        total += j
        made.append(j)
    made[0] = total
    return sum(made) / 100


def _calls_a_helper(i):
    return _arithmetic(i) + _builds_its_own(i)


def _has_a_default(i, table=(0.1, 0.2)):
    return table[i]


def _counts_in_a_dict(_):
    COUNT["n"] += 1
    return COUNT["n"] / 4


def _appends_to_a_list(_):
    SEEN.append(1)
    return len(SEEN) / 4


def _rebinds_a_global(_):
    global STEP
    STEP += 1
    return STEP / 4


def _calls_a_method(_):
    return COUNTER.bump()


def _calls_one_that_counts(i):
    return _counts_in_a_dict(i)


def _draws(_):
    return random.random()


def _draws_from_numpy(_):
    return float(np.random.rand())


def _changes_its_argument(values):
    values.append(len(values))
    return len(values) / 8


def _reads_its_argument(values):
    return values[0] + len(values) / 8


def _loop_calling(helper, argument=0):
    def loop_test(q0):
        d0 = get_drive_line(q0)
        for _ in range(3):
            drive(d0, square(16, helper(argument)))

    return compile_kernel_bytecode(loop_test, unroll_threshold=0)(Q[0])


def _amplitudes(ir):
    return [op.attrs["amplitude"] for op in ir.ops if op.kind == "pulse.square"]


@pytest.mark.parametrize(
    "helper",
    [
        _arithmetic,
        _math_and_numpy,
        _reads_a_dict,
        _reads_a_list,
        _builds_its_own,
        _calls_a_helper,
        _has_a_default,
    ],
)
def test_a_helper_that_changes_nothing_keeps_the_loop_rolled(helper):
    ir = _loop_calling(helper)
    kinds = [op.kind for op in ir.ops]
    assert kinds.count("pulse.drive") == 1
    assert "scf.for_end" in kinds
    assert _amplitudes(ir) == [helper(0)]


@pytest.mark.parametrize(
    "helper",
    [
        _counts_in_a_dict,
        _appends_to_a_list,
        _rebinds_a_global,
        _calls_a_method,
        _calls_one_that_counts,
    ],
)
def test_a_helper_that_changes_state_unrolls_the_loop_from_the_state_before_it(helper, monkeypatch):
    monkeypatch.setitem(COUNT, "n", 0)
    monkeypatch.setattr(COUNTER, "n", 0)
    monkeypatch.setattr(f"{__name__}.STEP", 0)
    monkeypatch.setattr(f"{__name__}.SEEN", [])
    ir = _loop_calling(helper)
    assert _amplitudes(ir) == [0.25, 0.5, 0.75]
    assert not any(op.kind.startswith("scf.") for op in ir.ops)


@pytest.mark.parametrize("helper", [_draws, _draws_from_numpy])
def test_a_helper_that_draws_a_random_number_unrolls_the_loop(helper):
    ir = _loop_calling(helper)
    assert len(set(_amplitudes(ir))) == 3
    assert not any(op.kind.startswith("scf.") for op in ir.ops)


def test_a_helper_that_changes_a_list_it_is_given_unrolls_the_loop():
    ir = _loop_calling(_changes_its_argument, [])
    assert _amplitudes(ir) == [0.125, 0.25, 0.375]
    assert not any(op.kind.startswith("scf.") for op in ir.ops)


def test_a_helper_that_reads_a_list_it_is_given_keeps_the_loop_rolled():
    ir = _loop_calling(_reads_its_argument, [0.25, 0.5])
    assert _amplitudes(ir) == [0.5]
    assert "scf.for_end" in [op.kind for op in ir.ops]


def _writes_through_out(i):
    made = np.zeros(2)
    np.add(made, i, out=made)
    return float(made[0])


def _reads_a_dunder(i):
    return _arithmetic.__globals__["CAL"]["amp"] + i


def _imports(i):
    import os

    return len(os.sep) + i


def _makes_a_generator(i):
    yield i


@pytest.mark.parametrize(
    ("helper", "args", "known"),
    [
        (_arithmetic, [3], True),
        (_arithmetic, [np.float64(3.0)], True),
        (_arithmetic, [(1, 2.0, "a")], True),
        (_writes_through_out, [1], True),
        (_reads_its_argument, [[1, 2]], True),
        (_reads_its_argument, [{"k": [1, 2]}], True),
        (_changes_its_argument, [[1, 2]], False),
        (_builds_its_own, [[1, 2]], False),
        (_arithmetic, [np.zeros(2)], False),
        (_arithmetic, [iter([1])], False),
        (_arithmetic, [COUNTER], False),
        (_reads_a_dunder, [1], False),
        (_imports, [1], False),
        (_makes_a_generator, [1], False),
        (_calls_a_method, [1], False),
        (_draws, [1], False),
    ],
)
def test_what_is_known_to_change_nothing(helper, args, known):
    assert changes_nothing(helper, args, None) is known


def test_a_helper_with_attributes_of_its_own_is_not_known_to_change_nothing():
    def remembers(i):
        return i

    assert changes_nothing(remembers, [1], None)
    remembers.cache = {}
    assert not changes_nothing(remembers, [1], None)


def test_a_helper_that_assigns_to_a_name_of_its_closure_is_not_known_to_change_nothing():
    calls = 0

    def counts(i):
        nonlocal calls
        calls += 1
        return calls + i

    assert not changes_nothing(counts, [1], None)
