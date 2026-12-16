# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The all-pairs selection that cuts the tests marked ``pairwise``
(tests/_pairwise.py)."""

from __future__ import annotations

import itertools

import pytest

from tests._pairwise import cover_pairs, select


def _pairs(rows):
    width = len(rows[0])
    return {
        (i, row[i], j, row[j]) for row in rows for i, j in itertools.combinations(range(width), 2)
    }


@pytest.mark.parametrize("sizes", [(2, 2, 2), (3, 3, 3), (2, 6, 3, 8), (5, 3, 25, 2, 3, 2)])
def test_the_picked_rows_hold_every_pair_and_every_value(sizes):
    rows = list(itertools.product(*(range(n) for n in sizes)))
    picked = [rows[index] for index in cover_pairs(rows)]
    assert _pairs(picked) == _pairs(rows)
    for factor, size in enumerate(sizes):
        assert {row[factor] for row in picked} == set(range(size))
    assert len(picked) < len(rows)


def test_the_same_rows_give_the_same_picks_in_order():
    rows = list(itertools.product("abc", "xyz", (1, 2, 3)))
    assert cover_pairs(rows) == cover_pairs(list(rows))
    assert cover_pairs(rows) == sorted(cover_pairs(rows))
    assert len(cover_pairs(rows)) == 10


def test_a_pair_no_row_makes_is_not_asked_for():
    rows = [row for row in itertools.product((0, 1), (0, 1), (0, 1, 2)) if not (row[0] and row[2])]
    picked = [rows[index] for index in cover_pairs(rows)]
    assert _pairs(picked) == _pairs(rows)


def test_seeds_are_kept():
    rows = list(itertools.product((0, 1), (0, 1), (0, 1)))
    assert {5, 6} <= set(cover_pairs(rows, seeds=[6, 5]))


def test_one_factor_keeps_every_value():
    assert cover_pairs([(0,), (1,), (2,)]) == [0, 1, 2]


def test_select_keeps_the_cases_and_their_order():
    cases = [f"{a}{b}{c}" for a, b, c in itertools.product("ab", "xyz", "01")]
    kept = select(cases, tuple)
    assert kept == [case for case in cases if case in kept]
    assert _pairs([tuple(case) for case in kept]) == _pairs([tuple(case) for case in cases])
