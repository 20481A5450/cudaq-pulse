# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""All-pairs selection of a test's parameter combinations.

A test whose parameters form a full product of three or more factors runs
only the combinations that ``cover_pairs`` picks: every pair of values that
two factors take together somewhere in the product is in at least one
picked combination. Every value of every factor is therefore kept, the
first and the last of an ordered factor included, and a combination keeps
the id pytest gives it in the full product.

Two ways to ask for it:

* ``@pytest.mark.pairwise`` above stacked ``@pytest.mark.parametrize``
  decorators. Each decorator is one factor. ``together=("a", "b")`` makes
  the decorators of ``a`` and ``b`` one factor, so each combination of the
  two meets every value of the others: for a pair of parameters the code
  under test is known to read together. ``keep=["id", ...]`` runs the
  combinations of those ids beside the all-pairs ones: a case the level
  table names, or one that alone catches a fault the pairs miss.
* ``select(cases, key, keep)`` for a list of cases built as a product:
  *key* gives the factors of a case.

``pytest --full-products`` runs every combination, as before the cut.

Only the standard library is imported here and nothing of the package: the
selection is deterministic and the same on every Python version.
"""

from __future__ import annotations

import sys
from collections.abc import Callable, Hashable, Iterable, Sequence
from typing import Any

import pytest

#: Set by ``--full-products``: every combination runs.
FULL = False

OPTION = "--full-products"


def cover_pairs(rows: Sequence[Sequence[Hashable]], seeds: Iterable[int] = ()) -> list[int]:
    """The indices, in order, of rows that hold every pair of values found
    together in *rows*.

    Each row gives one value for each factor; the rows are the combinations
    that exist (a constrained product leaves some out, and a pair it never
    makes is not asked for). *seeds* are taken first. Greedy: the next row
    is the one that adds the most pairs not yet held, the earliest on a
    tie, so the same rows give the same answer everywhere.
    """
    width = len(rows[0]) if rows else 0
    if any(len(row) != width for row in rows):
        raise ValueError("every row needs a value for each factor")
    if width < 2:
        # One factor has no pairs: each of its values is a case of its own.
        return list(range(len(rows)))
    ids: dict[tuple[int, Hashable, int, Hashable], int] = {}
    pairs_of: list[list[int]] = []
    for row in rows:
        pairs = []
        for i in range(width):
            for j in range(i + 1, width):
                pairs.append(ids.setdefault((i, row[i], j, row[j]), len(ids)))
        pairs_of.append(pairs)
    open_pairs = [True] * len(ids)
    gain = [len(set(pairs)) for pairs in pairs_of]
    rows_of: list[list[int]] = [[] for _ in ids]
    for index, pairs in enumerate(pairs_of):
        for pair in set(pairs):
            rows_of[pair].append(index)
    chosen: set[int] = set()

    def take(index: int) -> None:
        chosen.add(index)
        for pair in set(pairs_of[index]):
            if open_pairs[pair]:
                open_pairs[pair] = False
                for other in rows_of[pair]:
                    gain[other] -= 1

    for index in seeds:
        if index not in chosen:
            take(index)
    left = sum(open_pairs)
    while left:
        best = max(range(len(rows)), key=lambda index: (gain[index], -index))
        left -= gain[best]
        take(best)
    return sorted(chosen)


def select[T](
    cases: Sequence[T], key: Callable[[T], Sequence[Hashable]], keep: Iterable[T] = ()
) -> list[T]:
    """The cases, in order, whose factors (``key(case)``) hold every pair
    of values found together among *cases*, and the cases in *keep*; all
    of them under ``--full-products``."""
    if FULL:
        return list(cases)
    picked = set(cover_pairs([tuple(key(case)) for case in cases]))
    kept = set(keep)
    return [case for index, case in enumerate(cases) if index in picked or case in kept]


def _factors(item: pytest.Item, together: Sequence[Sequence[str]]) -> list[tuple[str, ...]]:
    """The factors of *item*: the argnames of each of its parametrize
    decorators, the decorators named together joined into one."""
    groups = []
    for mark in item.iter_markers("parametrize"):
        names = mark.args[0] if mark.args else mark.kwargs["argnames"]
        if isinstance(names, str):
            names = [name.strip() for name in names.split(",") if name.strip()]
        groups.append(tuple(names))
    for joined in together:
        merged = tuple(name for group in groups if set(group) & set(joined) for name in group)
        if set(joined) - set(merged):
            raise pytest.UsageError(f"{item.nodeid}: pairwise(together=...) names {joined}")
        groups = [group for group in groups if not set(group) & set(joined)] + [merged]
    return groups


def _pairwise(items: list[pytest.Item]) -> list[pytest.Item]:
    """*items* without the combinations of marked tests that all-pairs
    leaves out."""
    tests: dict[tuple[str, str], list[int]] = {}
    for index, item in enumerate(items):
        if item.get_closest_marker("pairwise") is not None and hasattr(item, "callspec"):
            key = (item.parent.nodeid if item.parent else "", item.originalname)
            tests.setdefault(key, []).append(index)
    dropped: set[int] = set()
    for indices in tests.values():
        first = items[indices[0]]
        mark = first.get_closest_marker("pairwise")
        together = mark.kwargs.get("together", ())
        if together and isinstance(together[0], str):
            together = [together]
        keep = set(mark.kwargs.get("keep", ()))
        factors = _factors(first, together)
        if len(factors) < 3:
            raise pytest.UsageError(
                f"{first.nodeid}: pairwise needs three factors or more; "
                f"with {len(factors)} it would run every combination anyway"
            )
        # A value is told by its identity: the parametrize decorator hands
        # each case the same object for the same entry.
        rows = [
            tuple(
                tuple(id(items[index].callspec.params[name]) for name in group) for group in factors
            )
            for index in indices
        ]
        seeds = [n for n, index in enumerate(indices) if items[index].callspec.id in keep]
        if len(seeds) != len(keep):
            found = {items[indices[n]].callspec.id for n in seeds}
            raise pytest.UsageError(
                f"{first.nodeid}: pairwise(keep=...) names no case {sorted(keep - found)}"
            )
        picked = set(cover_pairs(rows)) | set(seeds)
        dropped |= {index for n, index in enumerate(indices) if n not in picked}
    return [item for index, item in enumerate(items) if index not in dropped]


def add_options(parser: pytest.Parser) -> None:
    parser.addoption(
        OPTION,
        action="store_true",
        help="run every combination of the tests whose parameters are cut to all pairs "
        "(tests/_pairwise.py)",
    )


def register(config: pytest.Config) -> None:
    """Read ``--full-products`` and register the hook below."""
    global FULL
    FULL = bool(config.getoption(OPTION))
    config.pluginmanager.register(sys.modules[__name__], "tests-pairwise")


# Before every other hook of the collection (the test levels, -m, -k), so
# what they see and count is the cut.
@pytest.hookimpl(wrapper=True)
def pytest_collection_modifyitems(config: pytest.Config, items: list[Any]) -> Any:
    if not FULL:
        kept = _pairwise(items)
        if len(kept) < len(items):
            left = set(map(id, kept))
            config.hook.pytest_deselected(items=[item for item in items if id(item) not in left])
            items[:] = kept
    return (yield)
