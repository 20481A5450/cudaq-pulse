# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A qudit's dressed levels above the first are worked out among the qudits
within a few couplings of it. Each is found from that qudit's own couplings
(quantum_systems.base._neighbours), and equals, to the bit, what a scan of
every coupling of the system for each qudit gives: on random systems of 1 to
60 qudits, after replace(), after pickling, and from several threads."""

from __future__ import annotations

import pickle
import random
import threading
from itertools import count

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit, TransmonModel
from cudaq_pulse.quantum_systems.base import (
    _HOPS,
    _exchange_pairs,
    _level,
    dressed_level_energy,
    layout_anharmonicities,
)

# Descriptions compare by value: a name of its own keeps each system from
# finding levels another test worked out.
_names = count()


def _scanned_group(description, qudit: int) -> list[int]:
    """The qudits within _HOPS couplings of *qudit*, every coupling of the
    system read at each step."""
    pairs = _exchange_pairs(description)
    group, edge = {qudit}, {qudit}
    for _ in range(_HOPS):
        reached = set()
        for (a, b), _ in pairs:
            if a in edge and b not in group:
                reached.add(b)
            elif b in edge and a not in group:
                reached.add(a)
        group |= reached
        edge = reached
    return sorted(group)


def _scanned_level(description, qudit: int, level: int) -> float:
    """The dressed level *level* (from 2) of *qudit*, its group and the
    couplings within it found by reading every coupling of the system."""
    pairs = _exchange_pairs(description)
    group = _scanned_group(description, qudit)
    model = description.model
    energies = {
        q: model.energies_hz(
            description.qudits[q],
            level + 1 if q == qudit else min(level, model.levels_of(q) - 1) + 1,
        )
        for q in group
    }
    within = [(q, s) for q, s in pairs if set(q) <= set(group)]
    return _level(energies, within, qudit, level)[0]


def _random_system(rng: random.Random):
    n = rng.randint(1, 60)
    shape = rng.choice(["none", "chain", "ring", "star", "groups", "random"])
    edges: list[tuple[int, int]] = []
    if n > 1:
        if shape == "chain":
            edges = [(i, i + 1) for i in range(n - 1)]
        elif shape == "ring":
            edges = [(i, (i + 1) % n) for i in range(n)] if n > 2 else [(0, 1)]
        elif shape == "star":
            center = rng.randrange(n)
            edges = [(center, i) for i in range(n) if i != center]
        elif shape == "groups":
            order = list(range(n))
            rng.shuffle(order)
            start = 0
            while start < n:
                block = order[start : start + rng.randint(1, 5)]
                edges += list(zip(block, block[1:], strict=False))
                start += len(block)
        elif shape == "random":
            edges = [(a, b) for a in range(n) for b in range(a + 1, n) if rng.random() < 2.0 / n]
    # Listed in any order, either qudit first; some of unknown or no strength.
    rng.shuffle(edges)
    edges = [(b, a) if rng.random() < 0.5 else (a, b) for a, b in edges]
    strengths = [rng.choice([3e6, 30e6, rng.uniform(1e5, 2e7), 0.0, None]) for _ in edges]
    qudits = {
        q: PhysicalQudit(
            q, rng.uniform(4.5e9, 5.5e9), 30.0, 20.0, anharmonicity_hz=rng.choice([-330e6, -200e6])
        )
        for q in range(n)
    }
    levels = {q: rng.choice([3, 4]) for q in range(n) if rng.random() < 0.2}
    return pulse.quantum_system(
        name=f"groups-{next(_names)}",
        qudits=qudits,
        couplings=[Coupling(e, s) for e, s in zip(edges, strengths, strict=True)],
        model=TransmonModel(levels=levels or None),
    )


def _check_levels(qs, rng: random.Random) -> int:
    description = qs._description
    asked = [(q, 2) for q in description.qudits]
    if len(description.qudits) <= 12:
        asked += [(q, 3) for q in description.qudits]
    rng.shuffle(asked)
    for q, level in asked:
        if not _exchange_pairs(description):
            # Nothing dresses: the bare level, no group worked out.
            continue
        assert dressed_level_energy(description, q, level) == _scanned_level(
            description, q, level
        ), (q, level)
    return len(asked)


def _check_seeds(seeds) -> None:
    for seed in seeds:
        rng = random.Random(seed)
        qs = _random_system(rng)
        _check_levels(qs, rng)
        # A variant without some of the couplings: its own groups.
        couplings = list(qs._description.couplings)
        if couplings:
            rng.shuffle(couplings)
            variant = qs.replace(couplings=couplings[: len(couplings) // 2])
            _check_levels(variant, rng)


def test_levels_match_a_scan_of_every_coupling():
    _check_seeds(range(12))


@pytest.mark.level2
def test_levels_match_a_scan_of_every_coupling_on_many_systems():
    _check_seeds(range(12, 400))


@pytest.mark.level0
def test_a_variant_without_a_coupling_is_not_dressed_by_it():
    # Asked on the whole chain first, then on a variant that drops the
    # coupling of qudits 1 and 2: qudit 0's group ends at qudit 1.
    qudits = {
        i: PhysicalQudit(i, 5.0e9 + 80e6 * i, 30.0, 20.0, anharmonicity_hz=-200e6) for i in range(4)
    }
    chain = pulse.quantum_system(
        name=f"chain-{next(_names)}",
        qudits=qudits,
        couplings=[Coupling((0, 1), 30e6), Coupling((1, 2), 30e6), Coupling((2, 3), 30e6)],
    )
    whole = dressed_level_energy(chain._description, 0, 2)
    cut = chain.replace(couplings=[Coupling((0, 1), 30e6), Coupling((2, 3), 30e6)])
    alone = dressed_level_energy(cut._description, 0, 2)
    assert alone == _scanned_level(cut._description, 0, 2)
    assert alone != whole
    # And the whole chain again, as before.
    assert dressed_level_energy(chain._description, 0, 2) == whole


def test_the_second_qudit_of_a_coupling_is_dressed_by_it():
    qudits = {
        i: PhysicalQudit(i, 5.0e9 + 80e6 * i, 30.0, 20.0, anharmonicity_hz=-200e6) for i in range(3)
    }
    for pairs in ([(0, 1), (1, 2)], [(1, 0), (2, 1)], [(2, 1), (0, 1)]):
        qs = pulse.quantum_system(
            name=f"order-{next(_names)}",
            qudits=qudits,
            couplings=[Coupling(p, 30e6) for p in pairs],
        )
        for q in range(3):
            assert dressed_level_energy(qs._description, q, 2) == _scanned_level(
                qs._description, q, 2
            )


def test_a_part_is_corrected_for_a_neighbour_left_out_in_either_order():
    # Qudit 2's group reaches qudit 0 through qudit 1, whichever way the
    # couplings name them: simulated alone with qudit 1, its level 2 is
    # corrected for qudit 0.
    qudits = {
        i: PhysicalQudit(i, 5.0e9 + 80e6 * i, 30.0, 20.0, anharmonicity_hz=-200e6) for i in range(3)
    }
    for pairs in ([(0, 1), (1, 2)], [(1, 0), (2, 1)]):
        qs = pulse.quantum_system(
            name=f"part-{next(_names)}",
            qudits=qudits,
            couplings=[Coupling(p, 30e6) for p in pairs],
        )
        assert set(layout_anharmonicities(qs._description, (1, 2))) == {1, 2}


def test_an_unpickled_system_has_the_same_levels():
    qs = _random_system(random.Random(7))
    description = qs._description
    assert _exchange_pairs(description)
    data = pickle.dumps(qs)
    levels = [dressed_level_energy(description, q, 2) for q in sorted(description.qudits)]
    # Working the levels out stores nothing in the pickle.
    assert pickle.dumps(qs) == data
    back = pickle.loads(data)
    assert back._description == description
    assert [dressed_level_energy(back._description, q, 2) for q in sorted(description.qudits)] == (
        levels
    )
    # Unpickled where the original is gone: worked out again, the same.
    del qs, description, back
    again = pickle.loads(data)
    assert [
        dressed_level_energy(again._description, q, 2) for q in sorted(again._description.qudits)
    ] == levels
    assert [
        _scanned_level(again._description, q, 2) for q in sorted(again._description.qudits)
    ] == levels


def _ask_all(description, start, got, k: int) -> None:
    """Thread *k*: every qudit's level 2, in an order of its own."""
    start.wait()
    order = sorted(description.qudits, key=lambda q: (q * (k + 1)) % 24)
    got[k] = sorted((q, dressed_level_energy(description, q, 2)) for q in order)


def test_threads_asking_a_new_system_get_the_levels_of_one_thread():
    rng = random.Random(3)
    qudits = {
        i: PhysicalQudit(i, rng.uniform(4.8e9, 5.2e9), 30.0, 20.0, anharmonicity_hz=-250e6)
        for i in range(24)
    }
    couplings = [Coupling((i, i + 1), 5e6) for i in range(23)] + [Coupling((0, 12), 5e6)]
    expected = None
    for round_ in range(6):
        qs = pulse.quantum_system(
            name=f"threads-{next(_names)}", qudits=qudits, couplings=couplings
        )
        description = qs._description
        start = threading.Barrier(8)
        got: list[list[tuple[int, float]]] = [[] for _ in range(8)]
        threads = [
            threading.Thread(target=_ask_all, args=(description, start, got, k)) for k in range(8)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if expected is None:
            expected = [(q, _scanned_level(description, q, 2)) for q in range(24)]
        assert all(g == expected for g in got), round_
