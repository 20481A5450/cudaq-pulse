# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""benchmarks/simulation/qec_scaling.py: the surface code's stabilizers are
those of a [[d^2,1]] code and the gross code's those of a [[144,12]] code,
no qudit is in two CNOTs of one step, and both cycles compile to the sizes
the performance notes quote."""

from __future__ import annotations

import runpy
import sys
from pathlib import Path

import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "benchmarks" / "simulation" / "qec_scaling.py"
if not _SCRIPT.exists():
    pytest.skip("needs the source tree's benchmarks/", allow_module_level=True)


@pytest.fixture(scope="module")
def bench():
    return runpy.run_path(str(_SCRIPT), run_name="bench")


def _gf2_rank(rows: list[list[int]]) -> int:
    pivots: dict[int, int] = {}
    for row in rows:
        v = sum(1 << i for i in row)
        while v:
            top = v.bit_length() - 1
            if top not in pivots:
                pivots[top] = v
                break
            v ^= pivots[top]
    return len(pivots)


def test_the_gross_code_checks(bench):
    x_checks, z_checks = bench["gross_code_checks"]()
    assert len(x_checks) == len(z_checks) == 72
    assert {len(set(row)) for row in x_checks + z_checks} == {6}
    for checks in (x_checks, z_checks):
        degree = [0] * 144
        for row in checks:
            for q in row:
                degree[q] += 1
        assert set(degree) == {3}
    assert all(len(set(x) & set(z)) % 2 == 0 for x in x_checks for z in z_checks)
    assert 144 - _gf2_rank(x_checks) - _gf2_rank(z_checks) == 12


@pytest.mark.parametrize("d", [3, 5, 7])
def test_the_surface_code_checks(bench, d):
    checks = bench["surface_code_checks"](d)
    assert len(checks) == d * d - 1
    x_checks = [[q for q in row if q is not None] for kind, row in checks if kind == "X"]
    z_checks = [[q for q in row if q is not None] for kind, row in checks if kind == "Z"]
    assert len(x_checks) == len(z_checks)
    assert {len(row) for row in x_checks + z_checks} == {2, 4}
    assert sum(len(row) == 2 for row in x_checks + z_checks) == 2 * (d - 1)
    assert all(len(set(x) & set(z)) % 2 == 0 for x in x_checks for z in z_checks)
    assert d * d - _gf2_rank(x_checks) - _gf2_rank(z_checks) == 1


def _no_qudit_twice(steps):
    for step in steps:
        qudits = [q for pair in step for q in pair]
        assert len(qudits) == len(set(qudits))


@pytest.mark.parametrize("d", [3, 5, 7])
def test_a_surface_code_cycle_plays_each_stabilizer_in_four_parallel_steps(bench, d):
    x_ancillas, steps, ancillas = bench["surface_code_steps"](d)
    checks = bench["surface_code_checks"](d)
    assert len(steps) == 4 and len(ancillas) == d * d - 1
    _no_qudit_twice(steps)
    # Every stabilizer's ancilla meets each of its data qudits once: as the
    # control for an X check, as the target for a Z check.
    met = {ancilla: set() for ancilla in ancillas}
    for step in steps:
        for control, target in step:
            ancilla, data = (control, target) if control >= d * d else (target, control)
            assert (ancilla in x_ancillas) == (control == ancilla)
            assert data not in met[ancilla]
            met[ancilla].add(data)
    for ancilla, (kind, row) in zip(ancillas, checks, strict=True):
        assert met[ancilla] == {q for q in row if q is not None}
        assert (kind == "X") == (ancilla in x_ancillas)


def test_a_gross_code_cycle_plays_each_check_in_twelve_parallel_steps(bench):
    x_ancillas, steps, ancillas = bench["gross_code_steps"]()
    x_checks, z_checks = bench["gross_code_checks"]()
    assert len(steps) == 12 and len(ancillas) == 144 and len(x_ancillas) == 72
    _no_qudit_twice(steps)
    met = {ancilla: set() for ancilla in ancillas}
    for step in steps:
        assert len(step) == 72
        for control, target in step:
            ancilla, data = (control, target) if control >= 144 else (target, control)
            assert (ancilla in x_ancillas) == (control == ancilla)
            met[ancilla].add(data)
    for ancilla, row in zip(ancillas, x_checks + z_checks, strict=True):
        assert met[ancilla] == set(row)


def test_the_cycles_compile_to_the_quoted_sizes(bench):
    qudit_count, op_count, stages = bench["bench_gross"](1)
    assert (qudit_count, op_count) == (288, 6354)
    assert set(stages) == set(bench["_STAGES"])
    assert bench["bench"](31, 1)[:2] == (1921, 30011)


def test_a_cycle_is_as_long_as_its_steps(bench):
    # A Hadamard, four CNOTs of 260 ns each in parallel steps, a Hadamard and
    # a 400 ns readout: 20 + 4 * 260 + 20 + 400 ns at any distance.
    import cudaq_pulse as pulse

    for d in (3, 5):
        kernel, qudit_count = bench["surface_code_cycle"](d)
        system = bench["_device"]({q: 5.0e9 + 0.05e9 * (q % 8) for q in range(qudit_count)})
        compiled = pulse.compile(kernel, quantum_system=system)
        scheduled = compiled.lower(system.qudits[:qudit_count])
        assert scheduled.duration / pulse.ns == 1480
        kinds = [event.kind for event in scheduled.schedule]
        assert kinds.count("readout") == d * d - 1


def test_the_surface_code_takes_odd_distances(bench, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qec_scaling.py", "--distances", "4"])
    with pytest.raises(SystemExit) as raised:
        bench["main"]()
    assert raised.value.code == 2


def test_the_gross_code_takes_no_distances(bench, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["qec_scaling.py", "--code", "gross", "--distances", "5"])
    with pytest.raises(SystemExit) as raised:
        bench["main"]()
    assert raised.value.code == 2
