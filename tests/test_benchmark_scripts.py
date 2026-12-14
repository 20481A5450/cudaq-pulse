# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The benchmark scripts answer ``--help`` and refuse unknown options and low counts."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.level1

_REPO_ROOT = Path(__file__).resolve().parent.parent

_UNROLL = "benchmarks/compiler/unroll_threshold.py"
_SURFACE = "benchmarks/compiler/surface_round_stages.py"


@pytest.mark.parametrize(
    "script, expected",
    [
        (_UNROLL, ["--no-sim"]),
        (_SURFACE, ["--repeat-to", "--policy", "--no-control", "--inloop"]),
    ],
)
def test_help_exits_zero_and_names_the_options(script, expected):
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), "--help"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0
    for option in expected:
        assert option in result.stdout, f"{option} missing from {script} --help"


@pytest.mark.parametrize("script", [_UNROLL, _SURFACE])
def test_unknown_option_exits_two(script):
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), "--bogus"],
        capture_output=True,
        text=True,
    )
    assert result.returncode == 2


@pytest.mark.parametrize(
    ("script", "option", "bad_value"),
    [
        ("benchmarks/compiler/mlir_pipeline_bench.py", "--repeats", "0"),
        ("benchmarks/compiler/mlir_pipeline_bench.py", "--repeats", "-1"),
        ("benchmarks/compiler/relocation_bench.py", "--iterations", "0"),
        ("benchmarks/compiler/specialize_bench.py", "--iterations", "0"),
        ("benchmarks/classical/classical_calls.py", "--repeats", "0"),
        ("benchmarks/classical/classical_calls.py", "--max-calls", "0"),
        ("benchmarks/simulation/qec_scaling.py", "--repeats", "0"),
        ("benchmarks/classical/adaptive_t1_estimates.py", "--trajectories", "0"),
        ("benchmarks/classical/decoder_round_trip.py", "--rounds", "0"),
        ("benchmarks/classical/decoder_round_trip.py", "--warmup", "-1"),
        ("benchmarks/compiler/compile_time.py", "--iterations", "0"),
        ("benchmarks/compiler/controller_export.py", "--repeats", "0"),
        ("benchmarks/compiler/controller_export.py", "--rounds", "0"),
        ("benchmarks/compiler/controller_export.py", "--lines", "0"),
    ],
)
def test_benchmark_script_refuses_invalid_counts(script: str, option: str, bad_value: str) -> None:
    result = subprocess.run(
        [sys.executable, str(_REPO_ROOT / script), option, bad_value],
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 2, (
        f"{script} {option} {bad_value}: {result.stdout}\n{result.stderr}"
    )
    assert option in result.stderr
    assert "must be at least" in result.stderr


# benchmarks/simulation/simulate_scaling.py: the script runs at its smallest
# sizes, prints one table per sweep, and its ``--json`` report describes every
# row of them.

_SCRIPT = _REPO_ROOT / "benchmarks" / "simulation" / "simulate_scaling.py"

#: The smallest sizes of every sweep: one qudit, two levels, two rounds, one
#: shot, so that the script runs in well under a second.
_SMALLEST = (
    "--repeats",
    "1",
    "--qudits",
    "1",
    "--levels",
    "2",
    "--rounds",
    "2",
    "--shots",
    "1",
)

_SWEEPS = ("qudits", "levels", "rounds", "shots")


def _run(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, str(_SCRIPT), *args],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
    )


def test_the_report_describes_every_sweep() -> None:
    done = _run(*_SMALLEST, "--json")
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)

    assert report["system"] == "transmon_lattice:3"
    assert set(report["sweeps"]) == set(_SWEEPS)
    for name in _SWEEPS:
        rows = report["sweeps"][name]
        assert rows, f"the {name} sweep has no row"
        for row in rows:
            assert row["time_ms"] > 0.0, f"the {name} sweep timed no simulation"
            assert row["t_end_ns"] > 0.0
            assert row["dt_ns"] == report["dt_ns"]


def test_each_sweep_varies_one_size_and_holds_the_rest() -> None:
    done = _run(
        "--repeats",
        "1",
        "--qudits",
        "1",
        "2",
        "--levels",
        "2",
        "3",
        "--rounds",
        "2",
        "4",
        "--json",
    )
    assert done.returncode == 0, done.stderr
    report = json.loads(done.stdout)["sweeps"]

    for name in _SWEEPS:
        held = {field: {row[field] for row in report[name]} for field in _SWEEPS}
        varying = {field for field, values in held.items() if len(values) > 1}
        assert varying == {name}, f"the {name} sweep varies {sorted(varying)}"


def test_the_tables_print_without_json() -> None:
    done = _run(*_SMALLEST)
    assert done.returncode == 0, done.stderr
    assert "Time (ms)" in done.stdout
    assert done.stdout.count("Time (ms)") == len(_SWEEPS)


@pytest.mark.parametrize(
    "option, value",
    [("--qudits", "4"), ("--levels", "1"), ("--rounds", "0"), ("--shots", "0"), ("--repeats", "0")],
)
def test_a_size_the_sweeps_cannot_measure_is_refused(option: str, value: str) -> None:
    done = _run(option, value)
    assert done.returncode == 2
    assert option in done.stderr
