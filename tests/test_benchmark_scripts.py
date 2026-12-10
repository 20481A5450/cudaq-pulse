# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CLI validation tests for benchmark scripts."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent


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
