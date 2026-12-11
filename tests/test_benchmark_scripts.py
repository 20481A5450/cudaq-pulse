# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Both benchmark scripts answer ``--help`` and reject unknown options."""

from __future__ import annotations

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
