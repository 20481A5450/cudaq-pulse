# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The README's quick example and the getting-started Hello World run.

Both run as a reader would run them, in a fresh namespace. The README's
one-shot readout is a level of its transmon, 1 as often as its comment says,
and the rest is the scheduled Pulse MLIR. The Hello World of Getting Started
prints the schedule its output block shows, and the simulation page, which
defines the same kernel, the P(1) and the shots count of its own.
"""

from __future__ import annotations

import contextlib
import io
import os
import re
from pathlib import Path

import cudaq_pulse as pulse
import pytest

from tests.test_tutorials import code_blocks

_ROOT = Path(__file__).resolve().parents[1]
_README = _ROOT / "README.md"
_GETTING_STARTED = _ROOT / "docs" / "getting_started.rst"
_SIMULATION = _ROOT / "docs" / "simulation" / "index.rst"
_BUILD_BIN = _ROOT / "build" / "dev" / "bin"
_PYTHON_FENCE = re.compile(r"```python\n(.*?)\n```", re.S)
# The README's comment on its one shot: how many shots of 100 read 1.
_READS_ONE = re.compile(r"# the readout's outcome: 1 in about (\d+) shots of 100")


@pytest.fixture(autouse=True)
def _cudaq_pulse_opt_on_path(monkeypatch):
    """A build tree stages cudaq-pulse-opt in build/dev/bin; put it on PATH."""
    if (_BUILD_BIN / "cudaq-pulse-opt").exists():
        monkeypatch.setenv("PATH", f"{_BUILD_BIN}{os.pathsep}{os.environ.get('PATH', '')}")
    # Both blocks choose their own quantum system.
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)


def _first_python_fence(text: str) -> str:
    """The first block fenced with three backticks and ``python``."""
    match = _PYTHON_FENCE.search(text)
    assert match is not None, "no ```python block found"
    return match.group(1)


@pytest.mark.skipif(not _README.is_file(), reason="needs the source tree's README.md")
def test_the_readme_quick_example_runs(capsys):
    code = _first_python_fence(_README.read_text())
    namespace: dict = {"__name__": "readme_quick_example"}
    exec(compile(code, "README.md, quick example", "exec"), namespace)
    lines = capsys.readouterr().out.splitlines()
    assert lines, "the quick example printed nothing"
    # The example's one shot is not seeded, so its line is any outcome the
    # simulated transmon can give: one of its three levels, the third one
    # included (a few shots in a thousand end in it).
    kernel = namespace["rabi_oscillation"]
    arguments = (namespace["qubit"], 0.5, namespace["duration"], namespace["sigma"])
    result = pulse.simulate(kernel, *arguments)
    probability = {branch.levels[0]: branch.probability for branch in result.branches}
    assert set(probability) == {0, 1, 2}
    assert all(p > 0 for p in probability.values())
    assert lines[0] in {str(level) for level in probability}, (
        f"first line {lines[0]!r} is not a readout outcome"
    )
    assert "pulse.drive" in "\n".join(lines[1:]), "the rest is not the scheduled Pulse MLIR"
    # The outcome is 1 as often as the example's comment says.
    stated = _READS_ONE.search(code)
    assert stated is not None, "the quick example no longer says how often its shot reads 1"
    assert abs(probability[1] - int(stated[1]) / 100) < 0.005


@pytest.mark.skipif(not _GETTING_STARTED.is_file(), reason="needs the source tree's docs/")
def test_the_hello_world_blocks_run_and_print_what_the_pages_show():
    # Getting Started compiles the kernel and prints its schedule; the
    # simulation page defines the same kernel again and simulates it. They
    # run in one namespace, one page after the other, and each output block
    # is what the block before it prints.
    namespace: dict = {"__name__": "getting_started_hello_world"}
    checked = 0
    for page in (_GETTING_STARTED, _SIMULATION):
        blocks = code_blocks(page)
        assert blocks, f"{page.name} has no python block"
        for _, code, shown in blocks:
            printed = io.StringIO()
            with contextlib.redirect_stdout(printed):
                exec(compile(code, f"{page.name}, Hello World", "exec"), namespace)
            if shown is not None:
                assert printed.getvalue().rstrip("\n").splitlines() == shown, page.name
                checked += 1
    assert checked == 2, f"{checked} output blocks were checked, expected 2"
