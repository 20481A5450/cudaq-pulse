# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Each tutorial's code is one script, written from the page, linked from it,
and runs.

``tools/tutorial-scripts.py`` writes docs/tutorials/scripts/ from the pages,
those of docs/tutorials/ and of each target's tutorials folder;
a page edited without running it leaves its script stale, which fails here.
A page with a tab for each target has a script per target, which the
page's tab of that target links. Each script runs as a reader runs it,
``python <script>``, in an empty directory: its GPU, matplotlib and CUDA-Q
QEC blocks are skipped where those are missing.
"""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

_ROOT = Path(__file__).resolve().parents[1]
_TOOL = _ROOT / "tools" / "tutorial-scripts.py"

pytestmark = pytest.mark.skipif(not _TOOL.is_file(), reason="needs the source tree")


def _tool():
    spec = importlib.util.spec_from_file_location("tutorial_scripts", _TOOL)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _scripts() -> dict[Path, tuple[Path, str | None]]:
    return _tool().scripts() if _TOOL.is_file() else {}


def test_every_script_is_written_from_its_page():
    tool = _tool()
    scripts = tool.scripts()
    assert scripts
    stale = [
        path.name
        for path, (page, target) in scripts.items()
        if not path.is_file() or path.read_text() != tool.script(page, target)
    ]
    assert stale == [], "run python tools/tutorial-scripts.py"
    assert sorted(tool.SCRIPTS.glob("*.py")) == sorted(scripts)


@pytest.mark.parametrize("script", sorted(_scripts()), ids=lambda p: p.stem)
def test_the_page_links_its_script(script):
    page, target = _scripts()[script]
    link = os.path.relpath(script, page.parent).replace(os.sep, "/")
    download = f":download:`{script.name} <{link}>`"
    text = page.read_text()
    assert download in text
    if target:
        # The link sits in the target's tab of the page's first tab-set, the
        # one a reader picks the target with.
        first = text.index(".. tab-set::")
        tab = text.index(f":sync: {target}", first)
        assert tab < text.index(download) < text.index(".. tab-set::", first + 1)


@pytest.mark.parametrize("saved_as", ["/{}.py", "/reader/scripts/{}.py"])
def test_a_script_saved_outside_a_clone_starts(saved_as, monkeypatch):
    """A reader may save a script anywhere, as ~/isa_lowering.py: looking for
    the clone's examples/ must not fail there."""
    monkeypatch.setattr(sys, "path", list(sys.path))
    tool = _tool()
    checked = []
    for path in tool.scripts():
        text = path.read_text()
        if "_EXAMPLES" in text:
            preamble = text.partition("\n# %% ")[0]
            script = saved_as.format(path.stem)
            exec(compile(preamble, script, "exec"), {"__file__": script})
            checked.append(path.stem)
    assert checked


@pytest.mark.slow
@pytest.mark.parametrize("script", sorted(_scripts()), ids=lambda p: p.stem)
def test_the_script_runs(script, tmp_path):
    env = {k: v for k, v in os.environ.items() if k != "CUDAQ_PULSE_QUANTUM_SYSTEM"}
    env["MPLBACKEND"] = "Agg"
    # The cudaq_pulse this test imports, installed or from a build tree.
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p)
    result = subprocess.run(
        [sys.executable, str(script)],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert result.returncode == 0, result.stderr[-4000:]
    assert result.stdout
