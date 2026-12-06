# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""docs/targets/neutral_atoms/target.rst runs what it shows and draws what it says.

The page's code is the examples of ``examples/neutral_atom/``, included in
parts; each part prints what the output block after it shows, as a
tutorial page's does. The page shows only what runs today: it has no
planned code. Its text names levels and transitions and holds no other
number: the numbers are the examples'. Each figure has both themes and the
page's ``:alt:`` as its description, and is what
``docs/targets/neutral_atoms/figures/target.py`` draws. The table of what
is built, with the list of what comes next, is one file, which every page
that shows it includes.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

from tests.test_transmon_surface17_page import _prose
from tests.test_tutorial_figures import _desc, _themed_figures, same_figure
from tests.test_tutorials import _abridges, code_blocks

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_TARGET = _DOCS / "targets" / "neutral_atoms"
_PAGE = _TARGET / "target.rst"
_TABLE = _TARGET / "status.inc"
_SCRIPT = _TARGET / "figures" / "target.py"
_EXAMPLES = _ROOT / "examples" / "neutral_atom"

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")


def test_the_page_runs_and_prints_what_it_shows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    namespace: dict = {"__name__": "neutral_atoms_page"}
    ran = 0
    for number, (classes, code, shown) in enumerate(code_blocks(_PAGE), 1):
        assert "fragment" not in classes, f"block {number} does not run"
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(
                compile(code, f"{_PAGE.name}, block {number}", "exec", dont_inherit=True), namespace
            )
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        assert shown is not None, f"block {number} has no output block"
        same = _abridges(shown, printed) if "abridged" in classes else printed == shown
        assert same, f"block {number}: printed {printed!r}, its output block shows {shown!r}"
        ran += 1
    assert ran >= 8


def test_the_page_shows_all_of_each_example_it_includes():
    # Each example is included in parts, between "# [start x]" and "# [end x]"
    # markers, and the parts leave out nothing but the example's docstring.
    text = _PAGE.read_text()
    included = re.findall(
        r"literalinclude:: \.\./\.\./\.\./examples/neutral_atom/(\S+)\n"
        r"\s+:language: python\n\s+:start-after: # \[start ([\w ]+)\]\n"
        r"\s+:end-before: # \[end \2\]",
        text,
    )
    by_file: dict[str, list[str]] = {}
    for name, part in included:
        by_file.setdefault(name, []).append(part)
    assert sorted(by_file) == sorted(p.name for p in _EXAMPLES.glob("*.py"))
    for name, parts in by_file.items():
        source = (_EXAMPLES / name).read_text()
        assert re.findall(r"^# \[start ([\w ]+)\]$", source, flags=re.M) == parts, name
        outside = re.sub(
            r"^# \[start [\w ]+\]$.*?^# \[end [\w ]+\]$", "", source, flags=re.M | re.S
        )
        body = outside.split('"""', 2)[2]
        assert body.strip() == "", f"{name} has code the page does not show: {body.strip()!r}"


def test_the_text_holds_no_number_but_the_names_of_levels():
    words = re.findall(r"[\w.*-]*\d[\w.*-]*", _prose(_PAGE.read_text()))
    # Levels 0, 1 and 2, the transitions 0-1 and 1-2, and T2*.
    named = {"0", "1", "2", "0-1", "1-2", "T2*"}
    typed = sorted({w.strip(".-") for w in words} - named)
    assert typed == [], f"the page's text gives {typed} itself; let the examples give them"


def _includes(page: Path) -> set[Path]:
    """The files *page* includes, resolved."""
    found = re.findall(r"^\.\. include:: (\S+)$", page.read_text(), flags=re.M)
    return {(page.parent / name).resolve() for name in found}


def test_the_table_of_what_is_built_is_one_file_that_the_pages_include():
    including = sorted(
        str(page.relative_to(_DOCS))
        for page in _DOCS.rglob("*.rst")
        if _TABLE.resolve() in _includes(page)
    )
    assert including == ["status.rst", "targets/neutral_atoms/target.rst"]
    text = _TABLE.read_text()
    assert "list-table" in text and "Built" in text and "Coming next" in text
    # Each built row names the example that shows it.
    for example in _EXAMPLES.glob("*.py"):
        assert f":example:`neutral_atom/{example.name}`" in text, example.name


def test_each_figure_has_both_themes_and_the_page_says_what_it_shows():
    figures = list(_themed_figures(_PAGE))
    assert len(figures) >= 2
    for light, alt in figures:
        dark = light.with_name(f"{light.stem}-dark{light.suffix}")
        assert light.exists() and dark.exists(), f"{light.name} needs both files"
        for svg in (light, dark):
            title, desc = _desc(svg)
            assert title and desc, f"{svg.name} has no title or description"
            assert alt == " ".join(desc.split()), (
                f"the :alt: of {light.name} is not its description; run "
                f"python {_SCRIPT.relative_to(_ROOT)} and copy the description"
            )
            assert "<image" not in svg.read_text(), f"{svg.name} embeds an image"


@pytest.mark.slow
@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="needs matplotlib")
def test_the_figures_are_what_the_script_draws(tmp_path):
    env = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(p for p in sys.path if p),
        "PULSE_FIGURES_DIR": str(tmp_path),
        "MPLBACKEND": "Agg",
    }
    env.setdefault("MPLCONFIGDIR", str(tmp_path / "mpl"))
    result = subprocess.run(
        [sys.executable, _SCRIPT.name],
        cwd=_SCRIPT.parent,
        env=env,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stderr[-3000:]
    update = f"run python {_SCRIPT.relative_to(_ROOT)}"
    drawn = sorted(tmp_path.glob("*.svg"))
    used = {light.name for light, _ in _themed_figures(_PAGE)}
    assert {svg.name for svg in drawn if not svg.stem.endswith("-dark")} == used
    for svg in drawn:
        committed = _SCRIPT.parent / svg.name
        assert committed.exists(), f"{_SCRIPT.name} draws {svg.name}, which is not committed"
        assert same_figure(svg.read_text(), committed.read_text()), (
            f"{svg.name} is not what {_SCRIPT.name} draws now; {update}"
        )
