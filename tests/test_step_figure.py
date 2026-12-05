# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The tutorials' step figures show the stills their scripts drew, and stay small.

A step figure (``docs/_ext/step_figure.py``) shows the stills
``<name>-step01.svg`` to ``<name>-stepNN.svg`` that a figure script draws;
tests/test_tutorial_figures.py checks that each is what its script draws
today, that each has a dark twin, a title and a description, and that the
page's ``:alt:`` is the description of the key still. Here:

- the script, ``docs/_static/step-figure.js``, stays within its budget of
  3 KB gzipped, follows the reduced-motion setting, and nothing moves
  without end;
- each step figure of the docs names every still its script draws, no more
  and no fewer, and a key still among them;
- its model, run under Node, starts at the first still or under reduced
  motion at the key still, stops at the last, and says each still's
  description;
- in a built site, each page with a step figure holds its stills, one key
  among them, and their titles and descriptions as the SVGs give them, and
  only those pages load the script.

Node is optional unless CUDAQ_PULSE_REQUIRE_NODE=1 (set in the docs workflow).
The site tests skip without a site unless CUDAQ_PULSE_REQUIRE_DOCS_SITE is set.
"""

from __future__ import annotations

import gzip
import json
import os
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tests._tools import tool_env

_ROOT = Path(__file__).resolve().parents[1]
_DOCS = _ROOT / "docs"
_SCRIPT = _DOCS / "_static" / "step-figure.js"
_STYLE = _DOCS / "_static" / "step-figure.css"
_SITE = _ROOT / "build" / "docs" / "docs" / "html"
_BUDGET_GZ = 3 * 1024
_SVG = "{http://www.w3.org/2000/svg}"
_DIRECTIVE = re.compile(r"^\.\. step-figure:: (\S+)\n((?:[ \t]+:[\w-]+:.*\n)+)", re.M)

pytestmark = pytest.mark.skipif(not _SCRIPT.exists(), reason="needs the source tree")


def _figures() -> list[tuple[Path, Path, int, int]]:
    """(page, light series file, steps, key) of each step figure of the docs."""
    found = []
    for page in sorted(_DOCS.rglob("*.rst")):
        for target, options in _DIRECTIVE.findall(page.read_text()):
            option = dict(re.findall(r":([\w-]+): *(.*)", options))
            steps = int(option["steps"])
            found.append((page, page.parent / target, steps, int(option.get("key", steps))))
    return found


def _still(series: Path, k: int, dark: bool = False) -> Path:
    return series.with_name(f"{series.stem}-step{k:02d}{'-dark' if dark else ''}{series.suffix}")


def _words(svg: Path, tag: str) -> str:
    found = ET.parse(svg).getroot().find(f"{_SVG}{tag}")
    return " ".join((found.text or "").split()) if found is not None else ""


def test_the_script_fits_its_budget_and_follows_the_reduced_motion_setting():
    size = len(gzip.compress(_SCRIPT.read_bytes(), compresslevel=9))
    assert size <= _BUDGET_GZ, f"step-figure.js is {size} bytes gzipped, over {_BUDGET_GZ}"
    script = _SCRIPT.read_text()
    assert '"(prefers-reduced-motion: reduce)"' in script
    assert 'addEventListener("change"' in script
    assert "setInterval" not in script and "infinite" not in _STYLE.read_text()


def test_each_step_figure_names_every_still_its_script_draws():
    figures = _figures()
    if not figures:
        pytest.skip("no page has a step figure")
    for page, series, steps, key in figures:
        assert 2 <= steps and 1 <= key <= steps, f"{page.name}: {series.name} key {key} of {steps}"
        for k in range(1, steps + 1):
            assert _still(series, k).exists(), f"{page.name}: no still {_still(series, k).name}"
        assert not _still(series, steps + 1).exists(), (
            f"{page.name}: {series.stem} has more stills than its :steps: {steps}"
        )


@pytest.fixture(scope="module")
def node():
    found = shutil.which("node")
    if found is None:
        if os.environ.get("CUDAQ_PULSE_REQUIRE_NODE"):
            pytest.fail("CUDAQ_PULSE_REQUIRE_NODE is set, but node is not on PATH")
        pytest.skip("needs Node.js to run the figures' script")
    return found


_MODEL = """
const m = require(process.argv[1]);
const steps = [{title: "a", desc: "A."}, {title: "b", desc: ""}, {title: "c", desc: "C."}];
const data = {key: 2, steps};
const out = {
  first: [m.firstStep(data, false), m.firstStep(data, true)],
  following: [m.following(0, 3), m.following(1, 3), m.following(2, 3)],
  clamp: [m.clampStep(-1, 3), m.clampStep(5, 3)],
  lines: [0, 1, 2].map((k) => m.line(data, k)),
};
console.log(JSON.stringify(out));
"""


def test_the_model_starts_steps_and_stops_as_its_settings_say(node):
    result = subprocess.run(
        [node, "-e", _MODEL, str(_SCRIPT)],
        capture_output=True,
        text=True,
        timeout=60,
        env=tool_env(),
    )
    assert result.returncode == 0, result.stderr[-3000:]
    out = json.loads(result.stdout)
    assert out["first"] == [0, 2]
    assert out["following"] == [1, 2, None]
    assert out["clamp"] == [0, 2]
    assert [line["head"] + line["text"] for line in out["lines"]] == [
        "Step 1 of 3: A.",
        "Step 2 of 3: b",
        "Step 3 of 3: C.",
    ]


def _site_pages() -> list[Path]:
    if not (_SITE / "index.html").is_file():
        if os.environ.get("CUDAQ_PULSE_REQUIRE_DOCS_SITE"):
            pytest.fail(
                "CUDAQ_PULSE_REQUIRE_DOCS_SITE is set, but build/docs/docs/html holds no site"
            )
        pytest.skip("build/docs/docs/html holds no site")
    return sorted(p for p in _SITE.rglob("*.html") if "_static" not in p.parts)


def test_a_built_page_holds_its_stills_and_alone_loads_the_script():
    bs4 = pytest.importorskip("bs4")
    figures = _figures()
    expected = {}
    for page, series, steps, key in figures:
        name = page.relative_to(_DOCS).with_suffix(".html").as_posix()
        expected.setdefault(name, []).append((series, steps, key))
    loading = set()
    for path in _site_pages():
        text = path.read_text(encoding="utf-8")
        name = path.relative_to(_SITE).as_posix()
        if "step-figure.js" in text:
            loading.add(name)
        if name not in expected:
            continue
        soup = bs4.BeautifulSoup(text, "html.parser")
        shown = soup.select("figure.step-figure")
        assert len(shown) == len(expected[name]), f"{name}: {len(shown)} step figures"
        for figure, (series, steps, key) in zip(shown, expected[name], strict=True):
            stills = figure.select(".step-still")
            assert len(stills) == steps, f"{name}: {len(stills)} stills of {series.stem}"
            assert [i for i, s in enumerate(stills) if "step-key" in s["class"]] == [key - 1]
            data = json.loads(figure.select_one("script.step-figure-data").string)
            assert data["key"] == key - 1
            assert data["steps"] == [
                {
                    "title": _words(_still(series, k), "title"),
                    "desc": _words(_still(series, k), "desc"),
                }
                for k in range(1, steps + 1)
            ]
            for k, still in enumerate(stills, start=1):
                images = still.find_all("img")
                assert ["only-light" in images[0]["class"], "only-dark" in images[1]["class"]] == [
                    True,
                    True,
                ]
                if k != key:
                    assert {i["alt"] for i in images} == {data["steps"][k - 1]["title"]}
    assert loading == set(expected), f"pages that load step-figure.js: {sorted(loading)}"
