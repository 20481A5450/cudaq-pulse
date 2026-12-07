# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The Visuals page has a card for every animated figure of the docs.

An animated figure is one that moves by itself: a ``pulse-visual``, a
``step-figure``, a ``toy-flow`` or a ``memory-gauge``. A ``choose-figure``
and the waveform explorer change only when the reader picks, and are not
listed. ``docs/visuals.rst`` has one card per animated figure, and the card
links, with ``:link-type: ref``, the label written just above the heading
of the section the figure is in. A section with two animated figures has two
cards. A card's ``themed-thumbnail`` is the still the figure shows readers
without JavaScript: the scene's still of a ``pulse-visual``, the key still
of a ``step-figure`` and the fallback of a ``toy-flow``; a figure with no
still has a card without one. None of this needs a build, and the build
warns of a card whose label is on no page.
"""

from __future__ import annotations

import re
from collections import Counter
from pathlib import Path, PurePosixPath

import pytest

_DOCS = Path(__file__).resolve().parents[1] / "docs"
_PAGE = _DOCS / "visuals.rst"
_ANIMATED = ("pulse-visual", "step-figure", "toy-flow", "memory-gauge")

pytestmark = pytest.mark.skipif(not _PAGE.is_file(), reason="needs the source tree's docs/")

_DIRECTIVE = re.compile(rf"^\s*\.\. ({'|'.join(_ANIMATED)}):: (\S+)\s*$")
_LABEL = re.compile(r"^\.\. _([\w-]+):\s*$")
_UNDERLINE = re.compile(r"^([=\-~^\"'`+*#])\1+$")
_CARD = re.compile(r"^(\s*)\.\. grid-item-card:: (.+)$")
_THUMBNAIL = re.compile(r"^\s*\.\. themed-thumbnail:: (\S+)\s*$")


def _heading(lines: list[str], i: int) -> bool:
    """Whether line *i* is a section title: unindented text over its underline."""
    title = lines[i]
    return (
        i + 1 < len(lines)
        and bool(title.strip())
        and not title[0].isspace()
        and not title.startswith("..")
        and bool(_UNDERLINE.match(lines[i + 1]))
        and len(lines[i + 1]) >= len(title.rstrip())
    )


def _label_above(lines: list[str], i: int) -> str | None:
    """The label just above the title on line *i*, past blank lines."""
    k = i - 1
    while k >= 0 and not lines[k].strip():
        k -= 1
    m = _LABEL.match(lines[k]) if k >= 0 else None
    return m[1] if m else None


def _options(lines: list[str], i: int) -> dict[str, str]:
    """The options of the directive on line *i*."""
    found = {}
    for line in lines[i + 1 :]:
        m = re.match(r"\s+:([\w-]+):\s*(.*)$", line)
        if not m:
            break
        found[m[1]] = m[2].strip()
    return found


def _still(page: Path, kind: str, argument: str, options: dict[str, str]) -> Path | None:
    """The still the figure shows readers without JavaScript, if it has one."""
    if kind == "pulse-visual":
        name = PurePosixPath(argument).with_name(f"{options['scene']}.svg")
    elif kind == "step-figure":
        series = PurePosixPath(argument)
        key = int(options.get("key", options["steps"]))
        name = series.with_name(f"{series.stem}-step{key:02d}{series.suffix}")
    elif kind == "toy-flow" and "fallback" in options:
        name = PurePosixPath(options["fallback"])
    else:
        return None
    return (page.parent / name).resolve()


def _animations() -> list[tuple[str, str | None, Path | None]]:
    """(where, label of its section, still) of each animated figure of the docs."""
    found = []
    for page in sorted(_DOCS.rglob("*.rst")):
        if page == _PAGE:
            continue
        lines = page.read_text().splitlines()
        section = None
        for i, line in enumerate(lines):
            if _heading(lines, i):
                section = i
            m = _DIRECTIVE.match(line)
            if m:
                where = f"{page.relative_to(_DOCS)}:{i + 1} ({m[1]})"
                label = _label_above(lines, section) if section is not None else None
                found.append((where, label, _still(page, m[1], m[2], _options(lines, i))))
    return found


def _cards() -> list[tuple[str, dict[str, str], Path | None]]:
    """(title, options, thumbnail) of each card of the Visuals page."""
    lines = _PAGE.read_text().splitlines()
    cards = []
    for i, line in enumerate(lines):
        m = _CARD.match(line)
        if not m:
            continue
        indent, thumbnail = len(m[1]), None
        for inner in lines[i + 1 :]:
            if inner.strip() and len(inner) - len(inner.lstrip()) <= indent:
                break
            t = _THUMBNAIL.match(inner)
            if t:
                thumbnail = (_PAGE.parent / t[1]).resolve()
        cards.append((m[2].strip(), _options(lines, i), thumbnail))
    return cards


def _labels() -> set[str]:
    return {
        m[1]
        for page in _DOCS.rglob("*.rst")
        for line in page.read_text().splitlines()
        if (m := _LABEL.match(line))
    }


def test_there_are_animated_figures_and_cards():
    assert len(_animations()) >= 10
    assert len(_cards()) >= 10


def test_each_animated_figure_has_a_label_on_its_section():
    unlabelled = [where for where, label, _ in _animations() if label is None]
    assert not unlabelled, (
        "write a label (.. _page-section:) above the heading of the section of "
        f"each of these, and a card for it on docs/visuals.rst: {unlabelled}"
    )


def test_each_animated_figure_has_a_card_and_each_card_a_figure():
    figures = Counter(label for _, label, _ in _animations() if label)
    cards = Counter(options.get("link") for _, options, _ in _cards())
    assert figures - cards == Counter(), (
        f"sections whose animated figures have no card: {figures - cards}"
    )
    assert cards - figures == Counter(), (
        f"cards that link no section with an animated figure: {cards - figures}"
    )


def test_each_card_links_a_label_by_ref_and_is_named_by_its_title():
    labels = _labels()
    for title, options, _ in _cards():
        assert options.get("link-type") == "ref", f"{title}: link a label, with :link-type: ref"
        assert options.get("link") in labels, (
            f"{title}: no page has the label {options.get('link')}"
        )
        assert options.get("link-alt") == title, f"{title}: its :link-alt: is not its title"


def test_each_card_shows_the_still_of_a_figure_of_its_section():
    stills: dict[str, list[Path]] = {}
    for _, label, still in _animations():
        if label and still:
            stills.setdefault(label, []).append(still)
    for title, options, thumbnail in _cards():
        own = stills.get(options.get("link", ""), [])
        if thumbnail is None:
            continue
        assert thumbnail in own, f"{title}: {thumbnail.name} is not the still of its figure"
        dark = thumbnail.with_name(f"{thumbnail.stem}-dark{thumbnail.suffix}")
        assert thumbnail.is_file() and dark.is_file(), f"{title}: {thumbnail.name} needs both files"
    # Each still is on one card, and a figure that has a still shows it.
    shown = Counter(t for _, _, t in _cards() if t is not None)
    assert all(n == 1 for n in shown.values()), "a still is on two cards"
    have = Counter(o.get("link") for _, o, t in _cards() if t is not None)
    assert have == Counter({label: len(s) for label, s in stills.items()})


def test_the_visuals_page_is_in_the_reference_table_of_contents():
    index = (_DOCS / "index.rst").read_text()
    reference = index.split(":caption: Reference", 1)[1].split("\n\n\n", 1)[0]
    assert re.search(r"^\s+visuals$", reference, re.M), "index.rst lists no visuals under Reference"
