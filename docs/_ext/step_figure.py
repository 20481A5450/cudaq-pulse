# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Figures that show one of several stills a figure script drew.

``.. step-figure:: figures/echo_refocus.svg`` shows the stills
``echo_refocus-step01.svg`` to ``echo_refocus-stepNN.svg`` in order, and
``step-figure.js`` runs them, with buttons to pause and to step. Its
``:key:`` is the last still by default::

    .. step-figure:: figures/echo_refocus.svg
       :steps: 10
       :alt: What the key still shows, its description.

       The caption.

``.. choose-figure:: figures/echo_fill.svg`` shows one of the stills
``echo_fill-choice01.svg`` to ``echo_fill-choiceNN.svg``, and the reader picks
which with a group of buttons named by ``:label:``, one per entry of
``:choices:``. Each entry must appear in its still's title, so the buttons
say what the script drew. Its ``:key:`` is the first still by default::

    .. choose-figure:: figures/echo_fill.svg
       :label: Fill
       :choices: no fill; 1 flip; 2 flips; 4 flips
       :alt: What the key still shows, its description.

       The caption.

Each still has its ``-dark`` twin, as a ``themed-figure`` has. The key still
stands for the whole figure: readers without JavaScript see it, so does a
page that is printed, a reader who asks for reduced motion is shown it first,
and the page's ``:alt:`` is its description. The other stills load only when
they are shown (``loading="lazy"``), and take their SVG's title as their alt
text; the line under the figure says each still's description as the reader
moves to it. Titles and descriptions go into the page once, in a ``<script
type="application/json">``, read from the SVG files the script wrote. A
page loads the script and its stylesheet only when it uses them.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

from docutils import nodes
from docutils.parsers.rst import Directive, directives

_DATA = "step-figure-data"
_SVG = "{http://www.w3.org/2000/svg}"
# The word in a still's file name, by the kind of figure.
WORDS = {"step": "step", "choose": "choice"}


def still_name(series: PurePosixPath, step: int, word: str = "step") -> PurePosixPath:
    """The light still *step* (from 1) of the series named by *series*."""
    return series.with_name(f"{series.stem}-{word}{step:02d}{series.suffix}")


def _words(element) -> str:
    return " ".join((element.text or "").split()) if element is not None else ""


def _choices(text: str) -> list[str]:
    return [c.strip() for c in text.split(";") if c.strip()]


class _Stills(Directive):
    required_arguments = 1
    has_content = True
    kind = "step"

    def count_and_key(self) -> tuple[int, int, list[str]]:
        raise NotImplementedError

    def run(self) -> list[nodes.Node]:
        env = self.state.document.settings.env
        series = PurePosixPath(self.arguments[0])
        count, key, choices = self.count_and_key()
        if key > count:
            raise self.error(f":key: {key} is past the last of {count} stills")

        stills = []
        for k in range(1, count + 1):
            light = still_name(series, k, WORDS[self.kind])
            relative, path = env.relfn2path(str(light), env.docname)
            env.note_dependency(relative)
            if not Path(path).is_file():
                raise self.error(f"{self.arguments[0]} has no still {light.name}")
            root = ET.parse(path).getroot()
            title = _words(root.find(f"{_SVG}title"))
            if choices and choices[k - 1] not in title:
                raise self.error(f"{light.name}'s title does not say {choices[k - 1]!r}: {title!r}")
            stills.append(
                {"light": light, "title": title, "desc": _words(root.find(f"{_SVG}desc"))}
            )

        # Each still sits in the figure itself, as a themed-figure's box does, so
        # a11y.py finds the figure of the key still's long alt text.
        kinds = ["step-figure"] + (["choose-figure"] if self.kind == "choose" else [])
        figure = nodes.figure(classes=kinds)
        for k, still in enumerate(stills, start=1):
            light = still["light"]
            dark = light.with_name(f"{light.stem}-dark{light.suffix}")
            alt = self.options.get("alt", "") if k == key else still["title"]
            classes = ["themed-figure", "step-still"] + (["step-key"] if k == key else [])
            holder = nodes.container(classes=classes)
            for uri, theme in ((light, "only-light"), (dark, "only-dark")):
                image = nodes.image(uri=str(uri), alt=alt, classes=[theme], width="100%")
                if k != key:
                    image["loading"] = "lazy"
                holder += image
            figure += holder
        data = {
            "kind": self.kind,
            "key": key - 1,
            "label": self.options.get("label", ""),
            "steps": [
                {"title": s["title"], "desc": s["desc"], **({"choice": c} if choices else {})}
                for s, c in zip(stills, choices or [""] * count, strict=True)
            ],
        }
        # "</" would end the script element early; JSON reads "<\/" as "</".
        body = json.dumps(data, separators=(",", ":"), ensure_ascii=False).replace("</", "<\\/")
        figure += nodes.raw(
            "", f'<script type="application/json" class="{_DATA}">{body}</script>', format="html"
        )

        if self.content:
            holder = nodes.Element()
            self.state.nested_parse(self.content, self.content_offset, holder)
            first = holder[0]
            if isinstance(first, nodes.paragraph):
                caption = nodes.caption(first.rawsource, "", *first.children)
                caption.source, caption.line = first.source, first.line
                figure += caption
        return [figure]


class StepFigure(_Stills):
    kind = "step"
    option_spec = {
        "steps": directives.positive_int,
        "key": directives.positive_int,
        "alt": directives.unchanged,
    }

    def count_and_key(self):
        count = self.options.get("steps")
        if not count or count < 2:
            raise self.error("a step-figure needs :steps: of 2 or more")
        return count, self.options.get("key", count), []


class ChooseFigure(_Stills):
    kind = "choose"
    option_spec = {
        "choices": directives.unchanged_required,
        "label": directives.unchanged_required,
        "key": directives.positive_int,
        "alt": directives.unchanged,
    }

    def count_and_key(self):
        choices = _choices(self.options.get("choices", ""))
        if len(choices) < 2 or not self.options.get("label"):
            raise self.error("a choose-figure needs a :label: and :choices: of 2 or more")
        return len(choices), self.options.get("key", 1), choices


def _add_assets(app, pagename, templatename, context, doctree) -> None:
    # Files added here load on this page only: Sphinx resets them per page.
    if doctree is None:
        return
    if any(f'class="{_DATA}"' in raw.astext() for raw in doctree.findall(nodes.raw)):
        app.add_css_file("step-figure.css")
        app.add_js_file("step-figure.js", defer="defer")


def setup(app):
    app.add_directive("step-figure", StepFigure)
    app.add_directive("choose-figure", ChooseFigure)
    app.connect("html-page-context", _add_assets)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
