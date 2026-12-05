# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A figure that steps through stills a figure script drew.

``.. step-figure:: figures/echo_refocus.svg`` shows the stills
``echo_refocus-step01.svg`` to ``echo_refocus-stepNN.svg``, each with its
``-dark`` twin as a ``themed-figure`` has, and ``step-figure.js`` runs them
in order, with buttons to pause and to step. The directive's content is the
caption::

    .. step-figure:: figures/echo_refocus.svg
       :steps: 10
       :key: 10
       :alt: What the key still shows, its description.

       The caption.

``:key:`` (the last still by default) names the still that stands for the
whole run: readers without JavaScript see it, a reader who asks for reduced
motion is shown it first, and the page's ``:alt:`` is its description. The
other stills take their SVG's title as their alt text; the line under the
figure says each still's description as the reader steps to it. The titles
and descriptions go into the page once, in a ``<script type="application/
json">``, read from the SVG files the script wrote. A page loads the script
and its stylesheet only when it uses them.
"""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path, PurePosixPath

from docutils import nodes
from docutils.parsers.rst import Directive, directives

_DATA = "step-figure-data"
_SVG = "{http://www.w3.org/2000/svg}"


def still_name(series: PurePosixPath, step: int) -> PurePosixPath:
    """The light still *step* (from 1) of the series named by *series*."""
    return series.with_name(f"{series.stem}-step{step:02d}{series.suffix}")


def _words(element) -> str:
    return " ".join((element.text or "").split()) if element is not None else ""


class StepFigure(Directive):
    required_arguments = 1
    has_content = True
    option_spec = {
        "steps": directives.positive_int,
        "key": directives.positive_int,
        "alt": directives.unchanged,
    }

    def run(self) -> list[nodes.Node]:
        env = self.state.document.settings.env
        series = PurePosixPath(self.arguments[0])
        count = self.options.get("steps")
        if not count or count < 2:
            raise self.error("a step-figure needs :steps: of 2 or more")
        key = self.options.get("key", count)
        if key > count:
            raise self.error(f":key: {key} is past the last of {count} steps")

        steps = []
        for k in range(1, count + 1):
            light = still_name(series, k)
            relative, path = env.relfn2path(str(light), env.docname)
            env.note_dependency(relative)
            if not Path(path).is_file():
                raise self.error(f"{self.arguments[0]} has no still {light.name}")
            root = ET.parse(path).getroot()
            steps.append(
                {
                    "light": light,
                    "title": _words(root.find(f"{_SVG}title")),
                    "desc": _words(root.find(f"{_SVG}desc")),
                }
            )

        figure = nodes.figure(classes=["step-figure"])
        stills = nodes.container(classes=["step-figure-stills"])
        for k, step in enumerate(steps, start=1):
            light = step["light"]
            dark = light.with_name(f"{light.stem}-dark{light.suffix}")
            alt = self.options.get("alt", "") if k == key else step["title"]
            classes = ["themed-figure", "step-still"] + (["step-key"] if k == key else [])
            box = nodes.container(classes=classes)
            box += nodes.image(uri=str(light), alt=alt, classes=["only-light"], width="100%")
            box += nodes.image(uri=str(dark), alt=alt, classes=["only-dark"], width="100%")
            stills += box
        figure += stills
        # "</" would end the script element early; JSON reads "<\/" as "</".
        body = json.dumps(
            {"key": key - 1, "steps": [{"title": s["title"], "desc": s["desc"]} for s in steps]},
            separators=(",", ":"),
            ensure_ascii=False,
        ).replace("</", "<\\/")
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


def _add_assets(app, pagename, templatename, context, doctree) -> None:
    # Files added here load on this page only: Sphinx resets them per page.
    if doctree is None:
        return
    if any(f'class="{_DATA}"' in raw.astext() for raw in doctree.findall(nodes.raw)):
        app.add_css_file("step-figure.css")
        app.add_js_file("step-figure.js", defer="defer")


def setup(app):
    app.add_directive("step-figure", StepFigure)
    app.connect("html-page-context", _add_assets)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
