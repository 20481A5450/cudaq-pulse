# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Old links keep working.

A link to a section carries the section's anchor after ``#``, which a web
server never sees. When a section moves to another page, or its anchor
changes, ``docs/_redirects/moved.json`` gets an entry from the old address,
``page.html#anchor``, to the new one. Each page that has entries gets a few
lines of script in its head that send a reader who arrives with an old
anchor to its new place; a reader without scripts stays on the page, which
keeps a visible link to where its sections went.

A whole page that moved keeps a short page at its old address, with
``:orphan:`` and ``:nosearch:``, that links its new place, and an entry
from the old page's address without an anchor: the script sends a reader
who arrives with no anchor there too.

A new address may pick a target's tab of a use-case tutorial,
``page.html?target=<id>#anchor``: the page then opens on that target's code.

``docs/_redirects/published.txt`` lists every page and anchor the published
site has had. ``tests/test_docs_published_links.py`` requires each of them
to be in the built site or to have an entry here whose target is.
"""

from __future__ import annotations

import json
import posixpath
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from sphinx.application import Sphinx

MOVED = Path(__file__).resolve().parents[1] / "_redirects" / "moved.json"

_SCRIPT = (
    "<script>(function () {{ var moved = {moved}; "
    "var to = moved[decodeURIComponent(window.location.hash.slice(1))]; "
    "if (to) {{ window.location.replace(new URL(to, window.location.href).href); }} "
    "}})();</script>"
)


def moved_from(page: str, moved: dict[str, str]) -> dict[str, str]:
    """The anchors of *page* (``folder/name.html``) that moved, each with its
    new address relative to the page; the key ``""`` is the page's own, when
    the whole page moved."""
    here = posixpath.dirname(page)
    found = {}
    for old, new in moved.items():
        old_page, _, anchor = old.partition("#")
        # An entry without an anchor is the whole page's: its key is "".
        if old_page == page:
            target, _, fragment = new.partition("#")
            relative = posixpath.relpath(target, here or ".")
            found[anchor] = f"{relative}#{fragment}" if fragment else relative
    return found


def _add_script(
    app: Sphinx, pagename: str, templatename: str, context: dict[str, Any], doctree: Any
) -> None:
    moved = moved_from(f"{pagename}.html", app.config.redirects_moved)
    if moved:
        script = _SCRIPT.format(moved=json.dumps(moved, sort_keys=True))
        context["metatags"] = context.get("metatags", "") + script


def setup(app: Sphinx) -> dict[str, bool]:
    # A configuration value, so that Sphinx writes the pages again when the map changes.
    app.add_config_value("redirects_moved", json.loads(MOVED.read_text()), "html")
    app.connect("html-page-context", _add_script)
    return {"parallel_read_safe": True, "parallel_write_safe": True}
