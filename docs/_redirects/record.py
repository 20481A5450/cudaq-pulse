# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Record the pages and anchors of a built site in ``published.txt``.

Usage: python docs/_redirects/record.py SITE COMMIT [--check]

SITE is the html folder of a site built from main with the ``docs`` preset
(``build/docs/docs/html``) and COMMIT the commit it was built from, which
the list's header names. The list holds every page of the site and every
``id`` inside each page's article, one ``page.html`` or ``page.html#id``
per line. Addresses the list already holds stay in it, since they were
published once: the list only grows. Record it again after a change to the
published site, then give each address the new site no longer has a kept
anchor or an entry in ``moved.json`` (``tests/test_docs_published_links.py``
says which).

With --check, write nothing and exit 1 if the site has an address the list
lacks.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

LIST = Path(__file__).resolve().parent / "published.txt"
# Folders and pages of a site that are not pages of the docs.
_NOT_PAGES = ("_modules/", "_static/", "_sources/", "_downloads/")
_GENERATED = {"search.html", "genindex.html", "py-modindex.html"}
_ARTICLE = re.compile(r"<article.*?</article>", re.S)
_ID = re.compile(r'\sid="([^"]+)"')


def addresses(site: Path) -> set[str]:
    """Every page of *site* and every anchor inside its article."""
    found = set()
    for page in sorted(site.rglob("*.html")):
        name = page.relative_to(site).as_posix()
        if name.startswith(_NOT_PAGES) or name in _GENERATED:
            continue
        found.add(name)
        article = _ARTICLE.search(page.read_text(errors="replace"))
        for anchor in _ID.findall(article.group(0) if article else ""):
            found.add(f"{name}#{anchor}")
    return found


def recorded() -> list[str]:
    """The addresses of the list, without its header."""
    if not LIST.exists():
        return []
    return [line for line in LIST.read_text().splitlines() if line and not line.startswith("#")]


def main() -> int:
    arguments = [argument for argument in sys.argv[1:] if argument != "--check"]
    if len(arguments) != 2:
        print(__doc__)
        return 2
    site, commit = Path(arguments[0]), arguments[1]
    before = set(recorded())
    new = addresses(site) - before
    if "--check" in sys.argv[1:]:
        for address in sorted(new):
            print(address)
        return 1 if new else 0
    header = [
        "# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. "
        "All rights reserved.",
        "# SPDX-License-Identifier: Apache-2.0",
        "# The pages and anchors the published site has had: see record.py.",
        f"# Last recorded from a site built from main at {commit}.",
    ]
    LIST.write_text("\n".join([*header, *sorted(before | new)]) + "\n")
    print(f"{len(before)} recorded before, {len(new)} new, {len(before | new)} now")
    return 0


if __name__ == "__main__":
    sys.exit(main())
