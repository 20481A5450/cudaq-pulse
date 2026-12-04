# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Every tutorial page runs, and prints what it says it prints.

A page's Python code blocks run in order in one namespace, as a reader who
pastes them would run them. An output block right after a code block
(``.. code-block:: text`` with ``:class: output``) is what that block
prints, line for line. Otherwise, a ``print(...)`` line that ends in a comment
must print that comment's first words (``# 3.885, its 0-1 transition``
checks ``3.885``); a block that prints from a loop instead lists what it
prints as comment lines after its last line of code.

An output block with ``:class: output abridged`` shows a long printout
rewrapped to fit the page, with ``...`` where it leaves out part of a line: it
must be what the block prints once white space is ignored.

A ``literalinclude`` of Python, cut by ``:start-after:`` and
``:end-before:``, runs like a code block, so code a page shows from an
example file runs as the page shows it. One cut any other way (such as by
``:pyobject:``) must have ``:class: fragment``, and the page imports the
example to run it. A block with ``:class: continues``
runs joined to the next one, as a class shown a method at a time.

Blocks with ``:class: fragment`` are not run. Blocks with ``:class: gpu``
run only where the GPU runtime loads, ``:class: viz`` only with matplotlib,
and ``:class: cudaq-qec`` only with CUDA-Q QEC; what they print is not
checked on other machines. A page may import the example modules it links
with ``:example:``, as a reader who saves them beside the page's code would.

A use-case tutorial may show a step's code for several targets, each in a
tab of a ``tab-set`` with ``:sync-group: target`` (a ``tab-item`` per
target, its ``:sync:`` the target's id). Each target of such a page runs as a
reader of that tab runs it: the blocks outside the tabs and the blocks of
that target's tabs, in page order, in a namespace of its own, so one
target's code cannot lean on another's.
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import itertools
import re
import textwrap
from pathlib import Path

import pytest

_TUTORIALS = Path(__file__).resolve().parents[1] / "docs" / "tutorials"
# The use-case tutorials, then each target's (docs/targets/<target>/tutorials).
# A page with ``:orphan:`` in docs/tutorials/ is the old address of one that
# moved to its target, and only links it.
_FOLDERS = [_TUTORIALS, *sorted(_TUTORIALS.parent.glob("targets/*/tutorials"))]
_PAGES = sorted(
    (
        p
        for folder in _FOLDERS
        for p in folder.glob("*.rst")
        if p.name != "index.rst" and ":orphan:" not in p.read_text()
    ),
    key=lambda p: p.stem,
)
_PRINT_WITH_VALUE = re.compile(r"^\s*print\(.*\)\s*#\s*(?P<value>.+)$")
_EXAMPLES = _TUTORIALS.parents[1] / "examples"
_EXAMPLE_LINK = re.compile(r":example:`(?P<path>[^`<>]+\.py)`")


def included(page: Path, target: str, options: dict[str, str]) -> str:
    """The code a ``literalinclude`` of *target* with *options* shows, as Sphinx cuts it."""
    lines = (page.parent / target).read_text().splitlines()
    if "start-after" in options:
        lines = lines[next(i for i, ln in enumerate(lines) if options["start-after"] in ln) + 1 :]
    if "end-before" in options:
        lines = lines[: next(i for i, ln in enumerate(lines) if options["end-before"] in ln)]
    return "\n".join(lines)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" \t"))


# The tab-sets of a page that show a step for each target.
TARGET_GROUP = "target"


def tabs(page: Path) -> list[tuple[int, str, str]]:
    """Each ``tab-item`` of a target ``tab-set`` of *page*, in order: the
    index of the tab-set on the page (0 for the first), the item's label
    and its ``:sync:`` id. A ``tab-set`` of another group, or none, is not a
    target's; a target ``tab-item`` without a ``:sync:`` is an error."""
    lines = page.read_text().splitlines()
    found, number, group = [], -1, None
    for i, line in enumerate(lines):
        if not re.match(r"\s*\.\. tab-(set|item)::", line):
            continue
        options = {}
        for option in lines[i + 1 :]:
            m = re.match(r"\s*:([\w-]+):\s*(.*)$", option)
            if not m:
                break
            options[m[1]] = m[2].strip()
        if re.match(r"\s*\.\. tab-set::\s*$", line):
            group = options.get("sync-group")
            number += group == TARGET_GROUP
        elif m := re.match(r"\s*\.\. tab-item::\s*(.+)$", line):
            if group != TARGET_GROUP:
                continue
            if "sync" not in options:
                raise ValueError(f"{page.name}: the tab {m[1].strip()!r} has no :sync:")
            found.append((number, m[1].strip(), options["sync"]))
    return found


def targets(page: Path) -> list[str]:
    """The ids of the targets *page* has a tab for, in the order of its first
    tab-set; ``[]`` for a page without target tabs."""
    return list(dict.fromkeys(sync for _, _, sync in tabs(page)))


def _blocks(
    page: Path,
) -> list[tuple[frozenset[str], str, list[str] | None, str | None, int, int]]:
    """Each block of ``code_blocks``, with the ``:sync:`` id of the target tab
    it is in (``None`` outside the tabs), the line its directive is on, and
    the number of the target tab-set it is in (as ``tabs`` numbers them)."""
    lines = page.read_text().splitlines()
    blocks: list[list] = []
    # The target tab-items around the line: (indent of the directive, its id).
    open_tabs: list[tuple[int, str | None]] = []
    group, number = None, -1
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.strip():
            while open_tabs and _indent(line) <= open_tabs[-1][0]:
                open_tabs.pop()
        if re.match(r"\s*\.\. tab-(set|item)::", line):
            options = {}
            for option in lines[i + 1 :]:
                m = re.match(r"\s*:([\w-]+):\s*(.*)$", option)
                if not m:
                    break
                options[m[1]] = m[2].strip()
            if "tab-set" in line:
                group = options.get("sync-group")
                number += group == TARGET_GROUP
            else:
                sync = options.get("sync") if group == TARGET_GROUP else None
                open_tabs.append((_indent(line), sync))
        tab = next((sync for _, sync in reversed(open_tabs) if sync), None)
        block = re.match(r"\s*\.\. code-block:: (python|text)\s*$", line)
        include = re.match(r"\s*\.\. literalinclude:: (\S+)\s*$", line)
        if not (block or include):
            i += 1
            continue
        start, depth = i, _indent(line)
        i += 1
        body, classes, options = [], frozenset(), {}
        # The body is every line after the directive that is blank or indented
        # deeper than it: a block in a tab ends where its tab-item goes on.
        while i < len(lines) and (not lines[i].strip() or _indent(lines[i]) > depth):
            option = lines[i].split(maxsplit=1)
            if option[:1] == [":class:"]:
                classes = frozenset(option[1].split())
            # An option has a name between its colons; a lone colon starts a
            # body line, such as the types of a wrapped MLIR operation.
            elif option and option[0].strip(":") and option[0][0] == option[0][-1] == ":":
                options[option[0].strip(":")] = option[1].strip() if len(option) > 1 else ""
            else:
                body.append(lines[i])
            i += 1
        if block and block[1] == "text":
            if "abridged" in classes and "output" not in classes:
                raise ValueError(f"{page.name}: an abridged block needs the class output")
            # An output block shows what the code block before it in the same
            # tab (or outside the tabs) prints.
            if "output" in classes and blocks and blocks[-1][2] is None and blocks[-1][3] == tab:
                shown = textwrap.dedent("\n".join(body)).strip("\n").splitlines()
                blocks[-1][2] = [line.rstrip() for line in shown]
                blocks[-1][0] |= classes & {"abridged"}
            continue
        if include:
            if options.get("language") != "python":
                continue
            cut_by = {"pyobject", "lines", "start-at", "end-at"} & options.keys()
            if cut_by and "fragment" not in classes:
                raise ValueError(
                    f"{page.name}: a literalinclude cut by {sorted(cut_by)} can't be run "
                    "as the page shows it; cut it with start-after and end-before, "
                    "or give it the class fragment"
                )
            body = [included(page, include[1], options)]
        blocks.append([classes, "\n".join(body), None, tab, start + 1, number])
    # A piece with the class "continues" shows the start of code the next block
    # finishes, such as a class shown a method at a time: they run as one.
    joined: list[tuple[frozenset[str], str, list[str] | None, str | None, int, int]] = []
    pending, first = "", None
    for classes, code, shown, tab, line, number in blocks:
        if "continues" in classes:
            pending += code + "\n"
            first = first or line
            continue
        code = textwrap.dedent(pending + code).strip()
        joined.append((classes, code, shown, tab, first or line, number))
        pending, first = "", None
    return joined


def code_blocks(
    page: Path, target: str | None = None
) -> list[tuple[frozenset[str], str, list[str] | None]]:
    """Each ``.. code-block:: python`` and Python ``literalinclude`` of *page*,
    in order: its classes, its code, and the lines of the output block that
    follows it (``.. code-block:: text`` with ``:class: output``), if any.
    An output block that is ``abridged`` adds that class to its code block's.

    With *target*, only the blocks a reader of that target's tabs runs: those
    outside the target tabs and those in a tab of *target*."""
    return [
        (classes, code, shown)
        for classes, code, shown, tab, _, _ in _blocks(page)
        if target is None or tab in (None, target)
    ]


def code_block_lines(page: Path, target: str | None = None) -> list[int]:
    """The line (from 1) each block of ``code_blocks(page, target)`` starts on."""
    return [
        line for _, _, _, tab, line, _ in _blocks(page) if target is None or tab in (None, target)
    ]


def tab_contents(page: Path) -> dict[tuple[int, str], list[frozenset[str]]]:
    """The classes of the blocks in each target tab-item of *page*, by the
    number of its tab-set and its ``:sync:`` id; an item with no block has
    an empty list."""
    found: dict[tuple[int, str], list[frozenset[str]]] = {
        (number, sync): [] for number, _, sync in tabs(page)
    }
    for classes, _, _, tab, _, number in _blocks(page):
        if tab is not None:
            found[(number, tab)].append(classes)
    return found


def expected_output(code: str) -> list[str]:
    """What *code* says it prints, in order.

    A top-level print's trailing comment is one line of output. Comment
    lines at the left margin right after an indented body (a loop that
    prints) are that loop's output, a line each.
    """
    expected, after_body = [], False
    for line in code.splitlines():
        if not line.strip():
            after_body = False
            continue
        if line.startswith("# ") and after_body:
            expected.append(line[2:])
            continue
        indented = line[:1] in " \t"
        if not indented and (m := _PRINT_WITH_VALUE.match(line)):
            expected.append(m["value"])
        after_body = indented
    return expected


def _matches(expected: str, printed: str) -> bool:
    return expected == printed or expected.startswith((printed + ",", printed + " ", printed + ":"))


def _abridges(shown: list[str], printed: list[str]) -> bool:
    """Whether *shown* is *printed* rewrapped, with ``...`` where text is left out.

    White space is ignored, so a page may break a long line anywhere. What
    *shown* keeps must be in *printed* in the same order, from its first
    character to its last, and what one ``...`` leaves out must lie within
    one printed line: a page may shorten a line, not drop lines. A piece
    between two ``...`` is taken where it first occurs, so show enough of
    it to occur only there.
    """
    lines = ["".join(line.split()) for line in printed]
    text = "".join(lines)
    first, *rest = "".join("".join(shown).split()).split("...")
    if not rest:
        return first == text
    if not text.startswith(first) or not (first or any(rest)):
        return False
    ends = set(itertools.accumulate(len(line) for line in lines))
    at = len(first)
    for number, piece in enumerate(rest, 1):
        if number == len(rest):
            found = len(text) - len(piece) if text.endswith(piece) else -1
        else:
            found = text.find(piece, at)
        # What is left out is text[at:found]: no line may end inside it.
        if found < at or any(at < end < found for end in ends):
            return False
        at = found + len(piece)
    return True


def _gpu_available() -> bool:
    from cudaq_pulse.runtime import require_gpu_runtime

    try:
        require_gpu_runtime()
    except Exception:
        return False
    return True


def _runnable(classes: frozenset[str]) -> bool:
    if "fragment" in classes:
        return False
    if "viz" in classes and importlib.util.find_spec("matplotlib") is None:
        return False
    if "cudaq-qec" in classes and importlib.util.find_spec("cudaq_qec") is None:
        return False
    return not ({"gpu", "cudaq-qec"} & classes) or _gpu_available()


def test_an_output_block_belongs_to_the_code_block_before_it(tmp_path):
    page = tmp_path / "page.rst"
    page.write_text(
        ".. code-block:: python\n\n   print(1)\n   print('two')\n\n"
        ".. code-block:: text\n   :class: output\n\n   1\n   two\n\n"
        ".. code-block:: text\n\n   not output\n\n"
        ".. code-block:: python\n\n   x = 3\n"
    )
    assert code_blocks(page) == [
        (frozenset(), "print(1)\nprint('two')", ["1", "two"]),
        (frozenset(), "x = 3", None),
    ]


def test_an_abridged_output_block_is_the_printout_rewrapped(tmp_path):
    page = tmp_path / "page.rst"
    page.write_text(
        ".. code-block:: python\n\n   print(module)\n\n"
        ".. code-block:: text\n   :class: output abridged\n\n"
        "   module {...} {\n     op %x\n         : i64\n   }\n"
    )
    assert code_blocks(page) == [
        (
            frozenset({"abridged"}),
            "print(module)",
            ["module {...} {", "  op %x", "      : i64", "}"],
        ),
    ]

    printed = ["module {a = 1, b = 2} {", "  %0 = op %x, %y : i64, f64", "}"]
    rewrapped = ["module {a = 1, b = 2} {", "  %0 = op %x, %y", "      : i64, f64", "}"]
    assert _abridges(printed, printed)
    assert _abridges(rewrapped, printed)
    assert _abridges(["module {...} {", "  %0 = op %x, %y : i64, f64", "}"], printed)
    assert _abridges(["module {a = 1, ...} {", *printed[1:]], printed)
    assert _abridges(["module {...} {", "  %0 = op ... f64", "}"], printed)
    assert _abridges(["module {a = 1, b = 2} {", "  %0 = op %x, ...", "}"], printed)
    # A changed value, a dropped end, a reordered piece and a doubled piece
    # are not the printout.
    assert not _abridges(["module {a = 1, b = 3} {", *printed[1:]], printed)
    assert not _abridges(printed[:2], printed)
    assert not _abridges(
        ["module {...", "  %0 = op %x, %y : i64, f64", "... b = 2} {", "}"], printed
    )
    assert not _abridges(["module {a = 1, b = 2} {", "...", "{", *printed[1:]], printed)
    # With text left out, the start, the end and the order still count.
    assert not _abridges(["modul {...} {", *printed[1:]], printed)  # codespell:ignore modul
    assert not _abridges(["module {...} {", "  %0 = op %x, %y : i64, f32", "}"], printed)
    assert not _abridges(["module {...} {", "  %0 = op %x, %y : i64, f64"], printed)
    assert not _abridges(["module {a = 1, b = 2} {", "  %0 = op ... %y ... %x ...", "}"], printed)
    # What is left out stays within a line: no line is dropped behind it.
    assert not _abridges(["module {a = 1, ...", "}"], printed)
    assert not _abridges(["module {...} {", "}"], printed)
    assert not _abridges(["..."], printed)


def test_a_block_in_a_tab_ends_where_its_tab_goes_on(tmp_path):
    page = tmp_path / "page.rst"
    page.write_text(
        ".. code-block:: python\n\n   shared = 1\n\n"
        ".. tab-set::\n   :sync-group: target\n\n"
        "   .. tab-item:: First\n      :sync: first\n\n"
        "      Some words.\n\n"
        "      .. code-block:: python\n\n         print(shared)\n\n"
        "      .. code-block:: text\n         :class: output\n\n         1\n\n"
        "      What it means.\n\n"
        "   .. tab-item:: Second\n      :sync: second\n\n"
        "      .. code-block:: python\n\n         print(shared + 1)\n\n"
        "Shared words.\n\n"
        ".. code-block:: text\n   :class: output\n\n   not the second tab's\n\n"
        ".. tab-set::\n\n   .. tab-item:: Not a target\n\n"
        "      .. code-block:: python\n\n         x = 3\n"
    )
    assert code_blocks(page) == [
        (frozenset(), "shared = 1", None),
        (frozenset(), "print(shared)", ["1"]),
        (frozenset(), "print(shared + 1)", None),
        (frozenset(), "x = 3", None),
    ]
    assert targets(page) == ["first", "second"]
    assert [code for _, code, _ in code_blocks(page, "second")] == [
        "shared = 1",
        "print(shared + 1)",
        "x = 3",
    ]
    assert code_block_lines(page, "first") == [1, 13, 42]
    assert tabs(page) == [(0, "First", "first"), (0, "Second", "second")]
    assert tab_contents(page) == {(0, "first"): [frozenset()], (0, "second"): [frozenset()]}


def test_a_target_tab_needs_its_id(tmp_path):
    page = tmp_path / "page.rst"
    page.write_text(".. tab-set::\n   :sync-group: target\n\n   .. tab-item:: First\n\n      x\n")
    with pytest.raises(ValueError, match="no :sync:"):
        tabs(page)


def test_there_are_tutorials():
    if not _TUTORIALS.exists():
        pytest.skip("needs the source tree")
    assert len(_PAGES) >= 2


# Each page once, and a page with target tabs once per target.
_RUNS = [(page, target) for page in _PAGES for target in (targets(page) or [None])]


@pytest.mark.slow
@pytest.mark.parametrize(
    ("page", "target"),
    _RUNS,
    ids=[f"{p.stem}-{t}" if t else p.stem for p, t in _RUNS],
)
def test_tutorial_runs_and_prints_its_comments(page, target, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MPLBACKEND", "Agg")
    monkeypatch.delenv("CUDAQ_PULSE_QUANTUM_SYSTEM", raising=False)
    for linked in sorted({m["path"] for m in _EXAMPLE_LINK.finditer(page.read_text())}):
        monkeypatch.syspath_prepend(str((_EXAMPLES / linked).parent))
    namespace: dict = {"__name__": f"tutorial_{page.stem}"}
    blocks = code_blocks(page, target)
    assert blocks
    where = f"{page.name} ({target})" if target else page.name
    for number, (classes, code, shown) in enumerate(blocks, 1):
        if not _runnable(classes):
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            # dont_inherit: a reader's code runs without this module's
            # ``from __future__ import annotations``.
            code_object = compile(code, f"{where}, block {number}", "exec", dont_inherit=True)
            exec(code_object, namespace)
        printed = [line.rstrip() for line in out.getvalue().splitlines()]
        if shown is not None:
            same = _abridges(shown, printed) if "abridged" in classes else printed == shown
            assert same, (
                f"{where}, block {number}: printed {printed!r}, its output block shows {shown!r}"
            )
            continue
        for k, want in enumerate(expected_output(code)):
            got = printed[k] if k < len(printed) else "<nothing printed>"
            assert _matches(want, got), f"{where}, block {number}: printed {got!r}, says {want!r}"
