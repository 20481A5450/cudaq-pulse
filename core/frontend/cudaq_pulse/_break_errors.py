# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The errors about a point where a program's timing can move while it runs
(a wait whose length is an answer of a classical call, or an answer waited
for as long as it takes), in the terms of the kernel. Loaded when a pass or
the schedule refuses such a point."""

import linecache
import re
from collections.abc import Mapping
from typing import Any

from ._errors import CompilationError, Problem

# What a failure starts with: of the passes, which check such a point before
# the schedule, and of the schedule itself, which refuses it when no pass
# ran (``passes=()``).
_HEADINGS = ("MLIR pass pipeline failed\n", "pulse scheduling failed\n")
_PLACE = "  loc(unknown): "
_NOTE = "    note: see current operation: "
# The kernel line an op was traced at, as its index in the builder's table.
_SITE = re.compile(r"\bpulse\.break_site = (\d+) : i64")
# The classical function a wait takes the answer of, as the module names it.
_CALLEE = re.compile(r"callee = @([^,\s>}]+)")

# What a pass says of a point it refuses, by how its message starts: the
# error's code, whether it is an answer waited for (else a wait whose length
# is an answer), what is wrong and what to write instead.
_REFUSED = (
    (
        "a variable wait cannot be inside one arm of an scf.if",
        "runtime_value",
        False,
        "a wait whose length is an answer cannot be inside one arm of a branch taken while "
        "the program runs: its arms would end at times known only then",
        "wait after the branch, and let the answer be 0 where no wait is wanted",
    ),
    (
        "a blocking wait cannot be inside one arm of an scf.if",
        "runtime_value",
        True,
        "the answer of {} is waited for as long as it takes, which cannot be inside one arm "
        "of a branch taken while the program runs",
        "take it before or after the branch",
    ),
    (
        "a variable wait cannot be inside a pulse.schedule_block",
        "schedule_block",
        False,
        "a wait whose length is an answer cannot be inside a kernel called with its own "
        "schedule=, whose length is fixed",
        "call the kernel without schedule=, or move the wait out of it",
    ),
    (
        "a blocking wait cannot be inside a pulse.schedule_block",
        "schedule_block",
        True,
        "the answer of {} is waited for as long as it takes, which cannot be inside a kernel "
        "called with its own schedule=, whose length is fixed",
        "return the future from the kernel and take the answer after it returns, or call "
        "the kernel without schedule=",
    ),
)


def refusals(text: str) -> list[tuple[str, str]] | None:
    """The messages of *text*, what a pass or the schedule failed with, each
    with the operation its note shows (empty without one); ``None`` when
    *text* has a line that is neither a message nor part of a note."""
    found: list[tuple[str, str]] = []
    noted = False
    for line in text.split("\n")[1:]:
        if line.startswith(_PLACE):
            found.append((line[len(_PLACE) :], ""))
            noted = False
        elif line.startswith(_NOTE) and found:
            found[-1] = (found[-1][0], line[len(_NOTE) :])
            noted = True
        elif noted:
            # More of the operation a note shows, or another note.
            found[-1] = (found[-1][0], found[-1][1] + "\n" + line)
        else:
            return None
    return found


def site(operation: str, sites: Mapping[tuple[str, int], int] | None) -> tuple[str, int] | None:
    """The kernel line (file, line) of *operation*, an op as a note shows it,
    from the builder's *sites*; ``None`` for an op that names none."""
    found = _SITE.search(operation)
    if found is None or not sites:
        return None
    index = int(found[1])
    for place, at in sites.items():
        if at == index and place[1]:
            return place
    return None


def _problem(message: str, fix: str, place: tuple[str, int] | None) -> Problem:
    if place is None:
        return Problem(message, fix=fix)
    file, line = place
    return Problem(
        message, fix=fix, file=file, line=line, source=linecache.getline(file, line).strip()
    )


def refused_error(text: str, kernel: str, builder: Any) -> CompilationError | None:
    """The error for *text*, what the passes or the schedule of *kernel*
    failed with, when every message of it refuses a point where the
    program's timing can move: each with its kernel line, where the op names
    one. ``None`` for any other failure, which stays as it is."""
    if not text.startswith(_HEADINGS):
        return None
    messages = refusals(text)
    if not messages:
        return None
    names = {f.name: f.base_name for f in builder.classical}
    problems: list[Problem] = []
    codes: list[str] = []
    for message, operation in messages:
        refused = next((row for row in _REFUSED if message.startswith(row[0])), None)
        if refused is None:
            return None
        _, code, answer, what, fix = refused
        if answer:
            callee = _CALLEE.search(operation)
            symbol = callee[1] if callee else ""
            what = what.format(names.get(symbol, symbol) or "a classical call")
        problem = _problem(what, fix, site(operation, getattr(builder, "break_sites", None)))
        if problem not in problems:
            problems.append(problem)
            codes.append(code)
    code = codes[0] if len(set(codes)) == 1 else "other"
    return CompilationError(f"kernel '{kernel}' cannot be scheduled", problems=problems, code=code)


def placed(line: str, text: str, builder: Any) -> str:
    """*line*, the message of *text* about a wait or an answer that nothing
    bounds, naming the kernel line of the wait where its op names one."""
    for message, operation in refusals(text) or ():
        if message.endswith(line) or line in message:
            place = site(operation, getattr(builder, "break_sites", None))
            if place is not None:
                return line.replace(
                    "but this wait in it has", f"but the wait at {place[0]}:{place[1]} has", 1
                )
    return line
