# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The error for a schedule that cannot hold a limit its program declares.
Loaded when scheduling fails."""

import linecache
import math
import re
from collections.abc import Sequence
from typing import Any

from ._errors import CompilationError, Problem, TimingError
from .kernel._emitter import tracing_frames
from .kernel.packed_ir_builder import _RecordFinder

# What scheduling says of each thing it refuses, after this heading: the
# place (ops built from a kernel have none), the message, and as notes the
# operation as the module holds it.
_HEADING = "pulse scheduling failed"
_PLACE = "  loc(unknown): "
_NOTE = "    note: "

_CYCLES = r"(-?\d+)"
# A call whose answer is due later than its function's reaction_deadline_ns
# allows.
_REACTION = re.compile(
    rf"^'(?P<symbol>[^']+)' cannot react in time: (?P<what>.*its answer is due {_CYCLES} cycles .*"
    rf"but reaction_deadline_ns allows {_CYCLES} \(slack -?\d+\)); (?P<fix>.*reaction_deadline_ns)$"
)
# A function whose answer is due later than its deadline_ns allows.
_DEADLINE = re.compile(
    rf"^'(?P<symbol>[^']+)' cannot meet its deadline: (?P<what>its answer is due {_CYCLES} cycles "
    rf"after the submission starts, but the deadline is {_CYCLES} \(slack -?\d+\)); "
    r"(?P<fix>raise deadline_ns)(?P<rest>, .*)$"
)
# A reaction_deadline_ns that nothing bounds.
_UNBOUNDED_REACTION = re.compile(
    r"^'(?P<symbol>[^']+)' (?P<what>has reaction_deadline_ns, but .*?); (?P<fix>.*)$"
)
# A kernel over its max_duration_cycles, or with a length nothing bounds.
_DURATION = re.compile(
    r"^(?P<what>(?:each call of )?kernel '[^']+' (?:takes|has) .*?max_duration_cycles=\d+.*?); "
    r"(?P<fix>.*)$"
)
# A request or an answer larger than a slot of its link.
_SLOT_BYTES = re.compile(
    r"^(?P<head>a request|an answer) of '(?P<symbol>[^']+)' (?P<what>takes \d+ bytes, but a slot "
    r"of link \d+ holds \d+)$"
)


def _diagnostics(text: str) -> list[str] | None:
    """The messages of *text*, the error of a failed schedule; ``None`` when
    it is not one, or not in the form the kernels' modules give."""
    lines = text.split("\n")
    if lines[0] != _HEADING or len(lines) < 2:
        return None
    messages: list[str] = []
    noted = False
    for line in lines[1:]:
        if line.startswith(_PLACE):
            messages.append(line[len(_PLACE) :])
            noted = False
        elif line.startswith(_NOTE) and messages:
            noted = True
        elif not noted:
            # Text that is neither a message nor the operation a note shows.
            return None
    return messages


def _nanoseconds(cycles: int, clock_ghz: float) -> str:
    """*cycles* in nanoseconds, rounded up to a thousandth."""
    value = math.ceil(cycles / clock_ghz * 1000 - 1e-6) / 1000
    return f"{value:.3f}".rstrip("0").rstrip(".")


class _CallSites(_RecordFinder):
    """Traces a kernel again to find where it submits the functions of
    ``symbols``: ``found`` has, by the name the module holds a function
    under, (file, line, the line's text) for each line that submits it."""

    symbols: frozenset[str] = frozenset()
    found: dict[str, list[tuple[str, int, str]]] | None = None

    def classical_submit(self, index: int, operands: list[int]) -> int:
        symbol = self.classical[index].name
        found = self.found
        if symbol in self.symbols and found is not None:
            frames = tracing_frames()
            if frames:
                prog, at = frames[0]
                filename, lineno, *_ = prog.location(at)
                if lineno:
                    site = (filename, lineno, linecache.getline(filename, lineno).strip())
                    sites = found.setdefault(symbol, [])
                    if site not in sites:
                        sites.append(site)
        return super().classical_submit(index, operands)


def _call_sites(
    symbols: set[str], fn: Any, trace_args: Sequence[Any], builder: Any
) -> dict[str, list[tuple[str, int, str]]]:
    """Where the kernel submits each function of *symbols*: (file, line,
    the line's text), each line once, by the name the module holds the
    function under. Found by tracing the kernel again, without its host
    code; empty for a function whose calls that trace does not reach."""
    found: dict[str, list[tuple[str, int, str]]] = {}
    if not symbols:
        return found
    try:
        finder = builder.finder(-1, _CallSites)
        finder.symbols = frozenset(symbols)
        finder.found = found
        finder.locate(fn, trace_args)
    except Exception:  # noqa: S110
        # The lines found until the trace ended are the kernel's.
        pass
    return found


def declared_limit_error(
    text: str,
    kernel: str,
    fn: Any,
    trace_args: Sequence[Any],
    builder: Any,
    clock_ghz: float,
) -> CompilationError | None:
    """The error for *text*, what scheduling *kernel* failed with, when every
    message of it is a limit the program declares and cannot hold: a
    ``TimingError`` for timings, a ``CompilationError`` for the size of a
    link's slots. ``None`` for any other failure, which stays as it is."""
    messages = _diagnostics(text)
    if not messages:
        return None
    names = {f.name: f.base_name for f in builder.classical}
    parsed: list[tuple[str | None, str, str, bool]] = []
    for message in messages:
        timing = True
        if found := _REACTION.match(message):
            due = int(found[3])
            what = f"cannot react in time: {found['what']}"
            fix = f"{found['fix']} to {_nanoseconds(due, clock_ghz)} or more"
        elif found := _DEADLINE.match(message):
            due = int(found[3])
            what = f"cannot meet its deadline: {found['what']}"
            fix = f"{found['fix']} to {_nanoseconds(due, clock_ghz)} or more{found['rest']}"
        elif found := _UNBOUNDED_REACTION.match(message):
            what, fix = found["what"], found["fix"]
        elif found := _DURATION.match(message):
            parsed.append((None, found["what"], found["fix"], True))
            continue
        elif found := _SLOT_BYTES.match(message):
            what, fix, timing = f"{found['head']} of {{}} {found['what']}", "", False
        else:
            return None
        parsed.append((found["symbol"], what, fix, timing))
    sites = _call_sites({symbol for symbol, *_ in parsed if symbol}, fn, trace_args, builder)
    problems: list[Problem] = []
    timings = 0
    for symbol, what, fix, timing in parsed:
        timings += timing
        if symbol is None:
            problems.append(Problem(what, fix=fix))
            continue
        called = names.get(symbol, symbol)
        if timing:
            message = f"'{called}' {what}"
        else:
            # The size is that of the version the kernel's call compiles to.
            version = "" if called == symbol else f" (compiled as '{symbol}')"
            message = what.format(f"'{called}'{version}")
        lines = sites.get(symbol, [])
        if len(lines) == 1:
            file, line, source = lines[0]
            problems.append(Problem(message, fix=fix, file=file, line=line, source=source))
            continue
        if lines:
            # Which of its calls the message is about is not known.
            where = ", ".join(str(line) for _, line, _ in lines)
            message = f"{message} (it is called at lines {where})"
        problems.append(Problem(message, fix=fix))
    if timings == len(problems):
        one = "a timing" if timings == 1 else f"{timings} timings"
        return TimingError(f"kernel '{kernel}' cannot meet {one} it declares", problems=problems)
    what = (
        "cannot hold the limits it declares" if timings else "does not fit the slots of its links"
    )
    return CompilationError(f"kernel '{kernel}' {what}", problems=problems, code="control_system")
