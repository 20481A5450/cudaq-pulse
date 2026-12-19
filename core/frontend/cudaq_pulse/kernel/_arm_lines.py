# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if would be that arm's own:
the tracer drops it when the if ends (``_branch_journal``), and fetched
again after the if, the program would hold the qudit's line twice, which no
schedule takes. So the fetch is moved before the if, as it is traced: the
first fetch in an arm of a line whose qudits exist before the outermost if
around it (``first_fetch``) is written where the trace is, and its records
are given the place before that if's record (``_splice``). The trace goes
on and nothing is traced again: the kernel's own Python in the arm runs
once, as in any if.

The tracer then holds the line as one held before the if. Its channel takes
a place among the tracer's channels (``_Held.seq``) between the last one
held when the outermost if began and the first one an arm acquired, which
the if's end does not drop (``JournalLines.drop_acquired``), and every if
around the fetch yields its values as it does those of a line held before
it, in the order of a kernel that fetches the line just before the if.
Where the records go is the end of the outermost if's record, which its
region's mark holds (``packed_ir_builder``); the records stay where they
were written while the kernel is traced, so that every place the trace
keeps in the builder's records still holds, and the builder gives them in
their new order (``_spliced``). A rollback to a place before a fetch takes
the move back with it. Only a builder that moved a fetch has its rollback
and buffer go through here; an if whose arms fetch no line first pays
nothing.

A qudit made inside the if (after the value it tests; a kernel makes its
qudits as its trace begins, so none is) has no line before it. Its line is
kept here with the if it was first fetched in, and a later first fetch of
the same line outside that if is refused, saying to fetch the line before
the if. The other arm of the same if may fetch it again. A kept loop
fetches its body's lines once, before it (``_emitter._roll``), so a fetch
inside the loop the arm's fetch was made in is left to the loop.

The tracer calls this only on a first fetch from the first if of the trace
on, when the builder makes ``_arm_lines`` a dict: a kernel without ifs runs
nothing of it. What is kept for a qudit made in an if is the builder's
``_arm_lines``: line key to the marks of the innermost if and loop open at
the fetch, and the fetch's entry in the tracer's log of acquisitions
(``_lines.log``), with its place there. A mark is the object the builder
puts in each if's and loop's region record as it opens it
(``packed_ir_builder``), so a checkpoint's copy of a region carries the
same mark, and a region rolled back and traced again keeps it. Under None,
``_arm_lines`` holds the mark of the outermost if whose arms moved a fetch
and the number of fetches moved. A loop body traced and undone takes its
acquisitions out of the log (``_emitter._roll``): a fetch it recorded is
gone with them, and the loop's fetches made again before it are not
refused for it. A builder without regions (``ir_builder.PythonIRBuilder``)
has no ``_arm_lines`` and refuses nothing here."""

from __future__ import annotations

import math
import weakref
from array import array
from typing import Any

from .._errors import CompilationError

_KINDS = {
    "get_drive_line": "drive line",
    "get_readout_line": "readout line",
    "get_coupling_line": "coupling line",
    "get_move_line": "move line",
}


def _open(regions: list[dict[str, Any]], mark: object) -> bool:
    return any(region.get("mark") is mark for region in regions)


def first_fetch(
    emitter: Any, key: tuple[Any, str], fetch: str, qudits: list[Any] | None = None
) -> None:
    """Notes, records or refuses the first fetch *fetch* of the line *key*
    (not held), as the module docstring says. *qudits*: a coupling line's,
    which the log of acquisitions does not list; any other fetch is the
    log's last entry."""
    b = emitter.b
    regions: list[dict[str, Any]] = getattr(b, "_regions", None) or []
    log: list[Any] | None = None if fetch == "get_coupling_line" else emitter._lines.log
    # Line key to what is kept of it; under None, the mark of the outermost
    # if whose arms moved a fetch and how many (the module docstring).
    kept: Any = getattr(b, "_arm_lines", None)
    if kept:
        seen = kept.get(key)
        if seen is not None:
            arm, loop, place, logged = seen
            undone = logged is not None and (
                log is None or place >= len(log) or log[place] is not logged
            )
            if (
                not undone
                and not _open(regions, arm)
                and (loop is None or not _open(regions, loop))
            ):
                kind = _KINDS[fetch]
                # A call's fetch names the call and its qudits
                # (_definition_calls.traced_call).
                caller = getattr(b, "call_fetching", None)
                if caller is not None:
                    name, places = caller
                    which = "qudits" if len(places) > 1 else "qudit"
                    said = f"{name} takes the {kind} of its {which} {' and '.join(places)}"
                elif fetch == "get_move_line":
                    said = f"{fetch}() fetches the {kind} again"
                else:
                    said = f"{fetch}() fetches the {kind} of this qudit again"
                raise CompilationError(
                    f"{said}: the line was first fetched in an arm of an if, which holds it for "
                    f"that arm only; fetch it before the if, with {fetch}(), so that every use "
                    f"takes the same line",
                    code="unsupported_construct",
                )
    for outermost in regions:
        if "if" in outermost:
            break
    else:
        return
    assert kept is not None
    # A kernel's qudits are made as its trace begins, before any value an if
    # tests (bytecode_bridge._trace): one made after it is made in the if.
    tested = outermost["if"][0].vid
    if qudits is None:
        made_before = emitter._lines.log[-1][1].vid < tested
    else:
        made_before = all(q.vid < tested for q in qudits)
    if made_before and _splice(emitter, key, outermost, kept):
        return
    arm_region = next(region for region in reversed(regions) if "if" in region)
    loop_region = next((region for region in reversed(regions) if "if" not in region), None)
    loop = None if loop_region is None else loop_region["mark"]
    if log:
        kept[key] = (arm_region["mark"], loop, len(log) - 1, log[-1])
    else:
        kept[key] = (arm_region["mark"], loop, 0, None)


# The fetch being written, by id of the tracer's channels: the channels,
# the line's key, the builder (weakly), where the fetch's records begin,
# where they go, its channel's place and the if's mark.
_MOVING: dict[int, tuple[Any, ...]] = {}
# Per class of the tracer's channels, the one that moves the fetch being
# written as its channel is added; and back.
_ADDING: dict[type, type] = {}
_BASE: dict[type, type] = {}


def _splice(emitter: Any, key: tuple[Any, str], outermost: dict[str, Any], kept: Any) -> bool:
    """Has the fetch about to be written of the line *key* moved before the
    outermost if open, whose region is *outermost*, once its channel is
    added: False where no if being traced is found."""
    lines = emitter._lines
    held_count = _entering(lines)
    if held_count is None:
        return False
    b = emitter.b
    # The if's record is its header and the value it tests.
    from .packed_ir_builder import _IF_BEGIN

    mark = outermost["mark"]
    to = mark[0] - 2
    assert b._buf[to] & 0xFF == _IF_BEGIN
    moved = kept.get(None)
    count = moved[1] + 1 if moved is not None and moved[0] is mark else 0
    kept[None] = (mark, count)
    # Its place: after every channel held as the if began, the last of them
    # at held_count - 1 at most, and before the first an arm acquired, at
    # held_count; after those moved before the same if earlier.
    seq = held_count - 1 / (count + 2)
    # What a fetch refused after this was asked for it left, of a trace
    # that ended (``_added``).
    for gone in [i for i, moving in _MOVING.items() if moving[2]() is None]:
        del _MOVING[gone]
    _MOVING[id(lines)] = (lines, key, weakref.ref(b), b._cur, to, seq, mark)
    cls: Any = lines.__class__
    if cls.add is _added:
        # A fetch refused after this was asked for it left its class here.
        return True
    adding = _ADDING.get(cls)
    if adding is None:
        adding = _ADDING[cls] = type(cls.__name__, (cls,), {"__slots__": (), "add": _added})
        _BASE[adding] = cls
    lines.__class__ = adding
    return True


def _added(lines: Any, key: tuple[Any, ...], values: tuple[Any, ...]) -> None:
    """The channel of the fetch just written is added: the fetch's records
    are moved before the if (``_splice``), and the channel takes its place.
    What a fetch refused after ``_splice`` left (an error between, that a
    caller caught) moves nothing: another line's, or one whose if is no
    longer open or whose records are not after the if's."""
    base: Any = _BASE[lines.__class__]
    lines.__class__ = base
    base.add(lines, key, values)
    moving = _MOVING.pop(id(lines), None)
    if moving is None or moving[1] != key:
        return
    _, _, builder, start, to, seq, mark = moving
    b = builder()
    if b is None or not to < start < b._cur or not _open(b._regions, mark):
        return
    channel = lines.held[key]
    channel.seq = seq
    splices: list[tuple[int, int, int, Any]] | None = b.__dict__.get("_splices")
    if splices is None:
        splices = b._splices = []
    _hook(b)
    splices.append((to, start, b._cur, channel))


def _hook(b: Any) -> None:
    """Puts *b*'s rollback and buffer through the fetches moved. A rollback
    put over another names it (``wraps``): where none of those *b*'s
    rollback goes through is one of these, as after a tracer put its own
    rollback back (``_loop_bits._as_it_is``), one is put over them all."""
    own = b.__dict__
    held = weakref.ref(b)
    top = own.get("rollback")
    while top is not None and not hasattr(top, "drops_moved"):
        top = getattr(top, "wraps", None)
    if top is None:
        before = own.get("rollback")

        def rolled_back(checkpoint: tuple[Any, ...]) -> None:
            builder = held()
            assert builder is not None
            if before is None:
                type(builder).rollback(builder, checkpoint)
            else:
                before(checkpoint)
            # A fetch written at or after the cursor is undone, and its
            # channel with it (the undo drops it from the tracer's): an if
            # that noted it as changed in an arm no longer yields it.
            splices = builder._splices
            cursor = checkpoint[0]
            while splices and splices[-1][1] >= cursor:
                splices.pop()[3].seq = math.inf

        rolled_back.drops_moved = True  # type: ignore[attr-defined]
        rolled_back.wraps = before  # type: ignore[attr-defined]
        b.rollback = rolled_back
    if "_splice_buffer" not in own:
        written = own.get("get_buffer")

        def get_buffer() -> array[int]:
            builder = held()
            assert builder is not None
            buf: array[int] = type(builder).get_buffer(builder) if written is None else written()
            splices = builder._splices
            if not splices:
                return buf
            out = array("q")
            for start, n in _runs(splices, len(buf)):
                out += buf[start : start + n]
            return out

        b.get_buffer = b._splice_buffer = get_buffer


def _runs(splices: list[tuple[int, int, int, Any]], end: int) -> list[tuple[int, int]]:
    """The words of a buffer of *end* words as the builder gives them, as
    (where they were written, how many) in order: each moved fetch's before
    the if it goes before, in the order they were written."""
    if len(splices) == 1:
        ((to, start, stop, _),) = splices
        pieces = ((0, to), (start, stop - start), (to, start - to), (stop, end - stop))
        return [piece for piece in pieces if piece[1] > 0]
    events = sorted(
        [(splice[0], 0, i) for i, splice in enumerate(splices)]
        + [(splice[1], 1, i) for i, splice in enumerate(splices)]
    )
    runs: list[tuple[int, int]] = []
    at = 0
    for place, kind, i in events:
        _, start, stop, _ = splices[i]
        if place > at:
            runs.append((at, place - at))
            at = place
        if kind == 0:
            runs.append((start, stop - start))
        else:
            at = stop
    if end > at:
        runs.append((at, end - at))
    return runs


def traced_word(builder: Any, word: int) -> int:
    """Where the trace wrote the word *word* of *builder*'s buffer, as the
    builder gives it after moving fetches before ifs: a trace of the same
    kernel again writes it there."""
    splices = builder.__dict__.get("_splices")
    if not splices:
        return word
    given = 0
    for start, n in _runs(splices, builder._cur):
        if word < given + n:
            return start + word - given
        given += n
    return word


def _entering(lines: Any) -> int | None:
    """The number of channels *lines* held as the outermost if being traced
    began (``before_if``, which the tracer sets as it begins one). None
    outside the arms of every if the tracer traces: an if that chooses an
    op's operand is none of those (``_emitter._emit_per_arm``)."""
    if lines.journal is None:
        return None
    return lines.before_if  # type: ignore[no-any-return]
