# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if would be that arm's own:
the tracer drops it when the if ends (``_branch_journal``), and fetched
again after the if, the program would hold the qudit's line twice, which no
schedule takes. So the tracer fetches it before the if instead. The first
fetch in an arm of a line whose qudits exist before the outermost if around
it is noted with that if (``first_fetch``); when the if has been traced,
``fetch_before`` undoes it, fetches each noted line, and traces the if
again, which now holds the lines from before it. Nothing is kept as an if
begins: the undo finds the if's records in the builder's and reads what to
take back off them (``_last_if``), and an if whose arms fetch no line first
costs the tracer one test at its end. Only a kernel that fetches a line
first in an arm traces an if twice.

A qudit made inside the if (after the value it tests; a kernel makes its
qudits as its trace begins, so none is) has no line before it. Its line is
kept here with the if it was first fetched in, and a later first fetch of
the same line outside that if is refused, saying to fetch the line before
the if. The other arm of the same if may fetch it
again. A kept loop fetches its body's lines once, before it
(``_emitter._roll``), so a fetch inside the loop the arm's fetch was made in
is left to the loop.

The tracer calls this only on a first fetch from the first if of the trace
on, when the builder makes ``_arm_lines`` a dict: a kernel without ifs runs
nothing of it. What is kept for a qudit made in an if is the builder's
``_arm_lines``: line key to the marks of the innermost if and loop open at
the fetch, and the fetch's entry in the tracer's log of acquisitions
(``_lines.log``), with its place there. A mark is the object the builder
puts in each if's and loop's region record as it opens it
(``packed_ir_builder``), so a checkpoint's copy of a region carries the
same mark, and a region rolled back and traced again keeps it. Under None,
``_arm_lines`` holds what the outermost if open notes. A loop body
traced and undone takes its acquisitions out of the log
(``_emitter._roll``): a fetch it recorded is gone with them, and the loop's
fetches made again before it are not refused for it. A builder without
regions (``ir_builder.PythonIRBuilder``) has no ``_arm_lines`` and
refuses nothing here."""

from __future__ import annotations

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
    # Line key to what is kept of it; under None, what the outermost if
    # open notes (the module docstring).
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
    arm_region = next((region for region in reversed(regions) if "if" in region), None)
    if arm_region is None:
        return
    assert kept is not None
    # The fetch, as it is made again before the if: by op name and arguments.
    again: tuple[str, list[Any]]
    if qudits is None:
        op, qudit = emitter._lines.log[-1]
        again = (op, [qudit])
    else:
        again = (fetch, list(qudits))
    # What the outermost if open keeps of the first fetches in its arms
    # (under None): its region's mark, the value it tests, where its arms'
    # acquisitions begin in the log, and the fetches to make before it.
    outermost = next(region for region in regions if "if" in region)
    pending = kept.get(None)
    if pending is None or pending[0] is not outermost["mark"]:
        logged = len(emitter._lines.log) - (qudits is None)
        pending = kept[None] = (outermost["mark"], outermost["if"][0], logged, {})
    # A kernel's qudits are made as its trace begins, before any value an if
    # tests (bytecode_bridge._trace): one made after it is made in the if.
    tested = pending[1].vid
    if all(q.vid < tested for q in again[1]):
        pending[3].setdefault(key, again)
        return
    loop_region = next((region for region in reversed(regions) if "if" not in region), None)
    loop = None if loop_region is None else loop_region["mark"]
    if log:
        kept[key] = (arm_region["mark"], loop, len(log) - 1, log[-1])
    else:
        kept[key] = (arm_region["mark"], loop, 0, None)


# The records that fetch a line or make a tone (a coupling line's too):
# each counts once in the tracer's acquisitions (PulseIREmitter._acquired).
_ACQUIRED = frozenset({0, 1, 2, 44, 50, 52})
# Of them, those that fetch a line, each an op of the builder's count.
_FETCHED = frozenset({0, 1, 44, 52})
_IF_BEGIN, _IF_END, _CLASSICAL_DECLARE = 31, 33, 36


def _last_if(builder: Any) -> tuple[int, dict[int, int]]:
    """Where the last if of *builder*'s records begins, and the number of
    each kind of record from there on."""
    buf = builder._buf
    end = builder._cur
    at = 0
    opened: list[int] = []
    begins = 0
    while at < end:
        head = buf[at]
        op = head & 0xFF
        if op == _IF_BEGIN:
            opened.append(at)
        elif op == _IF_END:
            begins = opened.pop()
        n = (head >> 8) & 0xFF
        at += 1 + n if n != 0xFF else 2 + buf[at + 1]
    counts: dict[int, int] = {}
    at = begins
    while at < end:
        head = buf[at]
        op = head & 0xFF
        counts[op] = counts.get(op, 0) + 1
        n = (head >> 8) & 0xFF
        at += 1 + n if n != 0xFF else 2 + buf[at + 1]
    return begins, counts


def fetch_before(
    emitter: Any, prog: Any, index: int, cond: Any, jump_if_true: bool, traced: dict[str, Any]
) -> int | None:
    """At the end of the outermost if, traced: when its arms fetched lines
    of qudits from before it first, undoes it, fetches those lines, and
    traces the if again; returns where tracing continues then, else None.
    *traced* is the names of ``_runtime_branch`` that traced the if, its
    arguments the others.

    Nothing was kept as the if began: what it put in the builder's records
    begins at its record (``_last_if``), what it made has ids from its
    first on, and the counts it added are read off its records, or found
    again from those of the second trace, which adds what the first did but
    the lines fetched before it (an acquisition of a line is one op and one
    record)."""
    b = emitter.b
    pending = b._arm_lines.pop(None, None)
    if pending is None or pending[1] is not traced["value"] or not pending[3]:
        return None
    mark, _, logged, fetches = pending
    begins, counts = _last_if(b)
    declared = counts.get(_CLASSICAL_DECLARE, 0)
    # As packed_ir_builder.PackedIRBuilder.checkpoint lists them: the
    # counts are set right below and after the second trace.
    b.rollback(
        (
            begins,
            traced["first"],
            b.qudit_count,
            b._op_count,
            b._regions,
            b._n_readouts,
            len(b.variable_waits),
            len(b.sigmas),
            len(b._block_marks),
            len(b.classical) - declared,
            list(b._scope),
            list(b._flow),
            b._next_scope,
        )
    )
    lines = emitter._lines
    del lines.log[logged:]
    emitter._acquired[0] -= sum(counts.get(op, 0) for op in _ACQUIRED)
    # Where the qudits were (_sites.Sites): as the first change in the if
    # found them, or no sites when the if made them.
    sites: Any = getattr(lines, "sites", None)
    before = getattr(sites, "before_if", None)
    if before is not None and before[0] is mark:
        if before[1] is None:
            del lines.sites
        else:
            sites[0] = before[1]
        sites.before_if = None
    emitter.stack[:] = traced["saved_stack"]
    emitter.locals.clear()
    emitter.locals.update(traced["saved_locals"])
    # Each channel its value before the if; one the arms acquired is
    # already dropped.
    for cell, before in traced["journal"].items():
        cell.value = before
        before.chan = cell
    # The containers as they were before the if: those copied then, those
    # the else arm changed (the then arm's were put back before it), and
    # the list slots the if's results went into.
    for obj, copy in traced["containers"]:
        if copy is not None:
            emitter._restore_container(obj, copy)
    for obj, copy in traced.get("else_copies", ()):
        emitter._restore_container(obj, copy)
    keys = traced.get("keys")
    if keys:
        originals = traced["originals"]
        logs = (traced.get("then_log") or {}, traced.get("else_log") or {})
        slots = emitter._slots
        for key, obj in keys.items():
            copied = originals.get(key[0])
            entry = logs[0].get(key) or logs[1].get(key)
            if copied is not None:
                old = copied[key[1]]
            elif entry is not None:
                old = entry[2]
            else:
                continue
            slots.pop(id(obj[key[1]]), None)
            obj[key[1]] = old
            slots[id(old)] = (obj, key[1], old)
    if getattr(lines, "dirty", None) is not None:
        lines.dirty = True
    readouts = b._n_readouts
    grown = [(made, len(made)) for made in (b.variable_waits, b.sigmas, b.wait_grids) if made]
    for name, args in fetches.values():
        emitter._emit_pulse_call(name, args)
    ops = b._op_count
    at: int = emitter._runtime_branch(prog, index, cond, jump_if_true)
    # The first trace's ops are the second's and the lines its arms
    # fetched: what is left is the ops before the if, the fetches and the
    # second trace's.
    again = _last_if(b)[1]
    fetched = sum(counts.get(op, 0) - again.get(op, 0) for op in _FETCHED)
    b._op_count = ops - fetched
    # Its readouts, waits and sigmas: as many as the second trace's.
    b._n_readouts = readouts
    for made, n in grown:
        del made[2 * n - len(made) : n]
    return at


def sites_before(sites: Any, builder: Any, made: bool = False) -> None:
    """At the first change of *sites* (or as an if *made* them) in an arm:
    what they were as the outermost if around began, for ``fetch_before``."""
    outermost = next((region for region in builder._regions if "if" in region), None)
    before = getattr(sites, "before_if", None)
    if outermost is not None and (before is None or before[0] is not outermost["mark"]):
        sites.before_if = (outermost["mark"], None if made else sites[0])
