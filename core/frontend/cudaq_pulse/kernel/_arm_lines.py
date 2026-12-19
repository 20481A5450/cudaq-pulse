# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if would be that arm's own:
the tracer drops it when the if ends (``_branch_journal``), and fetched
again after the if, the program would hold the qudit's line twice, which no
schedule takes. So the tracer fetches it before the if instead. The first
fetch in an arm of a qudit that exists before the outermost if around it is
noted with the if (``PulseIREmitter._runtime_branch`` keeps, as each
outermost if opens, the builder's checkpoint and what the trace has
acquired: the builder's ``arm_start``); when that if has been traced,
``fetch_before`` undoes it, fetches each noted line, and traces the if
again, which now holds the lines from before it. Only a kernel that fetches
a line first in an arm traces an if twice.

A qudit made inside the if (a handle read first in an arm) has no line
before it. Its line is kept here with the if it was first fetched in, and a
later first fetch of the same line outside that if is refused, saying to
fetch the line before the if. The other arm of the same if may fetch it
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
same mark, and a region rolled back and traced again keeps it. A loop body
traced and undone takes its acquisitions out of the log
(``_emitter._roll``): a fetch it recorded is gone with them, and the loop's
fetches made again before it are not refused for it. A builder without
regions (``bytecode_bridge.PythonIRBuilder``) has no ``_arm_lines`` and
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
    kept: dict[tuple[Any, str], tuple[object, object | None, int, Any]] | None = getattr(
        b, "_arm_lines", None
    )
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
    # The fetch, as it is made again before the if: by op name and arguments.
    again: tuple[str, list[Any]]
    if qudits is None:
        op, qudit = emitter._lines.log[-1]
        again = (op, [qudit])
    else:
        again = (fetch, list(qudits))
    start = vars(b).get("arm_start")
    if start is not None and all(q.vid < start[0][1] for q in again[1]):
        # Its qudits exist before the outermost if: fetched before it.
        start[3].setdefault(key, again)
        return
    loop_region = next((region for region in reversed(regions) if "if" not in region), None)
    assert kept is not None
    loop = None if loop_region is None else loop_region["mark"]
    if log:
        kept[key] = (arm_region["mark"], loop, len(log) - 1, log[-1])
    else:
        kept[key] = (arm_region["mark"], loop, 0, None)


def fetch_before(
    emitter: Any, prog: Any, index: int, cond: Any, jump_if_true: bool, traced: dict[str, Any]
) -> int:
    """Undoes the outermost if just traced, whose arms fetched the lines the
    builder's ``arm_start`` notes first, fetches those lines, and traces the
    if again: *traced* is the names of ``_runtime_branch`` that traced it,
    its arguments the others. Returns where tracing continues."""
    b = emitter.b
    checkpoint, mark, acquired, fetches, sites = b.arm_start
    b.rollback(checkpoint)
    lines = emitter._lines
    # Where the qudits were (_sites.Sites): the trace's first move made in
    # the if is made again.
    if sites:
        lines.sites[:] = sites
    elif getattr(lines, "sites", None) is not None:
        del lines.sites
    del lines.log[mark:]
    emitter._acquired[0] = acquired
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
    for name, args in fetches.values():
        emitter._emit_pulse_call(name, args)
    return emitter._runtime_branch(prog, index, cond, jump_if_true)  # type: ignore[no-any-return]
