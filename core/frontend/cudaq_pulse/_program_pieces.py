# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program too long for the instructions its controller's lines hold, as
programs the controller runs one after another in one shot
(``ScheduledKernel.programs``).

Compiling splits a program when a line holds fewer instructions than the
program gives it (``Controller.max_line_instructions``, a line's
``max_instructions``) and the controller states how it runs a shot as
several programs (``Shot.programs_per_shot``, ``Shot.program_gap`` and,
where a tone plays on both sides of a cut, ``Shot.tones_across_programs``).
Without one of those facts the program is refused, and the refusal names
the fact.

Where a program may be cut: at a cycle where no drive, readout or wait runs
on any line, and no readout lies before it with an operation conditioned on
it after it; with ``Shot.cut_at == "round"`` (the default), inside a loop
only where a round of its outermost loop starts, so each value the loop
carries from round to round is complete through the gap. Each cut is the
latest such cycle at which the program from the cut before it still fits
every line (the fewest programs, cut greedily).
Each program is the window of the whole schedule between two cuts, moved to
start at cycle 0, as ``pulse-program-window`` cuts it: a loop the cut falls
in is split by its rounds, and each tone it plays starts in the state the
whole program leaves it in at the cut, set by a ``set_frequency`` and a
``set_phase`` at its start, which count as instructions of their lines. A
tone detuned from its line's frequency gains the phase of the gaps before
the program, as the line's oscillator runs on through them.
"""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

from ._errors import CompilationError

if TYPE_CHECKING:
    from ._system import Controller, ControlSystem
    from .compiler import ScheduledKernel

# The end of the last window: past every program.
_END = 1 << 62
_NOT_SPLIT = "the program is not split into programs that fit: "


def _events(lowered: ScheduledKernel) -> list[dict[str, Any]]:
    """The program's events, every execution (format ``/1``)."""
    events: list[dict[str, Any]] = lowered.export_to_controller()["events"]
    return events


def legal_cuts(events: Sequence[Any], tones_continue: bool) -> tuple[list[int], bool]:
    """The cycles the program of *events* may be cut at, in order, and
    whether some cut was given up because a tone plays on both sides of it
    (*tones_continue*: the controller's tones run on through a cut, so such
    a cut is kept)."""
    busy: list[tuple[int, int]] = []
    ends: set[int] = set()
    lines: dict[Any, list[int]] = {}
    for event in events:
        kind = event["kind"]
        start, end = event["start_cycles"], event["end_cycles"]
        if start is None or end is None:
            continue
        if kind in ("drive", "readout", "wait"):
            if end > start:
                busy.append((start, end))
            ends.add(end)
            if kind != "wait":
                span = lines.setdefault(event["line"], [start, start])
                span[0] = min(span[0], start)
                span[1] = max(span[1], start)
        for condition in event.get("conditions") or ():
            for ref in condition.get("readouts", ()):
                busy.append((events[ref]["start_cycles"], end))
    last = max((end for _, end in busy), default=0)
    busy.sort()
    found: list[int] = []
    gave_up = False
    k = 0
    reach = -1
    for cut in sorted(e for e in ends if 0 < e < last):
        while k < len(busy) and busy[k][0] < cut:
            reach = max(reach, busy[k][1])
            k += 1
        if reach > cut:
            continue
        if not tones_continue and any(a < cut <= b for a, b in lines.values()):
            gave_up = True
            continue
        found.append(cut)
    return found, gave_up


def at_round_starts(lowered: ScheduledKernel, places: Sequence[int]) -> list[int]:
    """Of *places*, those outside every loop and those where a round of the
    outermost loop around them starts (``Shot.cut_at == "round"``)."""
    from .controller import _rolled_walk

    loops = [
        (
            item["start_cycles"],
            item["start_cycles"] + item["duration_cycles"],
            item["period_cycles"],
        )
        for item in _rolled_walk(lowered)[1]
        if item["kind"] == "loop" and item.get("start_cycles") is not None
    ]
    return [
        place
        for place in places
        if all(
            not start < place < end or (period and (place - start) % period == 0)
            for start, end, period in loops
        )
    ]


def window(lowered: ScheduledKernel, start: int, end: int, extra_ns: float) -> ScheduledKernel:
    """The program of *lowered* from cycle *start* to *end*, as a program of
    its own (``PulseModule.program_window``), its tones' phases *extra_ns*
    further on."""
    from .compiler import _lowered

    module = lowered._concrete()
    try:
        with lowered._lock:
            made = module.program_window(start, end, extra_ns)
    except ValueError as error:
        raise CompilationError(
            f"the program cannot be cut at cycles {start} and {end}: {error}",
            code="controller_limit",
        ) from None
    # On the whole program's clocks: a controller's timestep holds for each
    # program, which starts on it (every cut is on it).
    return _lowered(
        made,
        lowered.clocks,
        None,
        quantum_system=lowered.quantum_system,
        metrics=lowered.metrics,
        parameters=(),
        qudits=lowered.qudits,
        options=lowered.options,
        scheduled=True,
    )


def _not_split(lowered: ScheduledKernel, system: ControlSystem | None) -> str | None:
    """Why *lowered* is not split, or ``None``."""
    if system is not None and len(system.controllers) > 1 and not system._one_box:
        return "it plays on several controllers"
    if lowered.classical:
        return "it calls classical functions"
    if lowered.waits is not None:
        return "a wait's length is a float value"
    if lowered.fine_delays is not None:
        return "its lines have delays"
    if lowered.clocks is not None and any(c.ratio != 1 for c in lowered.clocks.controllers):
        return "its controller has a clock of its own"
    if lowered._role is not None:
        return "it takes runtime qudits"
    return None


def _shot_facts(controller: Controller) -> tuple[list[str], Any]:
    """The facts a split needs that *controller*'s ``shot`` leaves out."""
    shot = controller.shot
    missing = []
    if shot is None or shot.programs_per_shot is None:
        missing.append("how many programs one shot runs (Shot.programs_per_shot)")
    elif shot.programs_per_shot < 2:
        missing.append("a shot of more than one program (Shot.programs_per_shot is 1)")
    if shot is None or shot.program_gap is None:
        missing.append("the time between programs (Shot.program_gap)")
    return missing, shot


def split(
    lowered: ScheduledKernel,
    limits: Controller | None,
    system: ControlSystem | None,
    violations: Sequence[str],
) -> tuple[tuple[ScheduledKernel, ...] | None, list[Any]]:
    """*lowered*, whose check found *violations*, as programs that each
    fit, when the only violations are of the instructions a line holds and
    the controller states what a split needs: the programs and the cycle of
    the whole program each starts at. Else ``None`` and the violations, the
    last naming what a split lacks."""
    from ._line_programs import instruction_violations, least_programs, stating

    found = list(violations)
    controllers = stating(limits, system)
    if not controllers:
        return None, found
    lines = instruction_violations(lowered, controllers, system)
    if not lines or any(text not in lines for text in found):
        return None, found
    why = _not_split(lowered, system)
    if why is not None:
        return None, [*found, _NOT_SPLIT + why]
    controller = controllers[0][1]
    missing, shot = _shot_facts(controller)
    tones = shot is not None and shot.tones_across_programs == "continue"
    tone_fact = (
        "whether a line's tone keeps its phase from one program to the next "
        "(Shot.tones_across_programs is "
        + (
            "'restart'"
            if shot is not None and shot.tones_across_programs == "restart"
            else "not stated"
        )
        + ")"
    )
    if missing:
        if not tones:
            missing.append(tone_fact + ", where a tone plays on both sides of a cut")
        return None, [
            *found,
            _NOT_SPLIT + "the controller does not state " + "; nor ".join(missing),
        ]
    assert shot is not None and shot.programs_per_shot is not None
    least = least_programs(lowered, controllers, system)
    if least > shot.programs_per_shot:
        return None, [
            *found,
            _NOT_SPLIT + f"it needs at least {least} programs, and one shot runs "
            f"{shot.programs_per_shot} (Shot.programs_per_shot)",
        ]
    places, gave_up = legal_cuts(_events(lowered), tones)
    if shot.cut_at == "round":
        places = at_round_starts(lowered, places)
    if lowered.clocks is not None:
        # Each program starts on every controller's timestep.
        grid = lowered.clocks.lcm
        places = [place for place in places if place % grid == 0]
    if not places:
        reason = (
            "the controller does not state "
            + tone_fact
            + ", and a tone plays on both sides of every place the program could be cut"
            if gave_up
            else "there is no cycle at which every line is idle and no branch is open"
            + (
                ", inside a loop where a round starts (Shot.cut_at is 'round')"
                if shot.cut_at == "round"
                else ""
            )
        )
        return None, [*found, _NOT_SPLIT + reason]
    gap = shot.program_gap
    pieces: list[ScheduledKernel] = []
    starts: list[int] = []
    start = 0
    while True:
        extra = len(pieces) * gap
        last = window(lowered, start, _END, extra)
        if not instruction_violations(last, controllers, system):
            pieces.append(last)
            starts.append(start)
            break
        # The latest cut after start at which the program from start fits.
        first = bisect.bisect_right(places, start)
        low, high = first, len(places) - 1
        best = None
        while low <= high:
            middle = (low + high) // 2
            piece = window(lowered, start, places[middle], extra)
            if instruction_violations(piece, controllers, system):
                high = middle - 1
            else:
                best = (middle, piece)
                low = middle + 1
        if best is None:
            stop = places[first] if first < len(places) else None
            return None, [
                *found,
                _NOT_SPLIT
                + (
                    "a program is cut only where a round starts (Shot.cut_at is 'round'); "
                    if shot.cut_at == "round"
                    else ""
                )
                + f"from cycle {start} to "
                + ("its end" if stop is None else f"the next place it can be cut ({stop})")
                + " it holds more than a line holds",
            ]
        pieces.append(best[1])
        starts.append(start)
        start = places[best[0]]
        if len(pieces) >= shot.programs_per_shot:
            return None, [
                *found,
                _NOT_SPLIT + f"it needs more than the {shot.programs_per_shot} programs one "
                "shot runs (Shot.programs_per_shot)",
            ]
    from .compiler import _check_controller

    return tuple(_check_controller(piece) for piece in pieces), starts
