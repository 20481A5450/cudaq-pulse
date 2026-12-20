# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The instruction spacing of a line across waits whose length a run gives.

A controller with ``instruction_cycles`` and ``min_idle_cycles`` starts two
operations of a line exactly ``instruction_cycles`` apart, or at least the
sum apart. A wait whose length a classical answer gives (or that waits for
an answer as it comes) moves everything after it on the lines it holds back
by however much longer than its lowest length it lasts, in whole timesteps
of the program (``ClockPlan.lcm`` program cycles). Two operations of a line
that such waits separate start their distance at the lowest lengths apart,
or one timestep more, or two, up to what the waits' bounds allow. The
schedule's checks find the distance at the lowest lengths; this module
finds the longer distances that break the spacing.

Loaded by the first check of a program with classical calls whose spacing
some longer distance could break, so other programs pay nothing for it."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._errors import _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .compiler import ScheduledKernel


class Moves:
    """The segment boundaries of a program as a check walk that keeps long
    loops rolled visits them (``PulseModule.segment_boundaries`` gives each
    as (kind, line or link, start, lowest, highest, after)), and the loop
    iterations it skips (``SegmentWalk::skips``: how many boundaries were
    visited before them, the first segment they open, how many each opens,
    how many they are). A skipped iteration opens the segments of the
    iteration visited just before it, each that many segments on; so any
    segment's boundary is found without walking the iterations, and a
    check costs the same for a loop of two rounds as for 10**9."""

    __slots__ = ("boundaries", "skips", "step")

    def __init__(
        self,
        boundaries: Sequence[tuple[str, int, int, int, int, int]],
        skips: Sequence[Sequence[int]],
        step: int,
    ) -> None:
        self.boundaries = boundaries
        self.skips = skips
        # Program cycles of one timestep: the waits move lines by these.
        self.step = step

    def boundary(self, segment: int) -> tuple[str, int, int, int, int]:
        """(kind, line or link, lowest, highest, after) of the boundary
        that opens *segment* (> 0)."""
        shift = 0
        while True:
            skipped = 0
            back = 0
            for _, first, each, times in self.skips:
                if segment < first:
                    break
                if segment < first + each * times:
                    # As in the iteration before the first skipped one,
                    # which may lie in skipped iterations of a loop in it.
                    back = ((segment - first) // each + 1) * each
                    break
                skipped += each * times
            if not back:
                kind, line, _, lowest, highest, after = self.boundaries[segment - 1 - skipped]
                return kind, line, lowest, highest, after + shift
            segment -= back
            shift += back

    def between(self, before: int, after: int, most: int) -> tuple[list[Any], int | None]:
        """The waits that open the segments from *after* back to *before*
        on one line (whose segments follow one another: a sync joins the
        lines it syncs into one timeline) and can last longer than their
        lowest lengths, as (kind, line or link, lowest): up to two; and the
        most cycles they add in all, ``None`` without a bound, counted no
        further than *most*."""
        found: list[Any] = []
        total: int | None = 0
        segment = after
        while segment > before:
            if total is None or (total >= most and len(found) > 1):
                break
            for _, first, each, times in self.skips:
                if first + each <= segment < first + each * times:
                    # The same boundary each iteration back is in a skipped
                    # iteration too, or the one they copy: when one
                    # iteration back adds nothing, none of them does.
                    back = min((segment - first) // each, (segment - before - 1) // each)
                    if back < 1 or self._adds(segment, segment - each):
                        break
                    segment -= back * each
                    break
            kind, line, lowest, highest, segment = self.boundary(segment)
            if highest < 0 or highest > lowest:
                if len(found) < 2:
                    found.append((kind, line, lowest))
                total = None if highest < 0 or total is None else total + highest - lowest
        return found, total

    def _adds(self, segment: int, stop: int) -> bool:
        """Whether a wait from *segment* back to *stop* can last longer
        than its lowest length."""
        while segment > stop:
            _, _, lowest, highest, segment = self.boundary(segment)
            if highest < 0 or highest > lowest:
                return True
        return False


def moves(lowered: ScheduledKernel) -> Moves:
    """The ``Moves`` of *lowered*, from a walk on the program clock."""
    from .controller import _AMPLITUDES, _PARAMETERS

    found: list[Any] = []
    module = lowered._concrete()
    with lowered._lock:
        module.controller_events(_PARAMETERS, _AMPLITUDES, None, [], [], found, None)
    if not found:
        return Moves((), (), step(lowered))
    return Moves(found[0], found[1], step(lowered))


def possible(lowered: ScheduledKernel, idle: int) -> bool:
    """Whether a wait of *lowered* whose length a run gives can last longer
    than its lowest length, on a controller that idles at least *idle*
    cycles (one timestep moves an operation at least a cycle, so a
    controller that idles at most one never refuses a longer distance)."""
    if idle < 2 or not lowered.classical:
        return False
    module = lowered._concrete()
    with lowered._lock:
        points = module.timing_breaks()[1]
    return any(point[5] < 0 or point[5] > point[4] for point in points)


def step(lowered: ScheduledKernel) -> int:
    """The program cycles of *lowered*'s timesteps."""
    plan = (lowered._generic or lowered).clocks
    return 1 if plan is None else int(plan.lcm)


def unit(lowered: ScheduledKernel, clocks: Any, line: Mapping[str, Any]) -> Fraction:
    """The cycles a timestep moves an operation of *line*, in the cycles
    its events count: its controller's own where *clocks* (or the
    program's clocks) give it one."""
    plan = (lowered._generic or lowered).clocks
    step = 1 if plan is None else int(plan.lcm)
    if clocks is None:
        clocks = plan
    if clocks is None:
        return Fraction(step)
    ratio: Fraction = clocks.controller_of(line["role"], line["qudit"]).ratio
    return step * ratio


def _cycles(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{float(value):g}"


def text(
    found: Moves,
    before: int,
    after: int,
    distance: int,
    issue: int,
    gap: int,
    unit: Fraction,
) -> str | None:
    """Why two operations of a line in segments *before* and *after*,
    *distance* cycles apart with every wait at its lowest length, which the
    controller issues (exactly *issue*, or at least *gap*), start some
    longer distance apart it cannot issue: the distances and the lengths of
    the waits between them that give those; ``None`` when none does. One
    timestep moves the later one *unit* cycles, so the first longer
    distance is *distance* + *unit*: below *gap* (and past *issue*), it
    breaks the spacing, as do the next ones up to *gap*."""
    if after <= before or distance + unit >= gap:
        return None
    # The most timesteps that keep the distance below gap.
    steps = int((gap - 1 - distance) // unit)
    step = found.step
    waits, total = found.between(before, after, steps * step)
    if not waits:
        return None
    if total is not None:
        steps = min(steps, total // step)
    if steps < 1:
        return None
    lo, hi = distance + unit, distance + steps * unit
    starts = _cycles(lo) if lo == hi else f"{_cycles(lo)} to {_cycles(hi)}"
    grid = f", in timesteps of {step} cycles" if step > 1 else ""
    if len(waits) == 1:
        kind, line, lowest = waits[0]
        if kind == "wait":
            wait = f"the wait of run-time length on line {line} between them"
        else:
            wait = f"the wait for an answer on link {line} between them"
        a, b = lowest + step, lowest + steps * step
        lasts = f"{a}" if a == b else f"{a} to {b}"
        return f"{starts} cycles after it when {wait} lasts {lasts} cycles{grid}"
    a, b = step, steps * step
    lasts = f"{a}" if a == b else f"{a} to {b}"
    return (
        f"{starts} cycles after it when the waits of run-time length between them last "
        f"{lasts} cycles longer than their lowest lengths in all{grid}"
    )


def unrolled(
    lowered: ScheduledKernel,
    clocks: Any,
    lines: Sequence[Mapping[str, Any]],
    by_line: Mapping[int, Sequence[Mapping[str, Any]]],
    issue: int,
    gap: int,
) -> list[str]:
    """``controller._violations``' spacing of the events *by_line* across
    the waits of run-time length: each pair of a line in two segments that
    keeps the spacing at the lowest lengths but not at some longer one."""
    from .controller import _pairs

    found: list[str] = []
    found_moves: Moves | None = None
    for line, items in sorted(by_line.items()):
        line_unit: Fraction | None = None
        for previous, event in _pairs(items):
            if previous["segment"] == event["segment"]:
                continue
            distance = event["start_cycles"] - previous["start_cycles"]
            if distance != issue and distance < gap:
                continue  # refused at its lowest lengths
            if line_unit is None:
                line_unit = unit(lowered, clocks, lines[line])
            if distance + line_unit >= gap:
                continue
            if found_moves is None:
                found_moves = moves(lowered)
            longer = text(
                found_moves,
                previous["segment"],
                event["segment"],
                distance,
                issue,
                gap,
                line_unit,
            )
            if longer is not None:
                found.append(
                    f"line {line}: {event['kind']} at {event['start_cycles']} starts "
                    f"{distance} cycles after the {previous['kind']} at "
                    f"{previous['start_cycles']} with the waits of run-time length at "
                    f"their lowest lengths, and {longer}; the controller needs exactly "
                    f"{issue} or at least {gap}"
                )
    return found


def rolled(
    lowered: ScheduledKernel,
    events: Sequence[Mapping[str, Any]],
    chains: Any,
    timed: Any,
    on_lines: Sequence[int],
    lines: Sequence[Mapping[str, Any]],
    own: Any,
    budget: Any,
    issue: int,
    gap: int,
) -> list[Any]:
    """``unrolled`` of the events of a summarizing walk (``_loops.parts``),
    whose loops stay rolled: a copy of a loop opens as many segments as the
    copy before it."""
    from ._loops import _At, _keep, _Pairs, _Text

    found: list[Any] = []
    found_moves: list[Moves] = []

    def segment(at: _At) -> int:
        # The segment of event at[0] in the copies at[2] places it in: copy
        # j of a loop is j times as many segments on from its first.
        index, _, path = at
        number: int = events[index]["segment"]
        for rep, place in zip(chains[index], path, strict=False):
            if type(place) is tuple and place[1]:
                number += place[1] * (
                    events[index]["segment"] - events[index - (rep.end - rep.begin)]["segment"]
                )
        return number

    class Walk(_Pairs):
        # Notes the two events it pairs next, which spacing reads.
        at: tuple[Any, Any] = ((), ())

        def apart(self, a: _At, b: _At) -> bool:
            if super().apart(a, b):
                return True
            self.at = (a, b)
            return False

    walker: list[Walk] = []

    def spacing(
        previous: Mapping[str, Any], dp: int, event: Mapping[str, Any], de: int
    ) -> _Text | None:
        distance = event["start_cycles"] + de - previous["start_cycles"] - dp
        if distance != issue and distance < gap:
            return None  # refused at its lowest lengths
        if own is not None:
            line_unit = step(lowered) * own.ratio
        else:
            line_unit = unit(lowered, None, lines[event["line"]])
        if distance + line_unit >= gap:
            return None
        mate, at = walker[0].at
        before, after = segment(mate), segment(at)
        if before == after:
            return None
        if not found_moves:
            found_moves.append(moves(lowered))
        longer = text(found_moves[0], before, after, distance, issue, gap, line_unit)
        if longer is None:
            return None
        return _Text(
            f"line {event['line']}: {event['kind']} at ",
            event["start_cycles"] + de,
            f" starts {distance} cycles after the {previous['kind']} at ",
            previous["start_cycles"] + dp,
            f" with the waits of run-time length at their lowest lengths, and {longer}; "
            f"the controller needs exactly {issue} or at least {gap}",
        )

    for line in on_lines:
        items = _keep(timed, lambda i: events[i]["line"] == line)  # noqa: B023
        walker[:] = [Walk(events, spacing, budget, (line,))]
        found.extend(walker[0].walk([(n, 0, ()) for n in items], [])[0])
    return found
