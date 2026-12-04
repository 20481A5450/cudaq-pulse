# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites: where each qudit that can be moved sits, in program order.

A quantum system may give places its qudits can sit at (``sites``, each a
position) and each qudit the site it starts at. A move statement carries
qudits to other sites over a line that can move them; this module follows
where they are while the kernel is traced, as a reader of the kernel follows
it, and refuses what cannot run:

- one site holds at most one qudit: a move to a site that a qudit which does
  not move in the same statement sits at is refused;
- the line states its own rules: ``line.shortest_ns(positions, at, moving)``
  answers the shortest duration of a move or raises the line's own
  ``ControllerLimitError``, and a move given a shorter duration is refused;
- a loop kept as one body is kept only when every round starts where the
  first one does: a body that leaves the qudits elsewhere changes state a
  later round reads, and the loop is written out, round after round, as a
  loop whose body changes any other state the rounds read is;
- the arms of a measured if may leave qudits at different sites: the
  statements after the if then see one of several *path states*, and each
  rule is checked for every distinct one of them. Equal path states are one;
  more than ``MOST_PATHS`` of them are refused.

Nothing here is imported until the first move of a trace. The trace keeps
its sites in ``_Lines.sites``, shared by the kernels it inlines; a loop or an
arm being traced learns of a change through the record of the host state it
changed (``PulseIREmitter._mutated``), and only an arm that would otherwise
be refused calls back here (``Sites.arm_end``).
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

from ._errors import CompilationError

if TYPE_CHECKING:
    from .kernel._emitter import PulseIREmitter

# The most distinct path states the statements after measured ifs may see.
MOST_PATHS = 64

# A from-site that depends on the path the program took.
ANY_SITE = -1


def system_sites(
    system: Any,
) -> tuple[Sequence[Sequence[float]], Mapping[int, int]]:
    """The positions of *system*'s sites (index -> (x, y) or (x, y, z), in
    um) and the site each of its qudits starts at, by qudit index (qudits
    without a site are left out). The one place that reads them off the
    system: ``QuantumSystem.sites`` and ``PhysicalQudit.site``."""
    positions = getattr(system, "sites", None) or ()
    start: dict[int, int] = {}
    qudits = getattr(system, "qudits", {})
    for index, qudit in qudits.items():
        site = getattr(qudit, "site", None)
        if site is None:
            site = getattr(getattr(qudit, "physical", None), "site", None)
        if site is not None:
            start[index] = site
    return positions, start


def _system_of(tracer: PulseIREmitter) -> Any:
    # compile() hands the trace its quantum system's tone table, a method of
    # the system; a trace without a system has none.
    tones = getattr(tracer.b, "line_tones", None)
    return getattr(tones, "__self__", None)


class Sites(list):  # type: ignore[type-arg]
    """The sites of one trace: a list of one item, the trace's state, so that
    a rolled loop or an arm that is undone puts it back as it puts back any
    list it changed.

    The state is ``(paths, parked)``: ``paths`` the distinct path states
    the program may be in, each a tuple of sites in the order of ``qudits``;
    ``parked``, for each measured if whose else arm is being traced, the
    path states its then arm ended in, as ``(regions around the if, region
    of the else arm, paths)``. Equal states are one object (``_one``), so
    that an unchanged state is the same item.
    """

    __slots__ = ("positions", "qudits", "column", "_states")

    positions: Sequence[Sequence[float]]
    qudits: tuple[int, ...]
    column: dict[int, int]
    _states: dict[Any, Any]

    def state(self) -> tuple[tuple[tuple[int, ...], ...], tuple[Any, ...]]:
        return self[0]  # type: ignore[no-any-return]

    def _one(self, paths: Any, parked: Any = ()) -> Any:
        key = (paths, parked)
        return self._states.setdefault(key, key)

    # ── Path states ──────────────────────────────────────────────────────

    def paths(self, tracer: PulseIREmitter) -> tuple[tuple[int, ...], ...]:
        """The path states now, with the then arms of the ifs whose else arm
        has ended taken in."""
        paths, parked = self[0]
        if parked:
            paths = self._settle(tracer, paths, parked)
        return paths  # type: ignore[no-any-return]

    def _settle(self, tracer: PulseIREmitter, paths: Any, parked: Any) -> Any:
        scope = getattr(tracer.b, "scope", ())
        kept = []
        for entry in parked:
            around, arm, then_paths = entry
            n = len(around)
            if scope[: n + 1] == (*around, arm):
                kept.append(entry)
            else:
                paths = self._joined(paths, then_paths)
        state = self._one(paths, tuple(kept))
        if state is not self[0]:
            self._set(tracer, state)
        return paths

    def _joined(self, a: Any, b: Any) -> Any:
        joined = tuple(sorted({*a, *b}))
        if len(joined) > MOST_PATHS:
            raise CompilationError(
                f"the measured ifs leave the qudits that can be moved at more than "
                f"{MOST_PATHS} different sets of sites (MOST_PATHS), which a trace "
                "follows one by one; move them to the same sites on every path, as "
                "after an if whose arms end alike, before the next measured if",
                code="limit_exceeded",
            )
        return joined

    def _set(self, tracer: PulseIREmitter, state: Any) -> None:
        """Make *state* the trace's, noted as a change for the loop or arm
        being traced: dropped again when the state comes back to what it
        was when that loop or arm began."""
        mutated = tracer._mutated
        if mutated is not None:
            entry = mutated.get(id(self))
            if entry is None:
                mutated[id(self)] = (self, [self[0]])
            elif entry[1] is not None and entry[1][0] is state:
                del mutated[id(self)]
        self[0] = state

    # ── The end of a measured if's arm ─────────────────────────────────────

    def arm_end(
        self,
        tracer: PulseIREmitter,
        copy: list[Any],
        copies: list[tuple[Any, Any]],
        view: Any,
        branch: int,
        join: int,
        start: int,
    ) -> None:
        """An arm of the measured if at *branch* of *view* that left the
        qudits elsewhere than it found them (*copy*) has ended. A then arm
        is parked for the else arm, which begins with the state the then arm
        began with (*copies*, which the if puts back); an else arm takes the
        parked then arm in: the statements after the if see the path states
        of both arms."""
        paths = self.paths(tracer)
        builder = tracer.b
        scope = getattr(builder, "scope", None)
        parked = self[0][1]
        began_paths, began_parked = copy[0]
        regions = getattr(builder, "_regions", None)
        if scope is not None and regions and "else" in regions[-1]:
            # The else arm: the then arm's end is parked, or the then arm left
            # the sites as they were when the else arm began.
            around = scope[:-1]
            arm = scope[-1]
            then_paths = began_paths
            rest = parked
            for entry in parked:
                if entry[0] == around and entry[1] == arm:
                    then_paths = entry[2]
                    rest = tuple(e for e in parked if e is not entry)
                    break
            self._set(tracer, self._one(self._joined(paths, then_paths), rest))
            return
        from .kernel._bytecode_normalize import JUMP

        target = view.instrs[branch][1]
        other = branch + 1 if start == target else target
        if other == join or view.instrs[other] == (JUMP, join):
            # No else arm: the program goes on from either arm's end.
            self._set(tracer, self._one(self._joined(paths, began_paths), parked))
            return
        if scope is None:
            raise CompilationError(
                "the arms of a measurement-conditioned if leave qudits at different "
                "sites, which only a compiling trace follows path by path",
                code="runtime_value",
            )
        # The region the else arm opens next is the builder's next one.
        entry = (scope[:-1], builder._next_scope, paths)
        copies.append((self, [self._one(began_paths, (*began_parked, entry))]))


def sites(tracer: PulseIREmitter) -> Sites:
    """The sites of *tracer*'s trace, made from its quantum system at the
    first use."""
    lines: Any = tracer._lines
    held = getattr(lines, "sites", None)
    if held is not None:
        return held  # type: ignore[no-any-return]
    system = _system_of(tracer)
    if system is None:
        raise CompilationError(
            "a move needs the sites of the kernel's quantum system; compile the "
            "kernel for a quantum system with sites",
            code="unsupported_construct",
        )
    positions, start = system_sites(system)
    if not positions:
        raise CompilationError(
            f"quantum system {getattr(system, 'name', '')!r} has no sites to move "
            "qudits between; give it sites=[...] and each qudit a site",
            code="unsupported_construct",
        )
    held = Sites()
    held.positions = positions
    held.qudits = tuple(sorted(start))
    held.column = {q: i for i, q in enumerate(held.qudits)}
    held._states = {}
    held.append(held._one((tuple(start[q] for q in held.qudits),)))
    lines.sites = held
    return held


def now(tracer: PulseIREmitter) -> tuple[dict[int, int], ...]:
    """Where the qudits with a site are at this point of the trace: one
    ``{qudit: site}`` per distinct path state (one without measured ifs
    that leave qudits at different sites). A statement whose meaning depends
    on where qudits are (the reach of a zone line's drive) reads it here, at
    the point it is emitted."""
    held = sites(tracer)
    return tuple(dict(zip(held.qudits, path, strict=True)) for path in held.paths(tracer))


def _qudit_index(tracer: PulseIREmitter, value: Any) -> int:
    from ._device import Qudit
    from .kernel.ir_builder import IRValue

    if value.__class__ is Qudit:
        # A qudit of the system the kernel reads from a global or a list.
        return int(value.index)
    if value.__class__ is not IRValue or value.vtype != "qref":
        raise CompilationError(
            f"move() takes qudits after its line, not {type(value).__name__}",
            code="wrong_argument",
        )
    index = getattr(tracer.b, "_qref_to_qudit", {}).get(value.vid)
    if index is None:
        raise CompilationError(
            "move() needs the qudits of a compiling trace", code="unsupported_construct"
        )
    return int(index)


def _sites_known(to: Any, count: int) -> tuple[int, ...]:
    try:
        sites = tuple(to)
    except TypeError:
        sites = (to,)
    for s in sites:
        if s.__class__ is not int and not (isinstance(s, int) and not isinstance(s, bool)):
            raise CompilationError(
                f"move(): to= holds {s!r}; a destination site must be known when the "
                "kernel is traced (an int), not decided when the program runs",
                code="runtime_value",
            )
    if len(sites) != count:
        raise CompilationError(
            f"move() of {count} qudit{'s' if count != 1 else ''} takes {count} sites "
            f"in to=, got {len(sites)}",
            code="wrong_argument",
        )
    return sites


def _on(paths: Any, label: Callable[[int], str]) -> Callable[[int], str]:
    # " on path k (...)" when there is more than one path state.
    if len(paths) == 1:
        return lambda k: ""
    return label


def moved(
    tracer: PulseIREmitter,
    line: Any,
    qudits: Sequence[Any],
    to: Any,
    duration: float | None,
) -> tuple[tuple[int, ...], float]:
    """The move of *qudits* to the sites *to* (one per qudit, in order) on
    the move line *line*, at this point of *tracer*'s trace.

    *line* is the controller's move line: its ``shortest_ns(positions, at,
    moving)`` gives the shortest duration of this move in ns, or raises a
    ``ControllerLimitError`` naming its own rule (``positions``: every site's
    position; ``at``: every qudit's site now; ``moving``: qudit -> its
    destination). *duration* is the duration given in ns, or None for the
    shortest. Returns the sites the qudits leave (``ANY_SITE`` where that
    depends on the path the program took) and the move's duration in ns,
    and makes *to* where the qudits are from here on.
    """
    held = sites(tracer)
    indices = tuple(_qudit_index(tracer, q) for q in qudits)
    if not indices:
        raise CompilationError("move() takes at least one qudit", code="wrong_argument")
    if len(set(indices)) != len(indices):
        twice = sorted({q for q in indices if indices.count(q) > 1})
        raise CompilationError(
            f"move() lists qudit {twice[0]} twice; a statement moves each qudit once",
            code="wrong_argument",
        )
    targets = _sites_known(to, len(indices))
    count = len(held.positions)
    for q, s in zip(indices, targets, strict=True):
        if not 0 <= s < count:
            raise CompilationError(
                f"move(): qudit {q} to site {s}, which the quantum system does not "
                f"have (its sites are 0..{count - 1})",
                code="wrong_argument",
            )
        if q < 0:
            raise CompilationError(
                "move() of a qudit each call of the kernel binds: where it starts depends "
                "on the call; move qudits of the quantum system (static qudits)",
                code="unsupported_construct",
            )
        if q not in held.column:
            raise CompilationError(
                f"move(): qudit {q} has no site in the quantum system; give it one "
                "(PhysicalQudit(..., site=i)) to move it",
                code="wrong_argument",
            )
    name = getattr(line, "name", None) or "the move line"
    paths = held.paths(tracer)
    where = _on(paths, lambda k: f" on path {k + 1} of {len(paths)} after measured ifs")
    moving = dict(zip(indices, targets, strict=True))
    columns = held.column
    shortest = 0.0
    leaves: list[set[int]] = [set() for _ in indices]
    after = []
    for k, path in enumerate(paths):
        at = dict(zip(held.qudits, path, strict=True))
        taken = {s: q for q, s in at.items() if q not in moving}
        for q, s in moving.items():
            other = taken.get(s)
            if other is not None:
                raise CompilationError(
                    f"move() of qudit {q} to site {s}, where qudit {other} sits{where(k)}; "
                    "a site holds one qudit: move it away first, or in the same move",
                    code="wrong_argument",
                )
        need = line.shortest_ns(held.positions, at, dict(moving))
        if not isinstance(need, (int, float)) or not math.isfinite(need) or need < 0:
            raise CompilationError(
                f"{name}.shortest_ns() answered {need!r}; it answers a duration in ns",
                code="wrong_argument",
            )
        shortest = max(shortest, float(need))
        for i, q in enumerate(indices):
            leaves[i].add(at[q])
        row = list(path)
        for q, s in moving.items():
            row[columns[q]] = s
        after.append(tuple(row))
    if duration is None:
        duration = shortest
    elif duration + 1e-9 < shortest:
        from .controller import ControllerLimitError

        raise ControllerLimitError(
            [
                f"a move on {name} lasts {duration:g} ns and the line needs at least "
                f"{shortest:g} ns for it; give duration= at least that, or leave it out"
            ]
        )
    from_sites = tuple(next(iter(s)) if len(s) == 1 else ANY_SITE for s in leaves)
    state = held._one(held._joined((), after), held[0][1])
    if state is not held[0]:
        held._set(tracer, state)
    return from_sites, float(duration)


__all__ = ["ANY_SITE", "MOST_PATHS", "Sites", "moved", "now", "sites", "system_sites"]
