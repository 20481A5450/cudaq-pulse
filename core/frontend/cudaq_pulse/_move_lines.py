# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``MoveLine``: a line of a controller that carries qudits between sites.

Loaded the first time ``cudaq_pulse.controller.MoveLine`` is read, a
controller is given ``move_lines``, or a kernel takes a move line, so that a
program without moves imports none of it.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from ._errors import InvalidTypeError, InvalidValueError

__all__ = ["MoveLine"]


class MoveLine:
    """A line of a controller that carries qudits from the sites they sit
    at to other sites of the quantum system (``Controller(move_lines=[...])``).
    A kernel takes it with ``get_move_line()``, or ``get_move_line(line=name)``
    among several, and carries qudits with ``move(line, *qudits, to=...)``.

    The line states its own rules through two methods the compiler calls
    with plain data, and nothing else about it is read:

    - ``shortest_ns(positions, at, moving)``: the shortest duration, in ns,
      of a move that carries each qudit of ``moving`` (qudit index -> the
      site it is carried to) while every qudit sits where ``at`` says (qudit
      index -> site); ``positions`` gives each site's position, by site
      index, as ``(x, y)`` or ``(x, y, z)`` in um. It raises
      ``ControllerLimitError`` naming the line's rule for a move the line
      cannot make at all. A move given a shorter ``duration=`` is a
      ``ControllerLimitError``; a move given none lasts this long, rounded
      up to a whole cycle.
    - ``path(start, end, s)``: where a qudit carried from position *start*
      to position *end* is at the fraction *s* (0 to 1) of the move's
      duration. By default a straight line at constant speed.

    ``MoveLine`` itself has no rule: give a line by a subclass that defines
    ``shortest_ns`` (and ``path`` where the motion is not straight at
    constant speed). ``name`` is how a kernel names the line among several
    (``None``: the only one).
    """

    __slots__ = ("_name",)

    def __init__(self, *, name: str | None = None) -> None:
        if name is not None and (name.__class__ is not str or not name):
            raise InvalidTypeError(f"MoveLine name= is a non-empty str or None, got {name!r}")
        self._name = name

    @property
    def name(self) -> str | None:
        """How a kernel names the line (``get_move_line(line=name)``), or ``None``."""
        return self._name

    def shortest_ns(
        self,
        positions: Sequence[Sequence[float]],
        at: Mapping[int, int],
        moving: Mapping[int, int],
    ) -> float:
        """The shortest duration in ns of a move that carries each qudit of
        *moving* to its site there, every qudit sitting where *at* says;
        raises ``ControllerLimitError`` for a move the line cannot make."""
        from ._errors import UnsupportedError

        raise UnsupportedError(
            f"{type(self).__name__} states no rule for a move: a move line is a subclass "
            "of MoveLine that defines shortest_ns(positions, at, moving)"
        )

    def path(self, start: Sequence[float], end: Sequence[float], s: float) -> tuple[float, ...]:
        """Where a qudit carried from *start* to *end* is at the fraction
        *s* of the move's duration: on the straight line between them, at
        constant speed."""
        return tuple(a + (b - a) * s for a, b in zip(start, end, strict=True))

    def __repr__(self) -> str:
        named = "" if self._name is None else f"name={self._name!r}"
        return f"{type(self).__name__}({named})"


def move_lines(value: Any) -> tuple[MoveLine, ...]:
    """``Controller.move_lines`` as a tuple of ``MoveLine``, names unique."""
    if isinstance(value, (str, bytes, Mapping, MoveLine)) or not isinstance(value, Iterable):
        raise InvalidTypeError(f"Controller.move_lines is a list of MoveLine, got {value!r}")
    lines = tuple(value)
    for index, line in enumerate(lines):
        if not isinstance(line, MoveLine):
            raise InvalidTypeError(
                f"Controller.move_lines[{index}] is not a MoveLine: {line!r}; a move line is "
                "a subclass of cudaq_pulse.controller.MoveLine that states its rules"
            )
        if type(line).shortest_ns is MoveLine.shortest_ns:
            raise InvalidTypeError(
                f"Controller.move_lines[{index}] ({line!r}) states no rule for a move: a move "
                "line is a subclass of MoveLine that defines shortest_ns(positions, at, moving)"
            )
    names = [line.name for line in lines if line.name is not None]
    if len(names) != len(set(names)):
        twice = next(n for n in names if names.count(n) > 1)
        raise InvalidValueError(f"Controller.move_lines names the line {twice!r} twice")
    return lines


def lines_of(machine: Any) -> list[MoveLine]:
    """The move lines of the control system a program is compiled for
    (*machine*, ``ControlSystem._machine``), controller after controller:
    a move line's index in the program is its place here."""
    controller = getattr(machine, "controller", None)
    if controller is not None:
        controllers: Sequence[Any] = (controller,)
    else:
        system = getattr(machine, "_system", None)
        controllers = () if system is None else system.controllers
    return [line for controller in controllers for line in controller.move_lines]


def find(machine: Any, name: str | None) -> tuple[int, MoveLine]:
    """The index and line ``get_move_line(line=name)`` takes on the control
    system *machine* stands for: the one named *name*, or with no name the
    only one."""
    from ._errors import CompilationError

    lines = lines_of(machine)
    if not lines:
        raise CompilationError(
            "get_move_line(): the control system has no move line; give a controller "
            "move_lines=[...] (a MoveLine that states its rules), and compile for it",
            code="control_system",
        )
    if name is None:
        if len(lines) > 1:
            named = [line.name for line in lines]
            raise CompilationError(
                f"get_move_line(): the control system has {len(lines)} move lines; name one "
                f"with get_move_line(line=...): {named!r}",
                code="control_system",
            )
        return 0, lines[0]
    for index, line in enumerate(lines):
        if line.name == name:
            return index, line
    from ._errors import _closest

    known = [line.name for line in lines if line.name is not None]
    close = _closest(name, known)
    hint = f" (did you mean {close!r}?)" if close else ""
    raise CompilationError(
        f"get_move_line(): the control system has no move line {name!r}{hint}; it has {known!r}",
        code="control_system",
    )


def reaching(lines: Sequence[Sequence[Any]], machine: Any) -> frozenset[int]:
    """The indices, among a scheduled program's *lines* (``site_tree``'s),
    of the drive lines that reach qudits while they are carried: those of
    the control system's drive lines that say so (``reaches_moving``). The
    one set the time check, the idle windows and the check of a fill take."""
    reach: set[int] = set()
    controller = getattr(machine, "controller", None)
    if controller is not None:
        controllers: Sequence[Any] = (controller,)
    else:
        system = getattr(machine, "_system", None)
        controllers = () if system is None else system.controllers
    for held in controllers:
        for line in held.drive_lines:
            if getattr(line, "reaches_moving", False):
                reach.update(line.qudits)
    if not reach:
        return frozenset()
    return frozenset(
        index
        for index, entry in enumerate(lines)
        if entry[0] == "drive" and isinstance(entry[1], int) and entry[1] in reach
    )


def named(lines: Sequence[Sequence[Any]], machine: Any) -> list[tuple[Any, ...]]:
    """*lines* (``site_tree``'s) with each move line's name, where it has
    one, for the messages: ``("move", index, name)``."""
    found = lines_of(machine)
    out: list[tuple[Any, ...]] = []
    for entry in lines:
        if entry[0] == "move" and 0 <= entry[1] < len(found) and found[entry[1]].name:
            out.append(("move", entry[1], found[entry[1]].name))
        else:
            out.append(tuple(entry))
    return out


def confirm(module: Any, machine: Any, clock_ghz: float) -> None:
    """Check scheduled *module*, which takes a move line, against where its
    qudits are over time (``_sites_time.confirm``)."""
    from ._sites_time import confirm as confirmed

    try:
        lines, tree = module.site_tree()
    except RuntimeError as error:
        if "pulse.call" not in str(error):
            raise
        from ._errors import UnsupportedError

        raise UnsupportedError(
            "a program that moves qudits and keeps a called kernel as one call (pulse.call) "
            "is not supported yet: where its qudits are over time is checked on a program "
            "whose calls are written out"
        ) from None
    confirmed(
        named(lines, machine),
        tree,
        reaches_moving=reaching(lines, machine),
        clock_ghz=clock_ghz,
    )


def latest_end(module: Any) -> int:
    """The latest end, in cycles, of the moves and the waits on move lines
    of scheduled *module*, over every round of the loops around them and
    both arms of every if: what no event lists."""
    lines, tree = module.site_tree()
    moving = {index for index, entry in enumerate(lines) if entry[0] == "move"}
    end = 0

    def walk(nodes: Sequence[Any], trips: tuple[int, ...]) -> None:
        nonlocal end
        for node in nodes:
            kind = node[0]
            if kind == "for":
                if node[1] > 0:
                    walk(node[2], (*trips, int(node[1])))
            elif kind == "if":
                walk(node[1], trips)
                walk(node[2], trips)
            elif kind in ("move", "wait") and node[2] in moving:
                start, duration, shifts = node[4], node[5], node[6]
                if start is None or duration is None or None in shifts:
                    continue
                last = start + sum(
                    (n - 1) * shift for n, shift in zip(trips, shifts, strict=True) if shift > 0
                )
                end = max(end, last + duration)

    walk(tree, ())
    return end
