# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the rounds of a loop kept as one body trace alike, by what a
measured if left: a name or a list place on lines of different channels.

After such an if the name holds one line when the measurement is set and
another when it is not; no operation may be written on it. The tracer
traces a kept loop's body once, as its first round, and a round cannot
carry such a value into the next. A name that enters or leaves the loop on
one is traced again unbound (``PulseIREmitter._roll``), as the next round
enters: when the body binds it before reading it, the loop is kept and the
name is not carried. (So is a name the body leaves without a value:
``PulseIREmitter._rebound``, ``left_apart``.) Otherwise the next round would trace
otherwise than the first, and the loop is written out round by round, where
each round is checked as the program writes it. For a name or place on
lines, a loop of more than ``_MOST_WRITTEN_OUT`` rounds is instead kept
with the name carried, which is refused as an if that leaves it so in a
loop always was: its cost does not grow with the rounds. Nothing here is
imported until an if of the trace leaves such a value (``_Lines.differ``),
or a name an if left without a value is read (``one_arm_only``).
"""

from __future__ import annotations

from numbers import Number
from typing import TYPE_CHECKING, Any

from .._errors import CompilationError
from .ir_builder import LINEAR_TYPES, IRValue

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter, StackVal, _Loop, _UndefinedLocalError

# The most rounds of a loop written out for a name or place left on lines
# of different channels.
_MOST_WRITTEN_OUT = 1024


def rounds_alike(
    tracer: PulseIREmitter,
    loop: _Loop,
    delta: dict[str, IRValue],
    entering: dict[str, StackVal],
    unbound: dict[str, StackVal] | None,
    slot_changes: list[tuple[Any, int, IRValue]] | None,
    containers: list[tuple[Any, Any]],
    crossing: list[str],
) -> bool:
    """False, with *crossing* emptied, when a later round of *loop*, whose
    body was traced once, would trace otherwise than the first. A name
    that enters or leaves on lines of different channels is put in
    *crossing*: the body is traced again with it unbound."""
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed == "carried":
        return True
    now = tracer.locals
    if unbound and crossed.__class__ is set:
        for n in crossed:
            if n in unbound and n not in now:
                # Bound in one arm of an if only: the next round's if
                # would join it with what this round left.
                return _written_out(state, loop, crossing)
    if slot_changes:
        copies = {id(obj): copy for obj, copy in containers}
        for obj, i, new in slot_changes:
            for v in (new, copies[id(obj)][i]):
                if v.__class__ is IRValue and v.chan is None and v.vtype in LINEAR_TYPES:
                    return _written_out(state, loop, crossing)
    mixed = None
    for n, v in delta.items():
        old = entering.get(n, v)
        if (
            old is not v
            and old.__class__ is IRValue
            and (v.chan is None or old.chan is None)
            and v.vtype in LINEAR_TYPES
            and old.vtype in LINEAR_TYPES
            and n not in crossing
        ):
            crossing.append(n)
            if mixed is None:
                mixed = crossed if crossed.__class__ is set else set()
                state[loop] = mixed
            mixed.add(n)
    return True


def left_apart(tracer: PulseIREmitter, entering: dict[str, StackVal]) -> list[str]:
    """The names of Python values bound entering a loop whose body left
    them without a value because an if's arms left values it cannot choose
    between (``_settled.apart``): the next round enters without them, and
    the body is traced again with them unbound. Empty unless every name
    the body left without a value is one."""
    from ._settled import _Apart

    one_arm = getattr(tracer, "_one_arm", None)
    now = tracer.locals
    gone = [n for n in entering if n not in now]
    if one_arm and gone:
        for n in gone:
            where = one_arm.get(n)
            if where is None or where[0].__class__ is not _Apart:
                return []
        return gone
    return []


def as_carried(
    tracer: PulseIREmitter,
    loop: _Loop,
    unbound: dict[str, StackVal] | None,
    crossing: list[str],
) -> dict[str, StackVal] | None:
    """For a loop that is not kept, too long to write out, whose rounds
    would differ by a name or place on lines: the names to leave unbound
    when it is traced again, with those names and places carried; else
    None. That is so where its first trace found it so, or where a trace
    with such names unbound failed (it read one before binding it) and has
    no other names to trace again."""
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed.__class__ is set and not crossing and unbound:
        if any(n in unbound for n in crossed):
            _written_out(state, loop, crossing)
            crossed = state.get(loop)
    if crossed != "long":
        return None
    carried = state.get((loop,), ())
    state[loop] = "carried"
    return {n: v for n, v in (unbound or {}).items() if n not in carried}


def written_out(loop: _Loop, prog: Any, for_idx: int, why: str) -> None:
    """A loop whose rounds differ, which the tracer writes out round by
    round: refused instead where its rounds, times those of the loops
    around it being written out (``_written_around``), are more than
    ``_MOST_WRITTEN_OUT``, as the cost would grow with them; *why* says
    why its rounds differ. A loop of few rounds and calls (``_few``) is
    not refused. In
    the trace of a loop around it, that loop is written out, and this one
    met again in its rounds."""
    rounds = len(loop.rng)
    if _few(prog, for_idx, rounds):
        # The default unroll threshold writes it out as it is.
        return
    if rounds > _MOST_WRITTEN_OUT:
        total, around = rounds, ""
    else:
        total, at = rounds, []
        for trips, where in _written_around(loop, prog):
            total *= trips
            at.append(f"{where} ({trips:,} rounds)")
        if total <= _MOST_WRITTEN_OUT:
            return
        around = f", inside loops written out at {', '.join(at)}: {total:,} rounds in all"
    import sys

    from ._emitter import PulseIREmitter
    from ._host_state import ChangesStateError

    # The roll of a loop around this one, above this one's on the stack.
    roll = PulseIREmitter._roll.__code__
    caller: Any = sys._getframe(1)
    while caller is not None:
        if caller.f_code is roll and caller.f_locals.get("loop") is not loop:
            raise ChangesStateError
        caller = caller.f_back
    line = prog.location(for_idx)[1]
    at_line = f" at line {line}" if line else ""
    whose = "the loop's rounds" if not around else "the rounds in all"
    raise CompilationError(
        f"{why}, so the rounds of the loop{at_line} differ: a loop kept as one body traces "
        f"its body once for every round. Give an unroll_threshold above {whose} times the "
        "loop's calls to write it out round by round (at most "
        f"{_MOST_WRITTEN_OUT} rounds in all are written out without one); this loop has "
        f"{rounds:,}{around}",
        code="unsupported_construct",
    )


def _written_around(loop: _Loop, prog: Any) -> list[tuple[int, str]]:
    """The loops around *loop*, of *prog*, written out now as (rounds,
    where), in the traces of the functions on the stack
    (``PulseIREmitter._loop``): those over a Python iterable, and those
    over a range whose rounds differ; a loop the unroll threshold writes
    out has few rounds and calls, and is not counted."""
    import operator
    import os
    import sys

    from . import _bytecode_normalize as bc
    from ._emitter import PulseIREmitter, _Loop, _Unrolled

    code = PulseIREmitter._loop.__code__
    file = prog.location(0)[0]
    found: list[tuple[int, str]] = []
    seen: set[int] = set()
    caller: Any = sys._getframe(2)
    while caller is not None:
        if caller.f_code is code:
            local = caller.f_locals
            at, index, tracer = local["prog"], local["pc"] - 1, local["self"]
            own, ends = (at.base, at.ends()) if isinstance(at, bc.Region) else (at, ())
            headers = [
                i
                for i, (op, arg) in enumerate(own.instrs[: index + 1])
                if op is bc.FOR_ITER and i <= index < arg[0] and i not in ends
            ]
            loops = [v for v in tracer.stack if type(v) is _Loop or type(v) is _Unrolled]
            if len(loops) != len(headers):
                caller = caller.f_back
                continue
            for v, header in zip(loops, headers, strict=True):
                if v is loop or id(v) in seen:
                    continue
                seen.add(id(v))
                if isinstance(v, _Unrolled):
                    trips = v.count + max(operator.length_hint(v.it, 0), 0)
                elif v.rolled is not False:
                    continue
                else:
                    trips = len(v.rng)
                    exit_idx, unrolled = own.instrs[header][1]
                    if (
                        not tracer._can_roll
                        or unrolled
                        or _few(at, header, trips)
                        or tracer._unrolls(v, at, header, exit_idx)
                    ):
                        continue
                where, line = at.location(header)[:2]
                name = f"line {line}"
                if where != file:
                    name += f" of {os.path.basename(where)}"
                found.append((trips, name))
        caller = caller.f_back
    return found


def _few(prog: Any, header: int, rounds: int) -> bool:
    """Whether the loop at *header* of *prog* has rounds and calls few
    enough that the default unroll threshold writes it out (a larger
    one, too): any unroll threshold writes it out at about the same cost,
    and its rounds do not count toward ``_MOST_WRITTEN_OUT`` (so kept and
    unrolled at the default, a program is refused alike)."""
    from . import _bytecode_normalize as bc
    from ._unroll import DEFAULT_UNROLL_THRESHOLD

    if rounds > DEFAULT_UNROLL_THRESHOLD:
        return False
    calls = (bc.CALL, bc.CALL_KW, bc.CALL_EX)
    body = prog.instrs[header + 1 : prog.instrs[header][1][0]]
    return rounds * max(sum(op in calls for op, _ in body), 1) <= DEFAULT_UNROLL_THRESHOLD


def _written_out(state: dict[Any, Any], loop: _Loop, crossing: list[str]) -> bool:
    crossing.clear()
    if len(loop.rng) > _MOST_WRITTEN_OUT:
        crossed = state.get(loop)
        state[(loop,)] = crossed if crossed.__class__ is set else ()
        state[loop] = "long"
    return False


def one_arm_entered(tracer: PulseIREmitter, name: str) -> None:
    """A measurement-conditioned if bound *name* in one arm only. Where
    that is in the body of a loop traced with *name* unbound although it
    had a value entering the loop (``PulseIREmitter._roll``, on the stack
    here), after the if *name* holds the value of the arm or the value the
    round before left, so each round leaves it otherwise than the first;
    unless the body binds it again, the rounds differ (``rounds_alike``).
    Traced with it carried, the body of a loop too long to write out
    leaves it without a value: a read of it is refused, with that reason."""
    import sys

    from ._emitter import PulseIREmitter

    roll = PulseIREmitter._roll.__code__
    caller: Any = sys._getframe(1)
    while caller is not None:
        if caller.f_code is roll:
            local = caller.f_locals
            unbound = local.get("unbound")
            if unbound and name in unbound and local.get("self") is tracer:
                _entered_unbound(tracer, local["loop"], name, unbound[name])
        caller = caller.f_back


def _entered_unbound(tracer: PulseIREmitter, loop: _Loop, name: str, value: Any) -> None:
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed == "carried":
        # Its reasons are a DecodedCode or an object with its location.
        one_arm: dict[str, tuple[Any, int]] = tracer._one_arm
        where = one_arm.get(name)
        if where is not None and where[0].__class__ is not _Kept:
            # A number or a waveform an if chooses: written out, its values
            # would grow by one a round, past the most a choice holds.
            # (A bool and a NumPy scalar of a number are numbers.)
            chosen = isinstance(value, Number) or (
                value.__class__ is IRValue and value.vtype in ("f64", "i64", "waveform")
            )
            one_arm[name] = (_Kept(name, loop, where, chosen), 0)
    elif crossed is None or crossed.__class__ is set:
        if crossed is None:
            crossed = set()
            state[loop] = crossed
        crossed.add(name)
        tracer._lines.differ = True


class _Kept:
    """In place of the function a name bound in one arm only is noted with
    (``PulseIREmitter._undefined``): the reason a name an if of a loop too
    long to write out bound in one arm only, which had a value entering
    the loop, has none after it."""

    __slots__ = ("name", "loop", "where", "chosen")

    def __init__(self, name: str, loop: _Loop, where: tuple[Any, int], chosen: bool) -> None:
        self.name = name
        self.loop = loop
        self.where = where
        self.chosen = chosen

    def location(self, index: int) -> Any:
        from ._emitter import _MAX_CHOICE_VALUES, _UndefinedLocalError

        prog, at = self.where
        line = prog.location(at)[1]
        name = self.name
        if self.chosen:
            # As the loop written out is refused, past its first rounds: the
            # value an if chooses holds one value per combination of the
            # outcomes of each round's if.
            e = CompilationError(
                f"the value the measurement-conditioned if at line {line} chose for {name!r} "
                f"would have more than {_MAX_CHOICE_VALUES} values, one for each combination "
                "of measurement outcomes it depends on; use it inside the arms of the ifs "
                "instead",
                code="limit_exceeded",
            )
            error = _UndefinedLocalError(name, str(e))
            error.__dict__.update(e.__dict__)
            raise error from None
        raise _UndefinedLocalError(
            name,
            f"{name!r} is assigned in only one arm of the measurement-conditioned if at line "
            f"{line}, in a loop of {len(self.loop.rng):,} rounds kept as one body, so the loop "
            "cannot carry it from one iteration to the next: after each round it holds the "
            "value of that arm or the value the round before left, which a loop kept as one "
            "body has no value for; assign it in both arms, or give an unroll_threshold above "
            "the loop's rounds times its calls to write the loop out round by round (a loop of "
            f"at most {_MOST_WRITTEN_OUT} rounds is written out without one)",
        )


# By loop, what this module found of its rounds: the names it traces again
# unbound, "long", or "carried"; on the tracer from the first look on.
def _state(tracer: PulseIREmitter) -> dict[Any, Any]:
    try:
        state: dict[Any, Any] = getattr(tracer, "_round_joins")  # noqa: B009
    except AttributeError:
        state = {}
        setattr(tracer, "_round_joins", state)  # noqa: B010
    return state


def one_arm_only(name: str, where: tuple[Any, int]) -> _UndefinedLocalError:
    """The error for reading *name*, which a measurement-conditioned if
    (*where*: its function's code and its branch) bound in one arm only, or
    whose arms left it values the if cannot choose between (*where* holds
    a ``_settled._Apart``: its error is raised here)."""
    from ._emitter import _UndefinedLocalError

    prog, index = where
    line = prog.location(index)[1]
    return _UndefinedLocalError(
        name,
        f"{name!r} is assigned in only one arm of the measurement-conditioned if "
        f"at line {line} and has no value before it, so it has no value after the "
        "if when the other arm runs; assign it in both arms, or before the if",
    )
