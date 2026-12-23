# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the rounds of a loop kept as one body trace alike, by what a
measured if left: a name or a list place on lines of different channels.

After such an if the name holds one line when the measurement is set and
another when it is not; no operation may be written on it. The tracer
traces a kept loop's body once, as its first round, and a round cannot
carry such a value into the next. A name that enters or leaves the loop on
one is traced again unbound (``PulseIREmitter._roll``): when the body binds
it before reading it, in both arms of its ifs, the loop is kept and the
name is not carried. Otherwise the next round would trace otherwise than
the first, and a loop of at most ``_MOST_WRITTEN_OUT`` rounds is written
out round by round, where each round's operations are checked as the
program writes them. A longer loop is kept with the name carried, which is
refused as an if that leaves it so in a loop always was: its cost does not
grow with the rounds. Nothing here is imported until an if of the trace
leaves such a value (``_Lines.differ``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .ir_builder import LINEAR_TYPES, IRValue

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter, StackVal, _Loop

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
    """False when a later round of *loop*, whose body was traced once,
    would trace otherwise than the first, by a name or a list place an if
    left on lines of different channels. A name that enters or leaves on
    such lines is put in *crossing*: the body is traced again with it
    unbound."""
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed == "carried":
        return True
    now = tracer.locals
    one_arm = getattr(tracer, "_one_arm", None)
    if one_arm:
        for n in entering:
            if n not in now and n not in crossing and _left_apart(one_arm, n):
                # A line or other pulse value an if of the body left
                # without a value: the next round enters without it.
                crossing.append(n)
    if unbound and crossed.__class__ is set:
        for n in crossed:
            if n in unbound and n not in now:
                # Bound in one arm of an if only: the next round's if
                # would join it with what this round left.
                return _written_out(state, loop)
    if slot_changes:
        copies = {id(obj): copy for obj, copy in containers}
        for obj, i, new in slot_changes:
            for v in (new, copies[id(obj)][i]):
                if v.__class__ is IRValue and v.chan is None and v.vtype in LINEAR_TYPES:
                    return _written_out(state, loop)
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
    """The names bound entering a loop whose body left them without a value
    because an if's arms left values it cannot choose between: the next
    round enters without them. Empty unless every name the body left
    without a value is one."""
    one_arm = getattr(tracer, "_one_arm", None)
    now = tracer.locals
    gone = [n for n in entering if n not in now]
    if one_arm and gone and all(_left_apart(one_arm, n) for n in gone):
        return gone
    return []


def _left_apart(one_arm: dict[str, Any], name: str) -> bool:
    from ._settled import _Apart

    where = one_arm.get(name)
    return where is not None and where[0].__class__ is _Apart


def read_first(tracer: PulseIREmitter, loop: _Loop, name: str) -> None:
    """The body of *loop*, traced with *name* unbound, read it before
    binding it."""
    state = _state(tracer)
    crossed = state.get(loop)
    if crossed.__class__ is set and name in crossed:
        _written_out(state, loop)


def as_carried(
    tracer: PulseIREmitter, loop: _Loop, unbound: dict[str, StackVal] | None
) -> dict[str, StackVal] | None:
    """For a loop too long to write out whose rounds would differ: the
    names to leave unbound when it is traced again, with the names and
    places this module looked at carried; else None."""
    state = _state(tracer)
    if state.get(loop) != "long":
        return None
    crossed = state.get((loop,), ())
    state[loop] = "carried"
    return {n: v for n, v in (unbound or {}).items() if n not in crossed}


def _written_out(state: dict[Any, Any], loop: _Loop) -> bool:
    if len(loop.rng) > _MOST_WRITTEN_OUT:
        state[(loop,)] = state.get(loop) or ()
        state[loop] = "long"
    return False


def _state(tracer: PulseIREmitter) -> dict[Any, Any]:
    try:
        return tracer._round_joins
    except AttributeError:
        state: dict[Any, Any] = {}
        tracer._round_joins = state
        return state
