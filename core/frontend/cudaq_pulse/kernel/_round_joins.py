# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Whether the rounds of a loop kept as one body trace alike, by what a
measured if left: a name or list place on lines of different channels, or a
name bound in one arm only.

The tracer traces a kept loop's body once, as its first round. An if in the
body, or before the loop, may leave a later round a value the first did not
see; the loop is then written out, where every round's ifs and operations
are checked as the program writes them. Nothing here is imported until an if
of the process leaves such a value (``_emitter._ROUNDS_MAY_DIFFER``).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from .ir_builder import LINEAR_TYPES, IRValue

if TYPE_CHECKING:
    from . import _bytecode_normalize as bc
    from ._emitter import PulseIREmitter, StackVal


# Whether every round of a rolled loop traces as the first did, by what an
# if in the body or before the loop left: False when a later round would
# trace otherwise, and the loop is written out, where each round's ifs and
# operations are checked as the program writes them. A name or list place
# on a line or tone of no channel (a measured if bound it to different
# lines in its arms) cannot be carried into the next round: a name that
# enters or leaves on one is put in *crossing*, and the loop rolls only if
# the body binds it before reading it; a list place written out. A name
# traced unbound for that (*unbound*) that the body binds in one arm of an
# if only, and a name with no value before the loop that the body binds in
# one arm only and then binds again: the next round's if joins the value
# from before with the arm's, which the first did not.
def rounds_alike(
    tracer: PulseIREmitter,
    prog: bc.DecodedCode,
    for_idx: int,
    exit_idx: int,
    delta: dict[str, IRValue],
    entering: dict[str, StackVal],
    unbound: dict[str, StackVal] | None,
    slot_changes: list[tuple[Any, int, IRValue]] | None,
    containers: list[tuple[Any, Any]],
    crossing: list[str],
) -> bool:
    now = tracer.locals
    if unbound and not all(map(now.__contains__, unbound)):
        return False
    one_arm = getattr(tracer, "_one_arm", None)
    if one_arm:
        for name, where in one_arm.items():
            if (
                where[0] is prog
                and for_idx < where[1] < exit_idx
                and name in now
                and name not in entering
                and not _joined_alike(where[2], now[name])
            ):
                return False
    if slot_changes:
        copies = {id(obj): copy for obj, copy in containers}
        for obj, i, new in slot_changes:
            for v in (new, copies[id(obj)][i]):
                if v.__class__ is IRValue and v.chan is None and v.vtype in LINEAR_TYPES:
                    return False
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
    return True


# Whether the next round's if joins *arm*, what an arm left on a name, with
# *other*, what the round before left on it, as it joins any two such
# values: two numbers, two values of one kind of pulse value (lines of one
# kind, measurement results). Any other pair it may refuse.
def _joined_alike(arm: Any, other: Any) -> bool:
    return _join_kind(arm) is not None and _join_kind(arm) == _join_kind(other)


def _join_kind(value: Any) -> str | None:
    cls = value.__class__
    if cls is bool or cls is int or cls is float:
        return "number"
    if cls is IRValue:
        vtype = value.vtype
        if vtype in ("f64", "i64"):
            return "number"
        return None if vtype in ("qref", "waveform") else vtype
    return None
