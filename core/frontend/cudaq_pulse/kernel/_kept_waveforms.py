# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The waveforms a loop kept as one body leaves on a name it rebinds.

A loop kept as one body carries no waveform from one round to the next:
the scheduler times a drive by the length of its waveform, and a waveform
a loop carries has none it can know. A name the body binds to a waveform
is traced again unbound (``PulseIREmitter._roll``): where the body reads it
before binding it, a round drives the waveform the round before left, and
the first round the one bound before the loop, so the rounds differ; the
loop is written out round by round, as when it is not kept, and a loop of
more than ``_round_joins._MOST_WRITTEN_OUT`` rounds is refused, as writing it out would
make its cost grow with the rounds. Where the body binds it before it reads
it, the loop is kept and the name is not carried: after the loop it holds
the waveform its last round made, made again after the loop from the same
numbers, where those are known outside the loop. Nothing here is imported
until a body leaves a name on a waveform it made.
"""

from __future__ import annotations

import sys
from typing import TYPE_CHECKING, Any

from .._errors import _hide
from .ir_builder import IRValue
from .packed_ir_builder import _MAX_PAYLOAD, _WF_NAMES

if TYPE_CHECKING:
    from ._emitter import PulseIREmitter, StackVal, _Loop

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


def left(
    name: str,
    value: IRValue,
    before: dict[str, StackVal],
    stale: list[Any],
    crossing: list[str],
) -> None:
    """*value*, a waveform the body made, is what a trace of a loop's body
    left on *name* (``_emitter._stale_names``, called by the roll): entering
    with a value, the name is traced again unbound (*crossing*); else, where
    *value* can be made again after the loop, it is not carried (*stale*,
    whose ``value`` makes it). Else it is carried, as before."""
    if name in before:
        crossing.append(name)
        return
    # The roll that traced the body, and where its trace began.
    roll = sys._getframe(2).f_locals
    tracer = roll["self"]
    checkpoint = roll["checkpoint"]
    record = _record(tracer.b, checkpoint[0], value.vid, checkpoint[1])
    if record is not None:
        stale.append((name, _MadeAgain(tracer, record, value)))


def read_first(
    tracer: PulseIREmitter, loop: _Loop, prog: Any, for_idx: int, name: str, value: Any
) -> None:
    """A loop whose body reads *name* and then binds it again, which held
    *value* entering the loop: where *value* is a waveform, written out
    round by round, or refused where it is long
    (``_round_joins.written_out``)."""
    if value.__class__ is not IRValue or value.vtype != "waveform":
        return
    from ._round_joins import written_out

    written_out(
        loop,
        prog,
        for_idx,
        f"each round drives the waveform {name!r} held as the round began, which the round "
        "before it bound, and the first round the one bound before the loop; a loop kept as "
        "one body cannot carry a waveform from one round to the next, as the length of each "
        "drive must be known",
    )


def _record(builder: Any, start: int, vid: int, first: int) -> list[int] | None:
    """The record that makes the waveform *vid*, at *start* or after it in
    *builder*'s buffer, when it is one of a waveform function (not of the
    algebra of waveforms nor of samples) whose numbers are each a constant
    or a value made before *first*; else None."""
    buf = builder._buf
    end = builder._cur
    p = start
    while p < end:
        header = buf[p]
        length = (header >> 8) & 0xFF
        if length == _MAX_PAYLOAD:
            size = 2 + buf[p + 1]
        else:
            size = 1 + length
            if length and buf[p + 1] == vid and (header & 0xFF) in _WF_NAMES:
                mask = header >> 16
                k = 1
                while mask >> k:
                    if (mask >> k) & 1 and buf[p + 1 + k] >= first:
                        return None
                    k += 1
                return list(buf[p : p + size])
        p += size
    return None


class _MadeAgain:
    """In place of the channel of a name a loop kept as one body leaves on
    an old value: ``value`` is the waveform *record* made after the loop,
    as the name's value there."""

    __slots__ = ("tracer", "record", "made")

    def __init__(self, tracer: PulseIREmitter, record: list[int], made: IRValue) -> None:
        self.tracer = tracer
        self.record = record
        self.made = made

    @property
    def value(self) -> IRValue:
        tracer = self.tracer
        b = tracer.b
        vid = b._next_id
        b._next_id = vid + 1
        b._op_count += 1
        record = self.record
        record[1] = vid
        b._put(record)
        durations = tracer._durations
        duration = durations.get(self.made.vid)
        if duration is not None:
            durations[vid] = duration
        return IRValue(vid, "waveform")
