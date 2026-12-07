# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first rounds of a range() loop of many rounds that the tracer writes
out (``_emitter._watched``): where each of them traced as many operations,
a loop whose rounds would take the trace past its limit (compile's
``max_traced_operations``) is refused as its first rounds end, with the
estimate, rather than once the trace reaches the limit. Loaded with the
first such loop the tracer writes out."""

from __future__ import annotations

import operator
from collections.abc import Iterator
from typing import Any

# The rounds compared before the loop's operations are estimated.
ROUNDS = 4

_END = object()


def rounds(rng: range, frame: Any) -> Iterator[Any]:
    """The rounds of *rng*, whose loop the tracer's *frame* writes out: its
    first ``ROUNDS``, counted; then the loop takes the range's own iterator
    back, and where they show its rounds pass the limit, the next operation
    the round writes stops the trace, in the round, where the loop is
    named."""
    from ._emitter import PulseIREmitter

    it = iter(rng)
    if frame.f_code is not PulseIREmitter._loop.__code__:
        yield from it
        return
    held = frame.f_locals
    loop = held["loop"]
    builder: Any = held["self"].b
    most = getattr(builder, "max_operations", None)
    seen: list[int] = []
    while most is not None:
        seen.append(builder._op_count)
        if len(seen) > ROUNDS:
            break
        value = next(it, _END)
        if value is _END:
            return
        yield value
    loop.it = it
    if most is not None:
        per = seen[1] - seen[0]
        if per > 0 and all(b - a == per for a, b in zip(seen, seen[1:], strict=False)):
            if seen[-1] + per * operator.length_hint(it) > most:
                builder.estimated = per
                builder._cap = builder._cur
    value = next(it, _END)
    if value is not _END:
        yield value
