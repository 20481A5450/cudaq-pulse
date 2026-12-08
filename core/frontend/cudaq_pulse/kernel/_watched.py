# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The first rounds of a range() loop of many rounds that the tracer writes
out (``_emitter._watched``). Where the loop's body is plain, so that every
round traces as many operations as the next, and its first rounds show its
rounds would take the trace past its limit (compile's
``max_traced_operations``), the trace is refused as those rounds end, with
the projected total, rather than once it reaches the limit. Any other loop
is held to the stop at the limit. Loaded with the first such loop the tracer
writes out."""

from __future__ import annotations

import operator
import types
from typing import Any

from . import _bytecode_normalize as bc

# The rounds compared before the loop's operations are projected.
ROUNDS = 4

_END = object()

# What a plain body may run: no jump but the one back to its header, no
# return, raise, attribute (and so method) or nested loop.
_PLAIN = frozenset(
    {
        bc.LOAD_FAST,
        bc.STORE_FAST,
        bc.LOAD_CONST,
        bc.LOAD_GLOBAL,
        bc.LOAD_DEREF,
        bc.CALL,
        bc.CALL_KW,
        bc.BINARY,
        bc.UNARY,
        bc.NOT,
        bc.COMPARE,
        bc.IS,
        bc.CONTAINS,
        bc.SUBSCR,
        bc.BUILD_TUPLE,
        bc.BUILD_LIST,
        bc.BUILD_SLICE,
        bc.BUILD_STRING,
        bc.POP_TOP,
        bc.COPY,
        bc.SWAP,
        bc.CONVERT,
        bc.FORMAT,
        bc.JUMP,
    }
)


def _named(value: Any) -> bool:
    """Whether *value*, which a plain body names, cannot run code of the
    kernel's own: not a function or kernel it calls into (the pulse ops,
    types and built-ins can)."""
    if value is _END or not callable(value):
        return True
    if isinstance(value, (type, types.BuiltinFunctionType)):
        return True
    return isinstance(value, types.FunctionType) and value.__module__.startswith("cudaq_pulse")


def _plain(held: dict[str, Any], header: int) -> bool:
    """Whether the body of the loop at *header* in the tracer's frame
    (*held*, its locals) is plain: it cannot stop early (break, return), take
    another path from round to round (a Python-level conditional jump), or
    call into a function of the kernel's own, which could do either."""
    instrs = held["prog"].instrs
    end = instrs[header][1][0]
    names = held["local_vars"]
    closures = held["closures"]
    found = held["fn_globals"]
    for op, arg in instrs[header + 1 : end]:
        if op not in _PLAIN or (op is bc.JUMP and arg != header):
            return False
        if op is bc.LOAD_FAST and not _named(names.get(arg, _END)):
            return False
        if op is bc.LOAD_DEREF and not _named(names.get(arg, closures.get(arg, _END))):
            return False
        if op is bc.LOAD_GLOBAL and not _named(found.get(arg, _END)):
            return False
    return True


def rounds(loop: Any, it: Any, frame: Any) -> Any:
    """The rounds of *loop* from *it*, the range's own iterator, which the
    tracer's *frame* writes out: its first ``ROUNDS`` counted where its body
    is plain, then the loop takes *it* back. Where they show its rounds take
    the trace past the limit, the next operation the round writes stops the
    trace, in the round, where the loop is named."""
    held = frame.f_locals
    builder: Any = held["self"].b
    most = getattr(builder, "max_operations", None)
    seen: list[int] = []
    inlined = False
    if most is not None and _plain(held, held["pc"] - 1):
        # Whether its rounds run a function or kernel of the kernel's own,
        # however reached (a subscript, getattr): the tracer notes each it
        # enters on the builder (_emitter.PulseIREmitter._inline_helper).
        before = getattr(builder, "inlined", False)
        builder.inlined = False
        try:
            while True:
                seen.append(builder._op_count)
                if len(seen) > ROUNDS:
                    break
                value = next(it, _END)
                if value is _END:
                    return
                yield value
        finally:
            inlined = builder.inlined
            builder.inlined = before or inlined
    loop.it = it
    if seen and most is not None and not inlined:
        per = seen[1] - seen[0]
        if per > 0 and all(b - a == per for a, b in zip(seen, seen[1:], strict=False)):
            projected = seen[-1] + per * operator.length_hint(it)
            if projected > most:
                builder.estimated = (loop, per, projected)
                builder._cap = builder._cur
    value = next(it, _END)
    if value is not _END:
        yield value
