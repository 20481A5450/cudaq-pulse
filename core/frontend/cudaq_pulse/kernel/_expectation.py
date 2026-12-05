# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The statement ``expectation(qudit, operator)``, traced.

Loaded when a kernel first makes the statement. It emits one
``simulation.expectation`` that takes the qudit's lines and gives them back, and
gives the kernel a handle (``Expected``): a value only a simulation has,
which the kernel returns and does not compute with. The handle holds the
statement's number and its operator, so what a kernel returns holds the
operators a simulation needs (``runtime._expectations``).

Not built yet, and refused by name: a statement in a loop, in an arm of an
if, in a kernel called with a schedule of its own, or in a program whose idle
windows are replaced. Refused: a qudit named twice. A qudit none of whose
lines is fetched yet is named by index (``simulation.qudits``); the lines
fetched after the statement place it.
"""

from __future__ import annotations

import struct
from typing import Any, NoReturn

from .._errors import CompilationError
from . import _returned as _returned_module
from .ir_builder import IRValue

__all__: list[str] = []

# OpCodes
# [lines n, (in, out, line type) per line, number, the operator's name: its
# length in bytes, then the bytes eight to a word; where a qudit it names has
# no line yet, the count and indices of the qudits it names]
_EXPECTATION = 49

_LINE_TYPE_CODES = {"drive_line": 0, "readout_line": 1}
_WORD = struct.Struct("=q")

_ONLY_SIMULATED = (
    "an expectation gives a value only a simulation has; return it from the kernel and "
    "read it in pulse.simulate(...).returned, do not compute with it"
)


def _refuse(*_: Any) -> NoReturn:
    raise CompilationError(_ONLY_SIMULATED, code="runtime_value")


class Expected:
    """What ``expectation(...)`` gives a kernel: statement *number* of the
    kernel (from 0, in program order) and its *operator*."""

    __slots__ = ("number", "operator")

    def __init__(self, number: int, operator: Any) -> None:
        self.number = number
        self.operator = operator

    def __repr__(self) -> str:
        return f"<expectation {self.number}>"

    def __reduce__(self) -> tuple[Any, ...]:
        return (Expected, (self.number, self.operator))

    # A call of the kernel copies what it returns; it has no simulation.
    __deepcopy__ = __copy__ = _refuse
    __bool__ = __float__ = __int__ = __complex__ = __index__ = _refuse
    __add__ = __radd__ = __sub__ = __rsub__ = __mul__ = __rmul__ = _refuse
    __truediv__ = __rtruediv__ = __floordiv__ = __rfloordiv__ = _refuse
    __mod__ = __rmod__ = __pow__ = __rpow__ = __matmul__ = __rmatmul__ = _refuse
    __neg__ = __pos__ = __abs__ = __round__ = _refuse
    __lt__ = __le__ = __gt__ = __ge__ = __eq__ = __ne__ = _refuse
    __hash__ = object.__hash__


def _not_yet(what: str) -> CompilationError:
    return CompilationError(
        f"expectation {what} is not built yet; take it at the top level of the kernel, "
        "outside loops and ifs",
        code="unsupported_construct",
    )


def traced(emitter: Any, call_args: list[Any]) -> Expected:
    """Emit the statement for *call_args* (qudit, operator) and give its
    handle."""
    if len(call_args) != 2:
        raise CompilationError(
            f"expectation() takes a qudit and an operator, got {len(call_args)} arguments",
            code="wrong_argument",
        )
    qudit, operator = call_args
    named = tuple(qudit) if isinstance(qudit, (tuple, list)) else (qudit,)
    if not named:
        raise CompilationError(
            "expectation() takes a qudit, or a tuple of qudits, first; got an empty "
            f"{type(qudit).__name__}",
            code="wrong_argument",
        )
    for one in named:
        if one.__class__ is not IRValue or one.vtype != "qref":
            raise CompilationError(
                f"expectation() takes a qudit, or a tuple of qudits, first; got "
                f"{type(one).__name__}",
                code="wrong_argument",
            )
    if len({one.vid for one in named}) != len(named):
        raise CompilationError(
            "expectation() names a qudit twice; name each qudit of the operator once",
            code="wrong_argument",
        )
    if not callable(operator) or isinstance(operator, type):
        raise CompilationError(
            "expectation() takes the operator as a function of the qudit's lowering "
            "operator, as lambda a: a.conj().T @ a (the photon number); got "
            f"{type(operator).__name__}",
            code="wrong_argument",
        )
    builder = emitter.b
    if getattr(builder, "_regions", None):
        raise _not_yet("in a loop kept as a loop or in an arm of an if")
    if getattr(builder, "_block_marks", None):
        raise _not_yet("in a kernel called with a schedule of its own")
    if "emit" in vars(builder):
        # Idle replacement records what the builder is given.
        raise _not_yet("in a program whose idle windows are replaced (replace_idle)")
    from ._emitter import _unrolled_loops

    if _unrolled_loops():
        raise _not_yet("in a loop")
    lines = emitter._lines
    values: list[IRValue] = []
    lineless = False
    for one in named:
        before = len(values)
        for fetch in ("get_drive_line", "get_readout_line"):
            held = lines.held.get((one.vid, fetch))
            if held is not None:
                values.append(held.cells[0].value)
        lineless |= len(values) == before
    # A qudit none of whose lines is fetched yet: the statement names its
    # qudits, and the lines fetched after it place it (1801).
    indices: list[int] | None = None
    if lineless:
        known: dict[int, int] = getattr(builder, "_qref_to_qudit", {})
        found = [known.get(one.vid) for one in named]
        indices = [i for i in found if i is not None]
        if len(indices) != len(found):
            raise CompilationError(
                "expectation() of a qudit none of whose lines the program has fetched "
                "before it, in a program whose qudits are given when it runs: fetch one "
                "first, as get_drive_line(q)",
                code="unsupported_construct",
            )
    number = getattr(builder, "expectation_count", 0)
    builder.expectation_count = number + 1
    if number == 0:
        _taking(builder)
    builder.expectation_operators[number] = operator
    name = getattr(operator, "__name__", None) or type(operator).__name__
    symbol = "".join(c if c.isalnum() else "_" for c in name).strip("_") or "operator"
    operands = tuple(values)
    results = _emitted(builder, operands, number, f"{symbol}__{number}", indices)
    lines.rebind_linear(emitter, "expectation", list(operands), results)
    return Expected(number, operator)


class Taken:
    """What a kernel that takes expectations returns, as its program holds
    it: *value*, the description of what the kernel returned (None for
    nothing), and *operators*, the operator of every statement the kernel
    made by its number, returned or not, so that a simulation takes each."""

    __slots__ = ("value", "operators")

    def __init__(self, value: Any, operators: dict[int, Any]) -> None:
        self.value = value
        self.operators = operators

    def __reduce__(self) -> tuple[Any, ...]:
        return (Taken, (self.value, self.operators))

    def __repr__(self) -> str:
        return f"<returned {self.value!r}, expectations {sorted(self.operators)}>"

    # A call of the kernel copies what it returns; it has no simulation.
    __deepcopy__ = __copy__ = _refuse


_TAKING: dict[type, type] = {}


def _taking(builder: Any) -> None:
    """Make *builder*, at its first statement, keep what the trace returns
    as a ``Taken`` holding every statement's operator, which
    ``kernel._returned.described`` describes: the class of a builder of a
    kernel that makes none is left as it is."""
    builder.expectation_operators = {}
    cls = builder.__class__
    taking = _TAKING.get(cls)
    if taking is None:

        def get(self: Any) -> Taken:
            return Taken(self.__dict__.get("_returned_value"), self.expectation_operators)

        def put(self: Any, value: Any) -> None:
            self.__dict__["_returned_value"] = value

        taking = _TAKING[cls] = type(cls.__name__, (cls,), {"returned": property(get, put)})
    builder.__class__ = taking


def _emitted(
    builder: Any,
    operands: tuple[IRValue, ...],
    number: int,
    name: str,
    qudits: list[int] | None = None,
) -> Any:
    """The op's results, its record written by *builder*: here for a packed
    builder, which has no case for the op, so that a program without one
    loads none of this."""
    types = tuple(v.vtype for v in operands)
    if not hasattr(builder, "_record"):
        # The in-memory builder of the tests keeps every op as data.
        attributes: dict[str, Any] = {"number": number, "operator_name": name}
        if qudits is not None:
            attributes["simulation.qudits"] = qudits
        return builder.emit("simulation.expectation", operands, types, attributes)
    vid = builder._next_id
    results = tuple(IRValue(vid + i, vtype) for i, vtype in enumerate(types))
    builder._next_id = vid + len(results)
    encoded = name.encode("utf-8")
    padded = encoded + b"\0" * ((8 - len(encoded) % 8) % 8)
    words = [len(operands)]
    for value, result in zip(operands, results, strict=True):
        words += (value.vid, result.vid, _LINE_TYPE_CODES[value.vtype])
    words += (number, len(encoded))
    words += [_WORD.unpack(padded[i : i + 8])[0] for i in range(0, len(padded), 8)]
    if qudits is not None:
        words += [len(qudits), *qudits]
    builder._record(_EXPECTATION, words)
    return results


def called(qudit: Any, operator: Any) -> Expected:
    """``expectation(qudit, operator)`` called: in a kernel being traced,
    the statement emitted by the trace that runs the call (the innermost);
    anywhere else, the error any kernel op raises outside a kernel."""
    import sys

    from ._emitter import PulseIREmitter

    loop = PulseIREmitter._loop.__code__
    frame: Any = sys._getframe(1)
    while frame is not None:
        if frame.f_code is loop:
            return traced(frame.f_locals["self"], [qudit, operator])
        frame = frame.f_back
    raise CompilationError(
        "expectation() must be called inside a @cudaq_pulse.kernel function",
        code="unsupported_construct",
    )


# kernel._returned.described takes a Taken from here on.
_returned_module._TAKEN = Taken
