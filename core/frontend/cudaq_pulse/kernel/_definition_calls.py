# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``call(name, *qudits, **values)``: a kernel runs a calibration definition
of its quantum system by name.

The trace fetches the lines the definition plays on of each qudit (its drive
line and tone, its readout line and tone, the coupling lines of the qudits
it reaches), as ``get_drive_line`` and the others fetch them, and writes
one ``pulse.call`` of the definition's name: its values in the definition's
order, then those lines and tones, in the order the callee step takes them
(``cudaq-pulse/Transforms/Definitions.h``). What the call passes and takes
comes from that step, for the lines the control system has for each qudit
(the extension's ``definition_signature``). The call's results are the
lines' next versions, then the definition's measurements, which it returns.

A number the kernel gives a value is a value of the program named
``<qudits>.<definition>.<value>`` (``X2__D4.cz.amplitude``): an ``f64``
that sets no length is a float parameter of the module, which ``rebind``
changes; a length (an ``i64``, or an ``f64`` the definition waits or plays
for) is put in, and ``rebind`` compiles the kernel again with the new
number (``Recompile``). A float argument of the kernel keeps its name.

``compile`` makes the callee of each definition the module calls
(``PulseModule.resolve_definitions``), as ``pulse.load`` makes it, and the
schedule places the calls and writes them out.

Loaded only by a kernel that calls a definition."""

from __future__ import annotations

import math
from contextvars import ContextVar
from typing import Any

from .ir_builder import (
    AnswerValue,
    CompilationError,
    IRValue,
    Parameter,
    Selection,
    is_symbolic,
    parameter_names,
)

# Per (definition, text, lines), what a call of it passes and takes.
_SIGNATURES: dict[tuple[str, str, tuple[tuple[bool, bool], ...]], tuple[Any, ...]] = {}

# The numbers a compile again for a rebind gives lengths a call names
# (Recompile.again), by name.
_LENGTHS: ContextVar[dict[str, int | float] | None] = ContextVar("call_lengths", default=None)

_WHERE = "call()"


def _signature(name: str, text: str, lines: tuple[tuple[bool, bool], ...]) -> tuple[Any, ...]:
    """(values as (name, type, sets a length), (passes drive, passes
    readout) per qudit, the places of the qudits each coupling line reaches,
    readouts, the readout of each measurement returned) of *name*."""
    key = (name, text, lines)
    found = _SIGNATURES.get(key)
    if found is None:
        from .._native import _cudaq_pulse_native as native

        try:
            found = tuple(native.definition_signature(name, text, list(lines)))
        except (RuntimeError, ValueError) as error:
            raise CompilationError(f"{_WHERE}: {error}", code="wrong_argument") from None
        _SIGNATURES[key] = found
    return found


def _lines(emitter: Any, carriers: list[int]) -> tuple[tuple[bool, bool], ...]:
    """Per qudit, whether the control system has a drive line and a
    readout line for it; empty where it has both for every qudit."""
    machine = emitter.b.machine
    if machine is None:
        return ()
    from .._calibration_definitions import lines_of

    known = tuple(c if c >= 0 else 0 for c in carriers)
    lines = lines_of(known, machine)
    if not lines:
        return ()
    if any(c < 0 for c in carriers):
        raise CompilationError(
            f"{_WHERE}: the kernel's qudits are bound at each call, and the control system "
            "does not give every qudit a drive line and a readout line, so the lines the "
            "definition plays on are not known while the kernel compiles; compile the kernel "
            "for its qudits (no Qudit annotation)",
            code="wrong_argument",
        )
    return tuple((bool(d), bool(r)) for d, r in lines)


def _labels(emitter: Any, target: Any, carriers: list[int], qudits: list[IRValue]) -> str | None:
    """The qudits' labels joined by ``__``: the locus a number of the call
    is named after; None where a qudit is bound at each call."""
    if target is None or any(c < 0 for c in carriers):
        return None
    handles = target.qudits
    described = target._description.qudits
    labels = []
    for carrier in carriers:
        handle = handles[carrier]
        label = described[handle.index].label
        labels.append(label or f"q{handle.index}")
    return "__".join(labels)


def _line_of_call() -> str:
    """Where the call being traced is, as ``line N``."""
    from ._emitter import tracing_frames

    frames = tracing_frames()
    if not frames:
        return "a call"
    prog, index = frames[0]
    return f"the call at line {prog.location(index)[1]}"


def _number(value: Any, value_name: str, definition: str, kind: str) -> int | float:
    """The literal *value* of a call as an ``int`` or a finite ``float``."""
    import operator

    cls = value.__class__
    if cls is bool or type(value).__name__ == "bool_" or isinstance(value, (str, bytes, complex)):
        raise CompilationError(
            f"{_WHERE}: {value_name} of {definition} is a number, got "
            f"{type(value).__name__} {value!r}",
            code="wrong_argument",
        )
    if kind == "i64":
        if cls is float or not hasattr(value, "__index__"):
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is an i64, a whole number, got "
                f"{type(value).__name__} {value!r}",
                code="wrong_argument",
            )
        return operator.index(value)
    if not hasattr(value, "__float__"):
        raise CompilationError(
            f"{_WHERE}: {value_name} of {definition} is a number, got "
            f"{type(value).__name__} {value!r}",
            code="wrong_argument",
        )
    number = float(value)
    if not math.isfinite(number):
        raise CompilationError(
            f"{_WHERE}: {value_name} of {definition} is {number}; a value is a finite number",
            code="wrong_argument",
        )
    return number


def traced(emitter: Any, call_args: list[Any]) -> tuple[Any, ...]:
    """``call(name, *qudits, **values)`` as the tracer hands it over: its
    values, if any, last (``_moves.Keywords``); the definition's
    measurements."""
    from ._moves import Keywords

    kwargs: dict[str, Any] = {}
    if call_args and call_args[-1].__class__ is Keywords:
        kwargs = dict(call_args[-1])
        call_args = call_args[:-1]
    return tuple(traced_call(emitter, call_args, kwargs, results=True))


def _record_call(
    b: Any,
    name: str,
    values: list[int],
    lines: tuple[IRValue, ...],
    measurements: int,
    readouts: int,
) -> tuple[IRValue, ...]:
    """The builder's record of a ``pulse.call`` of the definition *name*:
    the value ids, then the lines and tones it takes; its results are a new
    version of each line and tone, then *measurements* measurements. The
    definition makes *readouts* readouts, numbered among the kernel's."""
    import struct

    from .packed_ir_builder import _CALL_DEFINITION

    vid = b._next_id
    count = len(lines)
    results = tuple(IRValue(vid + i, line.vtype) for i, line in enumerate(lines)) + tuple(
        IRValue(vid + count + k, "measurement") for k in range(measurements)
    )
    b._next_id = vid + len(results)
    b._op_count += 1
    raw = name.encode("utf-8")
    padded = raw + b"\0" * ((8 - len(raw) % 8) % 8)
    words = [struct.unpack("=q", padded[i : i + 8])[0] for i in range(0, len(padded), 8)]
    pairs: list[int] = []
    for line, result in zip(lines, results, strict=False):
        pairs += (line.vid, result.vid)
    b._record(
        _CALL_DEFINITION,
        [
            len(raw),
            len(values),
            count,
            measurements,
            readouts,
            *values,
            *pairs,
            *(r.vid for r in results[count:]),
            *words,
        ],
    )
    b.definition_calls = True
    return results


def traced_call(
    emitter: Any, call_args: list[Any], kwargs: dict[str, Any], results: bool = False
) -> Any:
    """Emit ``call(name, *qudits, **values)``; the measurements the
    definition returns: None, one, or a tuple (with *results*, always the
    tuple)."""
    from ._emitter import _current, _describe
    from ._qudit_handles import _target, qudit_ref

    if not call_args or call_args[0].__class__ is not str:
        got = _describe(call_args[0]) if call_args else "nothing"
        raise CompilationError(
            f'{_WHERE} takes the definition\'s name first, as in call("cz", a, b, ...), got {got}',
            code="wrong_argument",
        )
    name = call_args[0]
    qudits = list(call_args[1:])
    b = emitter.b
    if not hasattr(b, "_record"):
        raise CompilationError(
            f"{_WHERE} of {name}: this program is traced apart (lines of several sample "
            "rates, or a broadcast line), which does not run definitions yet",
            code="unsupported_construct",
        )
    target = _target(emitter)
    definitions = {} if target is None else target.mlir_definitions
    text = definitions.get(name)
    if text is None:
        system = "the quantum system" if target is None else f"quantum system {target.name!r}"
        known = ", ".join(sorted(definitions)) or "none"
        raise CompilationError(
            f"{_WHERE}: {system} has no definition {name!r} (its definitions: {known})",
            code="wrong_argument",
        )
    for place, qudit in enumerate(qudits):
        if qudit.__class__ is not IRValue or qudit.vtype != "qref":
            ref = qudit_ref(emitter, "call", qudit, place + 2)
            if ref is None:
                raise CompilationError(
                    f"{_WHERE}: argument {place + 2} of {name} must be a qudit, "
                    f"got {_describe(qudit)}",
                    code="wrong_argument",
                )
            qudits[place] = ref
    indices: dict[int, int] = b._qref_to_qudit
    carriers = [indices.get(q.vid, -1) for q in qudits]
    lines = _lines(emitter, carriers)
    # The qudit count first: lines are given per qudit of the definition.
    value_rows, held, coupling, readouts, returned = _signature(name, text, ())
    if len(qudits) != len(held):
        raise CompilationError(
            f"{_WHERE}: the definition {name} takes {len(held)} qudit"
            f"{'' if len(held) == 1 else 's'}, got {len(qudits)}",
            code="wrong_argument",
        )
    if len({q.vid for q in qudits}) != len(qudits):
        raise CompilationError(f"{_WHERE}: {name} got the same qudit twice", code="wrong_argument")
    if lines:
        value_rows, held, coupling, readouts, returned = _signature(name, text, lines)
    names = [row[0] for row in value_rows]
    unknown = [n for n in kwargs if n not in names]
    if unknown:
        raise CompilationError(
            f"{_WHERE}: the definition {name} takes no value {unknown[0]!r} "
            f"(its values: {', '.join(names) or 'none'})",
            code="wrong_argument",
        )
    missing = [n for n in names if n not in kwargs]
    if missing:
        raise CompilationError(
            f"{_WHERE}: the definition {name} needs the value {missing[0]!r} "
            f"(its values: {', '.join(names)})",
            code="wrong_argument",
        )
    locus = _labels(emitter, target, carriers, qudits)
    values = [
        _value(b, name, locus, value_name, kind, length, kwargs[value_name])
        for value_name, kind, length in value_rows
    ]
    passed: list[IRValue] = []
    for qudit, (drive_line, readout_line) in zip(qudits, held, strict=True):
        if drive_line:
            line, tone = emitter._emit_pulse_call("get_drive_line", [qudit])
            passed += (_current(line), _current(tone))
        if readout_line:
            line, tone = emitter._emit_pulse_call("get_readout_line", [qudit])
            passed += (_current(line), _current(tone))
    if coupling:
        from ._coupling import get_coupling_line

        for places in coupling:
            (line,) = get_coupling_line(emitter, [qudits[p] for p in places])
            passed.append(_current(line))
    made = _record_call(b, name, values, tuple(passed), len(returned), readouts)
    emitter._lines.rebind_linear(emitter, "call", passed, made[: len(passed)])
    measured = made[len(passed) :]
    if not b._regions:
        # Numbered among the kernel's readouts, as readout() numbers its own.
        first = b._n_readouts
        for result, readout in zip(measured, returned, strict=True):
            if readout >= 0:
                b.readouts[result.vid] = first + readout
    b._n_readouts += readouts
    if results:
        return measured
    if not measured:
        return None
    return measured[0] if len(measured) == 1 else measured


def _value(
    b: Any,
    definition: str,
    locus: str | None,
    value_name: str,
    kind: str,
    length: bool,
    value: Any,
) -> int:
    """The id of the value *value_name* a call of *definition* passes."""
    if (
        is_symbolic(value)
        or isinstance(value, (Selection, AnswerValue))
        or value.__class__ is IRValue
    ):
        if value.__class__ is IRValue:
            raise CompilationError(
                f"{_WHERE}: {value_name} of {definition} is a number, got a {value.vtype}",
                code="wrong_argument",
            )
        if length and is_symbolic(value):
            # A length is known while the kernel compiles.
            b.structural.update(parameter_names(value))
        return b._get_numeric_vid(value, kind)  # type: ignore[no-any-return]
    number = _number(value, value_name, definition, kind)
    if locus is None:
        # Qudits bound at each call: no locus names it.
        return b._get_numeric_vid(number, kind)  # type: ignore[no-any-return]
    named = f"{locus}.{definition}.{value_name}"
    put_in = length or kind == "i64"
    if put_in:
        # A rebind of a length compiles the kernel again with its number.
        given = _LENGTHS.get()
        if given is not None and named in given:
            number = given[named]
    kept: dict[str, tuple[int | float, str, Any]] = b.__dict__.setdefault("call_values", {})
    where = _line_of_call()
    held = kept.get(named)
    if held is not None:
        if held[0] != number or type(held[0]) is not type(number):
            raise CompilationError(
                f"{_WHERE}: {named} is {held[0]!r} in {held[1]} and {number!r} in {where}; "
                "a value a call names has one number in a program: give both calls the same "
                "number, or pass it as an argument of the kernel",
                code="wrong_argument",
            )
    if put_in:
        if held is None:
            kept[named] = (number, where, None)
        return b._get_numeric_vid(number, kind)  # type: ignore[no-any-return]
    if held is None:
        # A float parameter of the module after the kernel's own.
        parameters: dict[str, Parameter] = b.__dict__.setdefault("call_parameters", {})
        index = len(b.locate_structural) + len(parameters)
        held = kept[named] = (number, where, Parameter(named, index, "f64"))
        parameters[named] = held[2]
    return b._get_parameter_base_vid(held[2], "f64")  # type: ignore[no-any-return]


def built(
    builder: Any,
    buf: Any,
    target: Any,
    parameters: tuple[str, ...],
    name: str,
    slots: int,
    freq: Any,
    readout_freqs: Any,
) -> tuple[Any, tuple[str, ...]]:
    """The module of a trace that calls definitions, and its float
    parameters: the kernel's, then the numbers its calls name. The
    schedule makes the callee of each definition it calls, for the lines
    the control system has of each qudit."""
    from .._native import _cudaq_pulse_native as native

    named = tuple(vars(builder).get("call_parameters", ()))
    every = (*parameters, *named)
    module = native.PulseModuleBuilder().build_from_packed(
        buf,
        target.clock_ghz,
        builder.qudit_count,
        freq,
        list(every),
        ["f64"] * len(every),
        name=name,
        slot_count=slots,
        readout_freqs=readout_freqs,
    )
    lines: list[tuple[bool, bool]] = []
    machine = builder.machine
    if machine is not None and not slots:
        from .._calibration_definitions import lines_of

        lines = lines_of(tuple(range(builder.qudit_count)), machine)
    module.resolve_definitions(dict(target.mlir_definitions), lines)
    return module, every


def finished(
    lowered: Any,
    builder: Any,
    fn: Any,
    trace_args: Any,
    own: tuple[str, ...],
    target: Any,
    options: Any,
    max_duration_cycles: int | None,
) -> Any:
    """*lowered*, the program of a trace that calls definitions, as one
    that holds the numbers its calls name: a float one is a value of the
    program, which a call of the kernel gives after the kernel's own, and a
    length one is put in, which ``rebind`` compiles the kernel again for.
    Itself where its calls name no number."""
    kept: dict[str, tuple[int | float, str, Any]] = vars(builder).get("call_values", {})
    if not kept:
        return lowered
    floats = tuple(float(kept[n][0]) for n in vars(builder).get("call_parameters", ()))
    lengths = {n: number for n, (number, _, param) in kept.items() if param is None}
    cls = _called_class(type(lowered))
    from .._named_values import _copied

    program: Any = cls.__new__(cls)
    for slot in _copied(type(lowered)):
        try:
            setattr(program, slot, getattr(lowered, slot))
        except AttributeError:
            pass
    program._fixed = lengths
    program._reload = (
        Recompile(fn, trace_args, own, target, options, max_duration_cycles) if lengths else None
    )
    program._defaults = floats
    program._own = len(own)
    if not own and floats:
        # No value of the kernel's own: a call of it is the program with the
        # numbers its calls name.
        return program._with_values(())
    return program


# By class of program, its class that holds the numbers its calls name.
_CALLED: dict[type, Any] = {}


def _called_class(base: Any) -> Any:
    cls = _CALLED.get(base)
    if cls is None:

        def _with_values(self: Any, values: Any) -> Any:
            # A call of the kernel gives its own values; the numbers the
            # calls name follow them.
            if len(values) == self._own:
                values = (*values, *self._defaults)
            return base._with_values(self, values)

        cls = _CALLED[base] = type(
            f"_Called{base.__name__.lstrip('_')}",
            (base,),
            {
                "__slots__": ("_fixed", "_reload", "_defaults", "_own"),
                "__module__": __name__,
                "__qualname__": f"_Called{base.__name__.lstrip('_')}",
                "_with_values": _with_values,
            },
        )
    return cls


class Recompile:
    """What a ``rebind`` of a length a call names compiles the kernel again
    with (``_named_values.rebind`` calls ``again``)."""

    __slots__ = ("fn", "trace_args", "own", "target", "options", "longest")

    def __init__(
        self,
        fn: Any,
        trace_args: Any,
        own: tuple[str, ...],
        target: Any,
        options: Any,
        longest: int | None,
    ) -> None:
        self.fn = fn
        self.trace_args = list(trace_args)
        self.own = own
        self.target = target
        self.options = options
        self.longest = longest

    def again(self, numbers: dict[str, int | float]) -> Any:
        """The program the kernel compiles to with *numbers* for the
        lengths its calls name, given every value of the program by name."""
        from ..compiler import build

        token = _LENGTHS.set(dict(numbers))
        try:
            lowered, builder = build(
                self.fn,
                list(self.trace_args),
                self.own,
                self.target,
                self.options,
                max_duration_cycles=self.longest,
            )
        finally:
            _LENGTHS.reset(token)
        generic = lowered.generic
        names = generic.parameters
        program = generic.bind([numbers[n] for n in names]) if names else generic
        if builder.returned is not None:
            # What the kernel returns, described for the new program.
            from ._kernel import _return_spec

            _return_spec(builder, program, self.fn)
        return program
