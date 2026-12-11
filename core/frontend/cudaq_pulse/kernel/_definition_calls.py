# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kernel's call of a calibration definition of its quantum system by
name: ``_call_definition("cz", aux, data, amplitude=0.21, plateau=62)``.

The trace fetches the lines the definition gets of each qudit (its drive
line and tone, its readout line and tone, the coupling lines of the qudits
it reaches), as ``get_drive_line`` and the others fetch them, and emits one
``pulse.call`` of the definition's name: its values in the definition's
order, then those lines and tones, in the order the callee step takes them
(``cudaq-pulse/Transforms/Definitions.h``). The call's results are the
lines' next versions, then the definition's measurements, which the call
returns. ``compile`` makes the callee of each definition the module calls
(``PulseModule.resolve_definitions``), as ``pulse.load`` makes it, and the
schedule places the calls and writes them out.

Loaded only by a kernel that calls a definition."""

from __future__ import annotations

from typing import Any

from ..kernel.ir_builder import CompilationError, IRValue

# Per definition text, what a call of it passes and takes.
_SIGNATURES: dict[tuple[str, str], tuple[Any, ...]] = {}


def _signature(name: str, text: str) -> tuple[Any, ...]:
    """(value types, (drives, reads out) per qudit, places of the qudits
    each coupling line reaches, measurements) of the definition *name*."""
    key = (name, text)
    found = _SIGNATURES.get(key)
    if found is None:
        from .._native import _cudaq_pulse_native as native

        try:
            found = tuple(native.definition_signature(name, text))
        except (RuntimeError, ValueError) as error:
            raise CompilationError(str(error), code="wrong_argument") from None
        _SIGNATURES[key] = found
    return found


def _value_names(text: str, name: str) -> list[str]:
    """The names of the definition's value arguments, in order, as its
    text writes them (``%amplitude: f64``)."""
    import re

    head = re.search(
        r"func\.func\s+(?:private\s+)?@[\w.$-]+\s*\((.*?)\)\s*(?:->|attributes|\{)", text, re.S
    )
    if head is None:
        raise CompilationError(f"the definition {name} has no function", code="wrong_argument")
    names = []
    for argument in head.group(1).split(","):
        argument = argument.strip()
        if not argument:
            continue
        arg_name, _, arg_type = argument.partition(":")
        if arg_type.strip() in ("f64", "i64"):
            names.append(arg_name.strip().lstrip("%"))
    return names


def traced_call(
    emitter: Any, call_args: list[Any], kwargs: dict[str, Any], results: bool = False
) -> Any:
    """Emit ``_call_definition(name, *qudits, **values)``; the
    measurements the definition returns: None, one, or a tuple."""
    from ._emitter import _current, _describe
    from ._qudit_handles import _target, qudit_ref

    where = "_call_definition()"
    if not call_args or call_args[0].__class__ is not str:
        got = _describe(call_args[0]) if call_args else "nothing"
        raise CompilationError(
            f'{where} takes the definition\'s name first, as in {where[:-1]}"cz", a, b, ...), '
            f"got {got}",
            code="wrong_argument",
        )
    name = call_args[0]
    qudits = list(call_args[1:])
    target = _target(emitter)
    definitions = {} if target is None else target.mlir_definitions
    text = definitions.get(name)
    if text is None:
        system = "the quantum system" if target is None else f"quantum system {target.name!r}"
        known = ", ".join(sorted(definitions)) or "none"
        raise CompilationError(
            f"{where}: {system} has no definition {name!r} (its definitions: {known})",
            code="wrong_argument",
        )
    value_types, held, coupling, measurements = _signature(name, text)
    if len(qudits) != len(held):
        raise CompilationError(
            f"{where}: the definition {name} takes {len(held)} qudit"
            f"{'' if len(held) == 1 else 's'}, got {len(qudits)}",
            code="wrong_argument",
        )
    for place, qudit in enumerate(qudits):
        if qudit.__class__ is not IRValue or qudit.vtype != "qref":
            ref = qudit_ref(emitter, where[:-2], qudit, place + 2)
            if ref is None:
                raise CompilationError(
                    f"{where}: argument {place + 2} of {name} must be a qudit, "
                    f"got {_describe(qudit)}",
                    code="wrong_argument",
                )
            qudits[place] = ref
    names = _value_names(text, name)
    missing = [n for n in names if n not in kwargs]
    unknown = [n for n in kwargs if n not in names]
    if unknown:
        raise CompilationError(
            f"{where}: the definition {name} takes no value {unknown[0]!r} "
            f"(its values: {', '.join(names) or 'none'})",
            code="wrong_argument",
        )
    if missing:
        raise CompilationError(
            f"{where}: the definition {name} needs the value {missing[0]!r} "
            f"(its values: {', '.join(names)})",
            code="wrong_argument",
        )
    b = emitter.b
    values = []
    for value_name, value_type in zip(names, value_types, strict=True):
        value = kwargs[value_name]
        if value_type == "i64" and value.__class__ is float:
            raise CompilationError(
                f"{where}: {value_name} of {name} is an i64, a whole number, got float {value!r}",
                code="wrong_argument",
            )
        values.append(b._get_numeric_vid(value, value_type))
    lines: list[IRValue] = []
    for qudit, (drives, reads_out) in zip(qudits, held, strict=True):
        if drives or reads_out:
            line, tone = emitter._emit_pulse_call("get_drive_line", [qudit])
            lines += (_current(line), _current(tone))
        if reads_out:
            line, tone = emitter._emit_pulse_call("get_readout_line", [qudit])
            lines += (_current(line), _current(tone))
    if coupling:
        from ._coupling import get_coupling_line

        for places in coupling:
            (line,) = get_coupling_line(emitter, [qudits[p] for p in places])
            lines.append(_current(line))
    made = b.call_definition(name, values, tuple(lines), measurements)
    emitter._lines.rebind_linear(emitter, "call_definition", lines, made[: len(lines)])
    measured = made[len(lines) :]
    if results:
        return measured
    if not measured:
        return None
    return measured[0] if len(measured) == 1 else measured
