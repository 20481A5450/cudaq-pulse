# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The simulation of a program that takes expectations
(``expectation(qudit, operator)`` in its kernel).

Loaded when such a program is first simulated: the walk of a program without
expectations refuses it (``simulate._ExpectationsHeldError``) before anything is
evolved, and ``simulate._simulate_lowered`` hands it here with the same
arguments. The state is evolved from one expectation's time to the next; at
each, ``tr(O rho)`` is taken with ``O`` the operator's matrix at the
simulated levels of its qudit, put on the whole register. The values are
kept on the result for ``result.returned`` (``runtime._returned``).

Built so far: the density matrix on the CPU, for a program that takes its
expectations at the top level of its kernel and makes no measurement and no
classical call. Everything else is refused by name.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._errors import ExecutionError, InvalidValueError, UnsupportedError
from ..compiler import _LISTED_EVENTS
from ..kernel._expectation import Expected
from ._attributes import _level_attributes, _target_attributes
from .simulate import (
    Branch,
    SimulationResult,
    _CpuBackend,
    _initial_state,
    _thermal_state,
)

__all__: list[str] = []


def _not_yet(what: str) -> UnsupportedError:
    return UnsupportedError(f"a program that takes an expectation is not simulated {what} yet")


def operators_of(spec: Any, found: dict[int, Any]) -> dict[int, Any]:
    """The operator of each expectation the description *spec* of what a
    kernel returns holds, by the statement's number."""
    if spec.__class__ is Expected:
        found[spec.number] = spec.operator
    elif isinstance(spec, (tuple, list)):
        for item in spec:
            operators_of(item, found)
    elif isinstance(spec, dict):
        for item in spec.values():
            operators_of(item, found)
    else:
        items = getattr(spec, "items", None)
        if items.__class__ is tuple:
            operators_of(items, found)
    return found


def matrix(operator: Any, levels: int, number: int) -> Any:
    """The matrix *operator* gives at *levels*, checked: square of the
    qudit's levels, finite."""
    lowering = np.diag(np.sqrt(np.arange(1, levels, dtype=float)), 1).astype(np.complex128)
    try:
        value = np.asarray(operator(lowering), dtype=np.complex128)
    except Exception as error:
        raise InvalidValueError(
            f"expectation {number}: the operator failed on the lowering operator of "
            f"{levels} levels: {error}"
        ) from error
    if value.shape != (levels, levels):
        raise InvalidValueError(
            f"expectation {number}: the operator gives a matrix of shape {value.shape}; "
            f"its qudit is simulated with {levels} levels, so it must give "
            f"{levels} x {levels}"
        )
    if not np.all(np.isfinite(value)):
        raise InvalidValueError(
            f"expectation {number}: the operator gives a matrix with an entry that is not finite"
        )
    return value


def _on_register(single: Any, mode: int, dims: tuple[int, ...]) -> Any:
    """*single*, an operator on mode *mode*, on the whole register (mode 0
    the least significant digit)."""
    full: Any = np.ones((1, 1), dtype=np.complex128)
    for m in reversed(range(len(dims))):
        full = np.kron(full, single if m == mode else np.eye(dims[m]))
    return full


def simulated(
    lowered: Any,
    target: Any,
    *,
    levels: Any,
    initial_state: Any,
    shots_count: int | None,
    seed: int | None,
    backend: str,
    t_start: float,
    t_end: float | None,
    dt_ns: float,
    integrator: str,
    clock_ghz: float,
    dephasing: str,
    handlers: Any,
    readout: str,
    branches: Any,
) -> SimulationResult:
    """``simulate()`` of *lowered*, a program that takes expectations, on
    *target*, with the arguments ``_simulate_lowered`` gives its model."""
    compiled = lowered
    if backend != "cpu":
        raise _not_yet("on the GPU (backend='gpu')")
    if tuple(getattr(compiled, "classical", ())):
        raise _not_yet("with classical calls")
    if readout != "ideal":
        raise _not_yet(f"with readout={readout!r}")
    if branches != "all":
        raise _not_yet(f"with branches={branches!r}")
    arguments = list(compiled.arguments)
    for v in arguments:
        if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
            arguments = compiled._checked_arguments()
            break
    if compiled.waits is not None:
        module = compiled._concrete()
    elif compiled.carriers:
        from .._programs import _placement

        module = _placement(compiled) if compiled.arguments else compiled._concrete()
    else:
        module = compiled._module
    if compiled.runtime_selects:
        raise _not_yet("with values a measurement selects")
    events = module.event_tree(_LISTED_EVENTS)
    if events.__class__ is not list:
        raise _not_yet("with this many events")
    if any(kind == "readout" for kind, *_ in events):
        raise _not_yet("in a program that measures")
    qudits = compiled.qudits
    spec = getattr(qudits, "returns", None)
    operators = operators_of(spec, {})
    stops = module.expectations()
    for number, name, qudit, start in stops:
        if number not in operators:
            raise UnsupportedError(
                f"expectation {number} ({name}) is not among what the kernel returns, or the "
                "program was read from a pickle or a text that does not hold its operator; "
                "return what expectation() gives from the kernel, and simulate the program "
                "the kernel compiled"
            )
        if qudit not in qudits:
            raise ExecutionError(
                f"expectation {number} is of qudit {qudit}, which is not simulated"
            )
        if start < 0:
            raise ExecutionError(f"expectation {number} is not placed in time")

    mode = {q: i for i, q in enumerate(qudits)}
    dims, level_fields = _level_attributes(target, qudits, levels)
    base = _target_attributes(
        target,
        qudits,
        integrator=integrator,
        dephasing=dephasing,
        levels=level_fields,
        module=module,
    )
    if t_end is None:
        ends = [
            start + length
            for _, _, _, start, length in events
            if start is not None and length is not None
        ]
        t_end = max(ends, default=0) / clock_ghz
    if t_end < t_start:
        raise InvalidValueError(f"t_end ({t_end}) must not precede t_start ({t_start})")
    dim = math.prod(dims)
    state = _initial_state(initial_state, dim)
    if initial_state is None:
        state = _thermal_state(target, qudits, dims, state)
    engine = _CpuBackend(module, dims, dt_ns, base, compiled._lock, arguments)
    state = engine.prepare(state)

    values: dict[int, Any] = {}
    t = t_start
    for number, _, qudit, start in sorted(stops, key=lambda stop: (stop[3], stop[0])):
        time = start / clock_ghz
        if time > t_end:
            continue
        if time > t:
            state = engine.evolve(state, [], t, time)
            t = time
        m = mode[qudit]
        single = matrix(operators[number], dims[m], number)
        rho = engine.density(state)
        value = complex(np.trace(_on_register(single, m, dims) @ rho) / np.trace(rho))
        values[number] = value.real if np.allclose(single, single.conj().T) else value
    if t_end > t:
        state = engine.evolve(state, [], t, t_end)

    rho = np.asarray(engine.density(state), dtype=np.complex128)
    records = None
    if shots_count is not None:
        records = np.zeros((shots_count, 0), dtype=np.int64)
    result = SimulationResult(
        density_matrix=rho,
        dims=dims,
        qudits=qudits,
        measurements=[],
        branches=[Branch((), float(np.real(np.trace(rho))))],
        records=records,
        times_ns=(t_start, t_end),
        _states=[state],
    )
    result.__dict__["_expected"] = values
    return result


def returned_means(result: SimulationResult, shots: int | None) -> Any:
    """``result.returned`` of a result that holds expectation values: shaped
    as the kernel's ``return``, each expectation its value, a number the
    kernel returned an array that repeats it once per shot (*shots*), or
    the number itself without shots."""
    values = result.__dict__["_expected"]
    spec = getattr(result.qudits, "returns", None)

    def shaped(item: Any) -> Any:
        kind = item.__class__
        if kind is Expected:
            value = values.get(item.number)
            if value is None:
                raise ExecutionError(
                    f"result.returned reads expectation {item.number} of the kernel, which "
                    "this simulation's window ends before; lengthen t_end, or leave it out "
                    "to simulate to the end of the program"
                )
            return value
        if kind is tuple or kind is list:
            return kind(shaped(i) for i in item)
        if kind is dict:
            return {key: shaped(i) for key, i in item.items()}
        if kind in (bool, int, float, complex):
            return item if shots is None else np.full(shots, item)
        if hasattr(item, "items") and hasattr(item, "kind"):
            raise _not_yet("where the kernel also returns a measurement")
        return item

    return shaped(spec)
