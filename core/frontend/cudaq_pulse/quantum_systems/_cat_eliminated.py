# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CatModel(buffer="eliminated")``: each buffer left out of the simulation.

A buffer that loses its photons much faster than the pump and its drive
move them follows them: with ``F`` the operator the buffer's raising
operator multiplies in the Hamiltonian (``H = F b^dagger + F^dagger b +
...``: the pump's ``g2 a^2`` and the drive's ``eps_d``), and Gamma the
decay rate of the buffer's 0-1 coherence, the buffer sits at ``b = -i F /
Gamma``, and the storage loses photon pairs through the jump operator
``sqrt(kappa_b) F / Gamma`` (``2 (g2 a^2 + eps_d) / sqrt(kappa_b)`` for a
buffer without pure dephasing: ``kappa_2 = 4 g2^2 / kappa_b``). ``F`` is
read from the same lowered program the full model simulates, at each
step, so a pump or a drive that changes in time changes the jump operator
with it.

The register is the program's qudits without the buffers, simulated as a
density matrix with fixed RK4 steps on the CPU. A program that measures,
calls classical code, takes expectations or reads out with errors is
refused, as is a term that reaches a buffer and is neither its drive nor
the pump (a detuning, a coupling to another qudit).
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from .._errors import InvalidValueError, UnsupportedError
from .._native._cudaq_pulse_native import evaluate_callback
from ..compiler import _LISTED_EVENTS, ScheduledEvent
from ..runtime import _propagate
from ..runtime import simulate as _simulate
from ..runtime._attributes import _level_attributes
from ..runtime._coupled import _Mapping, mapped_step

# Matrix elements of a buffer's factor at most this far from zero count as zero.
_ZERO = 1e-12


def _refused(what: str) -> UnsupportedError:
    return UnsupportedError(
        f'CatModel(buffer="eliminated") does not simulate {what}; simulate it with the buffer '
        'modeled (CatModel(..., buffer="modeled"))'
    )


def simulate_eliminated(compiled: Any, target: Any, mapping: Any = None, **options: Any) -> Any:
    """The simulation of *compiled* on *target* with each buffer of
    ``target.model`` left out; *options* are ``simulate``'s."""
    system = compiled.quantum_system if mapping is None else mapping
    if options.get("backend", "cpu") != "cpu":
        raise _refused("on the GPU backend")
    if options.get("shots_count") is not None:
        raise _refused("shots")
    if options.get("readout", "ideal") != "ideal":
        raise _refused("readout errors")
    if getattr(compiled, "classical", ()):
        raise _refused("a program with classical calls")
    model = target.model
    qudits: tuple[int, ...] = compiled.qudits
    buffers = {b: s for s, b in model.cats.items()}
    for q in qudits:
        if q in buffers and buffers[q] not in qudits:
            raise InvalidValueError(
                f"the program drives buffer {q} without its storage {buffers[q]}, so nothing "
                "is left of it once the buffer is left out"
            )
    kept = tuple(q for q in qudits if q not in buffers)
    if not kept:
        raise InvalidValueError(
            "the program uses only buffers; with them left out nothing is simulated"
        )
    module = compiled._concrete() if compiled.arguments else compiled._module
    if module.next_measurement([]) is not None:
        raise _refused("a program that measures")
    dims, level_fields = _level_attributes(target, qudits, options["levels"])
    base = (
        "{"
        + target._simulation_attributes(
            qudits,
            integrator=options.get("integrator", "rk4"),
            dephasing=options.get("dephasing", "t2_star"),
            levels=level_fields,
            module=module,
        )
        + "}"
    )
    modes = {q: i for i, q in enumerate(qudits)}
    buffer_modes = {modes[b] for b in buffers if b in modes}
    reduced = {modes[q]: i for i, q in enumerate(kept)}
    small = tuple(dims[modes[q]] for q in kept)
    dim = math.prod(small)

    t_start = float(options.get("t_start", 0.0))
    t_end = options.get("t_end")
    clock_ghz = float(options["clock_ghz"])
    if t_end is None:
        t_end = _latest_end(module) / clock_ghz
    t_end = float(t_end)
    if t_end < t_start:
        raise InvalidValueError(f"t_end ({t_end}) must not precede t_start ({t_start})")

    given = options.get("initial_state")
    rho = _simulate._initial_state(given, dim)
    if given is None:
        rho = _simulate._thermal_state(target, kept, small, rho)
    if rho.ndim == 1:
        rho = np.outer(rho, rho.conj())
    rho = np.asarray(rho, dtype=np.complex128)

    if t_end > t_start:
        rho = _evolve(
            module,
            system,
            compiled,
            base,
            rho,
            (t_start, t_end),
            float(options["dt_ns"]),
            1.0 / clock_ghz,
            small,
            reduced,
            buffer_modes,
        )
    return _simulate.SimulationResult(
        density_matrix=rho,
        dims=small,
        qudits=kept,
        measurements=[],
        branches=[_simulate.Branch((), float(np.real(np.trace(rho))))],
        records=None,
        times_ns=(t_start, t_end),
        _states=[rho],
    )


def _latest_end(module: Any) -> float:
    """The latest end, in cycles, of the program's timed events."""
    events = module.event_tree(_LISTED_EVENTS)
    if events.__class__ is list:
        return float(
            max(
                (s + n for _, _, _, s, n in events if s is not None and n is not None),
                default=0,
            )
        )
    from .._loops import Schedule

    end = Schedule(events[0], ScheduledEvent).latest_end(timed_only=True)
    return float(end or 0)


def _factor(data: Any, d: int) -> Any:
    values = np.asarray(data, dtype=float)
    return (values[0::2] + 1j * values[1::2]).reshape((d, d), order="F")


def _operator(factors: list[Any], reduced: dict[int, int], small: tuple[int, ...]) -> Any:
    """The product of *factors* on the register without the buffers."""
    return _simulate._full_operator([(reduced[mode], d, data) for mode, d, data in factors], small)


def _evolve(
    module: Any,
    system: Any,
    compiled: Any,
    base: str,
    rho: Any,
    span: tuple[float, float],
    dt_ns: float,
    cycle_ns: float,
    small: tuple[int, ...],
    reduced: dict[int, int],
    buffer_modes: set[int],
) -> Any:
    t0, t1 = span
    steps = max(1, math.ceil((t1 - t0) / dt_ns - 1e-9))
    mapped = _Mapping(module, system)
    with compiled._lock:
        mapped.set_attributes(base, _simulate._interval_attributes([], t0, t1, steps))
        _, hamiltonian, collapse, *_ = mapped.operator_program([])
    h_ns = mapped_step(mapped.fastest, dt_ns, cycle_ns, t0, t1)
    steps = max(1, math.ceil((t1 - t0) / h_ns - 1e-9))
    h = (t1 - t0) / steps
    dim = math.prod(small)

    static = np.zeros((dim, dim), dtype=np.complex128)
    driven: list[tuple[int, Any, Any]] = []
    # Per buffer mode: its static part of F, and its driven parts.
    raised_static: dict[int, Any] = {
        m: np.zeros((dim, dim), dtype=np.complex128) for m in buffer_modes
    }
    raised: dict[int, list[tuple[int, Any, Any]]] = {m: [] for m in buffer_modes}
    for re, im, kind, params, factors in hamiltonian:
        on_buffer = [f for f in factors if f[0] in buffer_modes]
        if on_buffer and not kind and re == 0.0 and im == 0.0:
            continue
        if not on_buffer:
            op = _operator(factors, reduced, small)
            if kind:
                start, end = _propagate.support(params)
                if end > t0 and start < t1:
                    driven.append((kind, params, op))
            else:
                static += (re + 1j * im) * op
            continue
        mode = _buffer_mode(on_buffer)
        buffer_factor = _product(on_buffer)
        up = _raising(buffer_factor, "a term of the Hamiltonian")
        if up == 0.0:
            continue  # its b part: the conjugate of a b^dagger part
        rest = [f for f in factors if f[0] not in buffer_modes]
        op = up * _operator(rest, reduced, small)
        if kind:
            start, end = _propagate.support(params)
            if end > t0 and start < t1:
                raised[mode].append((kind, params, op))
        else:
            raised_static[mode] += (re + 1j * im) * op

    jumps: list[Any] = []
    gain: dict[int, float] = {}
    coherence: dict[int, float] = dict.fromkeys(buffer_modes, 0.0)
    lost: dict[int, float] = dict.fromkeys(buffer_modes, 0.0)
    for re, im, _, _, factors in collapse:
        on_buffer = [f for f in factors if f[0] in buffer_modes]
        if not on_buffer:
            jumps.append((re + 1j * im) * _operator(factors, reduced, small))
            continue
        if len(on_buffer) != len(factors):
            raise _refused("a decay that reaches a buffer and another qudit")
        mode = _buffer_mode(on_buffer)
        c = (re + 1j * im) * _product(on_buffer)
        lost[mode] += abs(c[0, 1]) ** 2
        coherence[mode] += 0.5 * (abs(c[0, 1]) ** 2 + abs(c[1, 1] - c[0, 0]) ** 2)
    for mode in buffer_modes:
        if not coherence[mode] > 0.0:
            raise InvalidValueError(
                "a buffer left out must lose its photons: give it a t1_us "
                '(CatModel(buffer="eliminated") reads kappa_b from it)'
            )
        gain[mode] = math.sqrt(lost[mode]) / coherence[mode]

    # Every coefficient at the start, middle and end of each step.
    times = _simulate._step_times(t0, h, 0, steps).tolist()

    def values(terms: list[tuple[int, Any, Any]]) -> Any:
        if not terms:
            return np.zeros((0, steps, 3))
        return np.stack(
            [
                np.asarray(evaluate_callback(k, p, times), dtype=np.float64).reshape(steps, 3)
                for k, p, _ in terms
            ]
        )

    h_ops = np.stack([op for _, _, op in driven]) if driven else np.zeros((0, dim, dim), complex)
    h_values = values(driven)
    f_parts = []
    for mode in sorted(buffer_modes):
        terms = raised[mode]
        ops = np.stack([op for _, _, op in terms]) if terms else np.zeros((0, dim, dim), complex)
        f_parts.append((gain[mode], raised_static[mode], ops, values(terms)))

    adjoints = [c.conj().T for c in jumps]
    decay = sum((c.conj().T @ c for c in jumps), np.zeros((dim, dim), dtype=np.complex128))

    def generator(r: Any, step: int, at: int) -> Any:
        hm = static + np.tensordot(h_values[:, step, at], h_ops, axes=1)
        out = -1j * (hm @ r - r @ hm)
        for c, ca in zip(jumps, adjoints, strict=True):
            out += c @ r @ ca
        out -= 0.5 * (decay @ r + r @ decay)
        for scale, fixed, ops, coefficients in f_parts:
            jump = scale * (fixed + np.tensordot(coefficients[:, step, at], ops, axes=1))
            jd = jump.conj().T
            jj = jd @ jump
            out += jump @ r @ jd - 0.5 * (jj @ r + r @ jj)
        return out

    start = rho
    with np.errstate(over="ignore", invalid="ignore"):
        for step in range(steps):
            k1 = generator(rho, step, 0)
            k2 = generator(rho + 0.5 * h * k1, step, 1)
            k3 = generator(rho + 0.5 * h * k2, step, 1)
            k4 = generator(rho + h * k3, step, 2)
            rho = rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
    if not _simulate._bounded(rho, start):
        raise InvalidValueError(
            f'CatModel(buffer="eliminated"): the simulation diverged at steps of {h:.3g} ns; '
            "give a smaller dt_ns"
        )
    return rho


def _buffer_mode(factors: list[Any]) -> int:
    modes = {f[0] for f in factors}
    if len(modes) != 1:
        raise _refused("a term that reaches two buffers")
    return int(next(iter(modes)))


def _product(factors: list[Any]) -> Any:
    found = None
    for _, d, data in factors:
        matrix = _factor(data, d)
        found = matrix if found is None else matrix @ found
    return found


def _raising(matrix: Any, what: str) -> complex:
    """The 1-0 element of a buffer's factor, which must raise or lower the
    buffer by one photon and do nothing else."""
    d = matrix.shape[0]
    rows, columns = np.indices((d, d))
    if np.any(np.abs(matrix[np.abs(rows - columns) != 1]) > _ZERO):
        raise _refused(f"{what} that reaches a buffer other than its drive or the pump")
    return complex(matrix[1, 0])
