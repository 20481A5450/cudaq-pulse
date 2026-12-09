# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``CatModel(buffer="eliminated")``: each buffer left out of the simulation.

A buffer that loses its photons much faster than the pump and its drive
move them follows them. Write the Hamiltonian's terms that raise the buffer
as ``F_w b^dagger + h.c.``, ``F_w`` turning at ``w`` in the buffer's
reference (the pump's ``g2 a^2`` and the drive's ``eps_d``, both at ``w =
0`` on resonance), and let Gamma be the decay rate of the buffer's 0-1
coherence (``kappa_b / 2`` without pure dephasing). The buffer then sits at
``b = -i F_w / (Gamma + i Delta)`` and is excited at the rate ``2 Gamma
|F_w|^2 / (Gamma^2 + w^2)``, every excitation leaving through its loss: the
storage gets the jump operator ``sqrt(2 Gamma / (Gamma^2 + w^2)) F_w`` for
each ``w`` and the shift ``-w F_w^dagger F_w / (Gamma^2 + w^2)``. On
resonance and without pure dephasing the jump is ``2 (g2 a^2 + eps_d) /
sqrt(kappa_b)``: ``kappa_2 = 4 g2^2 / kappa_b``. ``F_w`` is read from the
same lowered program the modeled buffer simulates, at each step, so a pump
or a drive that changes in time, or a buffer tone moved in frequency (which
the pump's tone follows), changes the jump operator with it.

The elimination holds while the pump moves the storage's photons slowly
against the buffer's loss: a program whose pump reaches ``4 g2^2 /
kappa_b^2 > 0.25`` is refused. The register is the program's qudits without
the buffers, simulated as a density matrix with fixed RK4 steps on the CPU,
up to the model's ``dense_up_to`` levels; the step is chosen from the terms
kept, not from the buffer's. A program that measures, calls classical code,
takes shots or reads out with errors is refused, as is a term that reaches a
buffer and is neither its drive nor the pump.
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
from ..runtime._coupled import _Mapping

# Matrix elements of a buffer's factor at most this far from zero count as zero.
_ZERO = 1e-12
# The largest 4 g2^2 / kappa_b^2 the elimination is trusted at.
_MOST_PUMP = 0.25
# A step keeps at least this many steps per period of a kept term that
# turns, and at most this much of the generator's norm per step.
_PER_PERIOD = 20
_NORM_STEP = 0.5
# The sign of a detuned part's shift against the rate its coefficient turns at
# (header entry 9, the qudit's frequency less the tone's), checked against the
# buffer modeled with its tone moved both ways.
_SHIFT_SIGN = -1.0
# A callback that adds callbacks (WaveformCallback.h, kSumKind).
_SUM = 0x200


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
    reduced = {modes[q]: i for i, q in enumerate(kept)}
    small = tuple(dims[modes[q]] for q in kept)
    dim = math.prod(small)
    if dim > model.dense_up_to:
        raise _refused(
            f"a register of {dim} levels without its buffers ({' x '.join(map(str, small))} "
            f"for qudits {kept}), above dense_up_to={model.dense_up_to}: it is simulated as a "
            "density matrix only. Give fewer levels (simulate(..., levels=...)), a larger "
            "dense_up_to, or the buffer modeled, which takes trajectories above it; the register"
        )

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
            1.0 / clock_ghz,
            small,
            reduced,
            {modes[b]: modes[s] for b, s in buffers.items() if b in modes},
        )
    result = _simulate.SimulationResult(
        density_matrix=rho,
        dims=small,
        qudits=kept,
        measurements=[],
        branches=[_simulate.Branch((), float(np.real(np.trace(rho))))],
        records=None,
        times_ns=(t_start, t_end),
        _states=[rho],
    )
    vars(result)["_model"] = model
    return result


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


class _Op:
    """An operator on the register without the buffers: a matrix on one
    mode (``mode``), or on the whole register (``mode`` None)."""

    __slots__ = ("mode", "matrix")

    def __init__(self, mode: int | None, matrix: Any) -> None:
        self.mode = mode
        self.matrix = matrix


def _op(factors: list[Any], reduced: dict[int, int], small: tuple[int, ...]) -> _Op:
    """The product of *factors* (on the program's modes) without the buffers."""
    on = {reduced[mode] for mode, _, _ in factors}
    if len(on) == 1:
        found = None
        for _, d, data in factors:
            matrix = _factor(data, d)
            found = matrix if found is None else matrix @ found
        return _Op(next(iter(on)), found)
    if not on:
        return _Op(None, np.eye(math.prod(small), dtype=np.complex128))
    full = _simulate._full_operator([(reduced[mode], d, data) for mode, d, data in factors], small)
    return _Op(None, full)


def _dense(op: _Op, small: tuple[int, ...]) -> Any:
    """*op* on the whole register."""
    if op.mode is None:
        return op.matrix
    full: Any = np.ones((1, 1), dtype=np.complex128)
    for mode in reversed(range(len(small))):
        part = op.matrix if mode == op.mode else np.eye(small[mode])
        full = _propagate.kron(full, part)
    return np.asarray(full, dtype=np.complex128)


def _rate(kind: int, params: Any) -> float:
    """The rate (rad/ns) a driven term's coefficient turns at: header
    entry 9 (WaveformCallback.h); each member of a sum must turn at one."""
    if not kind & _SUM:
        # Rounded, so that the pump and the drive of one tone, whose rates
        # are worked out apart, are one part of F.
        return round(float(params[9]), 12)
    rates = set()
    at = 1
    for _ in range(int(params[0])):
        size = int(params[at + 1])
        rates.add(round(float(params[at + 2 + 9]), 12))
        at += 2 + size
    if len(rates) != 1:
        raise _refused("a sum of pulses at different frequencies on a buffer")
    return rates.pop()


def _evolve(
    module: Any,
    system: Any,
    compiled: Any,
    base: str,
    rho: Any,
    span: tuple[float, float],
    cycle_ns: float,
    small: tuple[int, ...],
    reduced: dict[int, int],
    storage_of: dict[int, int],
) -> Any:
    t0, t1 = span
    mapped = _Mapping(module, system)
    with compiled._lock:
        mapped.set_attributes(base, _simulate._interval_attributes([], t0, t1, 1))
        _, hamiltonian, collapse, *_ = mapped.operator_program([])
    dim = math.prod(small)
    buffer_modes = set(storage_of)

    n = len(small)
    # Single-mode parts by mode, and what couples modes, kept whole.
    static_mode = [np.zeros((d, d), dtype=np.complex128) for d in small]
    coupled = np.zeros((dim, dim), dtype=np.complex128)
    has_coupled = False
    driven: list[tuple[int, Any, _Op]] = []
    # By (buffer mode, rate): the static and the driven parts of F_w.
    raised: dict[tuple[int, float], list[tuple[int, Any, _Op, complex]]] = {}
    for re, im, kind, params, factors in hamiltonian:
        on_buffer = [f for f in factors if f[0] in buffer_modes]
        if not kind and re == 0.0 and im == 0.0:
            continue
        if not on_buffer:
            op = _op(factors, reduced, small)
            if kind:
                start, end = _propagate.support(params)
                if end > t0 and start < t1:
                    driven.append((kind, params, op))
            elif op.mode is not None:
                static_mode[op.mode] += (re + 1j * im) * op.matrix
            else:
                coupled += (re + 1j * im) * op.matrix
                has_coupled = True
            continue
        mode = _buffer_mode(on_buffer)
        up = _raising(_product(on_buffer))
        if up == 0.0:
            continue  # its b part: the conjugate of a b^dagger part
        rest = [f for f in factors if f[0] not in buffer_modes]
        part = _op(rest, reduced, small) if rest else _Op(None, None)
        if kind:
            start, end = _propagate.support(params)
            if not (end > t0 and start < t1):
                continue
            raised.setdefault((mode, _rate(kind, params)), []).append((kind, params, part, up))
        else:
            raised.setdefault((mode, 0.0), []).append((0, None, part, up * (re + 1j * im)))

    static_jumps: list[_Op] = []
    coherence = dict.fromkeys(buffer_modes, 0.0)
    lost = dict.fromkeys(buffer_modes, 0.0)
    for re, im, _, _, factors in collapse:
        on_buffer = [f for f in factors if f[0] in buffer_modes]
        if not on_buffer:
            jump = _op(factors, reduced, small)
            jump.matrix = (re + 1j * im) * jump.matrix
            static_jumps.append(jump)
            continue
        if len(on_buffer) != len(factors):
            raise _refused("a decay that reaches a buffer and another qudit")
        mode = _buffer_mode(on_buffer)
        c = (re + 1j * im) * _product(on_buffer)
        lost[mode] += abs(c[0, 1]) ** 2
        coherence[mode] += 0.5 * (abs(c[0, 1]) ** 2 + abs(c[1, 1] - c[0, 0]) ** 2)
    for mode in buffer_modes:
        if not lost[mode] > 0.0:
            raise InvalidValueError(
                "a buffer left out must lose its photons: give it a t1_us "
                '(CatModel(buffer="eliminated") reads kappa_b from it)'
            )

    def values(terms: list[Any], times: list[float], steps: int) -> Any:
        if not terms:
            return np.zeros((0, steps, 3))
        return np.stack(
            [
                np.asarray(evaluate_callback(k, p, times), dtype=np.float64).reshape(steps, 3)
                for k, p, *_ in terms
            ]
        )

    probe_steps = max(1, math.ceil((t1 - t0) / cycle_ns))
    probe_times = _simulate._step_times(t0, (t1 - t0) / probe_steps, 0, probe_steps).tolist()
    groups = []
    for (mode, w), parts in sorted(raised.items()):
        driven_parts = [p for p in parts if p[0]]
        peak = values(driven_parts, probe_times, probe_steps)
        if not np.any(peak) and not any(p[0] == 0 and p[3] != 0 for p in parts):
            continue  # a part that is zero throughout, as a coupling of strength 0
        groups.append((mode, w, parts))

    # The ops of each F_w: on the storage alone when every part is, else whole.
    def form(parts: list[Any]) -> tuple[int | None, list[Any]]:
        on = {p[2].mode for p in parts if p[2].matrix is not None}
        mode = next(iter(on)) if len(on) == 1 and None not in on else None
        size = small[mode] if mode is not None else dim
        ops = []
        for _, _, part, up in parts:
            if part.matrix is None:
                ops.append(up * np.eye(size, dtype=np.complex128))
            elif mode is None:
                ops.append(up * _dense(part, small))
            else:
                ops.append(up * part.matrix)
        return mode, ops

    # The elimination is trusted while 4 g2^2 / kappa_b^2 stays small: g2
    # read as F_w's element between 2 photons and none of its storage.
    for mode, _w, parts in groups:
        on, ops = form(parts)
        storage = reduced[storage_of[mode]]
        two = 2 if on is not None else 2 * math.prod(small[:storage])
        if small[storage] <= 2:
            continue
        element = sum((complex(o[0, two]) for p, o in zip(parts, ops, strict=True) if not p[0]), 0j)
        driven_parts = [(p, o) for p, o in zip(parts, ops, strict=True) if p[0]]
        series = np.full((probe_steps, 3), element, dtype=np.complex128)
        if driven_parts:
            peak = values([p for p, _ in driven_parts], probe_times, probe_steps)
            for row, (_, o) in enumerate(driven_parts):
                series = series + peak[row] * o[0, two]
        g2 = float(np.max(np.abs(series), initial=0.0)) / math.sqrt(2)
        ratio = 4 * g2**2 / lost[mode] ** 2
        if ratio > _MOST_PUMP:
            raise _refused(
                f"a pump that reaches g2 / 2 pi = {g2 / (2 * math.pi) * 1e3:.4g} MHz on a "
                f"buffer of kappa_b / 2 pi = {lost[mode] / (2 * math.pi) * 1e3:.4g} MHz: "
                f"4 g2^2 / kappa_b^2 = {ratio:.3g}, above {_MOST_PUMP}, where leaving the "
                "buffer out is not a good approximation"
            )

    # The step, for stretches whose coefficients change: from the kept
    # terms' rates and the generator's norm.
    norm = sum(_spectral(m) for m in static_mode) + _spectral(coupled)
    norm += sum(_spectral(j.matrix) ** 2 for j in static_jumps)
    fastest = 0.0
    if driven:
        peak = values(driven, probe_times, probe_steps)
        for row, (kind, params, op) in enumerate(driven):
            norm += float(np.max(np.abs(peak[row]))) * _spectral(op.matrix)
            fastest = max(fastest, abs(_rate(kind, params)))
    prepared = []
    for mode, w, parts in groups:
        on, ops = form(parts)
        gamma = coherence[mode]
        scale = math.sqrt(2 * gamma / (gamma**2 + w**2))
        shift = _SHIFT_SIGN * w / (gamma**2 + w**2)
        driven_parts = [p for p in parts if p[0]]
        driven_ops = [o for p, o in zip(parts, ops, strict=True) if p[0]]
        fixed = sum((o for p, o in zip(parts, ops, strict=True) if not p[0]), np.zeros_like(ops[0]))
        peak = values(driven_parts, probe_times, probe_steps)
        largest = _spectral(fixed) + sum(
            float(np.max(np.abs(peak[row]))) * _spectral(o) for row, o in enumerate(driven_ops)
        )
        norm += (scale**2 + abs(shift)) * largest**2
        prepared.append(
            (on, scale, shift, fixed, driven_parts, np.stack(driven_ops) if driven_ops else None)
        )
    bound = _NORM_STEP / norm if norm > 0 else cycle_ns
    if fastest > 0:
        bound = min(bound, 2 * math.pi / (_PER_PERIOD * fastest))
    per_cycle = max(1, math.ceil(cycle_ns / bound - 1e-9))
    steps = max(1, math.ceil((t1 - t0) * per_cycle / cycle_ns - 1e-9))
    h = (t1 - t0) / steps
    times = _simulate._step_times(t0, h, 0, steps).tolist()

    driven_values = values(driven, times, steps)
    jumps = [
        (on, scale, shift, fixed, ops, values(parts, times, steps))
        for on, scale, shift, fixed, parts, ops in prepared
    ]
    whole_driven = [row for row, (_, _, op) in enumerate(driven) if op.mode is None]
    whole_jumps = [j.matrix for j in static_jumps if j.mode is None]
    whole_groups = [j for j in jumps if j[0] is None]
    separable = not (has_coupled or whole_driven or whole_jumps or whole_groups)

    def superoperator(mode: int, step: int, at: int) -> Any:
        """The generator's part on *mode* alone, as a matrix on the mode's
        (row, column) pair, the row index first."""
        d = small[mode]
        eye = np.eye(d)
        hm = static_mode[mode].copy()
        for row, (_, _, op) in enumerate(driven):
            if op.mode == mode:
                hm += driven_values[row, step, at] * op.matrix
        out = -1j * (np.kron(hm, eye) - np.kron(eye, hm.T))
        for j in static_jumps:
            if j.mode == mode:
                c = j.matrix
                cc = c.conj().T @ c
                out += np.kron(c, c.conj()) - 0.5 * (np.kron(cc, eye) + np.kron(eye, cc.T))
        for on, scale, shift, fixed, ops, coefficients in jumps:
            if on != mode:
                continue
            f = (
                fixed
                if ops is None
                else fixed + np.tensordot(coefficients[:, step, at], ops, axes=1)
            )
            jump = scale * f
            g = -0.5 * (jump.conj().T @ jump) - 1j * shift * (f.conj().T @ f)
            out += np.kron(jump, jump.conj()) + np.kron(g, eye) + np.kron(eye, g.conj())
        return out

    shape = tuple(reversed(small)) * 2

    def apply(mode: int, sup: Any, r: Any) -> Any:
        d = small[mode]
        row, column = n - 1 - mode, 2 * n - 1 - mode
        moved = np.tensordot(
            sup.reshape(d, d, d, d), r.reshape(shape), axes=([2, 3], [row, column])
        )
        return np.moveaxis(moved, [0, 1], [row, column]).reshape(dim, dim)

    def whole(r: Any, step: int, at: int) -> Any:
        hm = coupled.copy()
        for row in whole_driven:
            hm += driven_values[row, step, at] * driven[row][2].matrix
        out = -1j * (hm @ r - r @ hm.conj().T)
        for c in whole_jumps:
            cc = c.conj().T @ c
            out += c @ r @ c.conj().T - 0.5 * (cc @ r + r @ cc)
        for _, scale, shift, fixed, ops, coefficients in whole_groups:
            f = (
                fixed
                if ops is None
                else fixed + np.tensordot(coefficients[:, step, at], ops, axes=1)
            )
            jump = scale * f
            g = -0.5 * (jump.conj().T @ jump) - 1j * shift * (f.conj().T @ f)
            out += jump @ r @ jump.conj().T + g @ r + r @ g.conj().T
        return out

    def generator(r: Any, step: int, at: int) -> Any:
        out = sum((apply(m, superoperator(m, step, at), r) for m in range(n)), np.zeros_like(r))
        if not separable:
            out += whole(r, step, at)
        return out

    # Stretches on which every coefficient holds: propagated exactly, mode
    # by mode, when no part couples modes.
    rows = [driven_values] + [j[5] for j in jumps]
    stacked = (
        np.concatenate([v for v in rows if v.size], axis=0)
        if any(v.size for v in rows)
        else np.zeros((0, steps, 3))
    )
    flat = np.all(stacked == stacked[:, :, :1], axis=(0, 2))
    same = np.zeros(steps, dtype=bool)
    same[1:] = flat[1:] & flat[:-1] & np.all(stacked[:, 1:, 0] == stacked[:, :-1, 0], axis=0)
    start_rho = rho
    with np.errstate(over="ignore", invalid="ignore"):
        step = 0
        while step < steps:
            end = step + 1
            if separable and flat[step]:
                while end < steps and same[end]:
                    end += 1
                for m in range(n):
                    rho = apply(
                        m, _propagate.expm(superoperator(m, step, 0) * (h * (end - step))), rho
                    )
                step = end
                continue
            k1 = generator(rho, step, 0)
            k2 = generator(rho + 0.5 * h * k1, step, 1)
            k3 = generator(rho + 0.5 * h * k2, step, 1)
            k4 = generator(rho + h * k3, step, 2)
            rho = rho + (h / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
            step = end
    if not _simulate._bounded(rho, start_rho):
        raise InvalidValueError(
            f'CatModel(buffer="eliminated"): the simulation diverged at steps of {h:.3g} ns'
        )
    return rho


def _spectral(matrix: Any) -> float:
    """The largest singular value of *matrix*."""
    if not np.any(matrix):
        return 0.0
    return float(np.linalg.norm(matrix, 2))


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


def _raising(matrix: Any) -> complex:
    """The 1-0 element of a buffer's factor, which must raise or lower the
    buffer by one photon and do nothing else."""
    d = matrix.shape[0]
    rows, columns = np.indices((d, d))
    if np.any(np.abs(matrix[np.abs(rows - columns) != 1]) > _ZERO):
        raise _refused(
            "a term that reaches a buffer other than its drive or the pump (a coupling to "
            "another qudit, or a detuning of the buffer itself)"
        )
    return complex(matrix[1, 0])
