# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The classical calls of a simulated or emulated program: the record of
a call, a function's latency, the values that go in and come back, and
the IQ points of readouts.

The simulation of programs that call classical functions, or that read out
through a readout model, is in ``_call_tree``, which needs numpy;
``ReadoutModel`` and ``simulate_tree`` are reached through this module.
Every export imports this module, so it loads neither numpy nor
``_call_tree`` until a simulation asks for one of them.
"""

from __future__ import annotations

import math
import sys
import types
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError
from ..classical import ClassicalFunction

if TYPE_CHECKING:
    import numpy as np

    from ._call_tree import ReadoutModel as ReadoutModel
    from ._call_tree import simulate_tree as simulate_tree


@dataclass(frozen=True)
class CallRecord:
    """One call a path made: what went in, what came back, in time.

    ``function`` is the name it is declared with and ``compiled_name`` the
    name it is compiled and served under: a version's, such as
    ``"flip__3"``, for a function whose list lengths come from its calls.
    """

    #: The name the classical function was declared with.
    function: str
    #: The name it is compiled and served under, such as ``"flip__3"`` for a
    #: version whose list lengths come from its calls.
    compiled_name: str
    #: When the call was made, in ns from the start of the program.
    start_ns: float
    #: The argument values passed to the call.
    inputs: tuple[Any, ...]
    #: The answer returned by the call, or ``None`` when the answer came too late.
    answer: Any
    #: Whether the answer came within its timeout.
    in_time: bool


def latency_in_time_probability(function: ClassicalFunction[..., Any], timeout_ns: float) -> float:
    """P(latency <= timeout) for the function's latency, triangular on
    [min, max] with its mode at the nominal latency."""
    lo, mode, hi = function.min_latency_ns, function.nominal_latency_ns, function.max_latency_ns
    if timeout_ns >= hi:
        return 1.0
    if timeout_ns < lo:
        return 0.0
    if hi == lo:
        return 1.0
    x = timeout_ns
    if x <= mode:
        return (x - lo) ** 2 / ((hi - lo) * (mode - lo)) if mode > lo else 0.0
    return 1.0 - (hi - x) ** 2 / ((hi - lo) * (hi - mode))


def _point(value: Any) -> complex:
    return complex(value) if isinstance(value, complex) else complex(*value)


def takes_iq(function: ClassicalFunction[..., Any]) -> bool:
    return any(spec.descriptor.startswith("iq") for spec in function.args)


def _call_inputs(
    function: ClassicalFunction[..., Any],
    arguments: Sequence[tuple[int, int, Sequence[int], float]],
    outcomes: Mapping[tuple[int, tuple[int, ...]], int],
    iq: Callable[[tuple[int, tuple[int, ...]]], tuple[float, float]] | None = None,
) -> tuple[Any, ...]:
    """The handler's arguments, grouped by the function's argument types.

    *iq* gives the IQ point of a measurement, for IQ arguments."""
    values: list[Any] = []
    keys: list[tuple[int, tuple[int, ...]]] = []
    for kind, readout, iteration, number in arguments:
        key = (readout, tuple(iteration))
        keys.append(key)
        values.append(outcomes[key] if kind == 0 else number)
    grouped: list[Any] = []
    cursor = 0
    for spec in function.args:
        part = values[cursor : cursor + spec.count]
        part_keys = keys[cursor : cursor + spec.count]
        cursor += spec.count
        if spec.descriptor.startswith("bits"):
            part = [int(v != 0) for v in part]
        elif spec.descriptor.startswith("iq"):
            if iq is None:
                raise InvalidValueError(
                    f"{function.name}: IQ points are drawn per shot; simulate with shots_count"
                )
            part = [_point(iq(key)) for key in part_keys]
        elif spec.source == "integer":
            part = [int(v) for v in part]
        grouped.append(part[0] if spec.is_scalar else list(part))
    return tuple(grouped)


def _answer_values(function: ClassicalFunction[..., Any], answer: Any) -> list[float]:
    """The handler's answer as the flat list of SSA values the wait gives."""
    results = function.results
    parts = answer if len(results) > 1 else (answer,)
    if len(results) > 1 and (not isinstance(answer, (tuple, list)) or len(answer) != len(results)):
        raise InvalidTypeError(
            f"{function.name} must return {len(results)} results, got {answer!r}"
        )
    flat: list[float] = []
    for spec, part in zip(results, parts, strict=False):
        if spec.is_scalar:
            items = [part]
        else:
            items = list(part)
            if len(items) != spec.answer_count:
                from ..classical import _wrong_length

                position = [s is spec for s in results].index(True)
                raise InvalidTypeError(_wrong_length(function, position, len(items)))
        for item in items:
            flat.append(float(bool(item)) if spec.answer == "i1" else float(item))
    return flat


class IQModel:
    """Synthesized IQ points of readouts, from each qudit's
    ``DispersiveReadout``, which must give its ``dispersive_shift_hz`` and
    ``linewidth_hz``, and its ``READOUT`` calibration (a ``ReadoutPulse``;
    one with every field left out if it publishes none); a qudit without a
    readout, or with another, is ``UnsupportedError``.

    The resonator, at its ``frequency_hz`` (else at the tone its readout
    line starts the program at, so that tone sits midway between the pulled
    frequencies and a ``shift_frequency`` of it detunes the readout), is
    pulled by
    ``chi_k = (2k - 1) chi`` for qudit level ``k`` (``dispersive_shift_hz``).
    Driven at the readout tone's frequency ``f`` with field rate ``epsilon``
    it settles at

        alpha_k = epsilon / (kappa / 2 - i 2 pi (f - f_r - chi_k)),

    (``linewidth_hz``). ``epsilon`` scales with the readout pulse's
    amplitude: at the pulse's ``amplitude`` (default: the amplitude played) driving
    midway holds ``photon_number`` photons. The integrated point over
    ``integration_ns`` (else the readout's length) ``tau`` is

        sqrt(eta kappa tau) alpha_k + noise,

    with vacuum noise of variance 1/2 per quadrature and efficiency
    ``efficiency`` eta.

    A simulation evolves the qudit, its relaxation included, through the
    readout and takes the true level at the window's end; ``sample`` is
    given that level and the probability that the level at the window's
    start was the other of 0 and 1 (``start_changed``). Without ``decay`` a
    point is drawn at the level the window starts at: no relaxation within
    it. With ``decay``, a qudit that went from ``|1>`` to ``|0>`` in the
    window relaxed once, at a time ``t`` drawn from its T1 within the
    window, and integrates ``alpha_1`` for ``t`` and ``alpha_0`` after (a
    thermal excitation from ``|0>`` to ``|1>`` likewise); one that stayed
    integrates its level's point, and relaxes or is excited again only in
    an ``integration_ns`` longer than the readout. The start is inferred
    from levels 0 and 1 alone, exchanging population only with each other
    in the window, and a point changes level at most once within it.

    A readout whose tone frequency (with a ``frequency_hz``) or pulse
    amplitude (with an ``amplitude``) is not a number where it plays is
    ``UnsupportedError``.
    """

    def __init__(self, target: Any, qudits: Sequence[int], decay: bool) -> None:
        from cudaq_pulse.quantum_systems.base import DispersiveReadout, ReadoutPulse

        self.decay = decay
        self._params: dict[int, dict[str, float]] = {}
        nan = math.nan
        for qudit in qudits:
            q = target.qudits[qudit]
            r = q.readout
            if not isinstance(r, DispersiveReadout):
                from .._errors import UnsupportedError

                problem = (
                    f"qudit {qudit} has no readout"
                    if r is None
                    else f"no readout model for {type(r).__name__} (qudit {qudit})"
                )
                raise UnsupportedError(
                    f"{problem}: IQ points are synthesized from a DispersiveReadout"
                )
            # DispersiveReadout._fields and ReadoutPulse._fields, in their order.
            f_r, chi, linewidth, eta, _, depletion = r._values
            pulse = q._calibrations.get("readout") or ReadoutPulse()
            _, amp, _, tau, photons = pulse._values
            if chi is None or linewidth is None:
                from .._errors import UnsupportedError

                missing = [
                    n
                    for n, v in (("dispersive_shift_hz", chi), ("linewidth_hz", linewidth))
                    if v is None
                ]
                raise UnsupportedError(
                    f"the IQ points of qudit {qudit} need its DispersiveReadout's "
                    f"{' and '.join(missing)}, which it does not give"
                )
            self._params[qudit] = {
                "chi": float(chi),
                "kappa": 2 * math.pi * float(linewidth) * 1e-9,
                "f_r": nan if f_r is None else float(f_r),
                "amp": nan if amp is None else float(amp),
                "photons": float(photons),
                "eta": float(eta),
                "tau": nan if tau is None else float(tau),
                # The rates, per ns, of 1 -> 0 and 0 -> 1, as the simulation's.
                **self._rates(q.t1_us, float(q.thermal_population)),
                "depletion": nan if depletion is None else float(depletion),
            }

    @staticmethod
    def _rates(t1_us: Any, thermal: float) -> dict[str, float]:
        """A qudit's relaxation rate ``down`` (1 -> 0) and excitation rate
        ``up`` (0 -> 1), per ns: (1 - p) / T1 and p / T1 for a number T1 and
        thermal population p, else the entries (1, 0) and (0, 1) of a T1 given
        per transition."""
        if t1_us.__class__ is types.MappingProxyType:
            down, up = (float(t1_us.get(pair, 0.0)) * 1e3 for pair in ((1, 0), (0, 1)))
            return {"down": 1 / down if down > 0 else 0.0, "up": 1 / up if up > 0 else 0.0}
        t1 = float(t1_us) * 1e3
        if t1 <= 0:
            return {"down": 0.0, "up": 0.0}
        return {"down": (1 - thermal) / t1, "up": thermal / t1}

    def depletion_ns(self, qudit: int) -> float:
        """The time the resonator takes to empty to 1% of its photons
        (its ``depletion_ns`` if given)."""
        explicit = self._params[qudit].get("depletion")
        if explicit is not None and math.isfinite(explicit):
            return explicit
        return math.log(100.0) / self._params[qudit]["kappa"]

    def center(
        self,
        qudit: int,
        level: int,
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None = None,
    ) -> complex:
        """The noiseless integrated IQ point of *level*, read out at the tone
        *frequency_hz* on a line whose tone started the program at
        *start_hz*, where a resonator without a ``frequency_hz`` sits (None:
        at the tone). NaN is a value that is not a number."""
        p = self._params[qudit]
        kappa, chi = p["kappa"], p["chi"]
        f_r = p["f_r"]
        if not math.isfinite(frequency_hz):
            if math.isfinite(f_r):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its tone's "
                    "frequency, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls; its DispersiveReadout's frequency_hz needs it"
                )
            if start_hz is not None and math.isfinite(start_hz):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its tone's "
                    "frequency, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls; its resonator sits at the tone its line starts the program "
                    f"at, {start_hz:g} Hz, and the readout's detuning from it needs it"
                )
            frequency_hz = f_r = 0.0
        elif not math.isfinite(f_r):
            if start_hz is None:
                f_r = frequency_hz
            elif math.isfinite(start_hz):
                f_r = start_hz
            else:
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on the frequency its "
                    "line's tone starts the program at, where its resonator sits without a "
                    "DispersiveReadout frequency_hz; that frequency is not a number: the "
                    "readout model computes it from constants"
                )
        reference = p["amp"]
        if not math.isfinite(amplitude):
            if math.isfinite(reference):
                from .._errors import UnsupportedError

                raise UnsupportedError(
                    f"the IQ points of a readout of qudit {qudit} depend on its pulse's peak "
                    "amplitude, which is not a number where the readout plays: the readout "
                    "model computes it from constants, float arguments and the answers of "
                    "earlier calls, for a built-in waveform; its READOUT calibration's amplitude "
                    "needs it"
                )
            scale = 1.0
        else:
            scale = amplitude / reference if math.isfinite(reference) and reference else 1.0
        epsilon = math.sqrt(p["photons"]) * abs(complex(kappa / 2, -2 * math.pi * chi * 1e-9))
        tau = p["tau"] if math.isfinite(p["tau"]) else duration_ns
        detuning = 2 * math.pi * (frequency_hz - f_r - (2 * level - 1) * chi) * 1e-9
        alpha = epsilon * scale / complex(kappa / 2, -detuning)
        return complex(math.sqrt(p["eta"] * kappa * tau) * alpha)

    def sample(
        self,
        rng: np.random.Generator,
        qudit: int,
        level: int,
        frequency_hz: float,
        amplitude: float,
        duration_ns: float,
        start_hz: float | None = None,
        start_changed: float = 0.0,
    ) -> tuple[float, float]:
        """A noisy point of a readout whose true level at the end of its
        window of *duration_ns* is *level*; *start_changed* is the
        probability that the window started at the other of levels 0 and 1
        (``start_changed_probability``)."""
        start = level
        if start_changed > 0 and level < 2 and rng.random() < start_changed:
            start = 1 - level
        point = self.center(qudit, start, frequency_hz, amplitude, duration_ns, start_hz)
        p = self._params[qudit]
        if self.decay and level < 2 and p["down"] + p["up"] > 0:
            tau = p["tau"] if math.isfinite(p["tau"]) else duration_ns
            # The rates of leaving 0 (an excitation) and 1 (a relaxation).
            leave = (p["up"], p["down"])
            after = level
            if start != level:
                # The one change within the window: its time has the density
                # exp(-leave[start] t) exp(-leave[level] (duration - t)).
                rate = leave[start] - leave[level]
                u = rng.random()
                t = (
                    -math.log1p(u * math.expm1(-rate * duration_ns)) / rate
                    if abs(rate * duration_ns) > 1e-12
                    else u * duration_ns
                )
            elif tau > duration_ns and leave[level] > 0:
                # Integrated past the readout's end, where the state was taken.
                t = duration_ns + rng.exponential(1 / leave[level])
                after = 1 - level
            else:
                t = math.inf
            if t < tau:
                # The level held first until t, the one changed to after.
                then = self.center(qudit, after, frequency_hz, amplitude, duration_ns, start_hz)
                point = (t * point + (tau - t) * then) / tau
        noise = rng.normal(0.0, math.sqrt(0.5), 2)
        return (point.real + noise[0], point.imag + noise[1])

    def start_changed_probability(
        self, qudit: int, level: int, populations: Sequence[float], window_ns: float
    ) -> float:
        """The probability that a readout of *qudit* whose true level at the
        end of its window of *window_ns* is *level* started the window at
        the other of levels 0 and 1, from *populations*, the qudit's level
        populations at the window's end.

        In the window levels 0 and 1 alone exchange population, down at the
        relaxation rate and up at the excitation rate (``_rates``), with
        nothing else driving the qudit: the population of 1 at the start is
        then ``q + (P_1 - q) exp(window rate)``, where ``rate`` is their sum
        and ``q`` the steady population of 1. A window so long against the
        rates that the end no longer tells the start takes the start as
        steady."""
        p = self._params[qudit]
        down, up = p["down"], p["up"]
        rate = down + up
        if level > 1 or rate <= 0 or len(populations) < 2:
            return 0.0
        n0, n1 = float(populations[0]), float(populations[1])
        if n0 + n1 <= 0:
            return 0.0
        steady = up / rate
        kept = math.exp(-window_ns * rate)
        started = (
            min(1.0, max(0.0, steady + (n1 / (n0 + n1) - steady) / kept)) if kept > 1e-6 else steady
        )
        moved = 1 - kept
        # The joint probabilities of (start, end): changed and stayed.
        if level == 0:
            changed = started * (1 - steady) * moved
            stayed = (1 - started) * (1 - steady * moved)
        else:
            changed = (1 - started) * steady * moved
            stayed = started * (1 - (1 - steady) * moved)
        return changed / (changed + stayed) if changed > 0 else 0.0


class _FromTree(str):
    """The name of a ``_call_tree`` attribute, imported on first use and then
    kept in this module's namespace, where later reads find it as a plain
    attribute."""

    def __get__(self, module: types.ModuleType | None, owner: type) -> Any:
        if module is None:
            return self
        from . import _call_tree

        name = str(self)
        value = module.__dict__[name] = getattr(_call_tree, name)
        return value


class _CallsModule(types.ModuleType):
    # Not a module __getattr__: the import system asks a module for __path__
    # on every ``from ... import``, and simulate() imports from this module
    # on every call.
    ReadoutModel = _FromTree("ReadoutModel")
    simulate_tree = _FromTree("simulate_tree")


sys.modules[__name__].__class__ = _CallsModule
