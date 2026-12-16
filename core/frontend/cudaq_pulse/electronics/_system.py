# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A system of parts, lines and wires, and the ``pulse.ControlSystem`` it
derives, with where each number comes from."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from fractions import Fraction
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from .._errors import InvalidTypeError, InvalidValueError, _hide
from ._parts import (
    DAC,
    Input,
    Line,
    Output,
    Part,
    Port,
    QuantumElement,
    Reference,
    Sequencer,
    Stage,
    Tones,
    Wire,
    short,
    walk,
)

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .._system import Controller, ControlSystem

# Clocks and rates are given in GHz as floats; their ratios are fractions
# with denominators up to this, within this relative tolerance.
_MAX_DENOMINATOR = 10_000
_TOLERANCE = 1e-9


def _ratio(a: float, b: float) -> Fraction | None:
    """``a / b`` as a fraction of small denominator, or ``None``."""
    ratio = Fraction(a / b).limit_denominator(_MAX_DENOMINATOR)
    if abs(float(ratio) * b - a) > _TOLERANCE * a:
        return None
    return ratio


def _ns(value: float) -> str:
    return f"{value:g} ns"


def _cycles(ns: float, clock_ghz: float) -> int:
    """The fewest whole cycles at *clock_ghz* that last *ns* or more."""
    return max(0, math.ceil(ns * clock_ghz - _TOLERANCE * max(1.0, ns * clock_ghz)))


def _fraction_text(value: Fraction) -> str:
    return str(value.numerator) if value.denominator == 1 else f"{value}"


class System:
    """Control hardware composed of parts, and the control system it derives.

    ``parts`` are the components and parts, by the names errors and
    listings use (``{"core0": core0, "qa": qa}``; a part inside one is named
    by where it is reached first through the parts that own it,
    ``core0.tones``). ``lines`` are the ``Line`` objects: drive lines from
    outputs to elements, and for each element read out a probe line from an
    output to its readout port and a return line from there to an input.
    ``wires`` are the ``Wire`` objects that carry measured bits between
    instruments (wires that components declare inside themselves are found
    there too); a line's or a wire's ends must be among ``parts``, and a
    wire from a ``Discriminator`` needs an ``Input`` among them that uses
    it.
    ``measured`` maps a wire to its measured latency in ns, from the end of
    a readout at the element to the first cycle the wire's target can act
    on its bit; an element's readout port (``QuantumElement(k).readout``)
    to the readout's measured round trip in ns, from the probe output to
    the input; and its probe half (``QuantumElement(k).readout.probe``) to
    the measured delay of the probe line alone.

    The derivation is a lower bound: a wire's latency is at least what its
    parts add up to (the return line, the ADC's pipeline, the
    discriminator, the link), and a round trip at least its probe and
    return lines. A measured value below that bound is an
    ``InvalidValueError`` naming the wire or the element and both values;
    one above it is used, and ``explain()`` reports the gap. A measured
    probe half is the probe line's delay; a measured round trip gives the
    return line what it leaves after the probe, measured or derived, and
    neither half may fall below its line's bound. ``explain()`` says which
    halves were measured and which derived. Measurements drift: to follow
    them, ``system.with_measured({wire: ns})`` derives the system again
    with these values added to its own; re-calibrating them is not
    automatic.

    ``control_system`` is the ``pulse.ControlSystem`` it derives, for
    ``pulse.quantum_system(..., control_system=system.control_system)``:
    one ``pulse.Controller`` for each sequencer that a line's output or
    input uses, in the order of ``parts``, with

    * its clock, and the sample rate of its DACs and ADCs;
    * its timestep: the least common multiple of each DAC's grid in
      sequencer cycles (the fewest whole cycles that are whole grids) and
      the sequencer's ``issue_cycles``;
    * its shortest pulse, from the DACs' ``min_samples``;
    * its waveform memory, ``"shared"`` when two of its lines read one
      ``Memory``;
    * the tones each of its lines may use, from its ``Tones`` banks, which
      must hold one count;
    * a ``DriveLine`` for each output that drives and a ``ReadoutLine`` for
      each output that probes, whose delay is the sum of the line's stages,
      on the timestep grid in whole timesteps and the rest in the output's
      ``FineDelay``, whose range is ``max_fine_delay_ns`` and whose step
      is ``fine_delay_step_ns``;
    * its feedback latency, the return line, the ADC's pipeline and the
      discriminator's latency, and the latency to each controller its wires
      reach.

    Lines that share a ``Tones`` bank are each held to the bank's count of
    tones (``max_frequencies_per_line``). The bank-wide check, of the tones
    that all its lines use at once, comes in a later release, as does any
    check of what one ``Memory`` holds for several lines beyond the
    controller's ``waveform_memory_samples``; a ``Memory`` used by outputs
    of two sequencers is refused until then. A readout's round trip, its
    probe line and its return line, is the ``ReadoutLine``'s
    ``acquire_offset_ns``: on a line shared by several elements, the
    longest of theirs.

    The clock rules are checked when the system is made, and an error names
    the part: a sequencer's clock must be a whole multiple of its
    ``Reference``, and a DAC's rate a ratio of small whole numbers to its
    sequencer's clock. ``reference_clock_ghz`` of the control system is the
    ``Reference`` all its sequencers share, if they share one.
    """

    def __init__(
        self,
        *,
        parts: Mapping[str, Part | Sequence[Part]],
        lines: Sequence[Line],
        wires: Sequence[Wire] = (),
        measured: Mapping[Wire | Port, float] | None = None,
    ) -> None:
        if not isinstance(parts, Mapping):
            raise InvalidTypeError(f"System.parts maps names to parts, got {parts!r}")
        for name in parts:
            if not isinstance(name, str) or not name:
                raise InvalidTypeError(f"System.parts is keyed by name, got {name!r}")
        self._parts = MappingProxyType(dict(parts))
        self._lines = tuple(lines)
        for line in self._lines:
            if not isinstance(line, Line):
                raise InvalidTypeError(f"System.lines holds Line objects, got {short(line)}")
        self._names: dict[int, str] = {}
        everything: list[Any] = []
        for name, part in walk(dict(self._parts)):
            self._names[id(part)] = name
            everything.append(part)
        given = tuple(wires)
        for wire in given:
            if not isinstance(wire, Wire):
                raise InvalidTypeError(f"System.wires holds Wire objects, got {short(wire)}")
        inside = [p for p in everything if isinstance(p, Wire)]
        self._wires = tuple(dict.fromkeys([*given, *inside]))
        self._measured = MappingProxyType(dict(measured or {}))
        self._explained: list[str] = []
        self._check_clocks(everything)
        self._control_system = self._derive(everything)

    # ---- what it holds ---------------------------------------------------

    @property
    def parts(self) -> Mapping[str, Part | Sequence[Part]]:
        """The parts it was given, by name."""
        return self._parts

    @property
    def lines(self) -> tuple[Line, ...]:
        """Its lines."""
        return self._lines

    @property
    def wires(self) -> tuple[Wire, ...]:
        """Its wires: those it was given, then those its components declare."""
        return self._wires

    @property
    def measured(self) -> Mapping[Wire | Port, float]:
        """The measured latency of each wire that has one, and the measured
        round trip of each readout that has one, in ns."""
        return self._measured

    @property
    def control_system(self) -> ControlSystem:
        """The ``pulse.ControlSystem`` it derives."""
        return self._control_system

    def with_measured(self, measured: Mapping[Wire | Port, float]) -> System:
        """The same system derived again with *measured* merged into its own
        measured values (a wire or readout given here takes the new value;
        the others keep theirs); the hook for latencies that drift."""
        return System(
            parts=self._parts,
            lines=self._lines,
            wires=self._wires,
            measured={**self._measured, **measured},
        )

    def name_of(self, part: Any) -> str:
        """The name a part goes by here: ``core0.tones``."""
        found = self._names.get(id(part))
        if found is not None:
            return found
        if isinstance(part, Port) and isinstance(part.part, QuantumElement):
            return f"element {part.part.index} {part.name}"
        return repr(part)

    # ---- listings --------------------------------------------------------

    def graph(self) -> str:
        """The parts that several others use (one object, shared), the wires
        and the lines, as text."""
        users: dict[int, list[str]] = {}
        for user_name, user in walk(dict(self._parts)):
            if isinstance(user, Output | Input):
                for value in (user.sequencer, *_converters(user), user.tones, *_memory(user)):
                    users.setdefault(id(value), []).append(user_name)
        out = ["shared (one object, used by several):"]
        shared = [(k, v) for k, v in users.items() if len(v) > 1]
        for key, names in shared:
            out.append(f"  {self._names.get(key, '?')}: {', '.join(names)}")
        if not shared:
            out.append("  none")
        out.append("wires:")
        for wire in self._wires:
            out.append("  " + self._wire_text(wire))
        if not self._wires:
            out.append("  none")
        out.append("lines:")
        for line in self._lines:
            out.append("  " + self._line_text(line))
        return "\n".join(out)

    def explain(self) -> str:
        """Each number of ``control_system`` and where it comes from, as
        text: ``feedback 200 ns = 100 cycles <- ADC 60 + discriminator 140``."""
        return "\n".join(self._explained)

    def __repr__(self) -> str:
        return (
            f"System(parts={list(self._parts)!r}, lines={len(self._lines)}, "
            f"wires={len(self._wires)})"
        )

    # ---- derivation --------------------------------------------------------

    def _named(self, part: Any) -> str:
        return self.name_of(part)

    def _line_text(self, line: Line) -> str:
        stages = ", ".join(_stage_text(s) for s in line.stages) or "no stages"
        if line.kind == "return":
            ends = f"element {line.element} readout -> {self._named(line.target)}"
        else:
            ends = f"{self._named(line.source)} -> element {line.element} {_PORT[line.kind]}"
        return f"{ends} via {stages}: {_ns(line.delay_ns)}, {line.gain_db:+g} dB"

    def _wire_text(self, wire: Wire) -> str:
        via = f" via link {_ns(wire.via.latency_ns)}" if wire.via is not None else ""
        return f"{self._named(wire.source)} -> {self._named(wire.target)}{via}"

    def _require_named(self, part: Any, what: str) -> None:
        if id(part) not in self._names:
            raise InvalidValueError(
                f"{what} is not among the system's parts; add the component that holds it to parts="
            )

    def _check_clocks(self, everything: list[Any]) -> None:
        for part in everything:
            if isinstance(part, Sequencer) and part.reference is not None:
                multiple = _ratio(part.clock_ghz, part.reference.ghz)
                if multiple is None or multiple.denominator != 1:
                    raise InvalidValueError(
                        f"{self._named(part)}: its {part.clock_ghz:g} GHz clock is not a "
                        f"whole multiple of its {part.reference.ghz:g} GHz reference "
                        f"{self._named(part.reference)}"
                    )
        for part in everything:
            if isinstance(part, Output):
                for dac in part.dacs:
                    self._grid_cycles(dac, part.sequencer)

    def _grid_cycles(self, dac: DAC, sequencer: Sequencer) -> tuple[int, Fraction]:
        """The fewest whole cycles of its sequencer that are whole sample
        grids of a DAC, and its samples per cycle: a 16-sample grid at 8
        samples per cycle is 2 cycles, and a 1-sample grid at 12/5 samples
        per cycle is 5 cycles (12 samples)."""
        per_cycle = _ratio(dac.rate_ghz, sequencer.clock_ghz)
        if per_cycle is None:
            raise InvalidValueError(
                f"{self._named(dac)}: its {dac.rate_ghz:.12g} GHz rate has no whole-sample ratio "
                f"to the {sequencer.clock_ghz:.12g} GHz clock of {self._named(sequencer)}"
            )
        return (Fraction(dac.grid_samples) / per_cycle).numerator, per_cycle

    def _measured_value(self, key: Wire | Port, what: str) -> float | None:
        value = self._measured.get(key)
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int | float):
            raise InvalidTypeError(f"the measured {what} must be a number of ns, got {value!r}")
        if not math.isfinite(value) or value < 0:
            raise InvalidValueError(
                f"the measured {what} must be a finite number of ns, zero or more, got {value!r}"
            )
        return float(value)

    def _derive(self, everything: list[Any]) -> ControlSystem:
        from .._system import Controller, ControlSystem, DriveLine, ReadoutLine

        explained = self._explained
        of_kind: dict[str, dict[int, Line]] = {"drive": {}, "probe": {}, "return": {}}
        by_output: dict[int, list[Line]] = {}
        by_input: dict[int, list[Line]] = {}
        for line in self._lines:
            hardware = line.hardware
            self._require_named(
                hardware,
                f"the {type(hardware).__name__} of the {line.kind} line of element {line.element}",
            )
            seen = of_kind[line.kind]
            if line.element in seen:
                raise InvalidValueError(
                    f"element {line.element} has two {line.kind} lines: "
                    f"{self._line_text(seen[line.element])}; and {self._line_text(line)}"
                )
            seen[line.element] = line
            grouped = by_input if line.kind == "return" else by_output
            grouped.setdefault(id(hardware), []).append(line)
        probes, returns = of_kind["probe"], of_kind["return"]
        for lines in by_output.values():
            if len({line.kind for line in lines}) > 1:
                driven = [str(line.element) for line in lines if line.kind == "drive"]
                probed = [str(line.element) for line in lines if line.kind == "probe"]
                raise InvalidValueError(
                    f"{self._named(lines[0].hardware)} drives element {', '.join(driven)} and "
                    f"probes the readout of element {', '.join(probed)}; an output drives or "
                    "probes, not both"
                )
        for k, probe in probes.items():
            back = returns.get(k)
            if back is None:
                raise InvalidValueError(
                    f"element {k} has a probe line from {self._named(probe.hardware)} and no "
                    f"return line; give Line(QuantumElement({k}).readout, ..., input)"
                )
            if back.hardware.sequencer is not probe.hardware.sequencer:
                raise InvalidValueError(
                    f"element {k}: its probe {self._named(probe.hardware)} is on "
                    f"{self._named(probe.hardware.sequencer)} and its return "
                    f"{self._named(back.hardware)} on {self._named(back.hardware.sequencer)}; "
                    "the probe and the return of a readout are on one sequencer"
                )
        for k, back in returns.items():
            if k not in probes:
                raise InvalidValueError(
                    f"element {k} has a return line to {self._named(back.hardware)} and no "
                    f"probe line; give Line(output, ..., QuantumElement({k}).readout)"
                )
        for wire in self._wires:
            text = self._wire_text(wire)
            self._require_named(wire.source, f"the source of wire {text}")
            self._require_named(wire.target, f"the target of wire {text}")
        for key in self._measured:
            if isinstance(key, Wire):
                if key not in self._wires:
                    raise InvalidValueError(
                        f"measured names wire {self._wire_text(key)}, which the system does not "
                        "have; give it in wires= or measure a wire of the system"
                    )
                self._measured_value(key, f"latency of wire {self._wire_text(key)}")
            elif (
                isinstance(key, Port)
                and isinstance(key.part, QuantumElement)
                and key.name in _HALVES
                and key.index is None
            ):
                what = f"{_HALVES[key.name]} of element {key.part.index}"
                if key.part.index not in probes:
                    raise InvalidValueError(
                        f"measured names the {what}, which has no probe and return lines"
                    )
                self._measured_value(key, what)
            else:
                raise InvalidTypeError(
                    "measured maps a Wire, an element's readout port (QuantumElement(k).readout) "
                    "for its round trip, or its probe half (QuantumElement(k).readout.probe) "
                    f"for the probe line's delay, to ns; got {short(key)}"
                )

        # Each readout's probe and return: derived from their lines, or
        # measured, the probe alone (readout.probe) or the round trip
        # (readout), whose return is what it leaves after the probe.
        probe_ns: dict[int, float] = {}
        back_ns: dict[int, float] = {}
        back_why: dict[int, str] = {}
        trip_text: dict[int, str] = {}
        for k, probe in probes.items():
            back = returns[k]
            port = QuantumElement(k).readout
            probe_ns[k] = probe.delay_ns
            probe_text = f"probe {_ns(probe.delay_ns)} derived"
            measured_probe = self._measured_value(port.probe, f"probe half of element {k}")
            if measured_probe is not None:
                if measured_probe < probe.delay_ns - _TOLERANCE * max(1.0, probe.delay_ns):
                    raise InvalidValueError(
                        f"element {k}: measured probe {_ns(measured_probe)}, below the "
                        f"{_ns(probe.delay_ns)} its probe line takes; a measured probe is at "
                        "least what the line derives: check the measurement or the line"
                    )
                probe_ns[k] = measured_probe
                probe_text = (
                    f"probe {_ns(measured_probe)} measured, "
                    f"{_ns(measured_probe - probe.delay_ns)} above the {_ns(probe.delay_ns)} "
                    "derived"
                )
            trip = self._measured_value(port, f"round trip of element {k}")
            if trip is None:
                back_ns[k] = back.delay_ns
                back_why[k] = f"return line {back.delay_ns:g}"
                back_text = f"return {_ns(back.delay_ns)} derived"
            else:
                least = probe_ns[k] + back.delay_ns
                if trip < least - _TOLERANCE * max(1.0, least):
                    raise InvalidValueError(
                        f"element {k}: measured round trip {_ns(trip)}, below the "
                        f"{_ns(least)} its halves take ({probe_text} + return "
                        f"{_ns(back.delay_ns)} derived); a measured round trip is at least "
                        "what its halves take: check the measurements or the lines"
                    )
                back_ns[k] = max(back.delay_ns, trip - probe_ns[k])
                back_why[k] = f"return {back_ns[k]:g} of the measured round trip"
                back_text = (
                    f"return {_ns(back_ns[k])} of the measured round trip {_ns(trip)}, "
                    f"{_ns(back_ns[k] - back.delay_ns)} above the {_ns(back.delay_ns)} derived"
                )
            trip_text[k] = f"{_ns(probe_ns[k] + back_ns[k])} = {probe_text} + {back_text}"

        all_inputs = [p for p in everything if isinstance(p, Input)]
        returned: dict[int, tuple[float, str]] = {}
        for i in all_inputs:
            lines = by_input.get(id(i), [])
            if lines:
                latest = max((line.element for line in lines), key=lambda k: back_ns[k])
                returned[id(i)] = (back_ns[latest], back_why[latest])

        def local(i: Input, derived: bool = False) -> tuple[float, str]:
            """The latency from a readout's end to its bit, through *i*:
            the return line (its derived delay where *derived*, else what
            a measured round trip leaves for it), the ADC and the
            discriminator."""
            back, why = returned.get(id(i), (0.0, ""))
            if derived:
                lines = by_input.get(id(i), [])
                back = max((line.delay_ns for line in lines), default=0.0)
                why = f"return line {back:g}" if lines else ""
            text = f"{why} + " if why else ""
            return (
                back + i.adc.pipeline_ns + i.discriminator.latency_ns,
                f"{text}ADC {i.adc.pipeline_ns:g} + discriminator {i.discriminator.latency_ns:g}",
            )

        # Every wire's latency, measured or derived, against its bound.
        wire_ns: dict[Wire, tuple[float, str, Input | None]] = {}
        for wire in self._wires:
            reader = _reader(wire, all_inputs)
            if reader is None:
                raise InvalidValueError(
                    f"wire {self._wire_text(wire)}: its source {self._named(wire.source)} is the "
                    "discriminator of no Input among the system's parts, so no readout gives it "
                    "a bit; start the wire from the Input, or add the Input that uses it"
                )
            link = wire.via.latency_ns if wire.via is not None else 0.0
            # The bound counts the return line as its stages derive it; a
            # wire not measured uses what a measured round trip leaves it.
            bound, bound_text = local(reader, derived=True)
            bound += link
            measured = self._measured_value(wire, f"latency of wire {self._wire_text(wire)}")
            if measured is None:
                base, base_text = local(reader)
                derived = base + link
                wire_ns[wire] = (
                    derived,
                    f"{_ns(derived)} derived ({base_text} + link {link:g}), not measured",
                    reader,
                )
                continue
            derived = bound
            parts_text = f"{bound_text} + link {link:g}"
            if measured < derived - _TOLERANCE * max(1.0, derived):
                raise InvalidValueError(
                    f"wire {self._wire_text(wire)}: measured {_ns(measured)}, below the "
                    f"{_ns(derived)} its parts take ({parts_text}); a measured latency "
                    "is at least what the parts derive: check the measurement or the parts"
                )
            else:
                wire_ns[wire] = (
                    measured,
                    f"measured {_ns(measured)}, {_ns(measured - derived)} above the "
                    f"{_ns(derived)} derived ({parts_text})",
                    reader,
                )

        outputs = [p for p in everything if isinstance(p, Output) and id(p) in by_output]
        inputs = [p for p in all_inputs if id(p) in by_input]
        ends: list[Output | Input] = [*outputs, *inputs]
        sequencers: list[Sequencer] = []
        for part in everything:
            if isinstance(part, Sequencer) and any(h.sequencer is part for h in ends):
                sequencers.append(part)
        index = {id(s): k for k, s in enumerate(sequencers)}

        # The tone banks and memories that several lines use.
        for bank_name, bank in [(self._named(t), t) for t in everything if isinstance(t, Tones)]:
            users = [h for h in ends if h.tones is bank]
            if len(users) > 1:
                explained.append(
                    f"{bank_name}: one bank of {bank.count} tones shared by "
                    f"{', '.join(self._named(h) for h in users)}; each line is held to "
                    f"{bank.count} (max_frequencies_per_line); the check of the tones they "
                    "use at once comes in a later release"
                )
        for memory in {id(o.memory): o.memory for o in outputs}.values():
            users_of = [o for o in outputs if o.memory is memory]
            on = list({id(o.sequencer): o.sequencer for o in users_of}.values())
            if len(on) > 1:
                raise InvalidValueError(
                    f"{self._named(memory)} is read by "
                    f"{', '.join(self._named(o) for o in users_of)}, on sequencers "
                    f"{', '.join(self._named(q) for q in on)}; a controller's waveform memory "
                    "is its own, and the check of a memory shared across sequencers comes in a "
                    "later release: give each sequencer its own Memory"
                )

        controllers: list[Controller] = []
        for seq in sequencers:
            k = index[id(seq)]
            name = self._named(seq)
            outs = [o for o in outputs if o.sequencer is seq]
            ins = [i for i in inputs if i.sequencer is seq]
            explained.append(f"{name} -> controllers[{k}] at {seq.clock_ghz:g} GHz")
            kw: dict[str, Any] = {"clock_ghz": seq.clock_ghz, "model": name}

            converters: list[tuple[Any, float]] = [(d, d.rate_ghz) for o in outs for d in o.dacs]
            converters += [(i.adc, i.adc.rate_ghz) for i in ins]
            first, rate = converters[0]
            for other, other_rate in converters[1:]:
                if _ratio(other_rate, rate) != 1:
                    raise InvalidValueError(
                        f"{name}: {self._named(first)} runs at {rate:g} GHz and "
                        f"{self._named(other)} at {other_rate:g} GHz; the lines of one "
                        "sequencer sample at one rate"
                    )
            kw["sample_rate_ghz"] = rate
            explained.append(
                f"  sample rate {rate:g} GHz <- "
                + ", ".join(dict.fromkeys(self._named(c) for c, _ in converters))
            )

            step = seq.issue_cycles
            reasons = []
            shortest, shortest_from = 0, None
            for o in outs:
                for dac in o.dacs:
                    grid, per_cycle = self._grid_cycles(dac, seq)
                    step = math.lcm(step, grid)
                    reasons.append(
                        f"{dac.grid_samples}-sample grid of {self._named(dac)} at "
                        f"{_fraction_text(per_cycle)} samples per cycle = {grid}"
                    )
                    if dac.min_samples:
                        least = math.ceil(dac.min_samples / per_cycle)
                        if least > shortest:
                            shortest, shortest_from = least, (dac, per_cycle)
            reasons.append(f"issue every {seq.issue_cycles}")
            kw["cycles_per_timestep"] = step
            explained.append(
                f"  timestep {step} cycles <- lcm of " + "; ".join(dict.fromkeys(reasons))
            )
            if shortest_from is not None:
                dac, per_cycle = shortest_from
                kw["min_pulse_cycles"] = shortest
                explained.append(
                    f"  shortest pulse {shortest} cycles <- {dac.min_samples} samples of "
                    f"{self._named(dac)} at {_fraction_text(per_cycle)} samples per cycle"
                )

            if outs:
                memories = list({id(o.memory): o.memory for o in outs}.values())
                samples = min(m.samples for m in memories)
                kw["waveform_memory_samples"] = samples
                shared = [m for m in memories if sum(o.memory is m for o in outs) > 1]
                if shared:
                    kw["waveform_memory"] = "shared"
                    explained.append(
                        f"  waveform memory shared, {samples} samples <- "
                        + ", ".join(
                            f"{self._named(m)} used by "
                            + ", ".join(self._named(o) for o in outs if o.memory is m)
                            for m in shared
                        )
                    )
                else:
                    explained.append(
                        f"  waveform memory per line, {samples} samples <- "
                        + ", ".join(self._named(m) for m in memories)
                    )

            served: list[Output | Input] = [*outs, *ins]
            banks = list({id(h.tones): h.tones for h in served}.values())
            if len({b.count for b in banks}) > 1:
                raise InvalidValueError(
                    f"{name}: its lines' tone banks hold different counts ("
                    + ", ".join(f"{self._named(b)} {b.count}" for b in banks)
                    + "); a controller holds each of its lines to one count of tones "
                    "(max_frequencies_per_line): give the banks of one sequencer one count"
                )
            per_line = banks[0].count
            kw["max_frequencies_per_line"] = per_line
            explained.append(
                f"  tones per line {per_line} <- "
                + ", ".join(f"{self._named(b)} ({b.count})" for b in banks)
            )

            step_ns = step / seq.clock_ghz
            fines = [o.fine_delay for o in outs if o.fine_delay is not None]
            fine_max = min((f.range_ns for f in fines), default=0.0)
            limit = next(
                (o for o in outs if o.fine_delay is not None and o.fine_delay.range_ns == fine_max),
                None,
            )
            if fines:
                kw["max_fine_delay_ns"] = fine_max
                steps = {f.step_ns for f in fines}
                if len(steps) > 1:
                    raise InvalidValueError(
                        f"{name}: its outputs' fine delays come in different steps ("
                        + ", ".join(
                            f"{self._named(o.fine_delay)} {_ns(o.fine_delay.step_ns)}"
                            for o in outs
                            if o.fine_delay is not None
                        )
                        + "); a controller states one step (fine_delay_step_ns): give the "
                        "outputs of one sequencer one step"
                    )
                kw["fine_delay_step_ns"] = fines[0].step_ns
                explained.append(
                    f"  fine delay up to {_ns(fine_max)} in steps of {_ns(fines[0].step_ns)} <- "
                    + ", ".join(
                        f"{self._named(o.fine_delay)} ({_ns(o.fine_delay.range_ns)})"
                        for o in outs
                        if o.fine_delay is not None
                    )
                )
            drive_lines = []
            readout_lines = []
            for o in outs:
                lines = by_output[id(o)]
                if lines[0].kind == "drive":
                    drive_lines.append(self._lowered(DriveLine, lines, o, step_ns, fine_max, limit))
                else:
                    # The acquisition opens a round trip after the probe
                    # leaves; on a shared line, the longest of its elements'.
                    trips = {k: probe_ns[k] + back_ns[k] for k in (x.element for x in lines)}
                    trip = max(trips.values())
                    readout_lines.append(
                        self._lowered(
                            ReadoutLine,
                            lines,
                            o,
                            step_ns,
                            fine_max,
                            limit,
                            probe_ns,
                            acquire_offset_ns=trip,
                        )
                    )
                    for line in lines:
                        explained.append(
                            f"    round trip of element {line.element}: {trip_text[line.element]}"
                        )
                    longest = (
                        ""
                        if len(trips) == 1
                        else f", the longest round trip of elements {', '.join(map(str, trips))}"
                    )
                    explained.append(f"    acquire offset {_ns(trip)}{longest}")
            kw["drive_lines"] = drive_lines
            kw["readout_lines"] = readout_lines

            if ins:
                slowest = max(ins, key=lambda i: local(i)[0])
                feedback_ns, why = local(slowest)
                why = f"{why} ({self._named(slowest)})"
                peers: dict[int, int] = {}
                wire_lines: list[str] = []
                for wire in self._wires:
                    used, text, reader = wire_ns[wire]
                    if reader is None or reader.sequencer is not seq or id(reader) not in by_input:
                        continue
                    target = wire.target
                    if isinstance(target, Output):
                        target = target.sequencer
                    line_text = f"  wire {self._wire_text(wire)}: {text}"
                    if id(target) not in index:
                        wire_lines.append(line_text + "; its target plays no line, not lowered")
                        continue
                    if target is seq:
                        if used > feedback_ns:
                            feedback_ns = used
                            why = f"wire {self._wire_text(wire)}, {text}"
                        wire_lines.append(
                            line_text + "; to its own sequencer, in the feedback latency"
                        )
                        continue
                    total = _cycles(used, seq.clock_ghz)
                    peers.setdefault(index[id(target)], 0)
                    wire_lines.append(line_text + f"; using {_ns(used)} = {total} cycles")
                    peers[index[id(target)]] = max(peers[index[id(target)]], total)
                feedback = _cycles(feedback_ns, seq.clock_ghz)
                kw["feedback_latency_cycles"] = feedback
                explained.append(f"  feedback {_ns(feedback_ns)} = {feedback} cycles <- {why}")
                explained.extend(wire_lines)
                if peers:
                    after = {r: max(0, c - feedback) for r, c in sorted(peers.items())}
                    kw["peer_latency_cycles"] = after
                    explained.append(
                        "  peer latency, cycles after the feedback latency <- "
                        + ", ".join(f"controllers[{r}] {c}" for r, c in after.items())
                    )
            controllers.append(Controller(**kw))

        for wire, (_used, text, reader) in wire_ns.items():
            if reader is None or id(reader) not in by_input:
                explained.append(
                    f"wire {self._wire_text(wire)}: {text}; its source reads no line, not lowered"
                )

        references = {id(s.reference): s.reference for s in sequencers}
        reference = next(iter(references.values())) if len(references) == 1 else None
        if isinstance(reference, Reference):
            explained.append(
                f"reference clock {reference.ghz:g} GHz <- {self._named(reference)}, "
                "shared by every sequencer"
            )
        elif sequencers:
            explained.append(
                "reference clock none: the sequencers share no one Reference, so each "
                "controller's start is known to one of its own cycles"
            )
        return ControlSystem(
            controllers=controllers,
            reference_clock_ghz=reference.ghz if isinstance(reference, Reference) else None,
        )

    def _lowered(
        self,
        cls: Any,
        lines: list[Line],
        output: Output,
        step_ns: float,
        fine_max: float,
        limit: Output | None,
        measured: Mapping[int, float] | None = None,
        **extra: Any,
    ) -> Any:
        given = [line.delay_ns if measured is None else measured[line.element] for line in lines]
        if max(given) - min(given) > _TOLERANCE * max(1.0, max(given)):
            raise InvalidValueError(
                f"{self._named(output)} reaches elements "
                f"{', '.join(str(line.element) for line in lines)} over {lines[0].kind} lines of "
                f"different delays ({', '.join(_ns(ns) for ns in given)}); one line has one "
                "delay"
            )
        delay = given[0]
        elements = [line.element for line in lines]
        what = (
            f"{lines[0].kind} line of element{'s' if len(elements) > 1 else ''} "
            f"{', '.join(map(str, elements))}"
        )
        stages = " + ".join(_stage_text(s) for s in lines[0].stages) or "no stages"
        if delay != lines[0].delay_ns:
            stages = f"measured (its stages derive {_ns(lines[0].delay_ns)})"
        split = self._split(what, delay, output, step_ns, fine_max, limit)
        self._explained.append(f"  {what}: delay {_ns(delay)} <- {stages}{split}")
        if len(elements) == 1:
            return cls(elements[0], delay_ns=delay, **extra)
        return cls(
            elements,
            delay_ns=delay,
            max_concurrent_tones=min(len(elements), output.tones.count),
            **extra,
        )

    def _split(
        self,
        what: str,
        delay: float,
        output: Output,
        step_ns: float,
        fine_max: float,
        limit: Output | None,
    ) -> str:
        """How a line's delay goes on the timestep grid and into fine delay,
        as text; an ``InvalidValueError`` for a delay neither can reach.
        *limit* is the output of the sequencer whose ``FineDelay`` has the
        shortest range, *fine_max* (``None``: no output has one)."""
        if not delay:
            return ""
        whole = math.floor(delay / step_ns + _TOLERANCE)
        rest = delay - whole * step_ns
        if rest < _TOLERANCE * max(1.0, delay):
            return f" = {whole} timesteps of {_ns(step_ns)}"
        low, high = whole * step_ns, (whole + 1) * step_ns
        on_grid = f"{whole} timesteps of {_ns(step_ns)}"
        fine = output.fine_delay
        if fine is None or limit is None:
            if limit is not None:
                raise InvalidValueError(
                    f"the {what} is delayed {_ns(delay)}, {_ns(rest)} past {on_grid}, and "
                    f"{self._named(output)} has no FineDelay while {self._named(limit)} of its "
                    "sequencer has one: a controller adds fine delay to all its lines or none; "
                    f"give it a FineDelay, or calibrate the delay to {low:g} or {high:g} ns"
                )
            nearest = low if rest <= step_ns / 2 else high
            return (
                f" = {on_grid} + {_ns(rest)} off the grid, with no fine delay: the compiler "
                f"rounds it to the nearest timestep, {nearest:g} ns, within the controller's "
                "alignment tolerance, or refuses it"
            )
        if rest > fine_max + _TOLERANCE * max(1.0, fine_max):
            raise InvalidValueError(
                f"the {what} is delayed {_ns(delay)}, {_ns(rest)} past {on_grid}, more than "
                f"the {_ns(fine_max)} of fine delay its controller adds (the range of "
                f"{self._named(limit.fine_delay)}, the shortest of its sequencer's); calibrate "
                f"the delay to {low:g} or {high:g} ns, or give its outputs a FineDelay of a "
                "longer range"
            )
        added = _nearest_step(rest, fine.step_ns, fine_max)
        text = f" = {on_grid} + {_ns(added)} fine delay ({self._named(fine)})"
        residual = rest - added
        if abs(residual) > _TOLERANCE * max(1.0, rest):
            text += f", {_ns(residual)} from the delay at its nearest step of {_ns(fine.step_ns)}"
        return text


def _nearest_step(rest: float, step: float, most: float) -> float:
    """The whole number of *step* ns nearest *rest*, at most *most*: what a
    fine delay in steps adds, as the compiler rounds it."""
    steps = math.floor(rest / step + 0.5 + _TOLERANCE)
    if steps * step > most + _TOLERANCE:
        steps = math.floor(most / step + _TOLERANCE)
    return steps * step


_PORT = {"drive": "drive", "probe": "readout"}
# The measured keys of a readout's halves, by port name.
_HALVES = {"readout": "round trip", "readout.probe": "probe half"}


def _stage_text(stage: Stage) -> str:
    return f"{type(stage).__name__} {stage.delay_ns:g}"


def _converters(part: Output | Input) -> tuple[Any, ...]:
    return part.dacs if isinstance(part, Output) else (part.adc, part.discriminator)


def _memory(part: Output | Input) -> tuple[Any, ...]:
    return (part.memory,) if isinstance(part, Output) else ()


def _reader(wire: Wire, inputs: list[Input]) -> Input | None:
    """The input of *inputs* whose measured bit *wire* carries."""
    for i in inputs:
        if wire.source is i or wire.source is i.discriminator:
            return i
    return None
