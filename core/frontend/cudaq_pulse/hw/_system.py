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
    by where it is reached first, ``core0.tones``). ``lines`` are the
    ``Line`` objects from outputs to qudits and from qudits to inputs;
    ``wires`` the ``Wire`` objects that carry measured bits between
    instruments (wires that components declare inside themselves are found
    there too). ``measured`` maps a wire to its measured latency in ns,
    from the end of a readout to the first cycle the wire's target can act
    on its bit.

    The derivation is a lower bound: a wire's latency is at least what its
    parts add up to (the ADC's pipeline, the discriminator, the link). A
    measured value below that bound is an ``InvalidValueError`` naming the
    wire and both values; one above it is used, and ``explain()`` reports
    the gap. Measurements drift: to follow them, make the system again with
    new values, ``system.with_measured({wire: ns})``; re-calibrating them
    is not automatic.

    ``control_system`` is the ``pulse.ControlSystem`` it derives, for
    ``pulse.quantum_system(..., control_system=system.control_system)``:
    one ``pulse.Controller`` for each sequencer that a line's output or
    input uses, in the order of ``parts``, with

    * its clock, and the sample rate of its DACs and ADCs;
    * its timestep: the least common multiple of each DAC's grid in
      sequencer cycles and the sequencer's ``issue_cycles``;
    * its shortest pulse, from the DACs' ``min_samples``;
    * its waveform memory, ``"shared"`` when two of its lines read one
      ``Memory``;
    * the tones each of its lines may use, from its ``Tones`` bank;
    * a ``DriveLine`` or ``ReadoutLine`` for each line, whose delay is the
      sum of the line's stages;
    * its feedback latency, the ADC's pipeline and the discriminator's
      latency, and the latency to each controller its wires reach.

    Lines that share a ``Tones`` bank are each held to the bank's count of
    tones (``max_frequencies_per_line``). The bank-wide check, of the tones
    that all its lines use at once, comes in a later release, as does any
    check of what ``Memory`` holds beyond the controller's
    ``waveform_memory_samples``.

    The clock rules are checked when the system is made, and an error names
    the part: a sequencer's clock must be a whole multiple of its
    ``Reference``, and a DAC's sample grid must be whole cycles of its
    sequencer (or a whole fraction of one). ``reference_clock_ghz`` of the
    control system is the ``Reference`` all its sequencers share, if they
    share one.
    """

    def __init__(
        self,
        *,
        parts: Mapping[str, Part | Sequence[Part]],
        lines: Sequence[Line],
        wires: Sequence[Wire] = (),
        measured: Mapping[Wire, float] | None = None,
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
    def measured(self) -> Mapping[Wire, float]:
        """The measured latency of each wire that has one, in ns."""
        return self._measured

    @property
    def control_system(self) -> ControlSystem:
        """The ``pulse.ControlSystem`` it derives."""
        return self._control_system

    def with_measured(self, measured: Mapping[Wire, float]) -> System:
        """The same system with these measured latencies in place of its own,
        derived again; the hook for latencies that drift."""
        return System(parts=self._parts, lines=self._lines, wires=self._wires, measured=measured)

    def name_of(self, part: Any) -> str:
        """The name a part goes by here: ``core0.tones``."""
        found = self._names.get(id(part))
        if found is not None:
            return found
        index = getattr(getattr(part, "part", None), "index", None)
        if index is not None:
            return f"qudit {index} {part.name}"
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
        if line.kind == "drive":
            ends = f"{self._named(line.source)} -> qudit {line.qudit} drive"
        else:
            ends = f"qudit {line.qudit} readout -> {self._named(line.target)}"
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
        """A DAC's grid in cycles of its sequencer, and its samples per cycle."""
        per_cycle = _ratio(dac.rate_ghz, sequencer.clock_ghz)
        if per_cycle is None:
            raise InvalidValueError(
                f"{self._named(dac)}: its {dac.rate_ghz:g} GHz rate has no whole-sample ratio "
                f"to the {sequencer.clock_ghz:g} GHz clock of {self._named(sequencer)}"
            )
        cycles = Fraction(dac.grid_samples) / per_cycle
        if cycles.denominator == 1:
            return int(cycles), per_cycle
        if (per_cycle / dac.grid_samples).denominator == 1:
            # A grid finer than a cycle, whole times in each.
            return 1, per_cycle
        raise InvalidValueError(
            f"{self._named(dac)}: a {dac.grid_samples}-sample grid at "
            f"{_fraction_text(per_cycle)} samples per cycle of {self._named(sequencer)} is "
            f"{_fraction_text(cycles)} cycles; a sample grid must be whole sequencer cycles"
        )

    def _derive(self, everything: list[Any]) -> ControlSystem:
        from .._system import Controller, ControlSystem, DriveLine, ReadoutLine

        explained = self._explained
        drive_of: dict[int, Line] = {}
        read_of: dict[int, Line] = {}
        by_output: dict[int, list[Line]] = {}
        by_input: dict[int, list[Line]] = {}
        for line in self._lines:
            hardware = line.hardware
            self._require_named(
                hardware,
                f"the {'Output' if line.kind == 'drive' else 'Input'} of the {line.kind} line "
                f"of qudit {line.qudit}",
            )
            seen = drive_of if line.kind == "drive" else read_of
            if line.qudit in seen:
                raise InvalidValueError(
                    f"qudit {line.qudit} has two {line.kind} lines: "
                    f"{self._line_text(seen[line.qudit])}; and {self._line_text(line)}"
                )
            seen[line.qudit] = line
            grouped = by_output if line.kind == "drive" else by_input
            grouped.setdefault(id(hardware), []).append(line)
        for wire in self._wires:
            self._require_named(wire.source, f"the source of a wire ({short(wire.source)})")
            self._require_named(wire.target, f"the target of a wire ({short(wire.target)})")
        for wire, value in self._measured.items():
            if wire not in self._wires:
                raise InvalidValueError(
                    "measured names a wire the system does not have; give it in wires= or "
                    "measure a wire of the system"
                )
            if isinstance(value, bool) or not isinstance(value, int | float) or not value >= 0:
                raise InvalidValueError(
                    f"the measured latency of wire {self._wire_text(wire)} must be a number of "
                    f"ns, zero or more, got {value!r}"
                )

        outputs = [p for p in everything if isinstance(p, Output) and id(p) in by_output]
        inputs = [p for p in everything if isinstance(p, Input) and id(p) in by_input]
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
            per_line = min(b.count for b in banks)
            kw["max_frequencies_per_line"] = per_line
            explained.append(
                f"  tones per line {per_line} <- "
                + ", ".join(f"{self._named(b)} ({b.count})" for b in banks)
            )

            drive_lines = []
            for o in outs:
                drive_lines.append(self._lowered(DriveLine, by_output[id(o)], o.tones))
            readout_lines = []
            for i in ins:
                readout_lines.append(self._lowered(ReadoutLine, by_input[id(i)], i.tones))
            kw["drive_lines"] = drive_lines
            kw["readout_lines"] = readout_lines

            if ins:
                local = {id(i): i.adc.pipeline_ns + i.discriminator.latency_ns for i in ins}
                slowest = max(ins, key=lambda i: local[id(i)])
                feedback_ns = local[id(slowest)]
                why = (
                    f"ADC {slowest.adc.pipeline_ns:g} ({self._named(slowest.adc)}) + "
                    f"discriminator {slowest.discriminator.latency_ns:g} "
                    f"({self._named(slowest.discriminator)})"
                )
                peers: dict[int, int] = {}
                wire_lines: list[str] = []
                for wire in self._wires:
                    reader = _reader(wire, ins)
                    if reader is None:
                        continue
                    target = wire.target
                    if isinstance(target, Output):
                        target = target.sequencer
                    link = wire.via.latency_ns if wire.via is not None else 0.0
                    derived = local[id(reader)] + link
                    parts_text = (
                        f"ADC {reader.adc.pipeline_ns:g} + discriminator "
                        f"{reader.discriminator.latency_ns:g} + link {link:g}"
                    )
                    used = derived
                    measured = self._measured.get(wire)
                    text = f"  wire {self._wire_text(wire)}: "
                    if measured is None:
                        text += f"{_ns(derived)} derived ({parts_text}), not measured"
                    elif measured < derived - _TOLERANCE * max(1.0, derived):
                        raise InvalidValueError(
                            f"wire {self._wire_text(wire)}: measured {_ns(measured)}, below the "
                            f"{_ns(derived)} its parts take ({parts_text}); a measured latency "
                            "is at least what the parts derive: check the measurement or the parts"
                        )
                    else:
                        used = float(measured)
                        text += (
                            f"measured {_ns(used)}, {_ns(used - derived)} above the "
                            f"{_ns(derived)} derived ({parts_text})"
                        )
                    if id(target) not in index:
                        wire_lines.append(text + "; its target plays no line, not lowered")
                        continue
                    if target is seq:
                        if used > feedback_ns:
                            feedback_ns = used
                            why = f"wire {self._wire_text(wire)}, {text.split(': ', 1)[1]}"
                        wire_lines.append(text + "; to its own sequencer, in the feedback latency")
                        continue
                    total = _cycles(used, seq.clock_ghz)
                    peers.setdefault(index[id(target)], 0)
                    wire_lines.append(text + f"; using {_ns(used)} = {total} cycles")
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

    def _lowered(self, cls: Any, lines: list[Line], tones: Tones) -> Any:
        delays = {line.delay_ns for line in lines}
        if len(delays) > 1:
            raise InvalidValueError(
                f"{self._named(lines[0].hardware)} reaches qudits "
                f"{', '.join(str(line.qudit) for line in lines)} over lines of different delays "
                f"({', '.join(_ns(line.delay_ns) for line in lines)}); one line has one delay"
            )
        delay = lines[0].delay_ns
        qudits = [line.qudit for line in lines]
        stages = " + ".join(_stage_text(s) for s in lines[0].stages) or "no stages"
        self._explained.append(
            f"  {lines[0].kind} line of qudit{'s' if len(qudits) > 1 else ''} "
            f"{', '.join(map(str, qudits))}: delay {_ns(delay)} <- {stages}"
        )
        if len(qudits) == 1:
            return cls(qudits[0], delay_ns=delay)
        return cls(qudits, delay_ns=delay, max_concurrent_tones=min(len(qudits), tones.count))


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
