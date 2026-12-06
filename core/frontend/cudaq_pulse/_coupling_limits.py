# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The check of a controller's limits on a program that holds a coupling
line (decisions 343, 344).

The walks every other program is checked from refuse such a program (its
exports refuse it too). It is checked in two parts:

- everything but its coupling lines, by the check every program takes,
  given a view of the program (``_PlainView``) in which the pulses and waits
  on coupling lines are events of the kind ``"coupling"``: no limit of a
  drive or readout counts them;
- its coupling lines, here: each is held to its controller's timing and
  counting limits as a drive line is, with what its ``CouplingLine`` states
  for itself in place of the controller's (``sample_rate_ghz``,
  ``cycles_per_timestep``, ``min_idle_cycles``, ``min_pulse_cycles``,
  ``max_pulse_cycles``, ``waveform_memory_samples``), to ``max_volts`` and
  ``max_volts_per_ns`` through ``amplitude_per_volt``, and never to
  ``Controller.max_amplitude``, ``Controller.max_slew_per_ns`` or the limits
  of a tone. The pulses on coupling lines count toward ``max_pulses`` and a
  shared waveform memory with the controller's others.

A program without a coupling line never loads this module."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

from ._errors import UnsupportedError
from ._programs import _CheckedPerCall

if TYPE_CHECKING:
    from ._system import Controller
    from .compiler import ScheduledKernel

# What the walks of every other program say of one that holds a coupling
# line (bindings.cpp, refuseCouplingLines), word for word: the refusal the
# check of such a program takes for its own walk.
REFUSAL = (
    "this program holds a coupling line, which is not exported: not in "
    "cudaq-pulse.controller/1, cudaq-pulse.controller/2 or "
    "cudaq-pulse.emulation/1, whose formats do not change. A backend is "
    "to read such a program through the typed walk of the scheduled "
    "program, which is not available yet. It compiles for a control "
    "system, which checks its controller's limits, and pulse.simulate "
    "simulates it"
)

# The kind a pulse or wait on a coupling line has in the plain view.
_KIND = "coupling"

# A value this much past a limit is past it; less is rounding.
_ROUNDING = 1e-9

# The most executions of operations the check of a program that holds a
# coupling line walks one by one (about 2.5 KB and 22 us each): past it, the
# program is refused by name instead of filling memory.
MAX_EXECUTIONS = 2_000_000


def refused(error: BaseException) -> bool:
    """Whether *error* is the walks' refusal of a program that holds a coupling line."""
    return isinstance(error, UnsupportedError) and str(error) == REFUSAL


def _quiet(run: Any, *args: Any) -> Any:
    """``run(*args)``, called while the walks' refusal is handled: what it
    raises is shown without that refusal, which is not the user's."""
    try:
        return run(*args)
    except BaseException as error:
        error.__suppress_context__ = True
        raise


class _PlainView:
    """A program's module as the check of everything but its coupling lines
    reads it: its controller walks are the walk that knows coupling lines
    (``coupled_controller_program``), with each pulse and wait on a coupling
    line an event of the kind ``"coupling"`` and each coupling line naming
    its controller (``"controller"``); the rest is the module's."""

    __slots__ = ("_module", "_owners")

    def __init__(self, module: Any, owners: Mapping[int, int | None]) -> None:
        self._module = module
        # By line index, the controller of each coupling line.
        self._owners = owners

    def __getattr__(self, name: str) -> Any:
        return getattr(self._module, name)

    def specialize(self, *args: Any, **kwargs: Any) -> _PlainView:
        return _PlainView(self._module.specialize(*args, **kwargs), self._owners)

    def controller_check(self, *args: Any, **kwargs: Any) -> tuple[list[str], bool]:
        # Sends the check to its walk, which reads this view's events.
        return ["a program that holds a coupling line is checked from its walk"], False

    def controller_program(
        self,
        parameters: Any,
        amplitudes: Any,
        segments: bool = False,
        rolled: bool = False,
        waveform: Any = None,
        own: Any = None,
        slots: list[int] | None = None,
        exportable: bool = True,
        ids: Any = None,
    ) -> tuple[Any, ...]:
        if rolled or waveform is not None or ids is not None:
            raise UnsupportedError(
                "the check of a program that holds a coupling line reads every execution of "
                "the program, not a rolled walk"
            )
        walked = self._module.coupled_controller_program(parameters, amplitudes, own)
        lines, events = walked[0], walked[1]
        self._relabel(lines, events)
        if slots is not None:
            slots.extend(-1 for _ in lines)
        if own is None:
            return lines, events, walked[2]
        off = [entry for entry in walked[3] if events[entry[0]]["kind"] != _KIND]
        return lines, events, walked[2], off

    def _relabel(self, lines: Any, events: Any) -> None:
        """Each coupling line names its controller, and each pulse and wait
        on one is an event of the kind ``"coupling"``."""
        coupling = set()
        for line in lines:
            if line["role"] == "coupling":
                coupling.add(line["line"])
                line["controller"] = self._owners.get(line["line"])
        for event in events:
            if event.get("line") in coupling and event["kind"] in ("drive", "wait"):
                event["kind"] = _KIND

    def controller_events(
        self,
        parameters: Any,
        amplitudes: Any,
        slots: list[int] | None = None,
        repeats: Any = None,
        periods: Any = None,
        segments: Any = None,
        phases: list[Any] | None = None,
    ) -> tuple[Any, Any]:
        if phases is None:
            lines, events, _ = self.controller_program(parameters, amplitudes, slots=slots)
            return lines, events
        # The slew check of drive lines: the walk that gives their phases.
        lines, events = self._module.coupled_controller_events(parameters, amplitudes, phases)
        self._relabel(lines, events)
        if slots is not None:
            slots.extend(-1 for _ in lines)
        return lines, events

    def controller_events_on(
        self,
        parameters: Any,
        amplitudes: Any,
        num: int,
        den: int,
        grid: int,
        slots: list[int] | None = None,
        repeats: Any = None,
        periods: Any = None,
    ) -> tuple[Any, Any, Any, Any]:
        lines, events, _, off = self.controller_program(
            parameters, amplitudes, own=(num, den, grid), slots=slots
        )
        return lines, events, off, []


def _plain_view(lowered: ScheduledKernel, owners: Mapping[int, int | None]) -> Any:
    """A copy of *lowered* whose module, and module of its values, are seen
    through ``_PlainView``: *lowered* itself is not changed, so the check is
    the same from any thread and leaves nothing behind."""
    concrete = lowered._concrete()
    copy = object.__new__(type(lowered))
    for cls in type(lowered).__mro__:
        for name in cls.__dict__.get("__slots__", ()):
            if name in ("__weakref__", "__dict__"):
                continue
            slot = cls.__dict__.get(name)
            try:
                value = slot.__get__(lowered, type(lowered))  # type: ignore[union-attr]
            except AttributeError:
                continue
            object.__setattr__(copy, name, value)
    own = getattr(lowered, "__dict__", None)
    if own:
        copy.__dict__.update(own)
    module = lowered._module
    object.__setattr__(copy, "_module", _PlainView(module, owners))
    object.__setattr__(
        copy, "_concrete_module", None if concrete is module else _PlainView(concrete, owners)
    )
    return copy


def _controllers(lowered: ScheduledKernel) -> tuple[Any, ...]:
    """The controllers ``lowered.lines`` numbers its lines' controllers among."""
    machine = lowered.options.machine
    system = machine._system
    if system is not None:
        return tuple(system.controllers)
    return () if machine.controller is None else (machine.controller,)


def _refuse_unsupported(lowered: ScheduledKernel, controllers: Sequence[Any] | None = None) -> None:
    """Refuses by name what the check of a program that holds a coupling
    line does not do yet: a qudit that a call binds, a controller that plays
    the program and has update buses (*controllers*, else those that play
    its lines), and more records than the check walks one at a time,
    counted before any is made."""
    if lowered._role is not None:
        raise UnsupportedError(
            "a program that holds a coupling line and binds qudits when it is called (a "
            "parameter annotated Qudit) does not compile for a control system yet; pass the "
            "qudits as static arguments"
        )
    buses(_playing(lowered) if controllers is None else controllers)
    module = lowered._module
    with lowered._lock:
        executions = module.coupled_executions()
    if executions is None or executions > MAX_EXECUTIONS:
        counted = "more than 2**63" if executions is None else f"{executions:,}"
        raise UnsupportedError(
            "a program that holds a coupling line is checked against its controller's limits "
            "one pulse, readout, wait, sync and tone change at a time, each loop round and "
            f"both arms of a measured if counted, at most {MAX_EXECUTIONS:,} of them yet, and "
            f"this one has {counted}; give its loops fewer rounds, or compile it with no "
            "control system to simulate it"
        )


def _playing(lowered: ScheduledKernel) -> list[Any]:
    """The controllers that play a line of *lowered*."""
    controllers = _controllers(lowered)
    machine = lowered.options.machine
    system = machine._system
    if machine.controller is not None and len(controllers) <= 1:
        return [machine.controller]
    if system is not None and system._plays_everything:
        return list(controllers[:1])
    owners = {row.controller for row in lowered.lines if row.controller is not None}
    return [controllers[index] for index in sorted(owners) if index < len(controllers)]


# Why a program that holds a coupling line does not compile for a controller with update buses.
BUSES = (
    "a controller with update_buses does not compile a program that holds a coupling line "
    "yet: the check and the spacing of its update buses do not read coupling lines; compile "
    "it for a controller without update_buses, or with no control system to simulate it"
)


def buses(controllers: Sequence[Any]) -> None:
    """Refuses a program that holds a coupling line for controllers with
    update buses, which its check does not read yet."""
    for controller in controllers:
        if controller is not None and controller.update_buses:
            raise UnsupportedError(BUSES)


def checked(lowered: ScheduledKernel) -> ScheduledKernel:
    """``compiler._check_controller`` of a program that holds a coupling line."""
    return _quiet(_checked, lowered)  # type: ignore[no-any-return]


def _checked(lowered: ScheduledKernel) -> ScheduledKernel:
    from .compiler import _over_concurrency
    from .controller import _limit_error

    _refuse_unsupported(lowered)
    machine = lowered.options.machine
    exact = False
    if lowered.scheduled and lowered.waits is None:
        violations, exact = _found(lowered, machine.controller, machine._system)
        over, known = _over_concurrency(_plain_view(lowered, _owners(lowered)))
        if over:
            violations = [*violations, *over]
        exact = exact and known
        if violations:
            raise _limit_error(lowered, violations)
    if exact:
        return lowered
    return _CoupledPerCall(lowered)


def check(lowered: ScheduledKernel, limits: Controller | None) -> list[str]:
    """``controller.check`` of a program that holds a coupling line."""
    return _quiet(_check, lowered, limits)  # type: ignore[no-any-return]


def _check(lowered: ScheduledKernel, limits: Controller | None) -> list[str]:
    from .compiler import _over_concurrency

    machine = lowered.options.machine
    limits = limits if limits is not None else machine.controller
    other = limits is not machine.controller
    _refuse_unsupported(lowered, (limits,) if other else None)
    over: Sequence[str] = []
    if not other and (machine.controller is not None or machine._system is not None):
        over = _over_concurrency(_plain_view(lowered, _owners(lowered)))[0]
    if limits is None:
        return list(over)
    if not other:
        found = _found(lowered, limits, machine._system)[0]
    else:
        found = _found(lowered, limits, None, (limits,))[0]
    seen = _plain_view(lowered, _owners(lowered))
    if any(len(line) > 2 for line in limits._all_lines):
        from ._shared_lines import against

        found = [*found, *against(seen, limits)]
    if other and limits._analog:
        # The limits of the other controller's drive lines' analog output,
        # as the check of a program without a coupling line adds them.
        from ._line_limits import violations as analog

        found = [*found, *analog(seen, limits)[0]]
    return [*found, *over]


def _owners(lowered: ScheduledKernel) -> dict[int, int | None]:
    return {row.index: row.controller for row in lowered.lines if row.role == "coupling"}


def _found(
    lowered: ScheduledKernel,
    limits: Controller | None,
    system: Any,
    controllers: tuple[Any, ...] | None = None,
) -> tuple[list[str], bool]:
    """The limits *lowered* exceeds whatever its float values, and whether
    that is exact (``controller._compile_check``): of *limits* (one
    controller) or of the controllers of *system*."""
    from .controller import _compile_check

    owners = _owners(lowered)
    if controllers is not None:
        # Checked for a controller it was not compiled for: its lines.
        owners = dict.fromkeys(owners, 0)
    found, exact = _compile_check(_plain_view(lowered, owners), limits, system)
    found = list(found)
    unresolved: list[str] = []
    found = _coupling_violations(lowered, found, unresolved, controllers)
    return found, exact and not unresolved


class _CoupledPerCall(_CheckedPerCall):
    """A program that holds a coupling line whose controller limits some
    float values exceed and others do not: each call's values are checked
    when they are bound, as ``_CheckedPerCall``'s are."""

    __slots__ = ()

    def _accept(self, view: ScheduledKernel, placement: bytes = b"") -> ScheduledKernel:
        from ._programs import _ACCEPTED_CALLS, _bits
        from .controller import _limit_error

        arguments = view.arguments
        for v in arguments:
            if v.__class__ is not float and v.__class__ is not int or v - v != 0.0:
                arguments = tuple(view._checked_arguments())
                break
        key = _bits(arguments) + placement
        if key not in self._accepted:
            violations = _quiet(_call_violations, view)
            if violations:
                raise _limit_error(view, violations)
            if len(self._accepted) >= _ACCEPTED_CALLS:
                self._accepted.clear()
            self._accepted.add(key)
        return view


def _call_violations(view: ScheduledKernel) -> list[str]:
    """The limits one call's values exceed (``controller._call_violations``)."""
    from .compiler import _over_concurrency
    from .controller import _system_call_violations

    _refuse_unsupported(view)
    seen = _plain_view(view, _owners(view))
    found = list(_system_call_violations(seen))
    over = _over_concurrency(seen)[0]
    found = _coupling_violations(view, found, None, None)
    return [*found, *over]


# ── The coupling lines' own check ───────────────────────────────────────────


def _what(qudits: Sequence[int]) -> str:
    from ._coupling_lines import _and

    many = len(qudits) > 1
    return f"coupling of qudit{'s' if many else ''} {_and(qudits)}"


def _coupling_violations(
    lowered: ScheduledKernel,
    found: list[str],
    unresolved: list[str] | None,
    controllers: tuple[Any, ...] | None,
) -> list[str]:
    """*found*, the violations of everything but the coupling lines, with
    those of the coupling lines: each line's own (below), and the counts a
    controller keeps of all its lines (``max_pulses``, a shared waveform
    memory), which replace the ones *found* has. With *unresolved*, what
    depends on a call's values is noted there."""
    from ._coupling_lines import CouplingLine
    from ._system import _label
    from .controller import _AMPLITUDES, _PARAMETERS

    machine = lowered.options.machine
    program_ghz = float(lowered.quantum_system.clock_ghz)
    if controllers is None:
        # The controllers it was compiled for, on its clocks.
        controllers = _controllers(lowered)
        if machine.controller is not None and len(controllers) == 1:
            controllers = (machine.controller,)
        clocks = (lowered._generic or lowered).clocks
    else:
        from . import _clocks

        clocks = _clocks.plan(controllers[0], program_ghz, machine.reference_clock_ghz)
    if not controllers:
        return found
    module = lowered._concrete()
    with lowered._lock:
        lines, events, _ = module.coupled_controller_program(_PARAMETERS, _AMPLITUDES)
    rows = lowered.lines
    several = len(controllers) > 1
    system = machine._system

    def owner_of(index: int) -> int | None:
        row = rows[index]
        if row.role == "coupling":
            if len(controllers) == 1:
                return 0
            return row.controller
        if not several:
            return 0
        if system is None:
            return 0
        if system._plays_everything:
            return 0
        return system._line_owners.get((row.role, row.qudits[0]))

    def clock_of(index: int) -> Any:
        if clocks is None:
            return None
        if clocks.owners is None:
            return clocks.controllers[0]
        return clocks.controllers[index]

    def label(index: int, text: str) -> str:
        return f"{_label(index, controllers[index])}: {text}" if several else text

    by_line: dict[int, list[dict[str, Any]]] = {}
    for event in events:
        if event["kind"] in ("drive", "readout", "wait") and event.get("line") is not None:
            by_line.setdefault(event["line"], []).append(event)

    out: list[str] = []
    for line in lines:
        index = line["line"]
        if line["role"] != "coupling":
            continue
        row = rows[index]
        owner = owner_of(index)
        if owner is None:
            continue
        controller = controllers[owner]
        declared: CouplingLine | None = next(
            (c for c in controller.coupling_lines if c.qudits == row.qudits), None
        )
        name = f"line {index} ({_what(row.qudits)})"
        if declared is None:
            out.append(
                label(
                    owner,
                    f"{name} is not a coupling line of this controller; give it "
                    f"CouplingLine({row.qudits[0] if len(row.qudits) == 1 else row.qudits!r})",
                )
            )
            continue
        clock = clock_of(owner)
        texts = _line_violations(
            name,
            declared,
            controller,
            clock,
            program_ghz,
            by_line.get(index, []),
            events,
            unresolved,
        )
        out.extend(label(owner, text) for text in texts)

    if any(c is not None and c.supports is not None for c in controllers):
        out.extend(_capabilities(lowered, lines, events, rows, controllers, owner_of, set(found)))

    # The counts a controller keeps of all its lines.
    for owner, controller in enumerate(controllers):
        clock = clock_of(owner)
        mine = [
            e
            for e in events
            if e["kind"] in ("drive", "readout")
            and e.get("end_cycles") is not None
            and owner_of(e["line"]) == owner
        ]
        coupled = {id(e) for e in mine if rows[e["line"]].role == "coupling"}
        if not coupled:
            continue
        own_events = [_in_own(e, clock) for e in mine]
        if controller.max_pulses is not None:
            from .controller import _event_count

            plain = [e for e, m in zip(own_events, mine, strict=True) if id(m) not in coupled]
            was = (
                _event_count(plain, controller.max_pulses, controller._runs_loops)
                if len(plain) > controller.max_pulses
                else []
            )
            now = (
                _event_count(own_events, controller.max_pulses, controller._runs_loops)
                if len(own_events) > controller.max_pulses
                else []
            )
            found = _replaced(found, [label(owner, t) for t in was], [])
            out.extend(label(owner, t) for t in now)
        if (
            controller.waveform_memory_samples is not None
            and str(controller.waveform_memory) == "shared"
        ):
            shared = [
                (e, m)
                for e, m in zip(own_events, mine, strict=True)
                if id(m) not in coupled or _memory_of(rows, m, controller) is None
            ]
            text = _shared_memory(shared, controller, clock, program_ghz, unresolved, rows)
            plain_text = _shared_memory(
                [(e, m) for e, m in shared if id(m) not in coupled],
                controller,
                clock,
                program_ghz,
                None,
                rows,
            )
            if plain_text is not None:
                found = _replaced(found, [label(owner, plain_text)], [])
            if text is not None:
                out.append(label(owner, text))
    return [*found, *out]


def _capabilities(
    lowered: ScheduledKernel,
    lines: Sequence[Mapping[str, Any]],
    events: Sequence[Mapping[str, Any]],
    rows: Any,
    controllers: Sequence[Any],
    owner_of: Any,
    said: set[str],
) -> list[str]:
    """What the pulses and waits on coupling lines need of their controller
    that it does not support (``Controller.supports``): ``"play"`` or
    ``"wait"``, ``"branch"`` in a measured branch, and ``"forward_outcome"``
    of the controller that reads a measurement it depends on; as the check
    of a drive line words it, and each once: none of *said*, what the rest of
    the check found."""
    from ._system import _DESCRIBE, _NEEDS, _label

    machine = lowered.options.machine
    system = machine._system
    bare = system is not None and getattr(system._machine, "_bare", False)
    several = len(controllers) > 1
    coupling = {line["line"] for line in lines if line["role"] == "coupling"}
    found: list[str] = []

    def need(index: int | None, capability: str, event: Mapping[str, Any]) -> None:
        if index is None:
            return
        controller = controllers[index]
        if controller.supports is None or capability in controller.supports:
            return
        name = _label(index, controller) if several else f"controllers[{index}]"
        line = event["line"]
        if line in coupling:
            where = f"the {event['kind']} on line {line} ({_what(rows[line].qudits)})"
        else:
            where = f"the {event['kind']} on line {line} (qudit {event['qudit']})"
        if event["start_cycles"] is not None:
            where += f" at cycle {event['start_cycles']}"
        needs = f"{name}: {where} needs {capability!r}"
        text = (
            f"{needs}, which the one Controller compile() was given does not support; write "
            f"that part of the program without {capability!r}, or {_DESCRIBE}"
            if bare
            else f"{needs}, which the controller does not support; run that part of the "
            f"program on a controller that supports it, or write it without {capability!r}"
        )
        if text not in said:
            said.add(text)
            found.append(text)

    for event in events:
        if event.get("line") not in coupling or event["kind"] not in _NEEDS:
            continue
        index = owner_of(event["line"])
        need(index, _NEEDS[event["kind"]], event)
        if event["conditions"]:
            need(index, "branch", event)
        for condition in event["conditions"]:
            for ref in condition["readouts"]:
                readout = events[ref]
                source = owner_of(readout["line"])
                if source is not None and index is not None and source != index:
                    need(source, "forward_outcome", readout)
    return found


def _replaced(found: list[str], old: list[str], new: list[str]) -> list[str]:
    """*found* without the texts *old*, then with *new*."""
    if not old:
        return [*found, *new]
    gone = set(old)
    return [text for text in found if text not in gone] + new


def _memory_of(rows: Any, event: Mapping[str, Any], controller: Any) -> int | None:
    """The waveform memory of its own of the coupling line *event* plays on."""
    qudits = rows[event["line"]].qudits
    for line in controller.coupling_lines:
        if line.qudits == qudits:
            return line.waveform_memory_samples  # type: ignore[no-any-return]
    return None


def _ratio(clock: Any) -> tuple[int, int]:
    """Own cycles per program cycle, as (a, b)."""
    if clock is None:
        return 1, 1
    return clock.ratio.numerator, clock.ratio.denominator


def _in_own(event: Mapping[str, Any], clock: Any) -> dict[str, Any]:
    """A copy of *event* with its times in the cycles of *clock*'s controller."""
    a, b = _ratio(clock)
    copy = dict(event)
    if a != b:
        for key in ("start_cycles", "duration_cycles", "end_cycles"):
            value = copy.get(key)
            if value is not None:
                copy[key] = -((-value * a) // b)
    return copy


def _samples_per_own(rate: float | None, controller: Any, program_ghz: float) -> tuple[int, int]:
    """Samples per cycle of *controller*'s clock at *rate* (else one per cycle)."""
    if rate is None:
        return 1, 1
    from . import _clocks

    return _clocks.made_for(rate, controller.clock_ghz or program_ghz)


def _shared_memory(
    pairs: list[tuple[dict[str, Any], Mapping[str, Any]]],
    controller: Any,
    clock: Any,
    program_ghz: float,
    unresolved: list[str] | None,
    rows: Any,
) -> str | None:
    """The violation of *controller*'s shared waveform memory by the played
    events of *pairs* (each in its controller's cycles, and as walked)."""
    from .controller import shape_key

    stored: dict[Any, int] = {}
    unknown = 0
    for own, event in pairs:
        rate = controller.sample_rate_ghz
        if rows[event["line"]].role == "coupling":
            for line in controller.coupling_lines:
                if line.qudits == rows[event["line"]].qudits and line.sample_rate_ghz is not None:
                    rate = line.sample_rate_ghz
        num, den = _samples_per_own(rate, controller, program_ghz)
        samples = -(-own["duration_cycles"] * num // den)
        key = shape_key(event.get("waveform"))
        if key is not None:
            stored[(key, own["duration_cycles"])] = samples
        elif unresolved is not None:
            unknown += samples
        else:
            stored[("event", event["index"])] = samples
    used = sum(stored.values())
    most = controller.waveform_memory_samples
    if used > most:
        return (
            f"its waveforms take {used} samples; the controller's shared waveform memory "
            f"holds {most}"
        )
    if unresolved is not None and used + unknown > most:
        unresolved.append("waveform memory")
    return None


def _line_violations(
    name: str,
    line: Any,
    controller: Any,
    clock: Any,
    program_ghz: float,
    items: list[dict[str, Any]],
    events: Sequence[Mapping[str, Any]],
    unresolved: list[str] | None,
) -> list[str]:
    """What the events *items* of coupling line *line* (as walked, in
    program cycles) exceed of its limits and its *controller*'s."""
    from .controller import _pairs, _peak_amplitude, _unset, shape_key
    from .kernel._coupling import line_grid, own_grid

    found: list[str] = []
    shown = line._shown(line.qudits)

    def source(own: Any, field: str) -> str:
        return f"{shown}.{field}" if own is not None else f"Controller.{field}"

    # Its timestep, in program cycles.
    grid = (
        line_grid(line, controller, clock, program_ghz)
        if own_grid(line)
        else (1 if clock is None else clock.grid)
    )
    if grid > 1:
        from . import _clocks

        for e in items:
            start, duration = e["start_cycles"], e["duration_cycles"]
            if start is None or duration is None:
                continue
            if start % grid or duration % grid:
                found.append(_clocks.off_timestep(name[5:], grid, e["kind"], start, duration))
    played = [e for e in items if e["kind"] == "drive" and e.get("end_cycles") is not None]
    own = [_in_own(e, clock) for e in played]
    # The spacing of its instructions.
    issue = controller.instruction_cycles
    idle = line.min_idle_cycles
    gap = issue + (controller.min_idle_cycles if idle is None else idle)
    for previous, event in _pairs(own):
        distance = event["start_cycles"] - previous["start_cycles"]
        if distance != issue and distance < gap:
            found.append(
                f"{name}: {event['kind']} at {event['start_cycles']} starts {distance} cycles "
                f"after the {previous['kind']} at {previous['start_cycles']}; the controller "
                f"needs exactly {issue} or at least {gap}"
                + (f" ({shown}.min_idle_cycles)" if idle is not None else "")
            )
    # Its pulses' lengths.
    least_own, most_own = line.min_pulse_cycles, line.max_pulse_cycles
    least = controller.min_pulse_cycles if least_own is None else least_own
    most = controller.max_pulse_cycles if most_own is None else most_own
    for e in own:
        duration = e["end_cycles"] - e["start_cycles"]
        if duration < least:
            who = "line" if least_own is not None else "controller"
            found.append(
                f"{name}: the drive at {e['start_cycles']} lasts {duration} cycles; the {who} "
                f"plays none shorter than {least} ({source(least_own, 'min_pulse_cycles')})"
            )
        elif most is not None and duration > most:
            who = "line" if most_own is not None else "controller"
            found.append(
                f"{name}: the drive at {e['start_cycles']} lasts {duration} cycles; the {who} "
                f"plays none longer than {most} ({source(most_own, 'max_pulse_cycles')})"
            )
    # Its waveform memory: its own, else the controller's memory of a line.
    memory = line.waveform_memory_samples
    if memory is None and str(controller.waveform_memory) != "shared":
        memory = controller.waveform_memory_samples
    if memory is not None:
        rate = line.sample_rate_ghz
        if rate is None:
            rate = controller.sample_rate_ghz
        num, den = _samples_per_own(rate, controller, program_ghz)
        shapes: dict[Any, int] = {}
        unknown = 0
        for e, walked in zip(own, played, strict=True):
            key = shape_key(walked.get("waveform"))
            samples = -(-e["duration_cycles"] * num // den)
            if key is not None:
                shapes[(key, e["duration_cycles"])] = samples
            elif unresolved is not None:
                unknown += samples
            else:
                shapes[("event", e["index"])] = samples
        used = sum(shapes.values())
        whose = "line's" if line.waveform_memory_samples is not None else "controller's"
        if used > memory:
            found.append(
                f"{name}: its waveforms take {used} samples; the {whose} waveform memory holds "
                f"{memory}"
            )
        elif unresolved is not None and used + unknown > memory:
            unresolved.append(f"{name}: waveform memory")
    # The feedback latency of a pulse that depends on a readout.
    latency = controller.feedback_latency_cycles
    if latency:
        for e, walked in zip(own, played, strict=True):
            for condition in walked["conditions"]:
                for ref in condition["readouts"]:
                    readout = _in_own(events[ref], clock)
                    if readout["end_cycles"] is None:
                        continue
                    ready = readout["end_cycles"] + latency
                    if e["start_cycles"] < ready:
                        found.append(
                            f"{name}: the drive at {e['start_cycles']} depends on the readout "
                            f"ending at {readout['end_cycles']}; the controller needs "
                            f"{latency} cycles of feedback latency (start at {ready} or later; "
                            "schedule with rcp and readout_latency_cycles >= "
                            "feedback_latency_cycles)"
                        )
    # Volts at the output, and how fast they change.
    per_volt = line.amplitude_per_volt
    if per_volt is not None and (line.max_volts is not None or line.max_volts_per_ns is not None):
        peaks: dict[str, float | None] = {}
        for e, walked in zip(own, played, strict=True):
            tree = walked.get("waveform")
            text = repr(tree)
            if text not in peaks:
                peaks[text] = _peak_amplitude(tree)
            peak = peaks[text]
            if peak is None:
                if tree is not None and unresolved is not None and _unset(tree):
                    unresolved.append(f"{name}: volts")
                continue
            if line.max_volts is None:
                continue
            volts = peak / abs(per_volt)
            if volts > line.max_volts * (1.0 + _ROUNDING):
                found.append(
                    f"{name}: the drive at {e['start_cycles']} reaches {volts:.6g} V; the line "
                    f"plays at most {line.max_volts:g} V ({shown}.max_volts; {peak:.6g} at "
                    f"{per_volt:g} per volt)"
                )
        if line.max_volts_per_ns is not None:
            found.extend(
                _slew(name, shown, line, controller, clock, program_ghz, played, own, unresolved)
            )
    return found


def _slew(
    name: str,
    shown: str,
    line: Any,
    controller: Any,
    clock: Any,
    program_ghz: float,
    played: list[dict[str, Any]],
    own: list[dict[str, Any]],
    unresolved: list[str] | None,
) -> list[str]:
    """The pulses of a coupling line whose output changes faster than its
    ``max_volts_per_ns``: between the samples it plays, at its sample rate,
    from idle and into idle at its ends, and from the pulse it follows
    where one ends as it starts."""
    from . import _clocks
    from ._line_limits import _exclusive, _sampled

    rate = line.sample_rate_ghz if line.sample_rate_ghz is not None else None
    if rate is None:
        rate = controller.sample_rate_ghz
    if rate is not None:
        n, d = _clocks.made_for(rate, program_ghz)
        spc = Fraction(n, d)
    else:
        a, b = _ratio(clock)
        spc = Fraction(a, b)
    per_ns = float(spc) * program_ghz
    most = line.max_volts_per_ns
    per_volt = abs(line.amplitude_per_volt)
    bound = f"the line plays at most {most:g} V per ns ({shown}.max_volts_per_ns)"
    samples: dict[Any, Any] = {}
    of = [
        _sampled(e.get("waveform"), e["end_cycles"] - e["start_cycles"], spc, samples)
        for e in played
    ]
    found: list[str] = []

    def over(step: float) -> bool:
        return bool(step / per_volt * per_ns > most * (1.0 + _ROUNDING))

    def say(at: int, step: float, where: str) -> None:
        found.append(
            f"{name}: the drive at {at} changes by {step / per_volt * per_ns:.6g} V per ns "
            f"{where}; {bound}"
        )

    # The pulses that end, and that start, at each cycle.
    ending: dict[int, list[int]] = {}
    starting: dict[int, list[int]] = {}
    for j, p in enumerate(played):
        ending.setdefault(p["end_cycles"], []).append(j)
        starting.setdefault(p["start_cycles"], []).append(j)
    for k, (e, mine) in enumerate(zip(played, of, strict=True)):
        at = own[k]["start_cycles"]
        if mine is None:
            if unresolved is not None:
                unresolved.append(f"{name}: volts per ns")
            continue
        inside, first, last = mine[:3]
        if over(inside):
            say(at, inside, "within its envelope")
        before = [
            j
            for j in ending.get(e["start_cycles"], ())
            if of[j] is not None and not _exclusive(played[j], e)
        ]
        if before:
            for j in before:
                step = abs(first - of[j][2])
                if over(step):
                    say(at, step, f"from the drive at {own[j]['start_cycles']} it follows")
        elif over(abs(first)):
            say(at, abs(first), "from idle at its start")
        after = [j for j in starting.get(e["end_cycles"], ()) if not _exclusive(played[j], e)]
        if not after and over(abs(last)):
            say(at, abs(last), "into idle at its end")
    return found
