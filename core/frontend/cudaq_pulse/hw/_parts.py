# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The parts control hardware is composed of, components, lines and wires.

A leaf part is a frozen dataclass compared by identity: two parts are the
same part only when they are the same object, so passing one object to two
places says that the two places share it. A component is a class whose class
attributes are parts; ``Cls()`` copies them (``Component``).
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field, fields, is_dataclass
from typing import Any

from .._errors import IndexOutOfRangeError, InvalidTypeError, InvalidValueError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide


# A dataclass field that refers to a part without owning it: copying the part
# that holds it keeps the same object (a lab-wide reference clock, the two
# ends of a wire).
_REFERS: dict[str, bool] = {"owned": False}


class Part:
    """Base of every part of control hardware: a leaf (a frozen dataclass,
    compared by identity) or a ``Component``."""

    __slots__ = ()


def _number(owner: str, name: str, value: Any, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise InvalidTypeError(f"{owner}.{name} must be a number, got {value!r}")
    if not math.isfinite(value) or value < 0 or (positive and value == 0):
        need = "positive" if positive else "zero or more"
        raise InvalidValueError(f"{owner}.{name} must be {need} and finite, got {value!r}")
    return float(value)


def _count(owner: str, name: str, value: Any, *, least: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise InvalidTypeError(f"{owner}.{name} must be an int, got {value!r}")
    if value < least:
        raise InvalidValueError(f"{owner}.{name} must be at least {least}, got {value!r}")
    return value


def short(value: Any) -> str:
    """*value* in a few words, for a message: ``an Output``, ``Qudit(0).drive``."""
    if isinstance(value, Part) and not isinstance(value, Stage):
        name = type(value).__name__
        return f"{'an' if name[0] in 'AEIOU' else 'a'} {name}"
    return repr(value)


def _set(part: Part, name: str, value: Any) -> None:
    object.__setattr__(part, name, value)


def _one_of(owner: str, name: str, value: Any, kinds: type | tuple[type, ...]) -> None:
    if not isinstance(value, kinds):
        names = " or ".join(k.__name__ for k in (kinds if isinstance(kinds, tuple) else (kinds,)))
        raise InvalidTypeError(f"{owner}.{name} must be a {names}, got {short(value)}")


@dataclass(frozen=True, eq=False)
class Port:
    """A named port of a part, and its index on a part that has several of
    it: ``tones[2]`` is ``Port(tones, "tone", 2)`` and ``Qudit(0).drive`` is
    ``Port(Qudit(0), "drive")``. Lines and wires end on ports or parts.
    Ports compare by their part, name and index."""

    part: Any
    name: str
    index: int | None = None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Port):
            return NotImplemented
        return (self.part is other.part or self.part == other.part) and (
            self.name,
            self.index,
        ) == (other.name, other.index)

    def __hash__(self) -> int:
        part = self.part if isinstance(self.part, Qudit) else id(self.part)
        return hash((part, self.name, self.index))

    def __repr__(self) -> str:
        at = "" if self.index is None else f"[{self.index}]"
        return f"{self.part!r}.{self.name}{at}"


# ---- leaves -----------------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Reference(Part):
    """A clock distributed to sequencers, at ``ghz``: every sequencer locked
    to it runs a whole multiple of it. One object passed to several
    sequencers is one reference they share, and a component that refers to
    it does not copy it."""

    ghz: float

    def __post_init__(self) -> None:
        _set(self, "ghz", _number("Reference", "ghz", self.ghz, positive=True))


@dataclass(frozen=True, eq=False)
class Sequencer(Part):
    """The processor that issues a stream of operations, at ``clock_ghz``.
    ``reference`` is the clock it locks to (``None``: none); its clock must
    be a whole multiple of the reference's. ``issue_cycles``: it issues an
    operation only every this many of its cycles, so operations start on
    those cycles."""

    clock_ghz: float
    reference: Reference | None = field(default=None, metadata=_REFERS)
    issue_cycles: int = 1

    def __post_init__(self) -> None:
        _set(self, "clock_ghz", _number("Sequencer", "clock_ghz", self.clock_ghz, positive=True))
        if self.reference is not None:
            _one_of("Sequencer", "reference", self.reference, Reference)
        _count("Sequencer", "issue_cycles", self.issue_cycles)


@dataclass(frozen=True, eq=False)
class DAC(Part):
    """A digital-to-analog converter at ``rate_ghz`` samples per ns. A
    waveform starts and lasts whole multiples of ``grid_samples`` samples,
    and lasts at least ``min_samples`` (0: no least)."""

    rate_ghz: float
    grid_samples: int = 1
    min_samples: int = 0

    def __post_init__(self) -> None:
        _set(self, "rate_ghz", _number("DAC", "rate_ghz", self.rate_ghz, positive=True))
        _count("DAC", "grid_samples", self.grid_samples)
        _count("DAC", "min_samples", self.min_samples, least=0)


@dataclass(frozen=True, eq=False)
class ADC(Part):
    """An analog-to-digital converter at ``rate_ghz`` samples per ns, whose
    samples reach the discriminator ``pipeline_ns`` after they arrive."""

    rate_ghz: float
    pipeline_ns: float = 0.0

    def __post_init__(self) -> None:
        _set(self, "rate_ghz", _number("ADC", "rate_ghz", self.rate_ghz, positive=True))
        _set(self, "pipeline_ns", _number("ADC", "pipeline_ns", self.pipeline_ns))


@dataclass(frozen=True, eq=False)
class Tones(Part):
    """A bank of ``count`` numerically controlled oscillators, the tones the
    outputs or inputs that use it may play. ``tones[k]`` is its tone ``k``,
    an ``IndexError`` past its end."""

    count: int

    def __post_init__(self) -> None:
        _count("Tones", "count", self.count)

    def __getitem__(self, k: int) -> Port:
        if isinstance(k, bool) or not isinstance(k, int):
            raise InvalidTypeError(f"a tone is taken by an int index, got {k!r}")
        if not 0 <= k < self.count:
            raise IndexOutOfRangeError(
                f"tones[{k}] is out of range: this bank has {self.count} tones, "
                f"tones[0] to tones[{self.count - 1}]"
            )
        return Port(self, "tone", k)

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[Port]:
        return (Port(self, "tone", k) for k in range(self.count))


@dataclass(frozen=True, eq=False)
class Memory(Part):
    """A waveform memory of ``samples`` samples."""

    samples: int

    def __post_init__(self) -> None:
        _count("Memory", "samples", self.samples)


@dataclass(frozen=True, eq=False)
class Discriminator(Part):
    """What turns acquired samples into a measured bit, ``latency_ns`` after
    the last sample reaches it."""

    latency_ns: float

    def __post_init__(self) -> None:
        _set(self, "latency_ns", _number("Discriminator", "latency_ns", self.latency_ns))


@dataclass(frozen=True, eq=False)
class Link(Part):
    """A connection that carries a measured bit, ``latency_ns`` from end to
    end: a digital I/O cable, a serial link, a backplane."""

    latency_ns: float

    def __post_init__(self) -> None:
        _set(self, "latency_ns", _number("Link", "latency_ns", self.latency_ns))


@dataclass(frozen=True, eq=False)
class Output(Part):
    """An analog output: the ``sequencer`` that issues its waveforms, its
    ``dacs`` (one, or two for I and Q), the ``tones`` it modulates with and
    the waveform ``memory`` it reads from. Outputs given one bank or one
    memory share it."""

    sequencer: Sequencer
    dacs: tuple[DAC, ...]
    tones: Tones
    memory: Memory

    def __post_init__(self) -> None:
        _one_of("Output", "sequencer", self.sequencer, Sequencer)
        dacs = tuple(self.dacs) if isinstance(self.dacs, list | tuple) else (self.dacs,)
        if not dacs:
            raise InvalidValueError("Output.dacs must hold at least one DAC, got none")
        for dac in dacs:
            _one_of("Output", "dacs", dac, DAC)
        _set(self, "dacs", dacs)
        _one_of("Output", "tones", self.tones, Tones)
        _one_of("Output", "memory", self.memory, Memory)


@dataclass(frozen=True, eq=False)
class Input(Part):
    """A readout input: the ``sequencer`` that times its acquisitions, its
    ``adc``, the ``discriminator`` that gives the measured bit and the
    ``tones`` it demodulates with."""

    sequencer: Sequencer
    adc: ADC
    discriminator: Discriminator
    tones: Tones

    def __post_init__(self) -> None:
        _one_of("Input", "sequencer", self.sequencer, Sequencer)
        _one_of("Input", "adc", self.adc, ADC)
        _one_of("Input", "discriminator", self.discriminator, Discriminator)
        _one_of("Input", "tones", self.tones, Tones)


@dataclass(frozen=True, eq=False)
class Wire(Part):
    """An edge with properties: the measured bit of ``source`` (an ``Input``
    or its ``Discriminator``) reaches ``target`` (a ``Sequencer``, or an
    ``Output`` for its sequencer) over ``via`` (``None``: at once). A wire
    refers to its ends: copying a component that holds one keeps the ends
    it refers to, and copies those the component owns."""

    source: Input | Discriminator = field(metadata=_REFERS)
    target: Sequencer | Output = field(metadata=_REFERS)
    via: Link | None = None

    def __post_init__(self) -> None:
        _one_of("Wire", "source", self.source, (Input, Discriminator))
        _one_of("Wire", "target", self.target, (Sequencer, Output))
        if self.via is not None:
            _one_of("Wire", "via", self.via, Link)


# ---- stages of a line --------------------------------------------------------


@dataclass(frozen=True, eq=False)
class Stage(Part):
    """One stage of a line, whatever it is made of: what a schedule needs of
    it is its delay ``delay_ns``, its gain ``gain_db`` (negative for a
    loss) and the band it passes, ``band_hz`` as ``(low, high)`` (``None``:
    any)."""

    delay_ns: float = 0.0
    gain_db: float = 0.0
    band_hz: tuple[float, float] | None = None

    def __post_init__(self) -> None:
        kind = type(self).__name__
        _set(self, "delay_ns", _number(kind, "delay_ns", self.delay_ns))
        if isinstance(self.gain_db, bool) or not isinstance(self.gain_db, int | float):
            raise InvalidTypeError(f"{kind}.gain_db must be a number, got {self.gain_db!r}")
        _set(self, "gain_db", float(self.gain_db))
        if self.band_hz is not None:
            low, high = self.band_hz
            if not 0 <= low < high:
                raise InvalidValueError(
                    f"{kind}.band_hz must be (low, high) with 0 <= low < high, got {self.band_hz!r}"
                )
            _set(self, "band_hz", (float(low), float(high)))


class Cable(Stage):
    """A cable: ``delay_ns`` long, losing ``loss_db``."""

    __slots__ = ()

    def __init__(self, delay_ns: float, loss_db: float = 0.0) -> None:
        super().__init__(delay_ns, -_number("Cable", "loss_db", loss_db))

    @property
    def loss_db(self) -> float:
        """What it loses, in dB."""
        return -self.gain_db

    def __repr__(self) -> str:
        return f"Cable(delay_ns={self.delay_ns}, loss_db={self.loss_db})"


class Attenuator(Stage):
    """An attenuator of ``db`` dB, with no delay."""

    __slots__ = ()

    def __init__(self, db: float) -> None:
        super().__init__(0.0, -_number("Attenuator", "db", db))

    @property
    def db(self) -> float:
        """Its attenuation, in dB."""
        return -self.gain_db

    def __repr__(self) -> str:
        return f"Attenuator(db={self.db})"


class Amplifier(Stage):
    """An amplifier of ``gain_db`` dB, ``delay_ns`` from input to output."""

    __slots__ = ()

    def __init__(self, gain_db: float, delay_ns: float = 0.0) -> None:
        super().__init__(delay_ns, gain_db)

    def __repr__(self) -> str:
        return f"Amplifier(gain_db={self.gain_db}, delay_ns={self.delay_ns})"


# ---- the quantum side ----------------------------------------------------------


@dataclass(frozen=True)
class Qudit:
    """A qudit of the quantum system as the control hardware reaches it, by
    its ``index`` (``PhysicalQudit.index``): its ports ``drive`` and
    ``readout`` are where lines end. Qudits compare by index."""

    index: int

    def __post_init__(self) -> None:
        _count("Qudit", "index", self.index, least=0)

    def __repr__(self) -> str:
        return f"Qudit({self.index})"

    @property
    def drive(self) -> Port:
        """The port a drive line ends on."""
        return Port(self, "drive")

    @property
    def readout(self) -> Port:
        """The port a readout line starts from."""
        return Port(self, "readout")


class Line:
    """The run of stages from a hardware output to a qudit's port, or from a
    qudit's port to a hardware input: ``Line(core.out, Attenuator(20),
    Cable(14.2), Qudit(0).drive)`` is a drive line and
    ``Line(Qudit(0).readout, Cable(16.0), Amplifier(40, delay_ns=2.5),
    qa.read)`` a readout line. Its ``kind`` comes from the port it ends on
    (``"drive"``, ``"readout"``), and the sum of its stages' delays is its
    ``delay_ns``, the delay of the ``DriveLine`` or ``ReadoutLine`` it
    becomes."""

    __slots__ = ("source", "stages", "target")
    source: Output | Port
    stages: tuple[Stage, ...]
    target: Port | Input

    def __init__(self, source: Output | Port, *rest: Stage | Port | Input) -> None:
        if not rest:
            raise InvalidValueError("a Line runs from a source to a target; it was given one end")
        *stages, target = rest
        for k, stage in enumerate(stages):
            if not isinstance(stage, Stage):
                raise InvalidTypeError(
                    f"stage {k} of a Line must be a Stage (a Cable, an Attenuator, an "
                    f"Amplifier, ...), got {short(stage)}"
                )
        drive = isinstance(source, Output) and isinstance(target, Port)
        readout = isinstance(source, Port) and isinstance(target, Input)
        if not (drive or readout):
            raise InvalidTypeError(
                "a Line runs from an Output to a qudit's port (Qudit(k).drive), or from a "
                f"qudit's port (Qudit(k).readout) to an Input; got {short(source)} to "
                f"{short(target)}"
            )
        port = target if drive else source
        assert isinstance(port, Port)
        if not isinstance(port.part, Qudit):
            raise InvalidTypeError(f"a Line ends on a qudit's port, got {short(port)}")
        if port.name != ("drive" if drive else "readout"):
            raise InvalidValueError(
                f"a Line from an Output ends on a qudit's drive port and one into an Input "
                f"starts from its readout port; got {short(source)} to {short(target)}"
            )
        object.__setattr__(self, "source", source)
        object.__setattr__(self, "stages", tuple(stages))
        object.__setattr__(self, "target", target)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(f"a Line is read-only; make another to change {name!r}")

    @property
    def kind(self) -> str:
        """``"drive"`` or ``"readout"``: the port it ends on."""
        return "drive" if isinstance(self.source, Output) else "readout"

    @property
    def qudit(self) -> int:
        """The index of the qudit it reaches."""
        port = self.target if isinstance(self.target, Port) else self.source
        assert isinstance(port, Port) and isinstance(port.part, Qudit)
        return port.part.index

    @property
    def hardware(self) -> Output | Input:
        """The ``Output`` it starts from or the ``Input`` it ends on."""
        end = self.source if isinstance(self.source, Output) else self.target
        assert isinstance(end, Output | Input)
        return end

    @property
    def delay_ns(self) -> float:
        """The sum of its stages' delays, in ns."""
        return sum(s.delay_ns for s in self.stages)

    @property
    def gain_db(self) -> float:
        """The sum of its stages' gains, in dB."""
        return sum(s.gain_db for s in self.stages)

    def __repr__(self) -> str:
        return "Line(" + ", ".join(repr(x) for x in (self.source, *self.stages, self.target)) + ")"


# ---- components ------------------------------------------------------------------


def _holds_parts(value: Any) -> bool:
    if isinstance(value, Part):
        return True
    return (
        isinstance(value, list | tuple) and bool(value) and all(isinstance(v, Part) for v in value)
    )


def declared_parts(cls: type) -> dict[str, Any]:
    """The parts a component class declares, by name, its bases' first."""
    out: dict[str, Any] = {}
    for klass in reversed(cls.__mro__):
        for name, value in vars(klass).items():
            if not name.startswith("_") and _holds_parts(value):
                out[name] = value
    return out


def _items(value: Any) -> tuple[Any, ...]:
    return tuple(value) if isinstance(value, list | tuple) else (value,)


def children(part: Any) -> Iterator[tuple[str, Any, bool]]:
    """(name, value, owned) of each field of *part* that holds parts: a
    component's declared parts, a leaf's part fields."""
    if isinstance(part, Component):
        for name in declared_parts(type(part)):
            yield name, getattr(part, name), True
    elif is_dataclass(part):
        for f in fields(part):
            value = getattr(part, f.name)
            if _holds_parts(value):
                yield f.name, value, f.metadata.get("owned", True)


def _owned(roots: Sequence[Any]) -> set[int]:
    """The ids of *roots* and of every part they own, through owned fields."""
    owned: set[int] = set()
    todo = [p for root in roots for p in _items(root) if isinstance(p, Part)]
    while todo:
        part = todo.pop()
        if id(part) in owned:
            continue
        owned.add(id(part))
        for _, value, own in children(part):
            if own:
                todo.extend(p for p in _items(value) if isinstance(p, Part))
    return owned


def _reachable(roots: Sequence[Any]) -> Iterator[Any]:
    seen: set[int] = set()
    todo = [p for root in roots for p in _items(root) if isinstance(p, Part)]
    while todo:
        part = todo.pop()
        if id(part) in seen:
            continue
        seen.add(id(part))
        yield part
        for _, value, _own in children(part):
            todo.extend(p for p in _items(value) if isinstance(p, Part))


def _copy(values: dict[str, Any], swaps: dict[int, Any]) -> dict[str, Any]:
    """Copies of *values*: of every part they own, keeping the sharing among
    them; a part they only refer to stays the same object, and a part whose
    id *swaps* names is replaced by its value there (not copied)."""
    roots = list(values.values())
    owned = _owned(roots)
    memo: dict[int, Any] = {}
    for part in _reachable(roots):
        if id(part) not in owned:
            memo[id(part)] = part
    memo.update(swaps)
    return copy.deepcopy(values, memo)


class Component(Part):
    """A part made of parts: a class whose class attributes are parts (or
    lists of parts), declared once::

        class AWGCore(pulse.hw.Component):
            sequencer = Sequencer(0.3, reference=lab_clock)
            tones = Tones(4)
            memory = Memory(64_000_000)
            i = DAC(2.4, grid_samples=16, min_samples=32)
            q = DAC(2.4, grid_samples=16, min_samples=32)
            out = Output(sequencer, (i, q), tones, memory)

    ``AWGCore()`` is a new core: a copy of the parts its class declares and
    of the parts those own, sharing among them what the class shares
    (``out`` uses the copy's ``tones``); a part they only refer to, as the
    sequencer refers to ``lab_clock``, stays the same object.
    ``AWGCore(tones=Tones(16))`` swaps the declared part ``tones`` for the
    given one, which every part that used it then uses (``out.tones`` is the
    new bank). A swap must be of the declared part's type. A component is
    read-only: ``pulse.hw.replace`` makes a changed copy."""

    def __init__(self, **swaps: Part | Sequence[Part]) -> None:
        declared = declared_parts(type(self))
        replaced: dict[int, Any] = {}
        for name, new in swaps.items():
            if name not in declared:
                known = ", ".join(declared) or "none"
                raise InvalidValueError(
                    f"{type(self).__name__} has no part {name!r}; its parts are {known}"
                )
            _check_swap(f"{type(self).__name__}.{name}", declared[name], new)
            replaced[id(declared[name])] = new
        for name, value in _copy(declared, replaced).items():
            object.__setattr__(self, name, value)

    def __setattr__(self, name: str, value: Any) -> None:
        raise AttributeError(
            f"{type(self).__name__} is read-only; swap {name!r} with "
            f"{type(self).__name__}({name}=...) or pulse.hw.replace"
        )

    def __delattr__(self, name: str) -> None:
        raise AttributeError(f"{type(self).__name__} is read-only")

    def __repr__(self) -> str:
        return f"{type(self).__name__}()"


def _check_swap(where: str, old: Any, new: Any) -> None:
    if isinstance(old, list | tuple):
        # A list of parts may be swapped for a list of any length of the
        # same kinds of part: four cores for eight.
        kinds = tuple({type(part) for part in old})
        names = " or ".join(sorted(k.__name__ for k in kinds))
        if not isinstance(new, list | tuple) or not new:
            raise InvalidTypeError(f"{where} is a list of {names}; got {short(new)}")
        for k, part in enumerate(new):
            if not isinstance(part, kinds):
                raise InvalidTypeError(
                    f"{where} is a list of {names}; item {k} of the swap is {short(part)}"
                )
        return
    if not isinstance(new, type(old)):
        raise InvalidTypeError(
            f"{where} is a {type(old).__name__}; a swap must be one too, got {short(new)}"
        )


def replace[T](obj: T, select: Callable[[T], Any], new: Any) -> T:
    """A copy of *obj* with the part *select* picks out of it replaced by
    *new*; everything that used the old part uses the new one. *obj* is a
    component or a part, and *select* a function of it::

        big = pulse.hw.replace(hd, lambda h: h.cores[2].tones, Tones(16))

    The copy is made as ``Cls()`` makes one: the parts *obj* owns are
    copied, keeping their sharing, and the parts it only refers to stay the
    same objects; *new* is used as it is given. A selector that returns a
    list replaces each part in it: given one *new* part, each gets its own
    copy of it, and given a list of as many, the part at the same place (the
    same object twice to share it). A selected part must be one *obj* owns,
    of *new*'s type."""
    picked = select(obj)
    spots = list(picked) if isinstance(picked, list) else [picked]
    if isinstance(new, list):
        if len(new) != len(spots):
            raise InvalidValueError(
                f"the selector picked {len(spots)} parts and {len(new)} replacements were given"
            )
        news = list(new)
    elif isinstance(picked, list):
        news = [_copy({"": new}, {})[""] for _ in spots]
    else:
        news = [new]
    owned = _owned([obj])
    swaps: dict[int, Any] = {}
    for old, part in zip(spots, news, strict=True):
        if not isinstance(old, Part) or id(old) not in owned:
            raise InvalidValueError(
                f"the selector picked {short(old)}, which is not a part {type(obj).__name__} owns"
            )
        _check_swap(type(old).__name__, old, part)
        swaps[id(old)] = part
    if id(obj) in swaps:
        return swaps[id(obj)]  # type: ignore[no-any-return]
    if isinstance(obj, Component):
        values = {name: getattr(obj, name) for name in declared_parts(type(obj))}
        made = object.__new__(type(obj))
        for name, value in _copy(values, swaps).items():
            object.__setattr__(made, name, value)
        return made
    copied = _copy({"": obj}, swaps)[""]
    return copied  # type: ignore[no-any-return]


def walk(parts: dict[str, Any]) -> Iterator[tuple[str, Any]]:
    """(name, part) of every part reachable from *parts*, each once, by the
    first name it is reached under: ``hd.cores[0].tones``."""
    seen: set[int] = set()

    def visit(name: str, part: Any) -> Iterator[tuple[str, Any]]:
        if id(part) in seen:
            return
        seen.add(id(part))
        yield name, part
        for key, value, _own in children(part):
            if isinstance(value, list | tuple):
                for k, item in enumerate(value):
                    yield from visit(f"{name}.{key}[{k}]", item)
            else:
                yield from visit(f"{name}.{key}", value)

    for name, value in parts.items():
        if isinstance(value, list | tuple):
            for k, item in enumerate(value):
                yield from visit(f"{name}[{k}]", item)
        else:
            yield from visit(name, value)
