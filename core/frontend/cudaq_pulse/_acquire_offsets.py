# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""``ReadoutLine(..., acquire_offset_ns=...)``: how much later than its
offset a readout's acquisition opens on the line.

The probe a readout line plays reaches the input that acquires its signal
that much after it leaves the line's output: the round trip through the
readout resonator. ``pulse.acquire(probe, offset_cycles, ...)`` opens its
window *offset_cycles* after the probe starts as the program schedules it;
on a line that states an acquire offset the window opens that many ns later
still, rounded up to whole program cycles. ``ScheduledKernel.detail()``
places each acquisition so (``Acquisition.window_start_cycles``), and a
shot lasts until the last window placed so ends (``shot_duration``).

The offset is not in the program's export, which is frozen: a backend reads
it from ``detail()`` or from the line. The waits of measured branches on an
acquisition, which the compiler places natively, do not count it yet.

A line that states one is of a class of its own, made here; only a process
that states one loads this module, and only a program compiled for a
control system that states one looks the offsets up (``offset_cycles``).
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

from ._errors import InvalidTypeError, InvalidValueError, _hide

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

if TYPE_CHECKING:
    from .compiler import ScheduledKernel

# By line class, the class of its lines that state an acquire offset.
_CLASSES: dict[type, type] = {}


class _AcquireOffset(tuple[Any, ...]):
    """What a readout line that states ``acquire_offset_ns`` adds to its
    class: the offset, kept beside its items (``_acquire_offset``), and in
    its equality, hash, repr and pickle; not in its export or system file
    data. ``_inner`` is the class of the same line without it."""

    __slots__ = ()
    _inner: type

    @property
    def acquire_offset_ns(self) -> float:
        ns: float = self.__dict__["_acquire_offset"]
        return ns

    def _without(self) -> Any:
        """The line without the offset."""
        inner: Any = tuple.__new__(self._inner, tuple(self))
        held = {k: v for k, v in self.__dict__.items() if k != "_acquire_offset"}
        if held:
            inner.__dict__.update(held)
        return inner

    def __eq__(self, other: object) -> bool:
        if other.__class__ is not self.__class__:
            return NotImplemented
        assert isinstance(other, _AcquireOffset)
        return bool(
            self.acquire_offset_ns == other.acquire_offset_ns
            and self._without() == other._without()
        )

    def __ne__(self, other: object) -> bool:
        equal = self.__eq__(other)
        return equal if equal is NotImplemented else not equal

    def __hash__(self) -> int:
        return hash((hash(self._without()), self.acquire_offset_ns))

    def __repr__(self) -> str:
        return repr(self._without())[:-1] + f", acquire_offset_ns={self.acquire_offset_ns!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (offset_line, (self._without(), self.acquire_offset_ns))

    def _undelayed(self) -> Any:
        inner = self._without()
        if len(inner) > 2:
            return offset_line(inner._undelayed(), self.acquire_offset_ns)
        # A line of one qudit: the same line at delay 0.
        under: Any = tuple.__new__(type(inner), (inner[0], 0.0))
        held = getattr(inner, "__dict__", None)
        if held:
            under.__dict__.update(held)
        return offset_line(under, self.acquire_offset_ns)

    def _data(self) -> Any:
        """The line as the controller exports list it: without the offset."""
        return self._without()._data()

    def _file_data(self) -> Any:
        """The line as a system file holds it: without the offset, which
        the Python view alone holds."""
        inner = self._without()
        written = getattr(inner, "_file_data", None)
        return inner._data() if written is None else written()


def offset_line(line: Any, acquire_offset_ns: Any) -> Any:
    """*line* (a ``ReadoutLine``, made with every other keyword it was
    given) stating its acquire offset; 0 is the line as it is."""
    from ._units import as_nanoseconds

    if line._role != "readout":
        raise InvalidValueError(
            "DriveLine states no acquire_offset_ns: a readout line (ReadoutLine) says how "
            "much later than its offset an acquisition of its probe opens"
        )
    ns = as_nanoseconds(acquire_offset_ns)
    if isinstance(ns, bool) or not isinstance(ns, (int, float)):
        raise InvalidTypeError(
            f"ReadoutLine.acquire_offset_ns is a time or a number of ns, got {acquire_offset_ns!r}"
        )
    ns = float(ns)
    if not (math.isfinite(ns) and ns >= 0):
        raise InvalidValueError(
            f"ReadoutLine.acquire_offset_ns must be a finite time, 0 or more; got "
            f"{acquire_offset_ns!r}"
        )
    if isinstance(line, _AcquireOffset):
        line = line._without()
    if ns == 0:
        return line
    base = type(line)
    cls = _CLASSES.get(base)
    if cls is None:
        cls = type(
            base.__name__,
            (_AcquireOffset, base),
            {"__module__": base.__module__, "__qualname__": base.__qualname__, "_inner": base},
        )
        _CLASSES[base] = cls
        from . import _system

        _system._ACQUIRE_OFFSET.add(cls)
        for registry in (_system._LIMITED, _system._REACHING, _system._PROGRAMMED):
            if base in registry:
                registry.add(cls)
    made: Any = tuple.__new__(cls, tuple(line))
    held = getattr(line, "__dict__", None)
    if held:
        made.__dict__.update(held)
    made.__dict__["_acquire_offset"] = ns
    return made


def _cycles(ns: float, clock_ghz: float) -> int:
    return max(0, math.ceil(ns * clock_ghz - 1e-9))


def _offset_of(lines: list[Any], qudit: int, name: str | None) -> float:
    """The acquire offset of the readout line of *qudit* named *name*; with
    no name, of the qudit's own (unnamed) line, else the largest of the
    lines that reach it."""
    reach = [line for line in lines if qudit in line.qudits]
    picked = [line for line in reach if getattr(line, "name", None) == name] or reach
    return max((float(getattr(line, "acquire_offset_ns", 0.0)) for line in picked), default=0.0)


def offset_cycles(program: ScheduledKernel) -> dict[tuple[int, str | None], int] | None:
    """By (qudit, line name), the program cycles its acquisitions open late
    by; ``None`` where no line of the program's controllers states one
    (nothing to look up)."""
    from . import _system
    from ._shot_time import _controllers

    if not _system._ACQUIRE_OFFSET:
        return None
    lines: list[Any] = [line for c in _controllers(program) for line in c.readout_lines]
    if not any(type(line) in _system._ACQUIRE_OFFSET for line in lines):
        return None
    clock = program.quantum_system.clock_ghz
    found: dict[tuple[int, str | None], int] = {}
    for line in lines:
        for qudit in line.qudits:
            for key in ((qudit, getattr(line, "name", None)), (qudit, None)):
                if key not in found:
                    found[key] = _cycles(_offset_of(lines, *key), clock)
    return found
