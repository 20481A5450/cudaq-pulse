# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calls that take the module kept for their lengths.

A compiled kernel whose float values set lengths (of a wait or a waveform)
and set other things too (amplitudes, phases, frequencies) is scheduled
with each call's lengths, its other values put in afterwards: what its
schedule holds depends on its code and its lengths, never on those other
values. ``PulseModule.kept_call`` gives the module with a call's lengths put
in and scheduled, its other values still arguments, and keeps the latest
few: a call whose lengths one of them has is not scheduled again. Its
schedule is read from that module, and what needs its values (an export,
its text) specializes it, which puts the values in. ``compiler`` gives a
module these classes when ``kept_call`` can serve its calls.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from operator import itemgetter
from typing import Any

from ._programs import _CheckedPerCall
from .compiler import _LISTED_EVENTS, ScheduledEvent, ScheduledKernel, _View

# For a _KeptChecked module on a control system with a limit that reads the
# values: how many checked calls with some lengths come before the module
# kept for them is made (each call with them is still checked, on it).
_VALUES_AFTER = 3
# The most lengths a _KeptChecked module counts at once: a dict that small
# is never resized.
_COUNTED = 4


class _KeptView(_View):
    """A call's view of the module kept for its lengths: its times come from
    scheduling that module with them (it is ``rescheduled``), and its
    schedule is read from that module, which has the ops, lines and times of
    the call's module with its values put in."""

    __slots__ = ()

    @property
    def rescheduled(self) -> bool:
        return True

    @property
    def schedule(self) -> Sequence[ScheduledEvent]:
        if self.waits is not None:
            return ScheduledKernel.schedule.fget(self)  # type: ignore[attr-defined,no-any-return]
        module = self._module
        # The events of the last call's kept module, which every call with
        # its lengths has (events are frozen: a list of them is shared).
        # The events of a kept module, which every call with its lengths
        # has (events are frozen: one list of them is shared), kept on it
        # once a second call reads them.
        shared = module.kept_events
        if shared:
            return list(shared)
        with self._lock:
            events = module.event_tree(_LISTED_EVENTS)
        if type(events) is list:
            made = [ScheduledEvent(*event) for event in events]
            if shared is None:
                module.kept_events = False
                return made
            module.kept_events = made
            return list(made)
        from ._loops import Schedule

        return Schedule(events[0], ScheduledEvent)


def _taken(view: ScheduledKernel, timed: Any) -> ScheduledKernel:
    """*view*, a call, as a call of *timed*, the module kept for its lengths:
    scheduled, so that its schedule is read from it."""
    view._module = timed
    view.scheduled = True
    view.waits = None
    if view.__class__ is _View:
        view.__class__ = _KeptView
    return view


# Lengths no call has: _let_go's mark of a module let go.
_NONE: Any = object()


def _let_go(generic: ScheduledKernel) -> bool:
    """Whether calls after the one that took the last kept module took it too
    (``kept_call``'s ``recurred``); if not, *generic* lets that module go
    before another is made, so that its memory is freed first."""
    last = generic._kept_last
    if last is None:
        return False
    if last[4] > 1:
        return True
    last[1] = _NONE
    last[2] = None
    return False


def _remember(generic: ScheduledKernel, values: Sequence[float], timed: Any) -> None:
    """Note on *generic* that a call with *values* took *timed*: a call with
    its lengths takes it without asking the module."""
    last = generic._kept_last
    if last is None:
        positions = generic._module.length_positions()
        if not positions:
            return
        get = itemgetter(*positions)
    else:
        get = last[0]
    uses = last[4] + 1 if last is not None and last[2] is timed else 1
    # A _KeptChecked module's counts of calls by lengths and how many it
    # takes before a module is kept for them.
    known = last[5:] if last is not None else []
    generic._kept_last = [get, get(values), timed, len(values), uses, *known]


def kept(generic: ScheduledKernel, view: ScheduledKernel) -> ScheduledKernel:
    """*view*, a call of *generic*, taking the module kept for its lengths
    when there is one (``kept_call`` schedules with the options
    ``_KeptLowered`` gave the module)."""
    module = generic._module
    if view._module is not module:
        return view
    arguments = view.arguments
    try:
        timed = module.kept_call(arguments, _let_go(generic))
    except TypeError:
        # A value that is not a float: the call is checked where it is used.
        return view
    if timed is None:
        return view
    _remember(generic, arguments, timed)
    return _taken(view, timed)


def retaken(generic: ScheduledKernel, view: ScheduledKernel) -> None:
    """*view*, a call of *generic* loaded from a pickle, taking the module
    kept for its lengths and its schedule options, as the call it was did."""
    try:
        timed = generic._module.kept_module(view.arguments, *view.options.schedule_args())
    except TypeError:
        return
    if timed is not None:
        _taken(view, timed)


def keep(lowered: ScheduledKernel) -> None:
    """Make *lowered*, a ``ScheduledKernel`` its compile made, one whose calls
    take the module kept for their lengths."""
    keep_module(lowered)
    lowered.__class__ = _KeptLowered


def keep_checked(lowered: ScheduledKernel) -> None:
    """Make *lowered*, a ``_CheckedPerCall`` its compile made, one whose
    calls take the module kept for their lengths: ``_KeptChecked``, unless
    its module has no lengths to keep a module for."""
    lowered.__class__ = _KeptChecked
    keep_module(lowered)


def keep_module(lowered: ScheduledKernel) -> None:
    """Give *lowered*'s module the schedule options its calls' kept modules
    are scheduled with (also for a module loaded from a pickle), and a
    ``_KeptChecked`` its counts of calls by lengths."""
    lowered._module.keep_schedule(*lowered.options.schedule_args())
    lowered._kept_last = None
    if type(lowered) is _KeptChecked:
        positions = lowered._module.length_positions()
        if not positions:
            lowered.__class__ = _CheckedPerCall  # type: ignore[assignment]
            return
        after = _VALUES_AFTER if _values_limited(lowered) else 1
        lowered._kept_last = [itemgetter(*positions), _NONE, None, -1, 0, {}, after]


def _view_of(generic: ScheduledKernel, values: Sequence[float], timed: Any) -> ScheduledKernel:
    """A call of *generic* with *values* taking *timed*, the module kept for
    its lengths, made as ``ScheduledKernel._with_values`` makes a call."""
    view = _KeptView()
    view._module = timed
    view._text = None
    view._lock = generic._lock
    view._concrete_module = None
    view.quantum_system = generic.quantum_system
    view.metrics = generic.metrics
    view.parameters = ()
    view.arguments = tuple(values)
    view.qudits = generic.qudits
    view.options = generic.options
    view.scheduled = True
    view._generic = generic
    view.waits = None
    view.classical = generic.classical
    view.runtime_selects = generic.runtime_selects
    return view


class _KeptLowered(ScheduledKernel):
    """A ``ScheduledKernel`` whose calls take the module kept for their
    lengths."""

    __slots__ = ()
    _takes_kept = True

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return kept(self, ScheduledKernel.bind(self, values))

    # A call with the lengths of the last call needs no check of its
    # lengths, which that call passed (the check written in).
    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        last = self._kept_last
        if last is not None and len(values) == last[3] and last[0](values) == last[1]:
            last[4] += 1
            return _view_of(self, values, last[2])
        return kept(self, ScheduledKernel._with_values(self, values))


# The limits of a controller whose verdict on a program can change with the
# values of its amplitudes, phases and frequencies.
_VALUE_LIMITS = (
    "max_amplitude",
    "max_slew_per_ns",
    "max_frequency_offset_hz",
    "max_frequencies_per_line",
    "waveform_memory_samples",
    "max_instructions",
    "max_pulses",
)


# By controller (held, so that its id is not reused): _reads_values's answer.
_READS: dict[int, tuple[Any, bool]] = {}


def _reads_values(controller: Any) -> bool:
    """Whether a limit of *controller* reads a program's values."""
    known = _READS.get(id(controller))
    if known is not None and known[0] is controller:
        return known[1]
    if len(_READS) >= 64:
        _READS.clear()
    reads = _limits_read_values(controller)
    _READS[id(controller)] = (controller, reads)
    return reads


def _limits_read_values(controller: Any) -> bool:
    for name in _VALUE_LIMITS:
        limit = getattr(controller, name, None)
        if limit is not None and limit < math.inf:
            return True
    return bool(getattr(controller, "update_buses", ())) or bool(
        getattr(controller, "persistent_frames", False)
    )


def _values_limited(view: ScheduledKernel) -> bool:
    """Whether a controller of *view*'s control system has a limit that
    reads a program's values (``_reads_values``)."""
    machine = view.options.machine
    system = machine._system
    controllers = (machine.controller,) if system is None else system.controllers
    return any(c is not None and _reads_values(c) for c in controllers)


class _KeptChecked(_CheckedPerCall):
    """A ``_CheckedPerCall`` whose calls take the module kept for their
    lengths. A call with lengths no call had lately is scheduled with its
    values and checked, as a ``_CheckedPerCall`` checks it. When no limit of
    the control system reads the values, a call within the limits makes
    every call with its lengths so, and the next ones take the module kept
    for them unchecked. When one does (``max_amplitude``, say), each call is
    checked with its values, and the module is kept for lengths that
    ``_VALUES_AFTER`` calls had before."""

    __slots__ = ()
    _takes_kept = True

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        # The path of lower(): a call's values are checked as a call's are.
        view = ScheduledKernel.bind(self, values)
        if view is self or view._module is not self._module or view.__class__ is not _View:
            return self._accept(view)
        return self._with_values(view.arguments)

    # A call with the lengths of the last call, whose kept module keeps to
    # the limits whatever the other values, needs no check.
    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        # Always a list on a _KeptChecked (keep_module).
        last: list[Any] = self._kept_last  # type: ignore[assignment]
        lengths = last[0](values)
        if lengths == last[1] and last[2].limits_hold:
            return _view_of(self, values, last[2])
        # _accept's first calls with some lengths, written in.
        counts = last[5]
        seen = counts.get(lengths, 0)
        if seen < last[6]:
            view = ScheduledKernel._with_values(self, values)
            checked = _CheckedPerCall._accept(self, view)
            if checked is view:
                if len(counts) > _COUNTED:
                    counts.clear()
                counts[lengths] = seen + 1
            return checked
        return self._take(ScheduledKernel._with_values(self, values), last)

    def _accept(self, view: ScheduledKernel, placement: bytes = b"") -> ScheduledKernel:
        module = self._module
        if view._module is not module or placement:
            return _CheckedPerCall._accept(self, view, placement)
        # Always a list on a _KeptChecked (keep_module).
        last: list[Any] = self._kept_last  # type: ignore[assignment]
        try:
            lengths = last[0](view.arguments)
            seen = last[6] if lengths == last[1] else last[5].get(lengths, 0)
        except (IndexError, TypeError):
            return _CheckedPerCall._accept(self, view, placement)
        if seen < last[6]:
            # Scheduled with its values and checked, in one step. Counted
            # when it keeps to the limits as asap or alap place it.
            checked = _CheckedPerCall._accept(self, view, placement)
            if checked is view:
                counts = last[5]
                if len(counts) >= _COUNTED:
                    counts.clear()
                counts[lengths] = seen + 1
            return checked
        return self._take(view, last)

    def _take(self, view: ScheduledKernel, last: list[Any]) -> ScheduledKernel:
        """*view*, a call whose lengths are counted enough, taking the module
        kept for them."""
        module = self._module
        arguments = view.arguments
        try:
            # A kept module made for these lengths is kept with the latest few.
            timed = module.kept_call(arguments, True)
        except TypeError:
            return _CheckedPerCall._accept(self, view)
        if timed is None:
            return _CheckedPerCall._accept(self, view)
        _remember(self, arguments, timed)
        if last[6] == 1:
            # No limit reads the values: these lengths keep to them.
            timed.limits_hold = True
            return _taken(view, timed)
        # A limit reads the values: they are checked on the kept module.
        taken = _taken(view, timed)
        checked = _CheckedPerCall._accept(self, taken)
        if checked is not taken:
            # Placed by the limits (rcp or alap_rcp): scheduled per call from
            # the module itself with that policy, as a compile places it.
            checked._module = module
            checked.scheduled = self.scheduled
            checked.waits = self.waits
            checked._concrete_module = None
            checked._text = None
            if type(checked) is _KeptView:
                checked.__class__ = _View  # type: ignore[assignment]
        return checked
