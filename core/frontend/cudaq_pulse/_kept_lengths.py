# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calls that take the module kept for their lengths.

A compiled kernel whose float values set lengths (of a wait or a waveform)
and set other things too (amplitudes, phases, frequencies) is scheduled
with each call's values. Its module keeps the last call's lengths: once a
call comes again with them, ``PulseModule.kept_module`` makes the module
with those lengths put in and scheduled, its other values still arguments,
as the kernel compiled with those lengths is. A call with those lengths
takes that module: it is not scheduled again, its schedule is read from the
kept module, and what needs its values (an export, its text) specializes
the kept module as a compile with those lengths would. ``compiler`` gives a
module these classes when ``kept_module`` can serve its calls.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ._programs import _CheckedPerCall, _placed
from .compiler import ScheduledKernel, _View

# The end of a key of _KeptChecked._accepted (the call's lengths and its
# schedule options): asap or alap place calls with these lengths past a
# limit, and placed by the limits (rcp or alap_rcp) they keep to every
# limit whatever their other values.
_KEPT_PLACED = b"\x00kept, placed"


def _taken(view: ScheduledKernel, timed: Any) -> ScheduledKernel:
    """*view*, a call, as a call of *timed*, the module kept for its lengths:
    scheduled, so that its schedule is read from it."""
    view._module = timed
    view.scheduled = True
    view.waits = None
    return view


def kept(generic: ScheduledKernel, view: ScheduledKernel) -> ScheduledKernel:
    """*view*, a call of *generic*, taking the module kept for its lengths
    when there is one (``kept_call`` schedules with the options
    ``_KeptLowered`` gave the module)."""
    module = generic._module
    if view._module is not module:
        return view
    try:
        timed = module.kept_call(view.arguments)
    except TypeError:
        # A value that is not a float: the call is checked where it is used.
        return view
    if timed is None:
        return view
    view._module = timed
    view.scheduled = True
    view.waits = None
    return view


def keep(lowered: ScheduledKernel) -> None:
    """Make *lowered*, a ``ScheduledKernel`` its compile made, one whose calls
    take the module kept for their lengths."""
    lowered._module.keep_schedule(*lowered.options.schedule_args())
    lowered.__class__ = _KeptLowered


def _view_of(generic: ScheduledKernel, values: Sequence[float], timed: Any) -> ScheduledKernel:
    """A call of *generic* with *values* taking *timed*, the module kept for
    its lengths, made as ``ScheduledKernel._with_values`` makes a call."""
    view = _View()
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

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return kept(self, ScheduledKernel.bind(self, values))

    # kept(), written in: a kernel call's values are floats. A call with the
    # lengths of the last call that took the kept module needs no check of
    # its lengths, which that call passed.
    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        module = self._module
        try:
            timed = module.kept_peek(values)
        except TypeError:
            # A value that is not a float: checked where the call is used.
            return ScheduledKernel._with_values(self, values)
        if timed is None:
            view = ScheduledKernel._with_values(self, values)
            timed = module.kept_call(view.arguments)
            if timed is not None:
                view._module = timed
                view.scheduled = True
                view.waits = None
            return view
        return _view_of(self, values, timed)


def _holds(generic: ScheduledKernel, view: ScheduledKernel, timed: Any) -> bool:
    """Whether every call with *view*'s lengths keeps to the limits, whatever
    its other values: the controller check of *timed*, the module kept for
    them, finds nothing and is exact, as a compile with those lengths checks
    its module once."""
    from .compiler import _over_concurrency
    from .controller import _compile_check

    probe = ScheduledKernel(
        timed,
        quantum_system=generic.quantum_system,
        metrics=generic.metrics,
        parameters=generic.parameters,
        qudits=generic.qudits,
        options=view.options,
    )
    probe.classical = generic.classical
    probe.runtime_selects = generic.runtime_selects
    machine = view.options.machine
    try:
        violations, exact = _compile_check(probe, machine.controller, machine._system)
        over, known = _over_concurrency(probe)
    except NotImplementedError:
        return False
    return bool(exact and known and not violations and not over)


class _KeptChecked(_CheckedPerCall):
    """A ``_CheckedPerCall`` whose calls take the module kept for their
    lengths. The limits are checked once for a call's lengths when they hold
    whatever the other values are (the kept module's ``limits_hold``); else
    each call's values are checked."""

    __slots__ = ()

    # A call with the lengths of the last call that took a kept module whose
    # limits hold needs no check: that call passed them.
    def _with_values(self, values: Sequence[float]) -> ScheduledKernel:
        try:
            timed = self._module.kept_peek(values)
        except TypeError:
            timed = None
        if timed is not None and timed.limits_hold:
            return _view_of(self, values, timed)
        return self._accept(ScheduledKernel._with_values(self, values))

    def _accept(self, view: ScheduledKernel, placement: bytes = b"") -> ScheduledKernel:
        module = self._module
        if view._module is not module or placement:
            return _CheckedPerCall._accept(self, view, placement)
        arguments = view.arguments
        try:
            timed = module.kept_call(arguments)
        except TypeError:
            return _CheckedPerCall._accept(self, view, placement)
        if timed is not None and timed.limits_hold:
            return _taken(view, timed)
        # Placed calls' lengths are marked only once one was placed.
        key = b""
        if _KEPT_PLACED in self._accepted:
            key = module.kept_module_key(arguments, *view.options.schedule_args())
        if key and key + _KEPT_PLACED in self._accepted:
            placed = _placed(view)
            timed = module.kept_module(arguments, *placed.options.schedule_args())
            if timed is not None and timed.limits_hold:
                return _taken(placed, timed)
        checked = _CheckedPerCall._accept(self, view, placement)
        if checked is not view:
            # Placed by the limits: kept for the policy that placed it.
            timed = module.kept_module(arguments, *checked.options.schedule_args())
        if timed is None:
            return checked
        if not timed.limits_hold:
            if not _holds(self, checked, timed):
                return checked
            timed.limits_hold = True
            if checked is not view:
                if not key:
                    key = module.kept_module_key(arguments, *view.options.schedule_args())
                self._accepted.add(_KEPT_PLACED)
                self._accepted.add(key + _KEPT_PLACED)
        return _taken(checked, timed)
