# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program's named values: those ``load`` is given for the value arguments
of a function, the programs it makes of them, and ``rebind``.

A loaded function keeps the schedule it came with, or the one ``load`` gave
it: its values set no length (``load`` puts in those that do), so a program
with other values has the same schedule, and its module with the values put
in is not scheduled again (``PulseModule.with_values``). ``compiler`` and
``_load`` import it when a program has values to give or to change.
"""

from __future__ import annotations

import math
import operator
from collections.abc import Mapping, Sequence
from typing import Any

from ._programs import _CheckedPerCall, _ClockedLowered
from .compiler import ScheduledKernel, _View

# The values an i64 argument may take: a signed 64-bit integer.
_I64 = range(-(2**63), 2**63)


def given_values(values: Any, entry: str) -> dict[str, int | float]:
    """``load(values=)`` for the function *entry* as a dict of each name to
    an ``int`` (given as an integer, for an i64 or an f64) or a finite
    ``float``, or the error naming the entry and the first that is
    neither."""
    from ._errors import InvalidTypeError, InvalidValueError

    where = f"load(values=) for {entry}"
    if not isinstance(values, Mapping):
        raise InvalidTypeError(
            f"{where} takes a mapping of each value's name to its number, "
            f"got {type(values).__name__}"
        )
    given: dict[str, int | float] = {}
    for name, value in values.items():
        if not isinstance(name, str):
            raise InvalidTypeError(
                f"{where} names each value by a str, got {type(name).__name__} {name!r}"
            )
        if _integer(value):
            whole = operator.index(value)
            if whole not in _I64:
                raise InvalidValueError(
                    f"{where}: the value of {name!r} is {whole}, outside the 64-bit integers"
                )
            given[name] = whole
        else:
            given[name] = _real(where, name, value)
    return given


def _integer(value: Any) -> bool:
    """Whether *value* is an integer and not a bool: an ``int`` or an integer
    of numpy."""
    if isinstance(value, bool) or type(value).__name__ in ("bool", "bool_"):
        return False
    return isinstance(value, int) or (
        hasattr(value, "__index__") and type(value).__module__ == "numpy"
    )


def _real(where: str, name: str, value: Any) -> float:
    """*value* as a finite float, or the error naming *name*."""
    from ._errors import InvalidTypeError, InvalidValueError

    if (
        isinstance(value, (bool, str, bytes, complex))
        or not hasattr(value, "__float__")
        or type(value).__name__ in ("bool", "bool_")
    ):
        raise InvalidTypeError(
            f"{where}: the value of {name!r} must be a real number, "
            f"got {type(value).__name__} {value!r}"
        )
    number = float(value)
    if not math.isfinite(number):
        raise InvalidValueError(
            f"{where}: the value of {name!r} is {number!r}; a value is a finite number"
        )
    return number


class _WithValues(_View):
    """A loaded program with its values: its module with the values put in
    has the schedule of the module without them."""

    __slots__ = ()

    def _concrete(self) -> Any:
        if not self.arguments:
            return self._module
        if self._concrete_module is None:
            arguments = self._checked_arguments()
            with self._lock:
                module = self._module.with_values(arguments)
            self._concrete_module = module
        return self._concrete_module


def _viewed(view: ScheduledKernel) -> ScheduledKernel:
    """*view*, a call's view of a loaded module, as one with its values."""
    if type(view) is _View:
        view.__class__ = _WithValues
    return view


class _Loaded(ScheduledKernel):
    """A loaded function that takes values, without them. ``_fixed`` gives
    the values ``load`` put in, which set a length, by name."""

    __slots__ = ("_fixed",)
    _fixed: dict[str, int | float]

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return _viewed(ScheduledKernel.bind(self, values))


class _LoadedClocked(_ClockedLowered):
    """A ``_Loaded`` function on several clocks."""

    __slots__ = ("_fixed",)
    _fixed: dict[str, int | float]

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return _viewed(ScheduledKernel.bind(self, values))


class _LoadedChecked(_CheckedPerCall):
    """A ``_Loaded`` function whose controller limits each call's values are
    checked against."""

    __slots__ = ("_fixed",)
    _fixed: dict[str, int | float]

    def bind(self, values: Sequence[float]) -> ScheduledKernel:
        return self._accept(_viewed(ScheduledKernel.bind(self, values)))


def loaded(
    program: ScheduledKernel, given: Mapping[str, int | float], kept: tuple[str, ...]
) -> ScheduledKernel:
    """*program*, a loaded function given the values *given*, of which it
    keeps *kept* as its float parameters: with those values, or itself when
    it keeps none."""
    cls: type[ScheduledKernel]
    if isinstance(program, _CheckedPerCall):
        cls = _LoadedChecked
    elif isinstance(program, _ClockedLowered):
        cls = _LoadedClocked
    else:
        cls = _Loaded
    generic: Any = cls.__new__(cls)
    for klass in type(program).__mro__:
        for name in getattr(klass, "__slots__", ()):
            try:
                setattr(generic, name, getattr(program, name))
            except AttributeError:
                pass
    generic._fixed = {name: number for name, number in given.items() if name not in kept}
    if not kept:
        return generic  # type: ignore[no-any-return]
    return generic.bind([float(given[name]) for name in kept])  # type: ignore[no-any-return]


def rebind(program: ScheduledKernel, values: Any) -> ScheduledKernel:
    """``ScheduledKernel.rebind``."""
    from ._errors import InvalidTypeError, InvalidValueError, UnsupportedError

    if not isinstance(values, Mapping):
        raise InvalidTypeError(
            "rebind() takes a mapping of each value's name to its number, "
            f"got {type(values).__name__}"
        )
    if program._role is not None:
        raise UnsupportedError(
            "rebind() does not take a program with list or qudit parameters yet; "
            "give all its values to program.generic.bind()"
        )
    generic = program.generic
    names = generic.parameters
    fixed: Mapping[str, int | float] = getattr(generic, "_fixed", {})
    before = dict(zip(names, program.arguments, strict=True)) if program.arguments else {}
    after = dict(before)
    for name, value in values.items():
        if not isinstance(name, str):
            raise InvalidTypeError(
                f"rebind() names each value by a str, got {type(name).__name__} {name!r}"
            )
        if name in fixed:
            # The number it was loaded with is the program's already.
            if _real("rebind()", name, value) != fixed[name]:
                raise InvalidValueError(
                    f"rebind(): the value {name!r} sets a length, and the program keeps "
                    "its lengths: load the function again with the new value"
                )
            continue
        if name not in names:
            known = ", ".join(repr(n) for n in names)
            raise InvalidValueError(
                f"rebind(): the program has no value named {name!r}; "
                + (f"its values are {known}" if names else "it has no named values")
            )
        after[name] = _real("rebind()", name, value)
    missing = [name for name in names if name not in after]
    if missing:
        raise InvalidTypeError(
            "rebind(): the program has no values yet, and "
            + ", ".join(repr(n) for n in missing)
            + (" is" if len(missing) == 1 else " are")
            + " not given; give every value the first time"
        )
    if after == before:
        return program
    if generic.waits is not None and before:
        # A compiled kernel whose float values set a wait's length.
        with generic._lock:
            roles = generic._module.parameter_roles()
        for name, role in zip(names, roles, strict=False):
            if "timing" in role and after[name] != before[name]:
                raise InvalidValueError(
                    f"rebind(): the value {name!r} sets a length, and the program "
                    "keeps its lengths: give the new value to program.generic.bind(), "
                    "which schedules the program again"
                )
    return generic.bind([after[name] for name in names])
