# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The quantum systems a kernel reads from its globals and closure cells.

A kernel that reads qudit handles (``qs.qudits[0]``, ``Q[2]``, a dict keyed
by handles) or a quantum system itself from a global or a closure cell
runs on that quantum system, as if the handles had been passed. The reads
are the guard's (``_guard._reads``): each global or closure read with the
attribute chain read off it (``system.qudits``), in the kernel and in every
Python helper and kernel it reaches. What decides is the value at the end
of the chain, the value the kernel gets: a quantum system, a handle, a
register, ``qs.qudits``, a bound method of a quantum system
(``qs.qudit``), or a list, tuple or dict of handles. A value read off a
quantum system that is none of these (``qs.name``, ``qs.qudit_freq``) is
not a captured system.

Globals are read when the kernel is called, as Python reads them: a
global rebound to another quantum system's handles moves the next call to
that quantum system.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Any

from .._device import QuantumSystem, Qudit, Register, _Handles
from .._errors import _hide

if TYPE_CHECKING:
    from collections.abc import Iterator

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_MAX_DEPTH = 8

# Where a captured value is read from: (globals or cell, name or None,
# attribute chain); and how the error names it.
type Path = tuple[Any, str | None, tuple[str, ...]]
type Found = tuple[str, Path, QuantumSystem]


def _of_item(item: Any) -> QuantumSystem | None:
    t = type(item)
    if t is Qudit:
        system: QuantumSystem = item.quantum_system
        return system
    if t is tuple or t is list or isinstance(item, Register):
        return _of_item(item[0]) if len(item) else None
    return None


def systems_of(value: Any) -> Iterator[QuantumSystem]:
    """The quantum systems of the handles in *value*, a value a kernel read
    from a global or a closure: one for a handle, a register or a quantum
    system; each of a list, tuple or dict of handles, read up to the first
    item that is not one (a list of numbers is not looked through)."""
    t = type(value)
    if t is Qudit:
        yield value.quantum_system
    elif isinstance(value, QuantumSystem):
        yield value
    elif isinstance(value, Register) or t is _Handles:
        if len(value):
            yield value[0].quantum_system
    elif t is tuple or t is list:
        for item in value:
            system = _of_item(item)
            if system is None:
                return
            yield system
    elif t is dict:
        for key, item in value.items():
            system = _of_item(key)
            other = _of_item(item)
            if system is None and other is None:
                return
            if system is not None:
                yield system
            if other is not None:
                yield other
    elif t is types.MethodType and isinstance(value.__self__, QuantumSystem):
        yield value.__self__


def _read(path: Path) -> Any:
    """The value at *path* now; raises when it cannot be read."""
    holder, name, chain = path
    value = holder.cell_contents if name is None else holder[name]
    for attribute in chain:
        value = getattr(value, attribute)
    return value


def captured(fn: types.FunctionType) -> list[Found]:
    """``(where, path, quantum system)`` for each quantum system *fn* reads
    from a global or a closure cell, directly or through the helpers and
    kernels it reaches, in the order the reads are met."""
    from . import _guard

    found: list[Found] = []
    visited: set[int] = set()

    def walk(func: types.FunctionType, depth: int) -> None:
        if id(func.__code__) in visited or depth > _MAX_DEPTH:
            return
        visited.add(id(func.__code__))
        fn_globals = func.__globals__
        freevars = func.__code__.co_freevars
        cells = func.__closure__ or ()
        of = "" if depth == 0 else f" in {func.__qualname__}()"
        for kind, name, chain, _ in _guard._reads(func.__code__):
            path: Path
            if kind == "g":
                if name not in fn_globals:
                    continue
                value = fn_globals[name]
                path = (fn_globals, name, ())
                what = "global"
            else:
                if name not in freevars:
                    continue
                cell = cells[freevars.index(name)]
                try:
                    value = cell.cell_contents
                except ValueError:
                    continue
                path = (cell, None, ())
                what = "closure variable"
            follow(value, depth)
            read = 0
            for attribute in chain:
                try:
                    value = getattr(value, attribute)
                except Exception:
                    break
                read += 1
                follow(value, depth)
            if read < len(chain):
                continue
            path = (path[0], path[1], chain)
            where = f"{what} {'.'.join((name, *chain))!r}{of}"
            for system in systems_of(value):
                found.append((where, path, system))

    def follow(value: Any, depth: int) -> None:
        if isinstance(value, types.FunctionType):
            module = getattr(value, "__module__", "") or ""
            if not module.startswith("cudaq_pulse."):
                walk(value, depth + 1)
        inner = getattr(value, "__pulse_kernel_fn__", None)
        if isinstance(inner, types.FunctionType):
            walk(inner, depth + 1)

    walk(fn, 0)
    return found


def still(paths: tuple[Path, ...], system: QuantumSystem) -> bool:
    """Whether each of *paths* still reads handles of *system* alone."""
    for path in paths:
        try:
            value = _read(path)
        except Exception:
            return False
        any_found = False
        for other in systems_of(value):
            if other is not system:
                return False
            any_found = True
        if not any_found:
            return False
    return True


def same(captured: QuantumSystem, target: QuantumSystem) -> bool:
    """Whether a kernel that reads handles of *captured* runs on *target*:
    the same quantum system, or one of them the other at a drift age."""
    return captured is target or (
        (captured._drift or target._drift) and captured._identity == target._identity
    )
