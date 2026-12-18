# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The quantum systems a kernel reads from its globals and closure cells.

A kernel that reads qudit handles (``qs.qudits[0]``, ``Q[2]``, a dict keyed
by handles) or a quantum system itself from a global or a closure cell runs
on that quantum system, as if the handles had been passed. The reads are the
guard's (``_guard._reads``): each global or closure read with the attribute
chain read off it (``system.qudits``), in the kernel and in every Python
helper and kernel it reaches. What decides is the value at the end of the
chain, the value the kernel gets: a quantum system, a handle, a register,
``qs.qudits``, a bound method of a quantum system (``qs.qudit``), or a list,
tuple or dict of handles or quantum systems. A value read off a quantum
system that is none of these (``qs.name``, ``qs.qudit_freq``) is not a
captured system.

Globals are read when the kernel is called, as Python reads them: a
global rebound to another quantum system's handles moves the next call to
that quantum system. A call checks, by identity, each value the search
read handles from or walked into (a helper, a kernel, a table of helpers),
and searches again only when one of them is another object. A list or dict
changed in place is seen by the specialization's guard, whose miss checks
the handles it holds (``holds``) and searches again if they are another
quantum system's (``_Dispatcher._settle``). Handles of another drift age
compare equal, so the guard holds for them: a kernel whose quantum system
is a drift age checks the handles of the lists and dicts it read at every
call.
"""

from __future__ import annotations

import types
from typing import TYPE_CHECKING, Any

from .._device import QuantumSystem, Qudit, Register, _Handles
from .._errors import _hide

if TYPE_CHECKING:
    from collections.abc import Iterator

    # Where a captured value is read from: (globals or cell, name or None,
    # attribute chain); found, how the error names it and its system; and
    # a value to find again at its path, by identity.
    type _Path = tuple[Any, str | None, tuple[str, ...]]
    type _Found = tuple[str, _Path, QuantumSystem]
    type _Check = tuple[_Path, Any]

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

_MAX_DEPTH = 8


def _of_item(item: Any) -> QuantumSystem | None:
    if type(item) is Qudit:
        system: QuantumSystem = item.quantum_system
        return system
    if isinstance(item, QuantumSystem):
        return item
    if isinstance(item, (tuple, list, Register)):
        return _of_item(item[0]) if len(item) else None
    return None


def systems_of(value: Any) -> Iterator[QuantumSystem]:
    """The quantum systems of the handles in *value*, a value a kernel read
    from a global or a closure: one for a handle, a register or a quantum
    system; each of a list, tuple or dict of handles or quantum systems
    (subclasses too), read up to the first item that is not one (a list of
    numbers is not looked through)."""
    if type(value) is Qudit:
        yield value.quantum_system
    elif isinstance(value, QuantumSystem):
        yield value
    elif isinstance(value, (Register, _Handles)):
        if len(value):
            yield value[0].quantum_system
    elif isinstance(value, (tuple, list)):
        for item in value:
            system = _of_item(item)
            if system is None:
                return
            yield system
    elif isinstance(value, dict):
        for key, item in value.items():
            system = _of_item(key)
            other = _of_item(item)
            if system is None and other is None:
                return
            if system is not None:
                yield system
            if other is not None:
                yield other
    elif type(value) is types.MethodType and isinstance(value.__self__, QuantumSystem):
        yield value.__self__


def _read(path: _Path) -> Any:
    """The value at *path* now; raises when it cannot be read."""
    holder, name, chain = path
    value = holder.cell_contents if name is None else holder[name]
    for attribute in chain:
        value = getattr(value, attribute)
    return value


def captured(fn: types.FunctionType) -> tuple[list[_Found], tuple[_Check, ...]]:
    """``(where, path, quantum system)`` for each quantum system *fn* reads
    from a global or a closure cell, directly or through the helpers and
    kernels it reaches, in the order the reads are met; and the values to
    find again (``unchanged``): each value handles were read from, and each
    helper, kernel or table of them that was walked into."""
    from . import _guard

    found: list[_Found] = []
    checks: dict[tuple[int, str | None, tuple[str, ...]], _Check] = {}
    # Functions, not codes: closures of one code hold different cells.
    visited: set[int] = set()

    def check(path: _Path, value: Any) -> None:
        checks.setdefault((id(path[0]), path[1], path[2]), (path, value))

    def walk(func: types.FunctionType, depth: int) -> None:
        if id(func) in visited or depth > _MAX_DEPTH:
            return
        visited.add(id(func))
        fn_globals = func.__globals__
        freevars = func.__code__.co_freevars
        cells = func.__closure__ or ()
        of = "" if depth == 0 else f" in {func.__qualname__}()"
        for kind, name, chain, indexed in _guard._reads(func.__code__):
            holder: Any
            if kind == "g":
                if name not in fn_globals:
                    continue
                value = fn_globals[name]
                holder, key, what = fn_globals, name, "global"
            else:
                if name not in freevars:
                    continue
                holder = cells[freevars.index(name)]
                try:
                    value = holder.cell_contents
                except ValueError:
                    continue
                key, what = None, "closure variable"
            follow((holder, key, ()), value, depth)
            read = 0
            for attribute in chain:
                try:
                    value = getattr(value, attribute)
                except Exception:
                    break
                read += 1
                follow((holder, key, chain[:read]), value, depth)
            if read < len(chain):
                continue
            path: _Path = (holder, key, chain)
            if indexed and isinstance(value, (list, tuple, dict)):
                # A table of helpers or kernels, called by index or key:
                # walked whole, as the search cannot tell which is called.
                for item in value.values() if isinstance(value, dict) else value:
                    if walked(item, depth):
                        check(path, value)
            where = f"{what} {'.'.join((name, *chain))!r}{of}"
            for system in systems_of(value):
                found.append((where, path, system))
                check(path, value)

    def walked(value: Any, depth: int) -> bool:
        if isinstance(value, types.FunctionType):
            module = getattr(value, "__module__", "") or ""
            if not module.startswith("cudaq_pulse."):
                walk(value, depth + 1)
                return True
        inner = getattr(value, "__pulse_kernel_fn__", None)
        if isinstance(inner, types.FunctionType):
            walk(inner, depth + 1)
            return True
        return False

    def follow(path: _Path, value: Any, depth: int) -> None:
        if walked(value, depth):
            check(path, value)

    walk(fn, 0)
    return found, tuple(checks.values())


def unchanged(checks: tuple[_Check, ...]) -> bool:
    """Whether each of *checks* still reads the very value it read: a bound
    method (``qs.qudit``), made anew at each read, is the same when it binds
    the same function to the same object."""
    try:
        for path, value in checks:
            now = _read(path)
            if now is not value and not (
                type(now) is types.MethodType
                and type(value) is types.MethodType
                and now.__self__ is value.__self__
                and now.__func__ is value.__func__
            ):
                return False
    except Exception:
        return False
    return True


def holds(paths: tuple[_Path, ...], system: QuantumSystem) -> bool:
    """Whether each of *paths*, where handles were read, still holds handles
    of *system* alone (``same``): a list or dict changed in place may hold
    another quantum system's, or another drift age's, which compare equal."""
    for path in paths:
        try:
            value = _read(path)
        except Exception:
            return False
        held = False
        for other in systems_of(value):
            if not same(other, system):
                return False
            held = True
        if not held:
            return False
    return True


def mutable(path: _Path) -> bool:
    """Whether *path* reads a list or dict, which may change in place."""
    try:
        return isinstance(_read(path), (list, dict))
    except Exception:
        return False


def same(a: QuantumSystem, b: QuantumSystem) -> bool:
    """Whether a kernel that reads handles of *a* and of *b* runs on one
    quantum system: the same, or an equal one made apart (two
    ``pulse.quantum_system()`` calls). Two drift ages of one system play
    different true values, so they are two."""
    return a is b or (a == b and not a._drift and not b._drift)
