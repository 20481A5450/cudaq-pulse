# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Python state a rolled loop's body may change that the tracer cannot put
back: an iterator made before the loop, an object a method changes, a
random generator, a NumPy array changed in place.

A rolled body is traced once, and every iteration would then read the state
that one trace left. So a call or an assignment that may change such state
stops the trace before it runs, and the loop is unrolled from the state
before it. The tracer imports this module when a branch arm or a rolled
body first calls Python or changes an object in place.
"""

from __future__ import annotations

import sys
import types
from typing import Any

from ._bytecode_normalize import (
    _CONDITIONAL_JUMPS,
    _IN_PLACE_OPS,
    BINARY,
    DELETE_SUBSCR,
    FOR_ITER,
    GEN_YIELD,
    IMPORT_FROM,
    IMPORT_NAME,
    JUMP,
    LOAD_ATTR,
    LOAD_GLOBAL,
    MAKE_GENEXPR,
    RAISE,
    REGION_END,
    RETURN,
    SET_FUNCATTR,
    STORE_DEREF,
    STORE_SUBSCR,
    UNSUPPORTED,
    decode,
)
from ._emitter import _CONTAINERS, _MUTABLE, PulseIREmitter, _NotRollableError

# A host call into these packages changes no Python state but an iterator
# passed to it, unless it is to one of the functions in _WRITES.
_COMPUTES = frozenset({"builtins", "math", "cmath", "numpy", "cudaq_pulse"})
_WRITES = frozenset(
    {
        "setattr",
        "delattr",
        "exec",
        "eval",
        "input",
        "copyto",
        "put",
        "place",
        "putmask",
        "put_along_axis",
        "fill_diagonal",
    }
)
_IMMUTABLE = frozenset({int, float, complex, bool, str, bytes, tuple, frozenset, range})
# The methods through which an augmented assignment, an item assignment or a
# del of an item changes an object in place.
_IN_PLACE = (
    "__iadd__",
    "__isub__",
    "__imul__",
    "__imatmul__",
    "__itruediv__",
    "__ifloordiv__",
    "__imod__",
    "__ipow__",
    "__ilshift__",
    "__irshift__",
    "__iand__",
    "__ixor__",
    "__ior__",
    "__setitem__",
    "__delitem__",
)
# The methods of a NumPy array or scalar that change it; the others compute.
_NUMPY_WRITES = frozenset(
    {
        "fill",
        "sort",
        "put",
        "resize",
        "partition",
        "setfield",
        "setflags",
        "itemset",
        "byteswap",
        "__setstate__",
        *_IN_PLACE,
    }
)
# The methods of the containers ``_note_mutation`` copies that consume an
# iterable they are given.
_CONSUMES = frozenset(
    {
        "extend",
        "extendleft",
        "update",
        "difference_update",
        "intersection_update",
        "symmetric_difference_update",
        "union",
        "intersection",
        "difference",
        "symmetric_difference",
        "isdisjoint",
        "issubset",
        "issuperset",
    }
)
# Lazy iterators a call makes from its arguments, without advancing them.
_ITERATORS = frozenset({zip, map, filter, enumerate, reversed})


# What a Python helper may call and still be known to change nothing: these
# builtins, which hand out no object that existed before the call, and the
# members of these modules that ``may_change_state`` takes as computing.
_HELPER_BUILTINS = frozenset(
    {
        abs,
        all,
        any,
        bin,
        bool,
        bytes,
        chr,
        complex,
        dict,
        divmod,
        enumerate,
        filter,
        float,
        frozenset,
        hash,
        hex,
        int,
        isinstance,
        iter,
        len,
        list,
        map,
        max,
        min,
        next,
        oct,
        ord,
        pow,
        range,
        repr,
        reversed,
        round,
        set,
        slice,
        sorted,
        str,
        sum,
        tuple,
        zip,
    }
)
_HELPER_MODULES = frozenset({"math", "cmath", "numpy"})
_SCALARS = frozenset({type(None), int, float, complex, bool, str, bytes, range})
_PLAIN_CONTAINERS = frozenset({list, dict, set})
_CO_NOT_A_PLAIN_CALL = 0x20 | 0x80 | 0x100 | 0x200  # generator, coroutine, async generator
# The instructions that change an object that is not a local name.
_STORES = frozenset({STORE_SUBSCR, DELETE_SUBSCR})
_NEVER = frozenset(
    {
        STORE_DEREF,
        IMPORT_NAME,
        IMPORT_FROM,
        UNSUPPORTED,
        REGION_END,
        MAKE_GENEXPR,
        SET_FUNCATTR,
        GEN_YIELD,
    }
)
# How many functions and container items one check reads before it gives up.
_HELPER_LIMIT = 32
_ITEM_LIMIT = 4096
_MISSING = object()


class _Reach:
    """What one check of a helper has found: whether its code can hold a
    list, dict or set that existed before the call (``existing``), whether
    it has an instruction that changes an object (``stores``), and the code
    objects read so far."""

    __slots__ = ("existing", "items", "seen", "stores")

    def __init__(self) -> None:
        self.existing = False
        self.stores = False
        self.items = 0
        self.seen: set[Any] = set()


def _is_data(value: Any, reach: _Reach) -> bool:
    """Whether *value* is a number, a string or the like, or a tuple, list,
    dict or set of such values. A list, dict or set is noted in *reach*."""
    cls = value.__class__
    if cls in _SCALARS:
        return True
    if cls.__module__ == "numpy":
        # A NumPy scalar; an array could be written through an ``out``.
        return not hasattr(cls, "__setitem__")
    if cls in _PLAIN_CONTAINERS:
        reach.existing = True
    elif cls is not tuple and cls is not frozenset:
        return False
    reach.items += len(value)
    if reach.items > _ITEM_LIMIT:
        return False
    if cls is dict:
        return all(_is_data(k, reach) and _is_data(v, reach) for k, v in value.items())
    return all(_is_data(item, reach) for item in value)


def _is_harmless(value: Any, reach: _Reach) -> bool:
    """Whether a helper may hold *value*, read from a global name, a closure
    cell or a default: data, a helper that itself changes nothing, a builtin
    of ``_HELPER_BUILTINS``, an exception class, or a computing function of
    ``_HELPER_MODULES``."""
    cls = value.__class__
    if cls is types.FunctionType:
        return _reads_only(value, reach)
    if cls is types.ModuleType:
        return False
    if cls is type or cls is types.BuiltinFunctionType:
        if value in _HELPER_BUILTINS:
            return True
        if cls is type:
            return value.__module__ == "builtins" and issubclass(value, BaseException)
    if callable(value):
        return _computes(value, getattr(value, "__name__", ""))
    return _is_data(value, reach)


def _computes(member: Any, name: str) -> bool:
    """Whether *member*, called *name* in a module of ``_HELPER_MODULES``,
    is a function that changes no state, or a value."""
    if member.__class__ is types.ModuleType:
        return False
    if not callable(member):
        reach = _Reach()
        return _is_data(member, reach) and not reach.existing
    module = (getattr(member, "__module__", None) or member.__class__.__module__).partition(".")[0]
    if module not in _HELPER_MODULES or name.startswith("set"):
        return False
    return not may_change_state(member, getattr(member, "__self__", None), name, None)


def _reads_only(fn: types.FunctionType, reach: _Reach) -> bool:
    """Whether the code of *fn*, and of the functions it names, can reach
    nothing but data, new objects and computing functions. *reach* collects
    whether any of it holds an existing container and whether any of it has
    an instruction that changes an object."""
    code = fn.__code__
    if code in reach.seen:
        return True
    reach.seen.add(code)
    if len(reach.seen) > _HELPER_LIMIT or code.co_flags & _CO_NOT_A_PLAIN_CALL or fn.__dict__:
        return False
    held = [*(fn.__defaults__ or ()), *(fn.__kwdefaults__ or {}).values()]
    for cell in fn.__closure__ or ():
        try:
            held.append(cell.cell_contents)
        except ValueError:  # a cell not yet filled
            return False
    if not all(_is_harmless(value, reach) for value in held):
        return False
    instrs = decode(code).instrs
    scope = fn.__globals__
    builtins: Any = scope.get("__builtins__") or {}
    if builtins.__class__ is types.ModuleType:
        builtins = builtins.__dict__
    reached = [False] * len(instrs)
    todo = [0]
    while todo:
        i = todo.pop()
        if i >= len(instrs) or reached[i]:
            continue
        reached[i] = True
        op, arg = instrs[i]
        if op in _NEVER:
            return False
        if op == RETURN or op == RAISE:
            continue
        if op == JUMP:
            todo.append(arg)
            continue
        if op == FOR_ITER:
            todo.append(arg[0])
        elif op in _CONDITIONAL_JUMPS:
            todo.append(arg)
        elif op in _STORES or (op == BINARY and arg in _IN_PLACE_OPS):
            reach.stores = True
        elif op == LOAD_ATTR:
            # A member of a module is read with its LOAD_GLOBAL, below. This
            # is an attribute of an object, whose methods may change it.
            if arg.startswith("__"):
                return False
            reach.stores = True
        elif op == LOAD_GLOBAL:
            try:
                value = scope[arg] if arg in scope else builtins[arg]
            except (KeyError, TypeError):
                return False
            if value.__class__ is types.ModuleType:
                # math.pi, np.linalg.norm: the member the attributes name.
                name = arg
                while value.__class__ is types.ModuleType:
                    if value.__name__.partition(".")[0] not in _HELPER_MODULES:
                        return False
                    i += 1
                    if i >= len(instrs) or instrs[i][0] != LOAD_ATTR:
                        return False
                    reached[i] = True
                    name = instrs[i][1]
                    value = getattr(value, name, _MISSING)
                    if value is _MISSING:
                        return False
                if not _computes(value, name):
                    return False
            elif not _is_harmless(value, reach):
                return False
        todo.append(i + 1)
    return True


def changes_nothing(fn: types.FunctionType, args: list[Any], kwargs: dict[str, Any] | None) -> bool:
    """Whether a call of the Python function *fn* is known to change no
    state that existed before it, so a rolled body may make it.

    Its code, and the code of the functions it names, is read, not run. It
    may reach data (numbers, strings, and tuples, lists, dicts and sets of
    them) through its arguments, defaults, closure and global names; the
    builtins of ``_HELPER_BUILTINS``; and the computing functions of math,
    cmath and NumPy. Everything else it holds, it made. So it changes
    nothing if it either reaches no existing list, dict or set, or has no
    instruction that changes an object: no item assignment, no augmented
    assignment, no method call. Anything else is not known, and the caller
    unrolls the loop as before."""
    reach = _Reach()
    if not all(_is_data(value, reach) for value in args):
        return False
    if kwargs and not all(_is_data(value, reach) for value in kwargs.values()):
        return False
    return _reads_only(fn, reach) and not (reach.existing and reach.stores)


class ChangesStateError(_NotRollableError):
    """The traced iteration of a rolled loop was about to change Python state
    that the iterations after it would read, and that cannot be put back."""


def in_rolled_body() -> bool:
    """Whether a rolled loop's body is being traced: ``PulseIREmitter._roll``
    runs further up this thread's stack, around the trace, inlined call or
    branch arm that asks. Asked only where a call or an assignment would
    change state, so that tracing pays nothing for it elsewhere."""
    roll = PulseIREmitter._roll.__code__
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None:
        if frame.f_code is roll:
            return True
        frame = frame.f_back
    return False


def may_change_state(fn: Any, owner: Any, fname: str, kwargs: dict[str, Any] | None) -> bool:
    """Whether a host call of *fn*, not a method of a container
    ``_note_mutation`` copies, may change Python state other than an
    iterator passed to it: the object it is a method of, unless that is an
    immutable value or a NumPy array or scalar it does not write to; a
    random generator it draws from; anything a user function reaches."""
    cls = owner.__class__
    if cls in _IMMUTABLE:
        return False
    if cls.__module__ == "numpy":
        return fname in _NUMPY_WRITES or (kwargs is not None and "out" in kwargs)
    module = getattr(fn, "__module__", None) or ""
    top = module.partition(".")[0]
    if top not in _COMPUTES or module.startswith("numpy.random"):
        return True
    return fname in _WRITES or (kwargs is not None and "out" in kwargs)


def changes_in_place(obj: Any) -> bool:
    """Whether an item assignment or an augmented assignment may change
    *obj*, which is not one of the containers ``_MUTABLE`` names, in place."""
    cls = obj.__class__
    return cls not in _IMMUTABLE and any(hasattr(cls, name) for name in _IN_PLACE)


def advances_an_iterator(
    mutated: dict[int, tuple[Any, Any]], args: list[Any], kwargs: dict[str, Any] | None
) -> bool:
    """Whether a call is passed an iterator that the body or arm being
    traced, whose record of changed containers is *mutated*, did not make."""
    for value in [*args, *kwargs.values()] if kwargs else args:
        if hasattr(value.__class__, "__next__"):
            noted = mutated.get(id(value))
            if noted is None or noted[1] is not None:
                return True
    return False


def checked_call(
    emitter: PulseIREmitter,
    fn: Any,
    owner: Any,
    fname: str,
    args: list[Any],
    kwargs: dict[str, Any] | None,
) -> Any:
    """Before *emitter* calls *fn* as Python in a branch arm or a rolled
    body: raise ``ChangesStateError`` in a rolled body if the call may change
    state a later iteration reads. Returns what to call: *fn*, or for one
    that makes an iterator, *fn* that marks the iterator free to advance.
    Between measured ifs (a record of another class) nothing is checked."""
    mutated = emitter._mutated
    if mutated.__class__ is not dict:
        return fn
    assert mutated is not None
    if owner.__class__ in _CONTAINERS or isinstance(owner, _MUTABLE):
        # A method of a container changes that container only, which the
        # tracer copies, or also an iterator it consumes (lst.extend(it)).
        if fname in _CONSUMES and advances_an_iterator(mutated, args, kwargs) and in_rolled_body():
            raise ChangesStateError
        return fn
    if (
        (may_change_state(fn, owner, fname, kwargs) or advances_an_iterator(mutated, args, kwargs))
        and in_rolled_body()
        # A Python helper that is known to change nothing keeps the loop.
        and not (fn.__class__ is types.FunctionType and changes_nothing(fn, args, kwargs))
    ):
        raise ChangesStateError
    if fn is iter or (fn.__class__ is type and fn in _ITERATORS):

        def made_here(*args: Any, **kwargs: Any) -> Any:
            # An iterator made here, as by zip(...), is free to advance.
            made = fn(*args, **kwargs)
            emitter._note_fresh(made)
            return made

        return made_here
    return fn


def check_in_place(obj: Any) -> None:
    """Stop a rolled body's trace before it changes *obj*, which is not one
    of the containers ``_note_mutation`` copies, in place: the change could
    not be put back."""
    if changes_in_place(obj) and in_rolled_body():
        raise ChangesStateError
