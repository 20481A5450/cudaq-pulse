# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A measured if in a loop whose arms leave a name, or a place of a list, on
different lines compiles kept as it compiles written out: both compile to
the same schedule, or both refuse with the same error.

After such an if the name holds one line when the measurement is set and
another when it is not. Nothing may be written on it then: an operation on
it, in this round or a later one, or after the loop, is refused. A name
that is only rebound, or read into another name, a list or a tuple that no
operation uses, is no error. Any other value an arm rebinds (a tuple, a
list) must be the value the other arm leaves: a tuple or a list built anew
in one arm is refused at the if, whatever it holds.

Kept, the loop's body is traced once: a name or list place the if leaves on
no one line cannot be carried into the next round. When the next round reads
it before rebinding it, the loop is written out, round by round; so is a
loop whose body binds a name in one arm of an if only, with no value before
the loop, and binds it again before the round ends (the next round's if
joins the two, which the first did not).

Besides the shapes written here, programs are generated from a fixed seed:
aliases, tuples and lists of the drive lines of two qudits, rebound in the
arms of measured ifs (on a readout, or on the answer of a classical call),
before, in and after nested loops.

With CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, the passes walk
every round of a kept loop; the walked side runs in a process of its own.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square

# The library reads CUDAQ_PULSE_TEST_WALK_LOOPS once, as it loads: set as
# this process started, both sides would walk. Only the child of `walked`
# sets it.
assert "CUDAQ_PULSE_TEST_WALK_LOOPS" not in os.environ or __name__ == "__main__"

QS = pulse.quantum_system("transmon_surface17")


# Two pulses of different amplitudes: written out, the pulse that ends one
# round and the one that starts the next do not fuse into one.
@pulse.kernel
def _two(d):
    drive(d, square(40, 0.1))
    drive(d, square(16, 0.2))


@pulse.kernel
def _read(r):
    readout(r, square(24, 0.05))
    readout(r, square(16, 0.07))


@pulse.classical(max_latency_ns=20)
def _flip(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


_FLIP = "_flip.submit([readout(r, square(24, 0.05))]).result()"
_READ = "readout(r, square(24, 0.05))"

# Each shape, and whether it compiles (None) or the text its refusal holds.
SHAPES: dict[str, tuple[str, str | None]] = {
    # The arms leave e on two lines; d takes it, the next round's tuple holds
    # d: no operation uses either.
    "arm_lines_carried_unused": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(o)
    p = d
    for _ in range(2):
        e = get_drive_line(q)
        _two(d)
    ls = [d]
    for _ in range(3):
        tp = (p, d)
        if {_FLIP}:
            e = p
        else:
            e = e
        d = e
    _two(p)
    _two(get_drive_line(q))
""",
        None,
    ),
    # A tuple built anew in one arm, with no value before the loop: the
    # second round's if joins it with the first round's.
    "tuple_rebuilt_in_one_arm": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    p = get_drive_line(q)
    for _ in range(2):
        if {_FLIP}:
            tp = (p, p)
        p = p
        for _ in range(2):
            tp = (p, p)
    for _ in range(3):
        e = p
    _two(get_drive_line(q))
""",
        "'tp' would depend on a runtime condition",
    ),
    "tuple_rebuilt_alike_driven": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    tp = (d, d)
    for _ in range(3):
        if {_READ}:
            tp = (d, d)
        _two(tp[0])
""",
        "'tp' would depend on a measurement result",
    ),
    # The arms leave e on two lines, and it is driven after the loop.
    "arm_lines_driven_after_loop": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    for _ in range(2):
        e = get_drive_line(q)
        if {_FLIP}:
            e = get_drive_line(o)
        else:
            _two(e)
        for _ in range(3):
            p = get_drive_line(q)
            _read(r)
        d = e
    p = get_drive_line(q)
    ls = [p]
    _two(e)
    _two(p)
""",
        "after this if, e holds one line when the measurement is set",
    ),
    # Read from a list into p in the next round, and d driven after the loop.
    "arm_lines_listed_next_round": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    p = get_drive_line(o)
    for _ in range(2):
        d = p
    for _ in range(2):
        ls = [d]
        if {_FLIP}:
            _read(r)
        else:
            d = get_drive_line(q)
        for _ in range(3):
            p = ls[0]
    _two(d)
    _two(p)
""",
        "after this if, d holds one line when the measurement is set",
    ),
    "arm_lines_through_alias": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(o)
    for _ in range(3):
        e = d
        if {_FLIP}:
            d = e
        else:
            e = get_drive_line(q)
        for _ in range(3):
            if {_FLIP}:
                ls = [e]
            _two(d)
        p = d
    p = e
    _two(p)
""",
        "after this if, e holds one line when the measurement is set",
    ),
    "arm_lines_rebound_by_name": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    p = get_drive_line(q)
    for _ in range(2):
        if {_FLIP}:
            p = get_drive_line(o)
        else:
            p = get_drive_line(q)
        p = p
        e = get_drive_line(q)
    _two(p)
""",
        "after this if, p holds one line when the measurement is set",
    ),
    "arm_line_bound_before_read": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    p = d
    for _ in range(3):
        p = d
        _two(p)
        if {_READ}:
            p = e
    _two(e)
""",
        None,
    ),
    "arm_line_read_next_round": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    p = d
    for _ in range(3):
        _two(p)
        if {_READ}:
            p = get_drive_line(o)
""",
        "after this if, p holds one line when the measurement is set",
    ),
    "one_arm_line_unused": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    p = get_drive_line(q)
    for _ in range(3):
        d = get_drive_line(o)
        _two(d)
        if {_READ}:
            p = get_drive_line(o)
    _two(d)
""",
        None,
    ),
    "lines_before_loop_rebound": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    if {_READ}:
        p = get_drive_line(o)
    else:
        p = get_drive_line(q)
    for _ in range(3):
        p = get_drive_line(q)
        _two(p)
""",
        None,
    ),
    "lines_before_loop_read": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    if {_READ}:
        p = get_drive_line(o)
    else:
        p = get_drive_line(q)
    for _ in range(3):
        _two(p)
        p = get_drive_line(q)
""",
        "after this if, p holds one line when the measurement is set",
    ),
    # A place of a list.
    "list_place_unused": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for _ in range(3):
        _two(d)
        if {_READ}:
            ls[0] = e
    _two(e)
""",
        None,
    ),
    "list_place_bound_before_read": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for _ in range(3):
        ls[0] = d
        _two(ls[0])
        if {_READ}:
            ls[0] = e
    _two(e)
""",
        None,
    ),
    "list_place_driven_after_loop": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for _ in range(3):
        _two(d)
        if {_READ}:
            ls[0] = e
    _two(ls[0])
""",
        "after this if, ls[0] holds one line when the measurement is set",
    ),
    "list_place_read_next_round": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    ls = [d]
    for _ in range(3):
        _two(ls[0])
        if {_READ}:
            ls[0] = e
""",
        "after this if, ls[0] holds one line when the measurement is set",
    ),
    # Bound in one arm, with no value before the loop, then again: the next
    # round's if leaves a list built anew in one arm and the other's.
    "one_arm_list_then_bound": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(o)
    for _ in range(3):
        if {_FLIP}:
            ls = [d]
        for _ in range(2):
            _two(d)
            ls = [d]
    _two(get_drive_line(q))
""",
        "'ls' would depend on a runtime condition",
    ),
    "one_arm_tuple_then_bound": (
        f"""
def k(q, o):
    r = get_readout_line(q)
    d = get_drive_line(q)
    e = get_drive_line(o)
    for _ in range(3):
        if {_READ}:
            tp = (e, d)
        tp = (d, e)
    _two(d)
""",
        "'tp' would depend on a measurement result",
    ),
}

_DN = ("d", "e", "p")


def _program(rng: random.Random, condition: str) -> str:
    """The source of one kernel ``k(q, o)``: fetches, aliases, tuples and
    lists of drive lines, measured ifs whose arms rebind them, drives,
    before, in and after a loop with loops nested in it. Lines are fetched,
    and lists made, outside the loops and ifs only (where else they are
    is no matter of the arms' names; the shapes above fetch lines in loops)."""
    bound: set[str] = set()

    def statement(ind: str, depth: int, in_if: bool = False) -> list[str]:
        k = rng.random()
        have = [n for n in _DN if n in bound]
        if k < 0.25 and depth == 0 and not in_if:
            n = rng.choice(_DN)
            bound.add(n)
            return [f"{ind}{n} = get_drive_line({rng.choice('qo')})"]
        if k < 0.42:
            n = rng.choice(_DN)
            bound.add(n)
            return [f"{ind}{n} = {rng.choice(have)}"]
        if k < 0.5 and depth == 0:
            bound.add("ls")
            return [f"{ind}ls = [{rng.choice(have)}]"]
        if k < 0.55 and "ls" in bound:
            n = rng.choice(_DN)
            bound.add(n)
            return [f"{ind}{n} = ls[0]"]
        if k < 0.6 and "ls" in bound:
            return [f"{ind}ls[0] = {rng.choice(have)}"]
        if k < 0.66:
            bound.add("tp")
            return [f"{ind}tp = ({rng.choice(have)}, {rng.choice(have)})"]
        if k < 0.7 and "tp" in bound:
            n = rng.choice(_DN)
            bound.add(n)
            return [f"{ind}{n} = tp[{rng.randint(0, 1)}]"]
        if k < 0.78 and not in_if and depth < 3:
            lines = [f"{ind}if {condition}:", *statement(ind + "    ", depth, True)]
            if rng.random() < 0.5:
                lines += [f"{ind}else:", *statement(ind + "    ", depth, True)]
            return lines
        if k < 0.85 and depth < 3:
            lines = [f"{ind}for _ in range({rng.choice((2, 3))}):"]
            for _ in range(rng.randint(1, 3)):
                lines += statement(ind + "    ", depth + 1, in_if)
            return lines
        if k < 0.88:
            return [f"{ind}_read(r)"]
        return [f"{ind}_two({rng.choice(have)})"]

    out = ["def k(q, o):", "    r = get_readout_line(q)", "    d = get_drive_line(q)"]
    bound.add("d")
    for _ in range(rng.randint(0, 2)):
        out += statement("    ", 0)
    out.append(f"    for _ in range({rng.choice((2, 3))}):")
    for _ in range(rng.randint(1, 4)):
        out += statement("        ", 1)
    for _ in range(rng.randint(1, 3)):
        out += statement("    ", 0)
    for n in _DN:
        if n in bound and rng.random() < 0.6:
            out.append(f"    _two({n})")
    if "ls" in bound and rng.random() < 0.4:
        out.append("    _two(ls[0])")
    if "tp" in bound and rng.random() < 0.4:
        out.append(f"    _two(tp[{rng.randint(0, 1)}])")
    out.append("    _two(get_drive_line(q))")
    return "\n".join(out) + "\n"


def generated(count: int, seed: int = 1269) -> dict[str, str]:
    rng = random.Random(seed)
    return {f"generated_{i:02}": _program(rng, _FLIP if i % 2 else _READ) for i in range(count)}


GENERATED = generated(30)

_NAMESPACE = {
    "_two": _two,
    "_read": _read,
    "_flip": _flip,
    "get_drive_line": get_drive_line,
    "get_readout_line": get_readout_line,
    "readout": readout,
    "square": square,
}


def _kernel_fn(name: str):
    source = SHAPES[name][0] if name in SHAPES else GENERATED[name]
    namespace = dict(_NAMESPACE)
    exec(compile(source, name, "exec"), namespace)
    return namespace["k"]


POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# Kept, the default threshold, written out.
THRESHOLDS = (0, None, 10**6)


def events(name: str, policy: str, threshold: int | None) -> list | str:
    """The program's pulses in time order, or the text of its refusal."""
    fn = _kernel_fn(name)
    kernel = pulse.kernel(fn) if threshold is None else pulse.kernel(unroll_threshold=threshold)(fn)
    try:
        lowered = pulse.compile(kernel, quantum_system=QS, schedule=policy).lower(*QS.qudits[:2])
    except (pulse.CompilationError, RuntimeError) as e:
        return str(e).splitlines()[0]
    return sorted(
        [
            e["start_cycles"],
            e["line"],
            e["kind"],
            e["duration_cycles"],
            e.get("phase_rad"),
            e.get("frequency_hz"),
        ]
        for e in lowered.export_to_controller()["events"]
        if e["kind"] != "frame_update"
    )


NAMES = [*SHAPES, *GENERATED]


def outcomes() -> list:
    """Kept, at the default threshold and written out, every kernel under every policy."""
    return [[events(n, p, t) for t in THRESHOLDS] for n in NAMES for p in POLICIES]


def walked() -> list:
    """outcomes() in a process whose passes walk every round."""
    path = os.pathsep.join(p for p in sys.path if p)
    run = subprocess.run(
        [sys.executable, __file__],
        env=dict(os.environ, PYTHONPATH=path, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=600,
        cwd=Path(__file__).parent.parent,
    )
    return json.loads(run.stdout)


def test_generated_programs_rebind_lines_in_measured_arms():
    source = "".join(GENERATED.values())
    for text in (f"if {_READ}:", f"if {_FLIP}:", "ls[0] = ", "tp = (", "        else:\n"):
        assert text in source


def test_kept_written_out_and_walked_agree():
    skipped = json.loads(json.dumps(outcomes()))
    names = [(n, p) for n in NAMES for p in POLICIES]
    differ = [
        name
        for name, (kept, default, written) in zip(names, skipped, strict=True)
        if not kept == default == written
    ]
    assert not differ, f"{len(differ)} of {len(names)} differ kept and written out: {differ}"
    for (name, policy), (_, _, written) in zip(names, skipped, strict=True):
        if name in SHAPES:
            refusal = SHAPES[name][1]
            if refusal is None:
                assert not isinstance(written, str), (name, policy, written)
            else:
                assert isinstance(written, str) and refusal in written, (name, policy, written)
    # The generated programs compile and refuse both.
    refused = {
        name for (name, _), (_, _, w) in zip(names, skipped, strict=True) if isinstance(w, str)
    }
    assert refused & set(GENERATED) and set(GENERATED) - refused
    walk = walked()
    differ = [name for name, one, other in zip(names, skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(names)} differ skipped and walked: {differ}"


if __name__ == "__main__":
    print(json.dumps(outcomes()))
