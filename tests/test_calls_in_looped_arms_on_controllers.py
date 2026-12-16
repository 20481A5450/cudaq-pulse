# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Calls in nested loops in an arm of a branch, on two controllers: a
loaded function reads out qudit 3, and in one arm of its outcome loops over
@mix (a drive on qudit 0's line, then one on qudit 1's a few cycles into
it) and @rz (a change of qudit 2's tone alone), carrying qudit 2's lines
through the loops; then reads out qudit 2.

The outcome reaches the controller of the reader at once and the other
controller 2 cycles later. A call whose first drive is on the reader's
controller may start there before the outcome reaches the other one, so
long as its drive on the other controller starts after it, and @rz changes
qudit 2's tone on its own controller only once the outcome is there.
Under alap the readout of qudit 2, the last operation on its lines, ends
where the program ends, on every layout, as it does with no control system.
"""

from __future__ import annotations

import random
import re

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.quantum_systems import PhysicalQudit

D, T, R, M = "!pulse.drive_line", "!pulse.tone", "!pulse.readout_line", "!pulse.measurement"
TIMED = "pulse.schedule_state = #pulse.schedule_state<timed>"
LINES = f"{D}, {T}, {D}, {T}, {D}, {T}"
# The readout of qudit 3 ends at 64; its outcome is usable on its own
# controller then, and on the other 2 cycles later.
OUTCOME = 64
LATER = 2


def _at(start: int, cycles: int) -> str:
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


def functions(first: int, offset: int, second: int) -> str:
    mix = (
        f"  func.func private @mix(%a: {D}, %at: {T}, %b: {D}, %bt: {T})"
        f" -> ({D}, {T}, {D}, {T}) attributes"
        f" {{pulse.length_cycles = {max(first, offset + second)} : i64, {TIMED}}} {{\n"
        f"    %n1 = arith.constant {first} : i64\n    %n2 = arith.constant {second} : i64\n"
        "    %amp = arith.constant 0.1 : f64\n    %z = arith.constant 0.0 : f64\n"
        "    %w1 = pulse.square %n1, %amp, %z : i64, f64, f64 -> !pulse.waveform\n"
        "    %w2 = pulse.square %n2, %amp, %z : i64, f64, f64 -> !pulse.waveform\n"
        f"    %a1, %at1 = pulse.drive %a, %w1, %at {_at(0, first)}"
        f" : {D}, !pulse.waveform, {T} -> {D}, {T}\n"
        f"    %b1, %bt1 = pulse.drive %b, %w2, %bt {_at(offset, second)}"
        f" : {D}, !pulse.waveform, {T} -> {D}, {T}\n"
        f"    return %a1, %at1, %b1, %bt1 : {D}, {T}, {D}, {T}\n  }}\n"
    )
    rz = (
        f"  func.func private @rz(%d: {D}, %t: {T}) -> ({D}, {T})"
        f" attributes {{pulse.length_cycles = 0 : i64, {TIMED}}} {{\n"
        "    %p = arith.constant -3.0855 : f64\n"
        f"    %t1 = pulse.shift_phase %t, %p {_at(0, 0)} : {T}, f64 -> {T}\n"
        f"    return %d, %t1 : {D}, {T}\n  }}\n"
    )
    mz = (
        f"  func.func private @mz(%d: {D}, %t: {T}, %r: {R}, %rt: {T})"
        f" -> ({D}, {T}, {R}, {T}, {M}) attributes {{pulse.length_cycles = 64 : i64, {TIMED}}} {{\n"
        "    %n = arith.constant 64 : i64\n    %amp = arith.constant 0.05 : f64\n"
        "    %z = arith.constant 0.0 : f64\n"
        f"    %s:2 = pulse.sync %d, %r : {D}, {R} -> {D}, {R}\n"
        "    %w = pulse.square %n, %amp, %z : i64, f64, f64 -> !pulse.waveform\n"
        f"    %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq {_at(0, 64)}"
        f" : {R}, !pulse.waveform, {T} -> {R}, {T}, {M}\n"
        f"    %e:2 = pulse.sync %s#0, %r1 : {D}, {R} -> {D}, {R}\n"
        f"    return %e#0, %t, %e#1, %rt1, %m : {D}, {T}, {R}, {T}, {M}\n  }}\n"
    )
    return mix + rz + mz


def shot(
    trips: tuple[int, ...],
    first: int = 20,
    offset: int = 20,
    second: int = 28,
    rz: bool = True,
    arm: str = "else",
) -> str:
    """mz on qudit 3; in the *arm* of its outcome, loops of *trips* rounds
    around @mix on qudits 0 and 1 and (with *rz*) @rz on qudit 2, qudit 2's
    lines carried through them; then mz on qudit 2."""
    body = [
        f"    %a0, %at0 = pulse.get_drive_line %qa : (!pulse.qudit) -> ({D}, {T})",
        f"    %b0, %bt0 = pulse.get_drive_line %qb : (!pulse.qudit) -> ({D}, {T})",
        f"    %c0, %ct0 = pulse.get_drive_line %qc : (!pulse.qudit) -> ({D}, {T})",
        f"    %cr, %crt = pulse.get_readout_line %qc : (!pulse.qudit) -> ({R}, {T})",
        f"    %rd, %rdt = pulse.get_drive_line %qr : (!pulse.qudit) -> ({D}, {T})",
        f"    %rr, %rrt = pulse.get_readout_line %qr : (!pulse.qudit) -> ({R}, {T})",
        "    %i0 = arith.constant 0 : index",
        "    %i1 = arith.constant 1 : index",
        f"    %x1, %x2, %x3, %x4, %m = pulse.call @mz(%rd, %rdt, %rr, %rrt)"
        f" : ({D}, {T}, {R}, {T}) -> ({D}, {T}, {R}, {T}, {M})",
        f"    %bit = pulse.is_set %m : {M} -> i1",
    ]
    given = ["%a0", "%at0", "%b0", "%bt0", "%c0", "%ct0"]
    work = [f"      %n{depth} = arith.constant {n} : index" for depth, n in enumerate(trips)]
    names = given
    for depth in range(len(trips)):
        carried = [f"%l{depth}_{k}" for k in range(6)]
        pairs = ", ".join(f"{a} = {v}" for a, v in zip(carried, names, strict=True))
        work.append(
            f"      %f{depth}:6 = scf.for %k{depth} = %i0 to %n{depth} step %i1"
            f" iter_args({pairs}) -> ({LINES}) {{"
        )
        names = carried
    work.append(
        f"      %g:4 = pulse.call @mix({', '.join(names[:4])})"
        f" : ({D}, {T}, {D}, {T}) -> ({D}, {T}, {D}, {T})"
    )
    out = ["%g#0", "%g#1", "%g#2", "%g#3", names[4], names[5]]
    if rz:
        work.append(
            f"      %h:2 = pulse.call @rz({names[4]}, {names[5]}) : ({D}, {T}) -> ({D}, {T})"
        )
        out[4:] = ["%h#0", "%h#1"]
    for depth in reversed(range(len(trips))):
        work.append(f"      scf.yield {', '.join(out)} : {LINES}\n      }}")
        out = [f"%f{depth}#{k}" for k in range(6)]
    work.append(f"      scf.yield {', '.join(out)} : {LINES}")
    idle = [f"      scf.yield {', '.join(given)} : {LINES}"]
    then, other = (idle, work) if arm == "else" else (work, idle)
    body += [f"    %o:6 = scf.if %bit -> ({LINES}) {{", *then, "    } else {", *other, "    }"]
    body.append(
        f"    %y1, %y2, %y3, %y4, %m2 = pulse.call @mz(%o#4, %o#5, %cr, %crt)"
        f" : ({D}, {T}, {R}, {T}) -> ({D}, {T}, {R}, {T}, {M})"
    )
    return (
        "module {\n"
        + functions(first, offset, second)
        + "  func.func @shot(%qa: !pulse.qudit, %qb: !pulse.qudit, %qc: !pulse.qudit,"
        " %qr: !pulse.qudit) {\n" + "\n".join(body) + "\n    return\n  }\n}\n"
    )


def load(text: str, layout, policy: str):
    qudits = {
        i: PhysicalQudit(i, 4.6e9 + 7.0e7 * i, 40.0, 20.0, anharmonicity_hz=-2.1e8)
        for i in range(4)
    }
    system = pulse.quantum_system(name="four", qudits=qudits, clock_ghz=2.0)
    more = {}
    if layout is not None:
        more["control_system"] = pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=g, readout_lines=g) for g in layout]
        )
    return pulse.load(text, entry="shot", qudits=system.qudits[:4], schedule=policy, **more)


def readout_of_2(program) -> tuple[int, int]:
    """Where the readout of qudit 2 starts, and where the program ends."""
    events = list(program.schedule)
    (read,) = [e for e in events if e.kind == "readout" and e.qudit == 2]
    return read.start_cycles, max(e.start_cycles + e.duration_cycles for e in events)


def tone_changes(program) -> list[int]:
    """The first start of each change of qudit 2's tone (the only changes)."""
    return [
        int(m.group(1))
        for m in re.finditer(r"pulse\.shift_phase [^\n]*start_cycles = (\d+)", program.mlir())
    ]


# The reader and @mix's first qudit on one controller; @mix's second qudit
# and qudit 2 on the other (the layout the case was found on).
FOUND = [[0, 3], [1, 2]]


@pytest.mark.parametrize("trips", [(2, 4), (8,)], ids=["two loops", "one loop"])
def test_a_tone_changed_by_calls_in_looped_arms_waits_for_the_outcome(trips):
    text = shot(trips)
    for policy in ("asap", "alap"):
        program = load(text, FOUND, policy)
        changes = tone_changes(program)
        assert changes and min(changes) >= OUTCOME + LATER, changes
        # @mix's drive on qudit 0 starts at the outcome, on qudit 1 after it.
        drives = sorted((e.start_cycles, e.qudit) for e in program.schedule if e.kind == "drive")
        assert drives[:2] == [(OUTCOME, 0), (OUTCOME + 20, 1)]
    # Under alap the readout of qudit 2 ends with the program, as with no
    # control system (it started where the outcome reached its controller,
    # the schedule of asap, before).
    for layout in (FOUND, None):
        start, end = readout_of_2(load(text, layout, "alap"))
        assert start + 64 == end


def _cases(count: int, seed: int):
    rng = random.Random(seed)
    for _ in range(count):
        trips = tuple(rng.choice([1, 2, 3, 4]) for _ in range(rng.choice([1, 2, 2, 3])))
        side = [rng.randrange(2) for _ in range(4)]
        layout = [g for g in ([q for q in range(4) if side[q] == c] for c in (0, 1)) if g]
        yield (
            trips,
            rng.choice([8, 20, 32]),
            rng.choice([0, 4, 20, 40]),
            rng.choice([8, 28]),
            rng.random() < 0.7,
            rng.choice(["else", "then"]),
            layout,
        )


@pytest.mark.parametrize("case", list(_cases(100, 2026_12_11)), ids=str)
def test_calls_in_looped_arms_keep_alap_and_their_tones_waiting(case):
    trips, first, offset, second, rz, arm, layout = case
    text = shot(trips, first, offset, second, rz, arm)
    program = load(text, layout, "alap")
    start, end = readout_of_2(program)
    assert start + 64 == end
    # Qudit 2's tone changes once the outcome reaches its controller.
    on_reader = len(layout) == 1 or any({2, 3} <= set(g) for g in layout)
    arrives = OUTCOME + (0 if on_reader else LATER)
    assert all(at >= arrives for at in tone_changes(program))
