# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kept loop whose lines fall into groups that repeat at different periods
(nothing in the body orders one group against another) is walked one group
at a time: format /2 writes one loop per group, each with its own period,
and format /1 lists each group's rounds in turn, as it lists two loops one
after the other. A loop of one group, or whose groups share a period, is
walked as before."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.compiler import DEFAULT_PASSES
from cudaq_pulse.controller import unroll

from tests import _seeds
from tests._handles import ladder_target
from tests.test_controller_structured import _unrolled_differences

_TARGET = ladder_target(3, clock_ghz=1.0)
_SYSTEM = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=[0, 1, 2], readout_lines=[0])]
)

# The body of the loop of the self_held kernel and of its variants: line 1
# idles 25 cycles a round while line 0 drives for 30 (base, noset), both 30
# (even), a sync at the end of each round (sync), line 1 not in the loop (one).
_BODIES = {
    "base": [
        "set_frequency(d[0].tone, 5.1e9)",
        "wait(d[1], 5)",
        "drive(d[0], square(30, 0.1))",
        "wait(d[1], 20)",
    ],
    "noset": ["wait(d[1], 5)", "drive(d[0], square(30, 0.1))", "wait(d[1], 20)"],
    "even": [
        "set_frequency(d[0].tone, 5.1e9)",
        "wait(d[1], 5)",
        "drive(d[0], square(30, 0.1))",
        "wait(d[1], 25)",
    ],
    "sync": [
        "set_frequency(d[0].tone, 5.1e9)",
        "wait(d[1], 5)",
        "drive(d[0], square(30, 0.1))",
        "wait(d[1], 20)",
        "sync(*d)",
    ],
    "one": ["set_frequency(d[0].tone, 5.1e9)", "drive(d[0], square(30, 0.1))"],
}
# The periods of the loops format /2 writes for each body, a group first
# where its first op is.
_PERIODS = {"base": [30, 25], "noset": [25, 30], "even": [30], "sync": [30], "one": [30]}


def _source(body, rounds, lines=2, before=("shift_frequency(d[0].tone, 1e5)",), readout=False):
    text = [
        "def k(qs):",
        f"    d = [get_drive_line(qs[i]) for i in range({lines})]",
        *(["    r = get_readout_line(qs[0])"] if readout else []),
        *(f"    {line}" for line in before),
        f"    for _ in range({rounds}):",
        *(f"        {line}" for line in body),
        f"    sync(*d{', r' if readout else ''})",
        "    drive(d[0], square(4, 0.1))",
    ]
    return "\n".join(text) + "\n"


def _lower(source, policy="asap", unroll_threshold=0, lines=2):
    scope: dict = {}
    exec(source, scope)
    return pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=unroll_threshold),
        control_system=_SYSTEM,
        quantum_system=_TARGET,
        passes=[p for p in DEFAULT_PASSES if p is not pulse.Pass.FUSE_PULSES],
        schedule=policy,
    ).lower(_TARGET.qudits[:lines])


def _loops(events):
    return [e for e in events if e["kind"] == "loop"]


def _events(flat):
    """The /1 events of *flat* in order, each as what it does: kind, line,
    start, length, frequency, phase, waveform (a digest) and the arms of its
    branches; without the numbers that place an event among the other
    lines' (index, iteration, branch number)."""
    out = []
    for e in flat["events"]:
        waveform = e.get("waveform")
        digest = None
        if waveform is not None:
            text = json.dumps(waveform, sort_keys=True).encode()
            digest = hashlib.sha256(text).hexdigest()[:12]
        phase = e.get("phase_rad")
        out.append(
            [
                e["kind"],
                e["line"],
                e["start_cycles"],
                e["duration_cycles"],
                e.get("frequency_hz"),
                None if phase is None else round(phase, 9),
                digest,
                [c["arm"] for c in e.get("conditions", ())],
            ]
        )
    return out


def _per_line(events):
    """*events* (``_events``) by line, in order; syncs left out."""
    lines: dict = {}
    for e in events:
        if e[0] != "sync":
            lines.setdefault(str(e[1]), []).append(e)
    return lines


def _same(a, b):
    """Whether two lists of ``_events`` are the same, phases to rounding."""
    if len(a) != len(b):
        return False
    for p, q in zip(a, b, strict=True):
        if p[:5] != q[:5] or p[6:] != q[6:] or (p[5] is None) != (q[5] is None):
            return False
        if p[5] is not None and abs(math.remainder(p[5] - q[5], 2 * math.pi)) > 1e-6:
            return False
    return True


# The /1 events of each program below as exported before loops were split:
# `python -m tests.test_split_loops` with that build writes them.
_GOLDEN_FILE = Path(__file__).with_name("split_loops_golden.json")


def _golden():
    return json.loads(_GOLDEN_FILE.read_text())


def _as_before(name, flat, split):
    """Whether *flat* is what main exported for program *name*: the same
    events in the same order where no loop is split, and each line's events
    in the same order where one is."""
    before = _golden()[name]
    now = _events(flat)
    if not split:
        return _same(now, before)
    x, y = _per_line(now), _per_line(before)
    return x.keys() == y.keys() and all(_same(x[k], y[k]) for k in x)


def _split(lowered):
    """Whether a loop of *lowered* has ops that move by different periods."""
    periods = {int(p) for p in re.findall(r"period_cycles = array<i64: (\d+)>", lowered.mlir())}
    return len(periods) > 1


@pytest.mark.parametrize("policy", ["asap", "alap"])
@pytest.mark.parametrize("name", list(_BODIES))
def test_a_loop_is_written_as_one_loop_per_group_of_lines_that_repeat_alike(name, policy):
    lowered = _lower(_source(_BODIES[name], 6), policy)
    flat, structured = lowered.export_to_controller(), lowered.export_to_controller(version=2)
    assert [loop["period_cycles"] for loop in _loops(structured["events"])] == _PERIODS[name]
    # /2 unrolls to /1 exactly.
    assert _unrolled_differences(flat, structured) == []
    # Each line does what it did; a loop not split is listed as it was.
    assert _as_before(f"body:{name}:{policy}", flat, _split(lowered))


@pytest.mark.level0
def test_a_split_loop_lists_each_groups_rounds_in_turn():
    flat = _lower(_source(_BODIES["base"], 3)).export_to_controller()
    order = [(e["kind"], e["line"], e["start_cycles"]) for e in flat["events"]]
    assert order == [
        ("drive", 0, 0),
        ("drive", 0, 30),
        ("drive", 0, 60),
        ("wait", 1, 0),
        ("wait", 1, 5),
        ("wait", 1, 25),
        ("wait", 1, 30),
        ("wait", 1, 50),
        ("wait", 1, 55),
        ("sync", None, 90),
        ("drive", 0, 90),
    ]


@pytest.mark.level0
def test_a_split_loop_of_a_hundred_million_rounds_exports_at_once():
    lowered = _lower(_source(_BODIES["base"], 10**8))
    began = time.perf_counter()
    structured = lowered.export_to_controller(version=2)
    took = time.perf_counter() - began
    loops = _loops(structured["events"])
    assert [
        (loop["period_cycles"], loop.get("first_iteration", 0) + loop["trips"]) for loop in loops
    ] == [
        (30, 10**8),
        (25, 10**8),
    ]
    assert len(structured["events"]) < 10
    # Main took 474-609 s, writing 3e8 events.
    assert took < 5.0, took


# Statements on line i of a random body; line 2 has the readout line r.
def _statement(rng, line):
    tone = f"d[{line}].tone"
    return rng.choice(
        [
            f"wait(d[{line}], {rng.randint(1, 40)})",
            f"drive(d[{line}], square({rng.randint(2, 40)}, 0.1))",
            f"drive(d[{line}], gaussian({rng.randint(8, 32)}, 0.1, 4.0))",
            f"shift_phase({tone}, {rng.choice([0.25, 0.3, 1.7])})",
            f"set_phase({tone}, {rng.choice([0.0, 0.4])})",
            f"set_frequency({tone}, {5.0e9 + 1.0e8 * line + rng.choice([0.0, 2.0e5])})",
        ]
    )


def _random_body(rng):
    lines = rng.choice([2, 3])
    readout = rng.random() < 0.3
    body = []
    for _ in range(rng.randint(2, 9)):
        roll = rng.random()
        if roll < 0.08 and lines > 1:
            a, b = rng.sample(range(lines), 2)
            body.append(f"sync(d[{a}], d[{b}])")
        elif roll < 0.15 and readout:
            line = rng.randrange(lines)
            body += [
                "m = readout(r, square(20, 0.05))",
                "if m:",
                f"    drive(d[{line}], square(12, 0.1))",
            ]
        else:
            body.append(_statement(rng, rng.randrange(lines)))
    before = [
        f"shift_frequency(d[{i}].tone, {1e5 * (i + 1)})" for i in range(lines) if rng.random() < 0.6
    ]
    return body, lines, readout, before


def _programs(seed):
    """Three random programs of *seed*: (name, source, policy, lines)."""
    rng = random.Random(seed)
    out = []
    for k in range(3):
        body, lines, readout, before = _random_body(rng)
        rounds = rng.choice([2, 3, 7])
        policy = rng.choice(["asap", "alap"])
        out.append(
            (f"fuzz:{seed}:{k}", _source(body, rounds, lines, before, readout), policy, lines)
        )
    return out


_SPLIT_SEEDS = [*range(24)]


@pytest.mark.parametrize("seed", _SPLIT_SEEDS)
def test_random_loops_unroll_to_format_1_and_keep_each_lines_events(seed):
    golden = _golden()
    for name, source, policy, lines in _programs(seed):
        lowered = _lower(source, policy, lines=lines)
        flat, structured = lowered.export_to_controller(), lowered.export_to_controller(version=2)
        assert _unrolled_differences(flat, structured) == [], source
        split = _split(lowered)
        if not split:
            # One period: /1 lists the loop round by round.
            rounds_seen = [e["iteration"][0] for e in flat["events"] if e["iteration"]]
            assert rounds_seen == sorted(rounds_seen), source
        if name in golden:
            assert _as_before(name, flat, split), source


@pytest.mark.level3
def test_random_loops_unroll_to_format_1_and_keep_each_lines_events_at_every_seed():
    _seeds.every_seed(
        test_random_loops_unroll_to_format_1_and_keep_each_lines_events,
        range(1000),
        keep="_SPLIT_SEEDS",
    )


def test_unroll_reads_sibling_loops_as_it_reads_loops_one_after_the_other():
    structured = _lower(_source(_BODIES["base"], 4)).export_to_controller(version=2)
    flat = unroll(structured)
    assert [e["line"] for e in flat["events"]] == [0] * 4 + [1] * 8 + [None, 0]


@pulse.kernel
def _echo(qudit, window):
    line = get_drive_line(qudit)  # noqa: F821
    lead = (window - 40) // 2
    wait(line, lead)  # noqa: F821
    drive(line, square(40, 0.1))  # noqa: F821
    wait(line, window - 40 - lead)  # noqa: F821


def test_the_readers_of_format_2_take_sibling_loops():
    from cudaq_pulse import controller
    from cudaq_pulse._program_pieces import at_round_starts
    from cudaq_pulse.controller import DriveLine

    lowered = _lower(_source(_BODIES["base"], 6))
    flat = lowered.export_to_controller()
    # Instruction counts: every execution, and the first round's.
    total, held = controller._rolled_counts(controller._rolled_walk(lowered)[1], True)
    assert total == len(flat["events"])
    assert held == sum(not any(e["iteration"]) for e in flat["events"])
    # A shot is cut only where a round of every group starts: line 0's loop
    # runs from cycle 30 (its first round is listed apart) in rounds of 30,
    # line 1's from 0 to 150 in rounds of 25.
    assert at_round_starts(lowered, [0, 30, 50, 60, 150]) == [0, 150]

    # Two lines that are tones of one shared physical line.
    shared = pulse.quantum_system(
        "transmon_surface17",
        layout=[0, 1],
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(drive_lines=[DriveLine([0, 1], max_concurrent_tones=2)])]
        ),
    )
    scope: dict = {}
    exec(_source(_BODIES["noset"], 6, before=()), scope)
    kernel = pulse.kernel(scope["k"], unroll_threshold=0)
    on_shared = pulse.compile(kernel, quantum_system=shared).lower(*shared.qudits[:2])
    structured = on_shared.export_to_controller(version=2)
    assert len(_loops(structured["events"])) == 2
    assert unroll(structured)["events"] == on_shared.export_to_controller()["events"]

    # Idle fills in line 1's rounds, which idle 150 cycles while line 0
    # drives for 100.
    scope = {}
    exec(_source(["drive(d[0], square(100, 0.1))", "wait(d[1], 150)"], 6, before=()), scope)
    compiled = pulse.compile(
        pulse.kernel(scope["k"], unroll_threshold=0), quantum_system=_TARGET, schedule="asap"
    )
    filled = compiled.replace_idle(pulse.IdleReplacement(_echo, threshold=100)).lower(
        *_TARGET.qudits[:2]
    )
    structured = filled.export_to_controller(version=2)
    assert sorted(loop["period_cycles"] for loop in _loops(structured["events"])) == [100, 150]
    assert _unrolled_differences(filled.export_to_controller(), structured) == []


if __name__ == "__main__":
    found = {}
    for body in _BODIES:
        for policy in ("asap", "alap"):
            found[f"body:{body}:{policy}"] = _events(
                _lower(_source(_BODIES[body], 6), policy).export_to_controller()
            )
    for seed in _SPLIT_SEEDS:
        for name, source, policy, lines in _programs(seed):
            found[name] = _events(_lower(source, policy, lines=lines).export_to_controller())
    rows = (f"{json.dumps(name)}: {json.dumps(events)}" for name, events in sorted(found.items()))
    _GOLDEN_FILE.write_text("{\n" + ",\n".join(rows) + "\n}\n")
