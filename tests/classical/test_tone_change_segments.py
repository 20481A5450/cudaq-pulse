# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A change of a tone's phase or frequency written after a point where the
program's timing can move (an answer waited for as long as it takes, a wait
whose length is an answer) is made no earlier than the segment that point
opens starts, with the loop around it kept or written out.
"""

from __future__ import annotations

import math
import random
import re
from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link

from tests._handles import Q

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
FORMS = pytest.mark.parametrize("threshold", [0, 1000], ids=["kept", "written out"])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def decide(bits: pulse.Bits) -> bool:
    return bool(bits[0])


@pulse.classical(link="fb", max_latency_ns=200)
def gap(bits: pulse.Bits) -> float:
    return 40.0 if bits[0] else 80.0


def _lowered(body, threshold, *values):
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    return pulse.compile(kernel, control_system=ONE).lower(Q[0], Q[1], *values)


def _changes(lowered) -> list[int]:
    """The cycle of each tone change of the module, in program order."""
    found = []
    for line in lowered.mlir().splitlines():
        if re.search(r"pulse\.(shift|set)_(phase|frequency) ", line):
            found.append(int(re.search(r"start_cycles = (\d+)", line)[1]))
    return found


def _listed(lowered) -> list[tuple[int, int]]:
    """(cycle, segment) of each tone change the flat export lists as an
    event of its own; the export that keeps loops rolled, written out, must
    equal the flat one."""
    flat = lowered.export_to_controller(version=1)
    assert controller.unroll(lowered.export_to_controller(version=2)) == flat
    return [
        (e["start_cycles"], e.get("segment", 0))
        for e in flat["events"]
        if e["kind"] == "frame_update"
    ]


def _starts(lowered) -> list[int]:
    return [segment.start_cycles for segment in lowered.segments()]


# ── After an answer waited for ──────────────────────────────────────────────


def change_after_the_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_phase(db.tone, 0.5)


@pytest.mark.level0
@FORMS
def test_a_change_after_an_answer_waited_for_is_at_its_segments_start(threshold):
    lowered = _lowered(change_after_the_answer, threshold)
    starts = _starts(lowered)
    # The line of the tone is free where the readout ends, at cycle 400; the
    # answer is in at the start of the segment it opens.
    assert starts[1] > 400
    assert _changes(lowered) == [starts[1]]
    assert _listed(lowered) == [(starts[1], 1)]


def frequency_after_the_answer(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_frequency(db.tone, 1e6)
    wait(db, 100)
    drive(db, square(40, 0.2))


@FORMS
def test_the_phase_at_a_drive_counts_from_the_segments_start(threshold):
    lowered = _lowered(frequency_after_the_answer, threshold)
    start = _starts(lowered)[1]
    assert _changes(lowered) == [start]
    flat = lowered.export_to_controller(version=1)
    (played,) = [e for e in flat["events"] if e["kind"] == "drive" and e["line"] == 1]
    # 100 cycles after the segment starts, however long the answer takes:
    # 50 ns at 1 MHz off the tone's own frequency.
    assert played["start_cycles"] == start + 100
    assert played["phase_rad"] == pytest.approx(2 * math.pi * 1e6 * 50e-9)


def change_before_the_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_frequency(db.tone, 1e6)
    m = readout(rb, square(400, 0.05))
    waited.submit([m]).result()
    sync(db, rb)
    drive(db, square(40, 0.2))


@FORMS
def test_a_change_before_the_answer_stays_where_it_is_made(threshold):
    lowered = _lowered(change_before_the_answer, threshold)
    start = _starts(lowered)[1]
    assert _changes(lowered) == [0]
    flat = lowered.export_to_controller(version=1)
    (played,) = [e for e in flat["events"] if e["kind"] == "drive"]
    # The tone runs at its new frequency through the wait for the answer.
    assert played["start_cycles"] == start
    assert played["phase_rad"] == pytest.approx(2 * math.pi * 1e6 * start / 2e9)


# ── In the rounds of a loop ─────────────────────────────────────────────────


def change_in_rounds_of_answers(a, b, rounds: int):
    da = get_drive_line(a)
    db = get_drive_line(b)
    ra = get_readout_line(a)
    rb = get_readout_line(b)
    for _ in range(rounds):
        sync(db, rb, ra)
        shift_phase(db.tone, 0.5)
        m = readout(rb, square(400, 0.05))
        f = waited.submit([m]).result()
        if f:
            drive(da, square(40, 0.2))


@FORMS
def test_a_change_in_each_round_of_answers_is_at_the_start_of_its_rounds_segment(threshold):
    lowered = _lowered(change_in_rounds_of_answers, threshold, 5)
    starts = _starts(lowered)
    assert len(starts) == 6
    # Round k's change follows round k - 1's answer: the same five cycles
    # with the loop kept and written out, the last round's too.
    assert _listed(lowered) == [(starts[k], k) for k in range(5)]


def test_the_rounds_changes_are_the_same_kept_and_written_out():
    kept = _lowered(change_in_rounds_of_answers, 0, 5)
    written_out = _lowered(change_in_rounds_of_answers, 1000, 5)
    assert _listed(kept) == _listed(written_out)
    assert len(_changes(kept)) < len(_changes(written_out)) == 5


# ── After a wait whose length is an answer ──────────────────────────────────


def change_after_an_answer_wait(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    t = gap.submit([m]).result()
    wait(da, t * pulse.ns, bounds=(20 * pulse.ns, 100 * pulse.ns))
    shift_phase(da.tone, 0.5)
    shift_phase(db.tone, 0.5)


@FORMS
def test_a_change_after_a_wait_whose_length_is_an_answer_follows_its_lowest_length(threshold):
    lowered = _lowered(change_after_an_answer_wait, threshold)
    starts = _starts(lowered)
    assert starts[1] > 400
    # The wait's own line follows it; a line the wait does not hold is in
    # no segment of it, and its tone changes where it is free.
    assert _changes(lowered) == [starts[1], 0]
    assert _listed(lowered) == [(starts[1], 1), (0, 0)]


# ── Where nothing moves the timing, nothing changes ─────────────────────────


def change_after_an_answer_taken_by_its_budget(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = decide.submit([m]).result()
    sync(db, rb)
    if f:
        drive(da, square(40, 0.2))
    shift_phase(db.tone, 0.5)


@FORMS
def test_a_change_after_an_answer_taken_by_its_budget_is_where_its_line_is_free(threshold):
    lowered = _lowered(change_after_an_answer_taken_by_its_budget, threshold)
    assert _starts(lowered) == [0]
    assert _changes(lowered) == [400]


# ── A change one arm of a later branch takes ────────────────────────────────


def _events(lowered, kind):
    flat = lowered.export_to_controller(version=1)
    assert controller.unroll(lowered.export_to_controller(version=2)) == flat
    return [e for e in flat["events"] if e["kind"] == kind]


def _updates(lowered) -> list[tuple[int, int, bool]]:
    """(cycle, segment, under a condition) of each tone update, sorted."""
    return sorted(
        (e["start_cycles"], e.get("segment", 0), bool(e.get("conditions")))
        for e in _events(lowered, "frame_update")
    )


def change_before_the_answer_taken_by_one_arm(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_frequency(db.tone, 1e6)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))


@pytest.mark.level0
@FORMS
def test_a_change_one_arm_takes_in_a_later_segment_is_one_update_where_it_is_made(threshold):
    lowered = _lowered(change_before_the_answer_taken_by_one_arm, threshold)
    start = _starts(lowered)[1]
    # Made at cycle 0, in the first segment, whichever arm runs after the
    # answer: one update there, under no condition.
    (update,) = _events(lowered, "frame_update")
    assert (update["start_cycles"], update.get("segment", 0)) == (0, 0)
    assert not update.get("conditions")
    # The arm that plays takes it as before: retuned since cycle 0.
    (played,) = _events(lowered, "drive")
    assert played["start_cycles"] == start and played["conditions"]
    assert played["phase_rad"] == pytest.approx(2 * math.pi * 1e6 * start / 2e9)


def change_before_the_answer_taken_by_both_arms(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))
    else:
        drive(db, square(20, 0.2))


@FORMS
def test_a_change_both_arms_take_is_no_update(threshold):
    lowered = _lowered(change_before_the_answer_taken_by_both_arms, threshold)
    assert _events(lowered, "frame_update") == []
    assert [e["phase_rad"] for e in _events(lowered, "drive")] == [0.5, 0.5]


def change_before_the_answer_taken_by_neither_arm(a, b):
    da = get_drive_line(a)
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(da, db, rb)
    if f:
        drive(da, square(40, 0.2))


@FORMS
def test_a_change_no_arm_takes_is_one_update_where_it_is_made(threshold):
    lowered = _lowered(change_before_the_answer_taken_by_neither_arm, threshold)
    assert _listed(lowered) == [(0, 0)]


def change_carried_out_of_a_later_segment(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    waited.submit([m]).result()
    sync(db, rb)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    g = waited.submit([m]).result()
    sync(db, rb)
    if g:
        drive(db, square(40, 0.2))


@FORMS
def test_a_change_made_in_a_later_segment_is_one_update_in_that_segment(threshold):
    lowered = _lowered(change_carried_out_of_a_later_segment, threshold)
    starts = _starts(lowered)
    assert len(starts) == 3
    (update,) = _events(lowered, "frame_update")
    assert (update["start_cycles"], update.get("segment", 0)) == (starts[1], 1)
    assert not update.get("conditions")
    (played,) = _events(lowered, "drive")
    assert played["phase_rad"] == 0.5 and played.get("segment", 0) == 2


def change_and_branch_in_one_segment(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    shift_phase(db.tone, 0.5)
    if f:
        drive(db, square(40, 0.2))


@FORMS
def test_a_change_in_the_segment_of_the_branch_is_listed_with_the_other_arm(threshold):
    lowered = _lowered(change_and_branch_in_one_segment, threshold)
    start = _starts(lowered)[1]
    # No segment starts between the change and the branch: the update is the
    # other arm's, under its condition, as without any answer waited for.
    (update,) = _events(lowered, "frame_update")
    assert (update["start_cycles"], update.get("segment", 0)) == (start, 1)
    assert update["conditions"]


def two_changes_around_the_answer(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_frequency(db.tone, 1e6)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    shift_phase(db.tone, 0.5)
    if f:
        drive(db, square(40, 0.2))


@FORMS
def test_only_the_change_in_another_segment_loses_the_arms_condition(threshold):
    lowered = _lowered(two_changes_around_the_answer, threshold)
    start = _starts(lowered)[1]
    # The first is made before the answer: where it is, always. The second
    # is made in the segment of the branch: the other arm's, as before.
    assert _updates(lowered) == [(0, 0, False), (start, 1, True)]


def change_before_a_measured_branch(a, b):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    shift_phase(db.tone, 0.5)
    m = readout(rb, square(400, 0.05))
    sync(db, rb)
    if m:
        drive(db, square(40, 0.2))


@FORMS
def test_a_change_before_a_branch_on_a_measurement_is_listed_with_the_other_arm(threshold):
    lowered = _lowered(change_before_a_measured_branch, threshold)
    assert _starts(lowered) == [0]
    (update,) = _events(lowered, "frame_update")
    assert update["start_cycles"] == 0 and update["conditions"]


def test_no_tone_update_is_listed_before_its_segment_starts_on_either_controller():
    from tests._handles import ladder_target

    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    qpu = ladder_target(4, control_system=system)
    kernel = pulse.kernel(change_before_the_answer_taken_by_one_arm)
    lowered = pulse.compile(kernel, quantum_system=qpu).lower(qpu.qudits[0], qpu.qudits[2])
    seen = 0
    for part in (0, 1):
        flat = lowered.export_to_controller(version=1, controller=part)
        starts = [segment["start_cycles"] for segment in flat["segments"]]
        for event in flat["events"]:
            if event["kind"] == "frame_update":
                seen += 1
                assert event["start_cycles"] >= starts[event.get("segment", 0)]
                assert not event.get("conditions")
    assert seen == 1


# ── A change a kept loop carries out to an arm in a later segment ───────────


def change_in_rounds_taken_after_the_answer(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))


def change_in_rounds_of_answers_taken_after_them(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)
        m = readout(rb, square(400, 0.05))
        waited.submit([m]).result()
        sync(db, rb)
    m = readout(rb, square(400, 0.05))
    f = waited.submit([m]).result()
    sync(db, rb)
    if f:
        drive(db, square(40, 0.2))


@pytest.mark.parametrize(
    "body", [change_in_rounds_taken_after_the_answer, change_in_rounds_of_answers_taken_after_them]
)
def test_a_kept_loop_lists_the_change_it_carries_out_as_the_loop_written_out_does(body):
    kept, written_out = _lowered(body, 0, 3), _lowered(body, 1000, 3)
    # Each round's drive takes the change of the round before; only the last
    # round's is left for the arm after the answer: one update, of the last
    # round, in the segment it is made in, under no condition.
    (update,) = _updates(written_out)
    assert _updates(kept) == [update]
    cycle, segment, conditional = update
    starts = _starts(kept)
    assert starts[segment] <= cycle and not conditional
    # Made before the round's own answer and the one after the loop.
    assert segment in (len(starts) - 2, len(starts) - 3)
    # The arm's drive has the three changes.
    assert _events(kept, "drive")[-1]["phase_rad"] == pytest.approx(0.75)


# ── Generated kernels ───────────────────────────────────────────────────────


def _generated(seed: int) -> str:
    """The text of a kernel ``k(a, b)`` of tone changes, drives, syncs,
    answers waited for and waits whose length is an answer, in and out of
    loops, drawn from *seed*."""
    rng = random.Random(seed)
    count = [0]

    def unit(depth: int, indent: int) -> list[str]:
        pad = "    " * indent
        k = rng.random()
        line = rng.choice(["da", "db"])
        if k < 0.25:
            change = rng.choice(["shift_phase({}.tone, 0.5)", "shift_frequency({}.tone, 1e6)"])
            return [pad + change.format(line)]
        if k < 0.40:
            return [f"{pad}drive({line}, square({rng.choice([12, 40])}, 0.2))"]
        if k < 0.50:
            return [f"{pad}sync({rng.choice(['da, db', 'db, rb', 'da, db, rb'])})"]
        if k < 0.58:
            count[0] += 1
            return [
                f"{pad}m{count[0]} = readout(rb, square(400, 0.05))",
                f"{pad}t{count[0]} = gap.submit([m{count[0]}]).result()",
                f"{pad}wait({line}, t{count[0]} * pulse.ns, bounds=(40, 200))",
                f"{pad}sync(da, db, rb)",
            ]
        if k < 0.85 or depth:
            count[0] += 1
            out = [
                f"{pad}m{count[0]} = readout(rb, square({rng.choice([100, 400])}, 0.05))",
                f"{pad}f{count[0]} = waited.submit([m{count[0]}]).result()",
            ]
            if rng.random() < 0.7:
                out.append(f"{pad}sync({rng.choice(['db, rb', 'da, db, rb'])})")
            if rng.random() < 0.8:
                out += [f"{pad}if f{count[0]}:", f"{pad}    drive({line}, square(40, 0.2))"]
            return out
        body: list[str] = []
        for _ in range(rng.randint(1, 3)):
            body += unit(depth + 1, indent + 1)
        return [f"{pad}for _ in range({rng.randint(2, 4)}):", *body]

    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
    ]
    for _ in range(rng.randint(3, 6)):
        lines += unit(0, 1)
    return "\n".join(lines) + "\n"


def _two_controllers():
    from tests._handles import ladder_target

    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    return ladder_target(4, control_system=system)


def _early_updates(seed: int) -> tuple[int, list[tuple[Any, ...]]]:
    """How many tone updates the exports of the kernel of *seed* list (on
    one controller in both formats, and each part on two controllers; kept
    and written out), and what is wrong with them: an update listed in a
    segment that starts after its cycle, or the rolled format, written out,
    listing other updates than the flat one."""
    scope = {"pulse": pulse, "waited": waited, "gap": gap}
    exec(compile(_generated(seed), f"<generated {seed}>", "exec"), scope)  # noqa: S102
    two = _two_controllers()
    listed, wrong = 0, []

    def check(flat, where):
        nonlocal listed
        starts = [segment["start_cycles"] for segment in flat["segments"]]
        for event in flat["events"]:
            if event["kind"] == "frame_update":
                listed += 1
                if event["start_cycles"] < starts[event.get("segment", 0)]:
                    wrong.append((*where, event["start_cycles"], event.get("segment", 0)))

    def updates(export):
        # What an update says, without its number among the events; the
        # phase to nine places, as the rolled format's is carried forward
        # round by round and can differ in its last bit.
        said = ("start_cycles", "segment", "conditions", "line", "frequency_hz")
        return [
            [*(event.get(key) for key in said), round(event.get("phase_rad") or 0.0, 9)]
            for event in export["events"]
            if event["kind"] == "frame_update"
        ]

    for threshold in (0, 1000):
        kernel = pulse.kernel(scope["k"], unroll_threshold=threshold)
        try:
            lowered = pulse.compile(kernel, control_system=ONE).lower(Q[0], Q[1])
        except pulse.PulseError:
            continue
        flat = lowered.export_to_controller(version=1)
        check(flat, ("one", threshold))
        rolled = controller.unroll(lowered.export_to_controller(version=2))
        if updates(rolled) != updates(flat):
            wrong.append(("rolled against flat", threshold))
        try:
            lowered = pulse.compile(kernel, quantum_system=two).lower(two.qudits[0], two.qudits[2])
        except pulse.PulseError:
            continue
        for part in (0, 1):
            try:
                check(lowered.export_to_controller(version=1, controller=part), (part, threshold))
            except pulse.PulseError:
                continue
    return listed, wrong


def _carried_out(seed: int) -> str:
    """A kernel whose loop leaves a change of its last round to a drive in
    one arm of a branch on an answer waited for after it, drawn from *seed*:
    with or without an answer waited for in each round."""
    rng = random.Random(seed)
    change = rng.choice(["shift_phase(db.tone, 0.25)", "shift_frequency(db.tone, 1e6)"])
    body = ["drive(db, square(40, 0.2))", change]
    if rng.random() < 0.5:
        body.append("drive(da, square(12, 0.2))")
    inside = rng.random() < 0.5
    if inside:
        body += ["m = readout(rb, square(400, 0.05))", "waited.submit([m]).result()"]
        if rng.random() < 0.6:
            body.append("sync(db, rb)")
    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
        f"    for _ in range({rng.randint(2, 4)}):",
        *(f"        {line}" for line in body),
    ]
    lines += [
        "    m = readout(rb, square(400, 0.05))",
        "    f = waited.submit([m]).result()",
        "    sync(db, rb)",
        "    if f:",
        "        drive(db, square(40, 0.2))",
    ]
    return "\n".join(lines) + "\n"


def test_generated_kept_loops_list_a_carried_change_as_written_out():
    for seed in range(40):
        scope = {"pulse": pulse, "waited": waited}
        exec(compile(_carried_out(seed), f"<carried {seed}>", "exec"), scope)  # noqa: S102
        kept, written_out = _lowered(scope["k"], 0), _lowered(scope["k"], 1000)
        assert _updates(kept) == _updates(written_out), (seed, _carried_out(seed))
        starts = _starts(kept)
        assert all(starts[segment] <= cycle for cycle, segment, _ in _updates(kept)), seed


def test_no_generated_kernel_lists_a_tone_update_before_its_segment_starts():
    listed = 0
    for seed in range(60):
        found, wrong = _early_updates(seed)
        assert not wrong, (seed, wrong, _generated(seed))
        listed += found
    # The kernels do list tone updates: the check is not empty.
    assert listed > 100


@pytest.mark.level2
def test_no_generated_kernel_lists_a_tone_update_before_its_segment_starts_in_six_hundred():
    counts = [_early_updates(seed) for seed in range(60, 600)]
    assert not [(seed, wrong) for seed, (_, wrong) in enumerate(counts, start=60) if wrong]
    assert sum(found for found, _ in counts) > 1000
