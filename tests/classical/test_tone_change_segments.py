# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A change of a tone's phase or frequency written after a point where the
program's timing can move (an answer waited for as long as it takes, a wait
whose length is an answer) is made no earlier than the segment that point
opens starts, with the loop around it kept or written out.
"""

from __future__ import annotations

import math
import re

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
