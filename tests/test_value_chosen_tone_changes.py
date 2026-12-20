# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A tone change whose value is an answer, or which an outcome chooses, is
made once that value is in, and holds its line there.

A change is made where the program reaches it on its tone's line. One whose
value a classical call answers, or that stands in an arm of a branch on an
outcome, cannot be made before the answer or the outcome is in: it is made
then, and what follows it on the line follows it, as written. So a wait
written after a retune by an answer is a settling time that starts once the
retune is made, and a kept loop places each round's change where the loop
written out places it, under every policy.
"""

from __future__ import annotations

import warnings

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.classical import Link
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    shift_frequency,
    square,
    sync,
    wait,
)

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
QS = pulse.quantum_system("transmon_surface17")
Q, OTHER = QS.qudit("X1"), QS.qudit("D1")
SETTLE = 200


@pulse.classical(max_latency_ns=100, link="estimator")
def detuning(outcome: pulse.Bits) -> float:
    return 1.0e5 if outcome[0] else -1.0e5


@pulse.classical(max_latency_ns=250, link="estimator")
def far_detuning(outcome: pulse.Bits) -> float:
    return 1.0e5 if outcome[0] else -1.0e5


@pulse.classical(max_latency_ns=250, link="estimator")
def decide(outcome: pulse.Bits) -> bool:
    return bool(outcome[0])


def retune_then_settle(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(32, 0.1))
    outcome = readout(r, square(40, 0.05))
    shift_frequency(d.tone, detuning.submit([outcome]).result())
    wait(d, SETTLE)
    drive(d, square(32, 0.1))


@pulse.kernel
def one_round(q):
    retune_then_settle(q)


@pulse.kernel
def four_rounds(q):
    for _ in range(4):
        retune_then_settle(q)


@pulse.kernel(unroll_threshold=5)
def four_rounds_written_out(q):
    for _ in range(4):
        retune_then_settle(q)


def every_round(q, other):
    d, r, o = get_drive_line(q), get_readout_line(q), get_drive_line(other)
    outcome = readout(r, square(200, 0.05))
    shift = far_detuning.submit([outcome])
    go = decide.submit([outcome])
    wait(o, 10)
    shift_frequency(o.tone, shift.result())
    if go.result():
        drive(o, square(48, 0.1))
    sync(d, r)
    drive(d, square(40, 0.1))
    sync(d, r)


ROUNDS = 40


@pulse.kernel
def kept(q, other):
    for _ in range(ROUNDS):
        every_round(q, other)


@pulse.kernel(unroll_threshold=ROUNDS + 1)
def written_out(q, other):
    for _ in range(ROUNDS):
        every_round(q, other)


@pulse.kernel
def outcome_chosen(q):
    d, r = get_drive_line(q), get_readout_line(q)
    drive(d, square(32, 0.1))
    if readout(r, square(40, 0.05)):
        shift_frequency(d.tone, 1.0e5)
    wait(d, SETTLE)
    drive(d, square(32, 0.1))


def _lower(kernel, arguments, control_system, policy):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return pulse.compile(
            kernel, quantum_system=QS, control_system=control_system, schedule=policy
        ).lower(*arguments)


def _timeline(scheduled):
    """(kind, line, start, end) of each event, and (line, start) of each tone
    change, both in order of time."""
    events, changes = [], []
    for event in scheduled.export_to_controller()["events"]:
        events.append((event["kind"], event["line"], event["start_cycles"], event["end_cycles"]))
        updates = [event] if event["kind"] == "frame_update" else event.get("frame_updates") or []
        changes += [(event["line"], update["start_cycles"]) for update in updates]
    return sorted(events, key=lambda e: (e[2], e)), sorted(changes, key=lambda c: (c[1], c))


def _settle_rows(scheduled):
    """For each answer in turn: when it is in, when the drive line's retune is
    made, and the drive line's wait after it."""
    events, changes = _timeline(scheduled)
    answers = [start for kind, _, start, _ in events if kind == "answer"]
    waits = [(start, end) for kind, line, start, end in events if kind == "wait" and line == 0]
    retunes = [start for line, start in changes if line == 0]
    return list(zip(answers, retunes, waits, strict=True))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_retune_by_an_answer_is_made_once_the_answer_is_in_and_the_settling_wait_follows(policy):
    """One round: the answer is in at 248 (the readout ends at 40, the request
    takes 8 cycles and is answered within 200). On main the retune was placed
    at 32, before the answer, and the wait at 32 too, so the drive after it
    played as the answer came in, with no settling time."""
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    scheduled = _lower(one_round, (Q,), cs, policy)
    [(answer, retune, (start, end))] = _settle_rows(scheduled)
    assert answer == 248
    assert retune == answer
    assert (start, end) == (retune, retune + SETTLE)
    drives = [s for kind, line, s, _ in _timeline(scheduled)[0] if kind == "drive" and line == 0]
    assert drives[-1] == end


@pytest.mark.parametrize("policy", POLICIES)
def test_kept_rounds_that_retune_by_an_answer_are_the_rounds_written_out(policy):
    cs = pulse.ControlSystem(links={"estimator": Link(fixed_ns=4)})
    rolled = _lower(four_rounds, (Q,), cs, policy)
    flat = _lower(four_rounds_written_out, (Q,), cs, policy)
    assert rolled.mlir().count("scf.for") == 1
    assert flat.mlir().count("scf.for") == 0
    assert _timeline(rolled) == _timeline(flat)
    rows = _settle_rows(rolled)
    assert len(rows) == 4
    for answer, retune, (start, end) in rows:
        assert retune >= answer
        assert (start, end) == (retune, retune + SETTLE)


@pytest.mark.parametrize("feedback", [0, 16])
@pytest.mark.parametrize("slots", [1, 4])
@pytest.mark.parametrize("policy", POLICIES)
def test_a_shift_by_an_answer_in_every_round_is_placed_alike_kept_and_written_out(
    policy, slots, feedback
):
    """On main, 39 of the 40 shifts of the kept loop (asap, one slot) were
    placed elsewhere than written out, and each, either way, before its
    answer was in."""
    cs = pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=feedback)],
        links={"estimator": Link(fixed_ns=4, bytes_per_ns=1, slots=slots)},
    )
    rolled = _lower(kept, (Q, OTHER), cs, policy)
    flat = _lower(written_out, (Q, OTHER), cs, policy)
    assert _timeline(rolled) == _timeline(flat)
    answers = sorted(
        event["start_cycles"]
        for event in flat.export_to_controller()["events"]
        if event["kind"] == "answer" and event["function"].startswith("far_detuning")
    )
    retunes = [start for _, start in _timeline(flat)[1]]
    assert len(retunes) == len(answers) == ROUNDS
    assert all(retune >= answer for retune, answer in zip(retunes, answers, strict=True))


def test_a_retune_an_outcome_chooses_holds_its_line_until_the_outcome_is_in():
    """The readout ends at 40 and its outcome is usable 100 cycles later: the
    retune in the arm is made at 140 and the settling wait runs from there
    (on main it ran from 32 and the drive played at 232)."""
    cs = pulse.ControlSystem(controllers=[pulse.Controller(feedback_latency_cycles=100)])
    events, changes = _timeline(_lower(outcome_chosen, (Q,), cs, "asap"))
    assert changes == [(0, 140)]
    assert ("wait", 0, 140, 340) in events
    assert [s for kind, line, s, _ in events if kind == "drive" and line == 0] == [0, 340]
