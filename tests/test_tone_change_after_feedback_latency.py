# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A phase or frequency change of a tone in an arm of a branch on a
measurement is made once the outcome is usable: the readout's end, then the
controller's feedback latency, where every schedule starts an operation in
that arm. A frequency changed sooner would run at its new frequency before
the controller knows the outcome. A measurement a ``pulse.call`` returns
counts as its readout's."""

from __future__ import annotations

import math
import re

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Controller, ControlSystem
from cudaq_pulse.controller import ReadoutLine
from cudaq_pulse.quantum_systems import PhysicalQudit

from tests.test_calls_kept_records import _latency, a_correction_in_each_round, loaded, write

POLICIES = [pytest.param("asap", marks=pytest.mark.level0), "alap", "rcp", "alap_rcp"]
LATENCY = 400
CLOCK_GHZ = 2.0
DETUNING_HZ = 1.0e6


def _qpu(latency):
    qudits = {
        i: PhysicalQudit(i, 4.5e9 + 1.0e5 * i, 37.7, 9.2, anharmonicity_hz=-215e6) for i in range(2)
    }
    extra = {"feedback_latency_cycles": latency} if latency else {}
    controller = Controller(
        clock_ghz=CLOCK_GHZ,
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=2)],
        max_amplitude=1.0,
        **extra,
    )
    system = ControlSystem(
        controllers=[controller],
        reference_clock_ghz=CLOCK_GHZ,
        max_concurrent_drives=2,
        max_concurrent_readouts=2,
    )
    return pulse.quantum_system(
        name=f"tone_latency_{latency}", qudits=qudits, control_system=system, clock_ghz=CLOCK_GHZ
    )


def _lowered(kernel, latency, policy, **options):
    qpu = _qpu(latency)
    return pulse.compile(kernel, quantum_system=qpu, schedule=policy, **options).lower(
        qpu.qudits[0:2]
    )


def _changes(lowered):
    """(op, start, period) of each phase or frequency change, in order."""
    return [
        (op, int(start), [int(p) for p in period.split(", ")] if period else None)
        for op, period, start in re.findall(
            r"pulse\.((?:shift|set)_(?:phase|frequency)) [^<]*<\{duration_cycles = 0 : i64"
            r"(?:, period_cycles = array<i64: ([0-9, ]+)>)?, start_cycles = (\d+)",
            lowered.mlir(),
        )
    ]


def _starts(lowered, kind):
    return sorted(e.start_cycles for e in lowered.schedule if e.kind == kind)


@pulse.kernel
def retuned_in_the_arm(qs):
    d = get_drive_line(qs[0])
    r = get_readout_line(qs[0])
    if readout(r, square(400, 0.05)):
        shift_frequency(d.tone, 1.0e6)
    drive(d, square(40, 0.3))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_change_in_an_arm_is_made_once_the_outcome_is_usable(policy):
    for latency in (0, LATENCY):
        lowered = _lowered(retuned_in_the_arm, latency, policy)
        assert _starts(lowered, "readout") == [0]
        assert _starts(lowered, "drive") == [400 + latency]
        assert _changes(lowered) == [("shift_frequency", 400 + latency, None)]
        # The drive starts where the tone was retuned: it plays the new
        # frequency with no phase gained at it before the outcome was known.
        drives, _ = lowered._concrete().drive_frames([], 1)
        [(_, _, start, frequency, phase)] = drives
        assert start == 400 + latency
        assert frequency == pytest.approx(4.5e9 + DETUNING_HZ)
        assert math.remainder(phase, 2 * math.pi) == pytest.approx(0.0, abs=1e-12)


@pulse.kernel
def retuned_in_a_nested_arm(qs):
    d = get_drive_line(qs[1])
    r0 = get_readout_line(qs[0])
    r1 = get_readout_line(qs[1])
    if readout(r0, square(400, 0.05)):
        if readout(r1, square(400, 0.05)):
            shift_frequency(d.tone, 1.0e6)
            drive(d, square(40, 0.3))


@pytest.mark.parametrize("policy", POLICIES)
def test_a_tone_change_in_a_nested_arm_waits_for_the_inner_outcome(policy):
    # The inner readout starts once the outer outcome is usable, 400 + 400,
    # and the change once the inner one is, 1200 + 400.
    lowered = _lowered(retuned_in_a_nested_arm, LATENCY, policy)
    assert _starts(lowered, "readout") == [0, 800]
    assert _starts(lowered, "drive") == [1600]
    assert _changes(lowered) == [("shift_frequency", 1600, None)]


@pulse.kernel
def retuned_in_each_round(qs):
    d = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    for _ in range(3):
        if readout(r, square(400, 0.05)):
            shift_frequency(d.tone, 1.0e6)


def _conditional_updates(lowered):
    """The readout windows, and the start of each update on a condition,
    from the flat export."""
    events = lowered.export_to_controller()["events"]
    readouts = [
        (e["start_cycles"], e["start_cycles"] + e["duration_cycles"])
        for e in events
        if e["kind"] == "readout"
    ]
    updates = sorted(
        e["start_cycles"] for e in events if e["kind"] == "frame_update" and e["conditions"]
    )
    return readouts, updates


@pytest.mark.parametrize("policy", POLICIES)
def test_a_kept_loop_makes_each_rounds_tone_change_once_its_outcome_is_usable(policy):
    rolled = _lowered(retuned_in_each_round, LATENCY, policy, unroll_threshold=0)
    assert "scf.for" in rolled.mlir()
    [(op, start, [period])] = _changes(rolled)
    readouts, updates = _conditional_updates(rolled)
    assert len(readouts) == 3
    assert op == "shift_frequency"
    assert (start, period) == (readouts[0][1] + LATENCY, readouts[1][0] - readouts[0][0])
    assert updates == [end + LATENCY for _, end in readouts]
    written_out = _lowered(retuned_in_each_round, LATENCY, policy, unroll_threshold=10**6)
    assert "scf.for" not in written_out.mlir()
    assert _conditional_updates(written_out) == (readouts, updates)


def a_correction_after_a_readout_call(shot):
    """A readout of the second qudit, then a branch on its measurement: a
    change of the first qudit's tone and a gate on it."""
    m = shot.read(1)

    def arm(a):
        a.shift_phase(0, 0.25)
        a.x(0)

    shot.if_set(m, 0, arm)


# _latency's controller: 37 cycles of feedback latency.
CALL_LATENCY = 37


@pytest.mark.parametrize("policy", POLICIES)
@pytest.mark.parametrize(
    "build", [a_correction_after_a_readout_call, a_correction_in_each_round], ids=["once", "rounds"]
)
def test_a_tone_change_in_a_branch_on_a_measurement_a_call_returns_waits_for_the_latency(
    build, policy
):
    # A call that returns its readout's measurement is a readout: the change
    # in a branch on it is made once the outcome is usable, as with the
    # readout written in place, in each round of a kept loop as well.
    system = pulse.quantum_system("transmon_surface17")
    machine = _latency(system)
    kept, in_place = write(build, 2)
    assert "pulse.call @read(" in kept
    placed = []
    for text in (kept, in_place):
        program = loaded(text, system, policy, 2, control_system=machine)
        ends = sorted(
            e.start_cycles + e.duration_cycles for e in program.schedule if e.kind == "readout"
        )
        [(op, start, period)] = _changes(program)
        assert op == "shift_phase"
        assert start == ends[0] + CALL_LATENCY
        assert period == ([ends[1] - ends[0]] if len(ends) > 1 else None)
        placed.append((start, period))
    assert placed[0] == placed[1]


@pulse.kernel
def retuned_where_the_outcome_is(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    drive(d0, square(40, 0.5))
    drive(d1, square(40, 0.5))
    sync(d0, r)
    if readout(r, square(400, 0.05)):
        shift_frequency(d1.tone, 1.0e6)
    drive(d1, square(40, 0.5))


@pulse.kernel
def retuned_after_a_wait(qs):
    d0 = get_drive_line(qs[0])
    d1 = get_drive_line(qs[1])
    r = get_readout_line(qs[0])
    drive(d0, square(40, 0.5))
    drive(d1, square(40, 0.5))
    sync(d0, r)
    readout(r, square(400, 0.05))
    sync(d1, r)
    wait(d1, 400)
    shift_frequency(d1.tone, 1.0e6)
    drive(d1, square(40, 0.5))


def test_the_simulation_retunes_the_tone_only_once_the_outcome_is_usable():
    # Where the readout gives 1, the branch retunes q1's tone; the program
    # that retunes it unconditionally after a wait of the latency is the
    # same there, cycle for cycle and state for state.
    branched = _lowered(retuned_where_the_outcome_is, LATENCY, "asap")
    waited = _lowered(retuned_after_a_wait, LATENCY, "asap")
    assert _changes(branched) == _changes(waited) == [("shift_frequency", 840, None)]
    assert [(e.kind, e.start_cycles) for e in branched.schedule if e.kind != "wait"] == [
        (e.kind, e.start_cycles) for e in waited.schedule if e.kind != "wait"
    ]
    results = [
        pulse.simulate(lowered, levels=2, dt_ns=0.5, seed=7).postselect(lambda b: b.levels[0] == 1)
        for lowered in (branched, waited)
    ]
    assert results[0].acceptance == pytest.approx(results[1].acceptance, abs=1e-12)
    assert results[0].acceptance > 0.05
    np.testing.assert_allclose(
        results[0].density_matrix, results[1].density_matrix, rtol=0, atol=1e-12
    )
