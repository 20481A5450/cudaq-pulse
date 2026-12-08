# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program too long for its controller's lines, split into programs the
controller runs one after another in one shot (``ScheduledKernel.programs``),
and the windows it is cut into (``pulse-program-window``).

The windows of one schedule, put back at the cycles they were cut at with
the controller's gaps between them, are that schedule: the same drives,
readouts and waits at the same cycles, on the same lines, with the same
waveforms and frequencies, and the same phases once a tone detuned from its
line gains the phase of the gaps. A random oracle checks this over cut
places, loops (nested, and rolled with measured branches) and detuned tones.
Each window, simulated from the whole program's state where it starts,
reaches the whole's state where it ends.
"""

from __future__ import annotations

import math
import random

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import Capability, CompilationError, Controller
from cudaq_pulse._program_pieces import legal_cuts, window
from cudaq_pulse.controller import ControllerLimitError, ReadoutLine, Shot, check
from cudaq_pulse.ops import (
    drive,
    gaussian,
    get_drive_line,
    get_readout_line,
    readout,
    set_phase,
    shift_frequency,
    shift_phase,
    square,
    sync,
    wait,
)

from tests._handles import LADDER, Q
from tests.test_load_program_length import as_written

NO_LOOPS = [c for c in Capability if c is not Capability.LOOP]
THREE = Controller(drive_lines=[0, 1, 2], readout_lines=[0, 1, 2], supports=NO_LOOPS)
END = 1 << 62


@pulse.kernel(unroll_threshold=0)
def rep(a, b, c, rounds: int):
    da, db, dc = get_drive_line(a), get_drive_line(b), get_drive_line(c)
    rb = get_readout_line(b)
    shift_frequency(da.tone, 3.0e6)
    for _ in range(rounds):
        drive(db, square(20, 0.1))
        sync(da, db)
        drive(da, gaussian(40, 0.2, 10.0))
        drive(db, square(40, 0.1))
        shift_phase(dc.tone, 0.3)
        drive(dc, square(24, 0.05))
        sync(db, rb)
        m = readout(rb, square(200, 0.05))
        sync(db, rb)
        if m:
            drive(db, square(40, 0.2))
        sync(da, db, dc, rb)


@pulse.kernel(unroll_threshold=0)
def nested(a, b, c, rounds: int):
    da, dc = get_drive_line(a), get_drive_line(c)
    shift_frequency(dc.tone, -7.0e6)
    drive(da, square(16, 0.1))
    for _ in range(rounds):
        for _ in range(3):
            drive(da, gaussian(32, 0.15, 8.0))
            shift_phase(da.tone, 0.17)
        wait(dc, 12)
        drive(dc, square(28, 0.07))
        sync(da, dc)
    drive(dc, square(20, 0.1))


@pulse.kernel
def straight(a, b, c):
    da, db = get_drive_line(a), get_drive_line(b)
    shift_frequency(db.tone, 11.0e6)
    for k in range(6):
        drive(da, square(20 + 4 * k, 0.1))
        drive(db, gaussian(24, 0.1, 6.0))
        sync(da, db)
        set_phase(db.tone, 0.1 * k)


KERNELS = {"rep": (rep, True), "nested": (nested, True), "straight": (straight, False)}


def rows(program, offset=0, gap_ns=0.0):
    """The drives, readouts and waits of *program*'s export, at *offset*
    cycles later, each phase less the phase *gap_ns* adds to its tone."""
    lines = {line["line"]: line for line in program["lines"]}
    events = program["events"]
    found = []
    for event in events:
        if event["kind"] not in ("drive", "readout", "wait"):
            continue
        line = lines[event["line"]]
        phase = event.get("phase_rad")
        if phase is not None and event.get("frequency_hz") is not None:
            detuning = event["frequency_hz"] - line["native_frequency_hz"]
            phase -= 2 * math.pi * detuning * gap_ns * 1e-9
        branches = tuple(
            sorted(
                (
                    condition["arm"],
                    lines[events[ref]["line"]]["qudit"],
                    events[ref]["start_cycles"] + offset,
                )
                for condition in event.get("conditions", ())
                for ref in condition["readouts"]
            )
        )
        frequency = event.get("frequency_hz")
        found.append(
            (
                event["start_cycles"] + offset,
                (line["role"], line.get("qudit")),
                event["kind"],
                event["duration_cycles"],
                None if frequency is None else round(frequency, 3),
                branches,
                repr(event.get("waveform")),
                phase,
            )
        )
    return sorted(found, key=lambda row: row[:3])


def assert_same(whole, stitched):
    assert len(whole) == len(stitched)
    for a, b in zip(whole, stitched, strict=True):
        assert a[:7] == b[:7]
        assert (a[7] is None) == (b[7] is None), (a, b)
        if a[7] is not None:
            assert abs(math.remainder(a[7] - b[7], 2 * math.pi)) < 1e-7, (a, b)


def gaps_are_seen(whole, first_cut) -> bool:
    """Whether every tone keeps one frequency from before *first_cut*, so
    that the phase a gap adds is its detuning times the gap."""
    first, frequencies = {}, {}
    for event in whole["events"]:
        if event["kind"] in ("drive", "readout") and event.get("frequency_hz") is not None:
            first.setdefault(event["line"], event["start_cycles"])
            frequencies.setdefault(event["line"], set()).add(event["frequency_hz"])
    return all(len(f) == 1 for f in frequencies.values()) and all(
        t < first_cut for t in first.values()
    )


def stitched_trial(rng):
    name = rng.choice(sorted(KERNELS))
    kernel, rounds = KERNELS[name]
    args = (Q[0], Q[1], Q[2]) + ((rng.randint(1, 9),) if rounds else ())
    schedule = rng.choice(["asap", "alap"])
    lowered = pulse.compile(
        kernel, quantum_system=LADDER, control_system=THREE, schedule=schedule
    ).lower(*args)
    whole = lowered.export_to_controller()
    places, _ = legal_cuts(whole["events"], True)
    if not places:
        return
    cuts = sorted(rng.sample(places, rng.randint(1, min(4, len(places)))))
    gap = rng.choice([0.0, 13.5, 333.25, 2000.0])
    # A set_phase after a gap sets the phase whatever the gap added.
    if name == "straight" or not gaps_are_seen(whole, cuts[0]):
        gap = 0.0
    bounds = [0, *cuts, END]
    stitched = []
    for k in range(len(bounds) - 1):
        piece = window(lowered, bounds[k], bounds[k + 1], k * gap)
        stitched += rows(piece.export_to_controller(), bounds[k], k * gap)
        # A window is a program of its own.
        piece.export_to_controller(version=2)
        assert "pulse.schedule_state<timed>" in piece.mlir()
    assert_same(rows(whole), sorted(stitched, key=lambda row: row[:3]))


@pytest.mark.parametrize("seed", range(4))
def test_windows_put_back_with_their_gaps_are_the_whole_schedule(seed):
    rng = random.Random(seed)
    for _ in range(10):
        stitched_trial(rng)


@pytest.mark.level2
@pytest.mark.parametrize("seed", range(4, 12))
def test_windows_put_back_with_their_gaps_are_the_whole_schedule_more_seeds(seed):
    rng = random.Random(seed)
    for _ in range(60):
        stitched_trial(rng)


@pulse.kernel(unroll_threshold=0)
def two(a, b, rounds: int):
    da, db, rb = get_drive_line(a), get_drive_line(b), get_readout_line(b)
    shift_frequency(da.tone, 4.0e6)
    drive(da, gaussian(40, 0.05, 10.0))
    for _ in range(rounds):
        drive(db, gaussian(40, 0.04, 10.0))
        sync(da, db)
        drive(da, gaussian(40, 0.03, 10.0))
        shift_phase(da.tone, 0.4)
        sync(db, rb)
        m = readout(rb, square(60, 0.05))
        sync(db, rb)
        if m:
            drive(db, gaussian(40, 0.05, 10.0))
        sync(da, db, rb)


@pytest.mark.parametrize("schedule", ["asap", "alap"])
def test_each_window_simulates_to_the_whole_s_state_where_it_ends(schedule):
    controller = Controller(drive_lines=[0, 1], readout_lines=[0, 1], supports=NO_LOOPS)
    lowered = pulse.compile(
        two, quantum_system=LADDER, control_system=controller, schedule=schedule
    ).lower(Q[0], Q[1], 3)
    clock = LADDER.clock_ghz
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    end = round(float(lowered.duration) * clock)
    bounds = [0, places[len(places) // 3], places[2 * len(places) // 3], end]
    for k in range(3):
        a, b = bounds[k], bounds[k + 1]
        start = pulse.simulate(lowered, levels=2, t_end=a / clock).density_matrix if a else None
        target = pulse.simulate(lowered, levels=2, t_end=b / clock).density_matrix
        piece = window(lowered, a, b if k < 2 else END, 0.0)
        got = pulse.simulate(piece, levels=2, initial_state=start, t_end=(b - a) / clock)
        assert np.max(np.abs(np.asarray(got.density_matrix) - np.asarray(target))) < 1e-9
        if k:
            # A window that left its detuned tone where a reset leaves it
            # would not: the tone state it starts in matters.
            wrong = window(lowered, a, b if k < 2 else END, 50.0)
            off = pulse.simulate(wrong, levels=2, initial_state=start, t_end=(b - a) / clock)
            assert np.max(np.abs(np.asarray(off.density_matrix) - np.asarray(target))) > 1e-6


def test_a_window_loads_as_the_program_it_is():
    lowered = pulse.compile(rep, quantum_system=LADDER, control_system=THREE).lower(
        Q[0], Q[1], Q[2], 5
    )
    places, _ = legal_cuts(lowered.export_to_controller()["events"], True)
    piece = window(lowered, places[len(places) // 2], END, 0.0)
    text, order = as_written(piece, "piece")
    loaded = pulse.load(text, entry="piece", qudits=order, control_system=THREE)
    assert list(loaded.schedule) == list(piece.schedule)


def test_a_window_is_refused_where_it_cuts_through_an_operation_or_a_branch():
    lowered = pulse.compile(rep, quantum_system=LADDER, control_system=THREE).lower(
        Q[0], Q[1], Q[2], 3
    )
    events = lowered.export_to_controller()["events"]
    drives = [e for e in events if e["kind"] == "drive" and e["duration_cycles"] > 1]
    middle = drives[0]["start_cycles"] + drives[0]["duration_cycles"] // 2
    with pytest.raises(CompilationError, match="across the edge of the window"):
        window(lowered, middle, END, 0.0)
    readouts = [e for e in events if e["kind"] == "readout"]
    after = readouts[0]["end_cycles"]
    with pytest.raises(CompilationError, match="reads an outcome"):
        window(lowered, after, END, 0.0)


# ── Compiling splits ─────────────────────────────────────────────────────────


@pulse.kernel(unroll_threshold=0)
def rounds_of(q, a, rounds: int):
    d, r = get_drive_line(q), get_readout_line(a)
    for _ in range(rounds):
        drive(d, square(8, 0.1))
        drive(d, square(8, 0.1))
        sync(d, r)
        readout(r, square(40, 0.05))
        sync(d, r)


def controller(shot=None, steps=1, **limits):
    return Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions=limits or {"drive": 1000},
        shot=shot,
        cycles_per_timestep=steps,
    )


CONTINUE = Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue")


def test_a_program_too_long_for_a_line_is_split_into_programs_that_fit():
    from cudaq_pulse.summary import summary

    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 1000)
    programs = lowered.programs
    assert len(programs) > 1
    assert lowered.program_starts[0] == 0
    assert list(lowered.program_starts) == sorted(lowered.program_starts)
    # Each fits: compiling it alone for the controller refuses nothing.
    for piece in programs:
        assert check(piece) == []
    whole = rows(
        pulse.compile(
            rounds_of, quantum_system=LADDER, control_system=controller(None, drive=10**6)
        )
        .lower(Q[0], Q[1], 1000)
        .export_to_controller()
    )
    stitched = []
    for k, (piece, start) in enumerate(zip(programs, lowered.program_starts, strict=True)):
        stitched += rows(piece.export_to_controller(), start, k * 2000.0)
    assert_same(whole, sorted(stitched, key=lambda row: row[:3]))
    report = summary(lowered)["programs"]
    assert [p["start_cycles"] for p in report] == list(lowered.program_starts)
    # The shot runs them one after another, the gap between each.
    alone = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(None, drive=10**6)
    ).lower(Q[0], Q[1], 1000)
    assert float(lowered.shot_duration()) == pytest.approx(
        float(alone.shot_duration()) + (len(programs) - 1) * 2000.0
    )


def test_a_program_that_fits_is_one_program():
    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 100)
    assert lowered.programs == (lowered,)
    assert lowered.program_starts == (0,)


@pytest.mark.parametrize(
    "shot, words",
    [
        (None, "how many programs one shot runs (Shot.programs_per_shot)"),
        (Shot(programs_per_shot=16), "the time between programs (Shot.program_gap)"),
        (
            Shot(programs_per_shot=16, program_gap=2000.0),
            "whether a line's tone keeps its phase from one program to the next "
            "(Shot.tones_across_programs is not stated)",
        ),
        (
            Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="restart"),
            "(Shot.tones_across_programs is 'restart')",
        ),
        (
            Shot(programs_per_shot=2, program_gap=2000.0, tones_across_programs="continue"),
            # 3000 instructions on the drive line (its 2 drives and a sync a
            # round), 1000 a program.
            "it needs at least 3 programs, and one shot runs 2 (Shot.programs_per_shot)",
        ),
    ],
)
def test_a_split_the_controller_does_not_state_is_refused_naming_the_fact(shot, words):
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(rounds_of, quantum_system=LADDER, control_system=controller(shot)).lower(
            Q[0], Q[1], 1000
        )
    text = str(info.value)
    assert "at most" in text and "rounds fit" in text
    assert words in text


def test_a_loaded_program_is_split_as_a_compiled_one():
    free = controller(None, drive=10**6)
    lowered = pulse.compile(rounds_of, quantum_system=LADDER, control_system=free).lower(
        Q[0], Q[1], 1000
    )
    text, order = as_written(lowered, "rounds_of")
    loaded = pulse.load(text, entry="rounds_of", qudits=order, control_system=controller(CONTINUE))
    compiled = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE)
    ).lower(Q[0], Q[1], 1000)
    assert loaded.program_starts == compiled.program_starts
    for a, b in zip(loaded.programs, compiled.programs, strict=True):
        assert list(a.schedule) == list(b.schedule)


def test_a_controller_with_a_timestep_splits_on_it():
    # Every operation of the kernel lasts a whole 8 cycles; the controller
    # starts operations only every 8 of its cycles, on the program clock.
    lowered = pulse.compile(
        rounds_of, quantum_system=LADDER, control_system=controller(CONTINUE, steps=8)
    ).lower(Q[0], Q[1], 1000)
    assert len(lowered.programs) > 1
    assert all(start % 8 == 0 for start in lowered.program_starts)
    whole = rows(
        pulse.compile(
            rounds_of, quantum_system=LADDER, control_system=controller(None, steps=8, drive=10**6)
        )
        .lower(Q[0], Q[1], 1000)
        .export_to_controller()
    )
    stitched = []
    for k, (piece, start) in enumerate(zip(lowered.programs, lowered.program_starts, strict=True)):
        assert check(piece) == []
        stitched += rows(piece.export_to_controller(), start, k * 2000.0)
    assert_same(whole, sorted(stitched, key=lambda row: row[:3]))


@pulse.kernel(unroll_threshold=0)
def qec(d0, a0, d1, a1, d2, rounds: int):
    """A repetition round: ancilla half pulses around CZ marks, both
    ancillas read out on one line, a measured reset."""
    d = [get_drive_line(q) for q in (d0, d1, d2)]
    a = [get_drive_line(q) for q in (a0, a1)]
    ra = [get_readout_line(q) for q in (a0, a1)]
    half = square(16, 0.1)
    cz = square(40, 0.0)
    for _ in range(rounds):
        for j in range(2):
            drive(a[j], half)
        for j in range(2):
            for k in (j, j + 1):
                sync(a[j], d[k])
                drive(a[j], cz)
                drive(d[k], cz)
        for j in range(2):
            drive(a[j], half)
        sync(*(a + ra))
        m = [readout(ra[j], square(400, 0.05)) for j in range(2)]
        for j in range(2):
            sync(a[j], ra[j])
            if m[j]:
                drive(a[j], square(40, 0.2))
        sync(*(d + a + ra))


def qec_split(cut_at):
    shot = Shot(
        programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue", cut_at=cut_at
    )
    five = Controller(
        drive_lines=[0, 1, 2, 3, 4],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions={"drive": 9000, "readout": 3000},
        shot=shot,
    )
    return pulse.compile(qec, quantum_system=LADDER, control_system=five).lower(*Q[:5], 3000)


def round_of(lowered):
    """Where the loop's first round starts, and its period."""
    from cudaq_pulse.controller import _rolled_walk

    (loop,) = [item for item in _rolled_walk(lowered)[1] if item["kind"] == "loop"]
    return loop["start_cycles"], loop["period_cycles"]


def test_inside_a_loop_a_program_is_cut_only_where_a_round_starts():
    idle, rounds = qec_split("idle"), qec_split("round")
    first, period = round_of(rounds)
    # The latest idle cycle lies inside a round: the ancillas are between
    # their half pulses through the gap.
    assert any((start - first) % period for start in idle.program_starts[1:])
    # Cut where a round starts, and as few programs.
    assert all((start - first) % period == 0 for start in rounds.program_starts)
    assert len(rounds.programs) == len(idle.programs)
    for lowered in (idle, rounds):
        stitched = []
        for k, (piece, start) in enumerate(
            zip(lowered.programs, lowered.program_starts, strict=True)
        ):
            assert check(piece) == []
            stitched += rows(piece.export_to_controller(), start, k * 2000.0)
        whole = rows(lowered.export_to_controller())
        assert_same(whole, sorted(stitched, key=lambda row: row[:3]))


def test_a_round_that_does_not_fit_a_line_is_refused_where_cuts_are_at_rounds():
    shot = Shot(programs_per_shot=16, program_gap=2000.0, tones_across_programs="continue")
    small = Controller(
        drive_lines=[0, 1, 2, 3, 4],
        readout_lines=[ReadoutLine([1, 3], max_concurrent_tones=2)],
        supports=NO_LOOPS,
        max_line_instructions={"drive": 6},
        shot=shot,
    )
    with pytest.raises(ControllerLimitError) as info:
        pulse.compile(qec, quantum_system=LADDER, control_system=small).lower(*Q[:5], 3)
    assert "a program is cut only where a round starts (Shot.cut_at is 'round')" in str(info.value)
