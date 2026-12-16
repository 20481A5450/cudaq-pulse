# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Acquisition windows hold the detector of their qudit.

The windows of a probe (``pulse.acquire``) are one acquisition on the
detector ``Controller.detectors`` gives its qudit: it is held from the
first window's start to the last window's end, gaps included, and
``detector_recovery_cycles`` follows the last window. The probe pulse
itself holds nothing. A window or readout that starts while another holds the same
detector is refused with both named, by the native check, by the walk of
every iteration and by the walk of one copy of a rolled loop alike.
``ScheduledKernel.detail()`` names each window's detector, so a backend
reads line, start, length, detector and outcome from one record.
"""

from __future__ import annotations

from typing import Any

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import Controller, ControlSystem, controller
from cudaq_pulse.controller import ControllerLimitError, check
from cudaq_pulse.quantum_systems import PhysicalQudit

QUDITS = 3
# Both qudits on detector 0, or each on its own.
SHARED = Controller(detectors={0: 0, 1: 0}, detector_recovery_cycles=16)
APART = Controller(detectors={0: 0, 1: 1}, detector_recovery_cycles=16)


def _target(system: ControlSystem | None = None) -> Any:
    qudits = {
        k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2, anharmonicity_hz=-215e6)
        for k in range(QUDITS)
    }
    if system is None:
        return pulse.quantum_system(name="three", qudits=qudits)
    return pulse.quantum_system(name="three", qudits=qudits, control_system=system)


QPU = _target()


def _kernel(offset: int, *, rounds: int = 0, readout_first: bool = False) -> Any:
    """Probes of 100 cycles on both readout lines at once: qudit 0's window
    of 30 cycles 10 cycles in (or, with *readout_first*, a readout of 40
    cycles in its place), qudit 1's window of 30 cycles *offset* cycles in;
    in a loop of *rounds* rounds when *rounds* is not 0. With a recovery of
    16 cycles, qudit 0 frees a shared detector 56 cycles in."""

    @pulse.kernel
    def windows(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        if readout_first:
            readout(r0, square(40, 0.05))
        else:
            first = probe(r0, square(100, 0.05))
            acquire(
                first, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
            )
        second = probe(r1, square(100, 0.05))
        acquire(
            second, offset, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
        )

    @pulse.kernel
    def rounds_of_windows(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        for _ in range(rounds):
            first = probe(r0, square(100, 0.05))
            acquire(
                first, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
            )
            second = probe(r1, square(100, 0.05))
            acquire(
                second,
                offset,
                (square(30, 1.0), square(30, 0.0)),
                ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
            )

    return rounds_of_windows if rounds else windows


def _lowered(kernel: Any, qpu: Any = QPU) -> Any:
    return pulse.compile(kernel, quantum_system=qpu, schedule="asap", unroll_threshold=1).lower(
        *qpu.qudits
    )


def _detector(found: Any) -> list[str]:
    return [v for v in found if v.startswith("detector ")]


def _walked(
    monkeypatch: pytest.MonkeyPatch, lowered: Any, limits: Controller, every: bool
) -> list[str]:
    """The detector violations ``check`` lists from its walk; with *every*,
    with every iteration of every loop played."""
    walk = controller._walk

    def played(*args: Any, summary: Any = None, **kwargs: Any) -> Any:
        return walk(*args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(controller, "_found_natively", lambda *args, **kwargs: True)
        if every:
            patch.setattr(controller, "_walk", played)
        return _detector(check(lowered, limits))


def _agree(monkeypatch: pytest.MonkeyPatch, kernel: Any, limits: Controller) -> list[str]:
    """The detector violations of *kernel* on *limits*, the same from the
    native check, both walks and the check at compile time."""
    lowered = _lowered(kernel)
    found = _walked(monkeypatch, lowered, limits, True)
    assert _walked(monkeypatch, lowered, limits, False) == found
    assert _detector(check(lowered, limits)) == found
    assert bool(_detector(controller._native_check(lowered, limits))) == bool(found)
    qpu = _target(ControlSystem(controllers=[limits]))
    if found:
        with pytest.raises(ControllerLimitError) as error:
            _lowered(kernel, qpu)
        assert _detector(error.value.violations) == found
        assert {e["limit"] for e in error.value.exceeded} == {"detector_recovery_cycles"}
    else:
        _lowered(kernel, qpu)
    return found


@pytest.mark.level0
def test_a_window_that_starts_while_another_holds_the_detector_is_refused(monkeypatch):
    # Qudit 0's window holds detector 0 over cycles 10 to 40, and 16 more.
    assert _agree(monkeypatch, _kernel(50), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the acquisition window of qudit 0 at 10)"
    ]
    # The native check names it alike.
    assert _detector(controller._native_check(_lowered(_kernel(50)), SHARED)) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the acquisition window of qudit 0 at 10)"
    ]


@pytest.mark.level0
def test_the_windows_hold_the_detector_and_the_probes_do_not(monkeypatch):
    # The probes play at once, over cycles 0 to 100; the windows meet no
    # earlier lease, so one detector records both.
    assert _agree(monkeypatch, _kernel(56), SHARED) == []
    program = _lowered(_kernel(56), _target(ControlSystem(controllers=[SHARED])))
    windows = program.detail().acquisitions
    assert [
        (w.probe.qudit, w.window_start_cycles, w.window_cycles, w.detector) for w in windows
    ] == [
        (0, 10, 30, 0),
        (1, 56, 30, 0),
    ]
    assert [w.index for w in windows] == [0, 1]


@pytest.mark.level0
def test_a_detector_per_qudit_records_windows_at_once(monkeypatch):
    assert _agree(monkeypatch, _kernel(50), APART) == []
    program = _lowered(_kernel(50), _target(ControlSystem(controllers=[APART])))
    assert [w.detector for w in program.detail().acquisitions] == [0, 1]


def test_a_window_is_held_against_a_readout_on_its_detector(monkeypatch):
    assert _agree(monkeypatch, _kernel(50, readout_first=True), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the readout of qudit 0 at 0)"
    ]
    assert _agree(monkeypatch, _kernel(56, readout_first=True), SHARED) == []


def test_a_window_has_no_detector_on_a_controller_that_states_none_for_its_qudit():
    lone = Controller(detectors={1: 3})
    program = _lowered(_kernel(50), _target(ControlSystem(controllers=[lone])))
    assert [w.detector for w in program.detail().acquisitions] == [None, 3]
    assert [w.detector for w in _lowered(_kernel(50)).detail().acquisitions] == [None, None]


def _message(start: int) -> str:
    """The violation of the windows of a round that starts at *start*."""
    return (
        f"detector 0: the acquisition window of qudit 1 at {start + 50} starts before the "
        f"detector is free at {start + 56} (the acquisition window of qudit 0 at {start + 10})"
    )


@pytest.mark.parametrize("offset", [50, 56])
def test_windows_in_a_rolled_loop_are_held_round_by_round(monkeypatch, offset):
    kernel = _kernel(offset, rounds=3)
    starts = sorted(
        {w.probe.start_cycles for w in _lowered(kernel).detail().acquisitions if w.probe.qudit == 0}
    )
    assert len(starts) == 3
    found = _agree(monkeypatch, kernel, SHARED)
    assert found == ([_message(start) for start in starts] if offset < 56 else [])


@pytest.mark.parametrize("offset", [50, 56])
def test_windows_in_a_loop_of_a_million_rounds_are_counted_without_playing_it(offset):
    lowered = _lowered(_kernel(offset, rounds=1_000_000))
    found = check(lowered, SHARED)
    assert bool(_detector(controller._native_check(lowered, SHARED))) == (offset < 56)
    assert len(found) == (1_000_000 if offset < 56 else 0)
    if offset < 56:
        period = 100
        assert found[0] == _message(0)
        assert found[999_999] == _message(999_999 * period)


# ── Several windows of one probe ─────────────────────────────────────────────


def _two_windows(second: int, other: int) -> Any:
    """Qudit 0's probe with windows of 30 cycles 10 and *second* cycles in,
    and qudit 1's window of 30 cycles *other* cycles into a probe beside it."""

    @pulse.kernel
    def several(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        first = probe(r0, square(100, 0.05))
        acquire(first, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
        acquire(
            first, second, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
        )
        beside = probe(r1, square(100, 0.05))
        acquire(
            beside, other, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
        )

    return several


@pytest.mark.level0
def test_a_probes_windows_are_one_acquisition_held_across_their_gap(monkeypatch):
    # Windows over 10 to 40 and 70 to 100: the detector is held from 10 to
    # 100, then 16 cycles of recovery; a window in the gap is refused.
    assert _agree(monkeypatch, _two_windows(70, 50), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 116 (the acquisition windows of qudit 0 at 10)"
    ]
    assert _agree(monkeypatch, _two_windows(70, 116), SHARED) == []


def test_overlapping_windows_of_one_probe_do_not_hold_each_other_off(monkeypatch):
    # Windows over 10 to 40 and 20 to 50: one acquisition, held to 50.
    assert _agree(monkeypatch, _two_windows(20, 66), SHARED) == []
    assert _agree(monkeypatch, _two_windows(20, 60), SHARED) == [
        "detector 0: the acquisition window of qudit 1 at 60 starts before the detector is "
        "free at 66 (the acquisition windows of qudit 0 at 10)"
    ]


# ── Branches and loops ───────────────────────────────────────────────────────


@pulse.kernel
def _window_in_an_arm(q0, q1, q2):
    """A window of qudit 0 in one arm of an if on qudit 2's readout, a
    readout of qudit 1 at the same time in the other."""
    r0, r1, r2 = get_readout_line(q0), get_readout_line(q1), get_readout_line(q2)
    if readout(r2, square(40, 0.05)):
        held = probe(r0, square(100, 0.05))
        acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
    else:
        readout(r1, square(40, 0.05))


def test_a_window_in_one_arm_is_not_held_against_a_readout_in_the_other(monkeypatch):
    assert _agree(monkeypatch, _window_in_an_arm, SHARED) == []


def _stated(offset: int) -> Any:
    """Rounds of 150 cycles (``pulse.round_period``): qudit 0's window of
    30 cycles 120 cycles in, past its probe, and qudit 1's window of 30
    cycles *offset* cycles in."""

    @pulse.kernel
    def stated(q0, q1, q2):
        r0, r1 = get_readout_line(q0), get_readout_line(q1)
        for _ in range(4):
            pulse.round_period(150)
            late = probe(r0, square(100, 0.05))
            acquire(
                late, 120, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0))
            )
            early = probe(r1, square(100, 0.05))
            acquire(
                early,
                offset,
                (square(30, 1.0), square(30, 0.0)),
                ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)),
            )

    return stated


@pytest.mark.parametrize("offset", [10, 16])
def test_a_window_is_held_into_the_next_round_of_a_loop_that_states_its_period(monkeypatch, offset):
    # Qudit 0's window of round k frees the detector at 150 k + 166; qudit
    # 1's window of round k + 1 starts at 150 (k + 1) + offset.
    starts = sorted(
        {
            w.probe.start_cycles
            for w in _lowered(_stated(offset)).detail().acquisitions
            if w.probe.qudit == 1
        }
    )
    assert [b - a for a, b in zip(starts, starts[1:], strict=False)] == [150, 150, 150]
    expected = [
        f"detector 0: the acquisition window of qudit 1 at {start + offset} starts before the "
        f"detector is free at {start + 16} (the acquisition window of qudit 0 at "
        f"{start - 30})"
        for start in starts[1:]
    ]
    assert _agree(monkeypatch, _stated(offset), SHARED) == (expected if offset < 16 else [])


# ── Windows whose place is not known ─────────────────────────────────────────

PROBED = (
    "!pulse.readout_line, !pulse.waveform, !pulse.tone\n"
    "        -> !pulse.readout_line, !pulse.tone, !pulse.probe"
)
LINES = "!pulse.readout_line, !pulse.tone"
LEVELS = "levels(%z, %z, %thr, %one, %z, %z)\n        : i64 -> !pulse.measurement"


def _unknown_offset() -> str:
    """Qudit 0's window at an offset made at run time from a value, so no
    check knows it; qudit 1's window 50 cycles into a probe beside it."""
    return f"""module attributes {{pulse.param_names = ["thr", "x"]}} {{
  func.func @main(%thr: f64, %x: f64, %q0: !pulse.qudit, %q1: !pulse.qudit,
      %q2: !pulse.qudit) {{
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> ({LINES})
    %s, %st = pulse.get_readout_line %q1 : (!pulse.qudit) -> ({LINES})
    %n = arith.constant 100 : i64
    %c30 = arith.constant 30 : i64
    %c50 = arith.constant 50 : i64
    %a = arith.constant 0.1 : f64
    %z = arith.constant 0.0 : f64
    %one = arith.constant 1.0 : f64
    %off = arith.fptosi %x : f64 to i64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %wt = pulse.square %c30, %one, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %rt1, %p = pulse.probe %r, %w, %rt : {PROBED}
    %m = pulse.acquire %p, %off, %wt, {LEVELS}
    %s1, %st1, %p1 = pulse.probe %s, %w, %st : {PROBED}
    %m1 = pulse.acquire %p1, %c50, %wt, {LEVELS}
    return
  }}
}}"""


def test_a_window_at_an_unknown_offset_holds_the_detector_over_its_probe(monkeypatch):
    def load(qpu: Any) -> Any:
        return pulse.load(
            _unknown_offset(),
            entry="main",
            qudits=list(qpu.qudits),
            values={"thr": 0.002, "x": 20.0},
            schedule="asap",
        )

    lowered = load(QPU)
    assert lowered.detail().acquisitions[0].offset_cycles is None
    refused = [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 116 (the acquisition window of qudit 0 at 0)"
    ]
    assert _walked(monkeypatch, lowered, SHARED, True) == refused
    assert _detector(check(lowered, SHARED)) == refused
    assert _detector(controller._native_check(lowered, SHARED)) == refused
    with pytest.raises(ControllerLimitError) as error:
        load(_target(ControlSystem(controllers=[SHARED])))
    assert _detector(error.value.violations) == refused


@pytest.mark.parametrize(
    ("offset", "held"), [(None, (0, 100)), (40, (0, 100)), (130, (0, 130)), (-20, (-20, 100))]
)
def test_a_window_of_unknown_length_holds_the_probe_and_its_offset(offset, held):
    # No program the frontends make leaves a window's length unknown to the
    # check; the rule is the native check's too (ControllerProgram.h).
    probe_event = {
        "kind": "probe",
        "start_cycles": 1000,
        "end_cycles": 1100,
        "duration_cycles": 100,
        "acquisitions": [{"offset_cycles": offset, "window_cycles": None}],
    }
    leased = controller._lease(probe_event)
    assert leased is not None
    assert (leased["start_cycles"], leased["end_cycles"]) == (1000 + held[0], 1000 + held[1])


# ── Control systems ──────────────────────────────────────────────────────────


def test_each_controller_holds_the_detectors_of_its_own_probes(monkeypatch):
    # Qudit 0's line on controller 0, which states a detector for qudit 1
    # too; qudit 1's on controller 1. Windows over 10 to 40 and 50 to 80
    # would meet on one detector, but controller 0 records only qudit 0's.
    first = Controller(
        drive_lines=[0], readout_lines=[0], detectors={0: 0, 1: 0}, detector_recovery_cycles=16
    )
    second = Controller(
        drive_lines=[1, 2], readout_lines=[1, 2], detectors={1: 7}, detector_recovery_cycles=16
    )
    program = _lowered(_kernel(50), _target(ControlSystem(controllers=[first, second])))
    mine = [
        [
            (w.probe.qudit, w.window_start_cycles, w.detector)
            for w in program.detail(controller=c).acquisitions
        ]
        for c in (0, 1)
    ]
    assert mine == [[(0, 10, 0)], [(1, 50, 7)]]


def test_a_detector_follows_the_qudit_each_call_binds():
    @pulse.kernel
    def bound(q: pulse.Qudit):
        line = get_readout_line(q)
        held = probe(line, square(100, 0.05))
        acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))

    qpu = _target(ControlSystem(controllers=[Controller(detectors={0: 4, 1: 5})]))
    compiled = pulse.compile(bound, quantum_system=qpu)
    assert [
        [(w.probe.qudit, w.detector) for w in compiled.lower(q).detail().acquisitions]
        for q in qpu.qudits
    ] == [[(0, 4)], [(1, 5)], [(2, None)]]


def test_windows_of_qudits_each_call_binds_are_checked_per_call():
    @pulse.kernel
    def bound(a: pulse.Qudit, b: pulse.Qudit):
        first, second = get_readout_line(a), get_readout_line(b)
        held = probe(first, square(100, 0.05))
        acquire(held, 10, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))
        later = probe(second, square(100, 0.05))
        acquire(later, 50, (square(30, 1.0), square(30, 0.0)), ((0.0, 0.0, 0.002), (1.0, 0.0, 0.0)))

    qpu = _target(ControlSystem(controllers=[SHARED]))
    compiled = pulse.compile(bound, quantum_system=qpu, schedule="asap")
    with pytest.raises(ControllerLimitError) as error:
        compiled.lower(qpu.qudits[0], qpu.qudits[1])
    assert _detector(error.value.violations) == [
        "detector 0: the acquisition window of qudit 1 at 50 starts before the detector is "
        "free at 56 (the acquisition window of qudit 0 at 10)"
    ]
    # Qudit 2 has no detector.
    assert compiled.lower(qpu.qudits[0], qpu.qudits[2]) is not None
