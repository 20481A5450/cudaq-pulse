# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Acquisition windows hold the detector of their qudit.

The windows of a probe (``pulse.acquire``) hold the detector
``Controller.detectors`` gives its qudit from the first window's start to
the last one's end, plus ``detector_recovery_cycles``; the probe itself
holds none. A window or readout that starts while another holds the same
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

QUDITS = 2
# Both qudits on detector 0, or each on its own.
SHARED = Controller(detectors={0: 0, 1: 0}, detector_recovery_cycles=16)
APART = Controller(detectors={0: 0, 1: 1}, detector_recovery_cycles=16)


def _target(system: ControlSystem | None = None) -> Any:
    qudits = {
        k: PhysicalQudit(k, 4.5e9 + 0.1e9 * k, 37.7, 9.2, anharmonicity_hz=-215e6)
        for k in range(QUDITS)
    }
    if system is None:
        return pulse.quantum_system(name="two", qudits=qudits)
    return pulse.quantum_system(name="two", qudits=qudits, control_system=system)


QPU = _target()


def _kernel(offset: int, *, rounds: int = 0, readout_first: bool = False) -> Any:
    """Probes of 100 cycles on both readout lines at once: qudit 0's window
    of 30 cycles 10 cycles in (or, with *readout_first*, a readout of 40
    cycles in its place), qudit 1's window of 30 cycles *offset* cycles in;
    in a loop of *rounds* rounds when *rounds* is not 0. With a recovery of
    16 cycles, qudit 0 frees a shared detector 56 cycles in."""

    @pulse.kernel
    def windows(q0, q1):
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
    def rounds_of_windows(q0, q1):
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
