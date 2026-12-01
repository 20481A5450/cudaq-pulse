# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The calibration protocol of examples/21 as programs: its steps simulated
end to end with their estimators on the controller link, and the
controller's limits on the whole chain. benchmarks/classical/
calibration_protocol.py runs the same steps over many more seeds."""

from __future__ import annotations

import dataclasses
import runpy
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse import controller
from cudaq_pulse.quantum_systems import transmon_surface17

_EXAMPLE = Path(__file__).resolve().parents[2] / "examples" / "21_calibration_protocol.py"
if not _EXAMPLE.exists():
    pytest.skip("needs the source tree's examples/", allow_module_level=True)
P = runpy.run_path(str(_EXAMPLE), run_name="calibration_protocol")
PI_AMP, CLOCK = P["nominal_pi_amplitude"], P["clock_ghz"]
amplitude, tracked_t1, TRAIN = P["amplitude"], P["tracked_t1"], P["pulses_per_train"]
# The pulse shape the example's kernels take.
PULSE_TIME, READOUT_TIME, READOUT_AMP = P["pulse_time"], P["readout_time"], P["readout_amplitude"]


@pulse.kernel
def _pi_step(q):
    amplitude(q, PI_AMP, TRAIN, PI_AMP, PULSE_TIME, READOUT_TIME, READOUT_AMP)


@pulse.kernel
def _adaptive_t1(q):
    tracked_t1(
        q,
        PI_AMP,
        3.0,
        450_000.0 * CLOCK,
        0.11,
        0.14,
        PULSE_TIME,
        READOUT_TIME,
        READOUT_AMP,
        1_600_000,
    )


_calibration_chain = P["calibration_chain"]
_decay = P["decay"]


@pulse.kernel
def _decay_then_track(q, t1_guess_cycles: float):
    t1, _ = _decay(q, PI_AMP, t1_guess_cycles, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    tracked_t1(q, PI_AMP, 3.0, 3.0 * t1, 0.03, 0.02, PULSE_TIME, READOUT_TIME, READOUT_AMP)


@pulse.kernel
def _two_chains(q, p, t1_guess_cycles: float):
    _calibration_chain(q, t1_guess_cycles, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    _calibration_chain(p, t1_guess_cycles, PULSE_TIME, READOUT_TIME, READOUT_AMP)


def _device(quantum_system):
    return quantum_system, quantum_system.qudits[0]


@pytest.mark.slow
def test_the_pi_train_corrects_a_drive_amplitude_error():
    target = transmon_surface17()
    dev, q = _device(target)
    lowered = pulse.compile(_pi_step, quantum_system=dev, control_system=P["control_system"]).lower(
        q
    )
    true_system = P["chain_system"](target, amplitude_scale=1.02)
    result = pulse.simulate(
        lowered,
        quantum_system=true_system,
        shots_count=2,
        seed=3,
        branches="sampled",
        readout="model",
    )
    for branch in result.branches:
        corrected, relative_sigma = branch.calls[-1].answer
        # 21 pulses amplify a 2% error to 0.84 rad; 50 shots per point.
        assert corrected == pytest.approx(PI_AMP / 1.02, rel=0.01)
        assert relative_sigma < 0.01


@pytest.mark.slow
def test_adaptive_t1_tracks_the_papers_device_on_the_controller():
    base = transmon_surface17()
    qudit = base.physical_qudits[0]
    device_qudit = qudit.replace(
        frequency_hz=4.13e9,
        anharmonicity_hz=-210e6,
        t1_us=160.0,
        t2_star_us=100.0,
        thermal_population=0.0,
        readout=qudit.readout.replace(error_1to0=0.11, error_0to1=0.14),
    )
    target = base.replace(qudits={**base.physical_qudits, 0: device_qudit})
    dev, q = _device(target)
    lowered = pulse.compile(
        _adaptive_t1, quantum_system=dev, control_system=P["control_system"]
    ).lower(q)
    shots_count = 32
    result = pulse.simulate(
        lowered, shots_count=shots_count, seed=4, branches="sampled", readout="model"
    )
    estimates = []
    for branch in result.branches:
        assert len(branch.answers("adaptive_t1")) == P["tracker_shots"]
        compiled = {c.compiled_name for c in branch.calls if c.function == "adaptive_t1"}
        assert compiled == {"adaptive_t1__1"}
        shape, rate, _ = branch.calls[-1].answer
        estimates += [rate / shape / CLOCK / 1e3] * round(branch.probability * shots_count)
    # The paper: 159 us, 68% interval [131, 202] us; the benchmark's 400
    # seeds give a median near 151 us at a true 160 us.
    assert 125 < np.median(estimates) < 190


def test_the_binary_search_narrows_on_the_controller():
    target = transmon_surface17()
    dev, q = _device(target)
    lowered = pulse.compile(
        P["binary_search"], quantum_system=dev, control_system=P["control_system"]
    ).lower(q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    for seed, offset in enumerate((-200e3, 120e3)):
        result = pulse.simulate(
            lowered,
            quantum_system=P["search_system"](target, offset),
            shots_count=1,
            seed=seed,
            branches="sampled",
            readout="model",
        )
        mean, sigma, _, _ = result.branches[0].calls[-1].answer
        assert 330e3 < sigma < 400e3
        assert abs(mean - offset) < 4 * sigma


def _chain():
    target = transmon_surface17()
    dev, q = _device(target)
    return (
        pulse.compile(
            P["calibration_chain"], quantum_system=dev, control_system=P["control_system"]
        ),
        dev,
        q,
    )


def test_the_chain_fits_the_declared_controller():
    compiled, _, q = _chain()
    lowered = compiled.lower(q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    report = lowered.controller_usage
    assert report.violations == () and report.off_board == ()
    rows = [f for c in report.controllers for p in c.processors for f in p.functions]
    assert all(row.cost.runs_on_processor for row in rows)
    by_name = {row.function: row for row in rows}
    assert by_name["adaptive_t1__1"].calls_per_shot == P["tracker_shots"]
    assert sum(link.calls_per_shot for link in report.links) == 7 + P["tracker_shots"]
    assert all(row.slack_ns > 0 for row in rows)


def test_a_slower_controller_rejects_the_chain_at_compile_time():
    _, dev, q = _chain()
    processor = P["processor"]
    slow = dataclasses.replace(processor, cycles_per_op=processor.cycles_per_op.replace(exp=400))
    system = pulse.ControlSystem(
        controllers=[pulse.Controller(processors=[slow])], links=P["control_system"].links
    )
    slow = pulse.compile(P["calibration_chain"], quantum_system=dev, control_system=system)
    with pytest.raises(controller.ControllerLimitError, match="adaptive_t1__1 computes for about"):
        slow.lower(q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)


def test_two_qudits_calibrate_side_by_side():
    chain, dev, _ = _chain()
    q, p = dev.qudits[:2]
    one = chain.lower(q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    two = pulse.compile(_two_chains, quantum_system=dev, control_system=P["control_system"]).lower(
        q, p, 20_000.0 * CLOCK
    )
    # Each chain waits only on its own answers, so two take about as long as
    # one: only their requests on the shared link go out one after the other.
    alone, side_by_side = (max(e.end for e in low.schedule) for low in (one, two))
    assert alone <= side_by_side < alone * 1.01
    assert two.controller_usage.violations == ()


# ── On a controller of coarser timesteps ────────────────────────────────────


def _coarse(cycles_per_timestep):
    """The example's control system, its controller starting and timing
    operations only every *cycles_per_timestep* cycles."""
    system = P["control_system"]
    return dataclasses.replace(
        system,
        controllers=[
            dataclasses.replace(c, cycles_per_timestep=cycles_per_timestep)
            for c in system.controllers
        ],
    )


def _waits_on_the_controller(lowered, branch):
    """The length of each wait a classical answer sets, as the controller
    computes it from the answers of *branch*: it fails the run
    (``ExecutionError``) on a length that is not whole timesteps."""
    program = controller.export(lowered)
    answered = [e["index"] for e in program["events"] if e["kind"] == "answer"]
    answers = {
        index: call.answer if isinstance(call.answer, tuple) else (call.answer,)
        for index, call in zip(answered, branch.calls, strict=True)
    }
    return [
        controller.evaluate_expression(e["length"], answers=answers)
        for e in program["events"]
        if e["kind"] == "wait" and "length" in e
    ]


@pytest.mark.parametrize("cycles_per_timestep", [2, 4])
def test_the_example_compiles_for_a_controller_of_coarser_timesteps(cycles_per_timestep):
    dev, q = _device(transmon_surface17())
    system = _coarse(cycles_per_timestep)
    chain = pulse.compile(P["calibration_chain"], quantum_system=dev, control_system=system).lower(
        q, 20_000.0 * CLOCK, PULSE_TIME, READOUT_TIME, READOUT_AMP
    )
    # The first wait of the search is a constant: 275.8 cycles, rounded to 276.
    search = pulse.compile(P["binary_search"], quantum_system=dev, control_system=system).lower(
        q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP
    )
    assert P["initial_wait_cycles"] == 276.0
    for lowered in (chain, search):
        timed = [e for e in lowered.schedule if e.kind in ("drive", "readout", "wait")]
        assert timed and all(
            e.start % cycles_per_timestep == 0 and e.duration_cycles % cycles_per_timestep == 0
            for e in timed
        )


def test_the_binary_search_waits_whole_timesteps_of_a_coarser_controller():
    target = transmon_surface17()
    dev, q = _device(target)
    lowered = pulse.compile(
        P["binary_search"], quantum_system=dev, control_system=_coarse(4)
    ).lower(q, 15, PULSE_TIME, READOUT_TIME, READOUT_AMP)
    for seed, offset in enumerate((-200e3, 120e3)):
        result = pulse.simulate(
            lowered,
            quantum_system=P["search_system"](target, offset),
            shots_count=1,
            seed=seed,
            branches="sampled",
            readout="model",
        )
        waits = _waits_on_the_controller(lowered, result.branches[0])
        assert len(waits) == 14 and all(wait % 4 == 0 for wait in waits)
        # The waits grow as the posterior narrows, so they are not all one length.
        assert len(set(waits)) > 5


@pytest.mark.slow
def test_the_decay_and_tracker_waits_are_whole_timesteps_of_a_coarser_controller():
    target = transmon_surface17()
    dev, q = _device(target)
    # A T1 guess off the timesteps: the delays are spaced by it, rounded.
    lowered = pulse.compile(_decay_then_track, quantum_system=dev, control_system=_coarse(4)).lower(
        q, 20_000.0 * CLOCK + 3.0
    )
    result = pulse.simulate(
        lowered,
        quantum_system=P["chain_system"](target),
        shots_count=1,
        seed=5,
        branches="sampled",
        readout="model",
    )
    branch = result.branches[0]
    waits = _waits_on_the_controller(lowered, branch)
    assert len(waits) == 2 * P["shots_per_setting"] + P["tracker_shots"]
    assert all(wait % 4 == 0 for wait in waits)
    second, third = branch.answers("decay_delays")[-1]
    assert (second, third) == (32.0 + 40_004.0, 32.0 + 3 * 40_004.0)
    # The tracker's waits follow its estimate: more than a few lengths.
    assert len(set(waits)) > 10
