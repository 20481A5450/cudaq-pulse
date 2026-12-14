# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The sequencer backend example lowers what it says it lowers.

Its validation reads the emitted listing back, so a lowering with a mistake
fails; the two arms of a branch become one instruction; any other two steps
at once on a channel are refused; and a wait whose length a register sets is
written in the units the listing states.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse.backends import IncompatibleBackendError
from cudaq_pulse.quantum_systems import PhysicalQudit

_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples" / "controller_backend" / "sequencer_backend.py"
)
pytestmark = pytest.mark.skipif(not _EXAMPLE.exists(), reason="needs the source tree")


@pytest.fixture(scope="module")
def example():
    spec = importlib.util.spec_from_file_location("sequencer_backend_example", _EXAMPLE)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _system(backend, links=None):
    qudit = PhysicalQudit(
        index=0, frequency_hz=5.0e9, t1_us=50.0, t2_star_us=30.0, anharmonicity_hz=-2.0e8
    )
    control = pulse.ControlSystem(controllers=[backend.control_system()], links=links or {})
    return pulse.quantum_system(
        name="one-qubit", qudits={0: qudit}, clock_ghz=1.0, control_system=control
    )


@pulse.kernel
def _two_arms(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    outcome = readout(readout_line, square(200, 0.05))
    sync(drive_line, readout_line)
    if outcome:
        drive(drive_line, gaussian(40, 0.5, 10))
    else:
        drive(drive_line, gaussian(80, 0.25, 20))
    sync(drive_line, readout_line)
    readout(readout_line, square(200, 0.05))


def test_validation_passes_on_what_the_backend_emits(example):
    report = backends.validate(example.SequencerBackend())
    assert report.ok, str(report)
    assert "PASS branch" in str(report)


def test_a_lowering_with_a_mistake_fails_validation(example):
    class Early(example.SequencerBackend):
        name = "early"

        def emit(self, program):
            listing = super().emit(program)
            for instructions in listing.channels.values():
                for place, instruction in enumerate(instructions):
                    if instruction.startswith("idle"):
                        instructions[place] = f"idle {int(instruction.split()[1]) - 1}"
            return listing

    report = backends.validate(Early())
    assert not report.ok
    assert "FAIL branch" in str(report)


def test_the_events_are_read_from_the_listing(example):
    backend = example.SequencerBackend()
    system = _system(backend)
    scheduled = _two_arms.lower(system.qudits[0])
    listing = backend.emit(scheduled.export_to_controller())
    events = example.read_back(listing)
    played = [(e["kind"], e["start_cycles"], e["duration_cycles"]) for e in events]
    scheduled_events = [(e.kind, e.start, e.duration_cycles) for e in scheduled.schedule]
    assert sorted(played) == sorted(scheduled_events)
    # Changing the listing changes what is read back.
    name = next(name for name in listing.channels if name.startswith("drive"))
    listing.channels[name].insert(0, "idle 1")
    assert example.read_back(listing) != events


def test_the_two_arms_of_a_branch_are_one_instruction(example):
    backend = example.SequencerBackend()
    scheduled = _two_arms.lower(_system(backend).qudits[0])
    listing = backend.emit(scheduled.export_to_controller())
    both = [line for line in listing.channels["drive0"] if " else: " in line]
    assert len(both) == 1
    # The arms end together, so the shorter one idles first.
    assert both[0].startswith("if not m0: drive ") and " else: idle 10; drive " in both[0]
    # The second readout starts after the longer arm on either path.
    second = [e for e in example.read_back(listing) if e["kind"] == "readout"][1]
    assert second["start_cycles"] == [e.start for e in scheduled.schedule if e.kind == "readout"][1]


def test_two_steps_at_once_on_a_channel_are_refused(example):
    wave = {
        "shape": "square",
        "params": {"duration": 40.0, "amplitude": 0.1, "amplitude_imag": 0.0},
    }
    step = dict(kind="drive", channel=0, length=40, waveform=wave, amplitude=0.1 + 0j)
    step.update(frequency_hz=5.0e9, phase_rad=0.0)
    program = example.Program(
        1.0,
        {0: "drive0"},
        {},
        [example.Step(index=0, start=0, **step), example.Step(index=1, start=20, **step)],
    )
    with pytest.raises(IncompatibleBackendError, match="one instruction at a time"):
        example.lower(program, timestep=4)


@pulse.kernel
def _spot_then_laser(a, b):
    spot = get_drive_line(a, line="spot0")
    laser = get_drive_line(a, b, line="laser")
    drive(spot, gaussian(800, 1.0, 100))
    sync(spot, laser)
    drive(laser, gaussian(800, 1.0, 100))


def test_two_lines_of_one_role_on_one_qudit_are_refused(example):
    from cudaq_pulse.controller import DriveLine

    box = pulse.Controller(
        clock_ghz=1.0,
        cycles_per_timestep=4,
        drive_lines=[DriveLine(range(2), broadcast=True, name="laser"), DriveLine(0, name="spot0")],
    )
    system = pulse.quantum_system("atom_array:2").replace(
        control_system=pulse.ControlSystem(controllers=[box])
    )
    exported = _spot_then_laser.lower(*system.qudits[0:2]).export_to_controller()
    with pytest.raises(IncompatibleBackendError, match="second drive line of qudit 0"):
        example.read_program(exported)


@pulse.classical(link="controller", max_latency_ns=100)
def _pick_wait(outcome: pulse.Bits) -> float:
    return 400.0 if outcome[0] else 80.0


@pulse.kernel
def _wait_on_answer(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    outcome = readout(readout_line, square(200, 0.05))
    wait_ns = _pick_wait.submit([outcome]).result()
    sync(drive_line, readout_line)
    wait(drive_line, wait_ns * pulse.ns, bounds=(80 * pulse.ns, 400 * pulse.ns))
    drive(drive_line, gaussian(40, 0.5, 10))


def test_a_register_wait_is_written_in_the_units_the_listing_states(example):
    backend = example.SequencerBackend()
    links = {"controller": pulse.Link(fixed_ns=4, feedback_ns=8)}
    scheduled = _wait_on_answer.lower(_system(backend, links).qudits[0])
    listing = backend.emit(scheduled.export_to_controller())
    # The register holds clock cycles; the channel counts 4-cycle timesteps.
    assert "wait_reg r2/4 min=20 max=100" in listing.channels["drive0"]
    assert "(times in timesteps)" in listing.text() and "(times in clock cycles)" in listing.text()
