# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop kept rolled lists a change of a tone's phase or frequency where the
loop written out lists it, with and without passes: after a pulse in one
arm of a branch written before the change, not at the start of the round.
"""

from __future__ import annotations

import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import controller
from cudaq_pulse.classical import Link

from tests._handles import Q, ladder_target

ONE = pulse.ControlSystem(links={"fb": Link(fixed_ns=4, feedback_ns=8)})
PASSES = pytest.mark.parametrize("passes", [None, []], ids=["default passes", "no passes"])


@pulse.classical(link="fb", max_latency_ns=200, latency_mode="blocking")
def waited(bits: pulse.Bits) -> bool:
    return bool(bits[0])


def _two_controllers():
    system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
            pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
        ],
        links={"fb": Link(fixed_ns=10, per_controller=True)},
    )
    return ladder_target(4, control_system=system)


def _lowered(body, threshold, passes, *values, two=None):
    options = {} if passes is None else {"passes": passes}
    kernel = pulse.kernel(body, unroll_threshold=threshold)
    if two is None:
        return pulse.compile(kernel, control_system=ONE, **options).lower(Q[0], Q[1], *values)
    compiled = pulse.compile(kernel, quantum_system=two, **options)
    return compiled.lower(two.qudits[0], two.qudits[2], *values)


def _said(export) -> list[tuple]:
    """What the export says of each drive and each tone update, in the order
    it lists them: cycle, line, phase to nine places, frequency, and whether
    it is under a condition."""
    return [
        (
            event["kind"],
            event["start_cycles"],
            event["line"],
            round(event.get("phase_rad") or 0.0, 9),
            event.get("frequency_hz"),
            bool(event.get("conditions")),
        )
        for event in export["events"]
        if event["kind"] in ("drive", "frame_update")
    ]


def change_after_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(db, square(40, 0.2))
        shift_phase(db.tone, 0.25)


@pytest.mark.level0
@PASSES
@pytest.mark.parametrize("rounds", [1, 3])
def test_a_kept_loop_lists_a_change_after_the_conditional_drive_before_it(passes, rounds):
    kept = _lowered(change_after_a_conditional_drive, 0, passes, rounds)
    written_out = _lowered(change_after_a_conditional_drive, 1000, passes, rounds)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    flat = kept.export_to_controller(version=1)
    assert _said(flat) == _said(written_out.export_to_controller(version=1))
    assert _said(controller.unroll(kept.export_to_controller(version=2))) == _said(flat)
    # In each round the drive, at the phase the rounds before left, then the
    # change, where the drive ends.
    played = [row for row in _said(flat) if row[0] == "drive"]
    changed = [row for row in _said(flat) if row[0] == "frame_update"]
    assert [row[3] for row in played] == [0.25 * k for k in range(rounds)]
    assert [row[1] for row in changed] == [row[1] + 40 for row in played]
    assert [row[3] for row in changed] == [0.25 * (k + 1) for k in range(rounds)]


def _generated(seed: int, inside: bool = False) -> str:
    """The text of a kernel ``k(a, b)`` whose loop has, in each round, a
    drive in one arm of a branch and a change of that drive's tone after
    the branch, drawn from *seed*. The branch is on the round's measurement
    or on an answer waited for before the loop; with *inside*, on an answer
    waited for in the round."""
    rng = random.Random(seed)
    line = rng.choice(["da", "db"])
    change = rng.choice(["shift_phase({}.tone, 0.25)", "shift_frequency({}.tone, 1e6)"])
    before = []
    test = "m"
    if not inside and rng.random() < 0.5:
        before = [
            "m0 = readout(rb, square(100, 0.05))",
            "f = waited.submit([m0]).result()",
            f"sync({line}, rb)",
        ]
        test = rng.choice(["m", "f"])
    # No drive opens a round: it would take the change of the round before,
    # which a kept loop then lists as well and the loop written out does not.
    body = [f"m = readout(rb, square({rng.choice([100, 200])}, 0.05))"]
    if inside:
        body += ["f = waited.submit([m]).result()", f"sync({line}, rb)"]
        test = "f"
    elif rng.random() < 0.5:
        body.append(f"sync({line}, rb)")
    body += [f"if {test}:", f"    drive({line}, square(40, 0.2))", change.format(line)]
    if rng.random() < 0.4:
        body.append(f"drive({line}, square(20, 0.1))")
    lines = [
        "def k(a, b):",
        "    da = get_drive_line(a)",
        "    db = get_drive_line(b)",
        "    rb = get_readout_line(b)",
        *(f"    {text}" for text in before),
        f"    for _ in range({rng.randint(1, 4)}):",
        *(f"        {text}" for text in body),
    ]
    return "\n".join(lines) + "\n"


def _differences(seed: int, passes, inside: bool = False) -> list[str]:
    """Where the kernel of *seed* kept rolled says another thing of its
    drives and tone updates than written out: on one controller, in both
    formats, and in each part on two controllers."""
    scope = {"pulse": pulse, "waited": waited}
    exec(compile(_generated(seed, inside), f"<generated {seed}>", "exec"), scope)  # noqa: S102
    found = []
    kept = _lowered(scope["k"], 0, passes)
    written_out = _lowered(scope["k"], 1000, passes)
    flat = _said(kept.export_to_controller(version=1))
    if flat != _said(written_out.export_to_controller(version=1)):
        found.append("kept against written out")
    if _said(controller.unroll(kept.export_to_controller(version=2))) != flat:
        found.append("rolled format against flat")
    two = _two_controllers()
    try:
        kept = _lowered(scope["k"], 0, passes, two=two)
        written_out = _lowered(scope["k"], 1000, passes, two=two)
    except pulse.PulseError:
        return found
    for part in (0, 1):
        if _said(kept.export_to_controller(version=1, controller=part)) != _said(
            written_out.export_to_controller(version=1, controller=part)
        ):
            found.append(f"controller {part}")
    return found


@PASSES
def test_generated_kept_loops_say_what_the_loops_written_out_say(passes):
    wrong = {seed: found for seed in range(40) if (found := _differences(seed, passes))}
    assert not wrong, {seed: _generated(seed) for seed in wrong}


@pytest.mark.level2
@PASSES
def test_generated_kept_loops_say_what_the_loops_written_out_say_for_four_hundred(passes):
    wrong = {seed: found for seed in range(40, 400) if (found := _differences(seed, passes))}
    assert not wrong


# ── The same program, simulated ─────────────────────────────────────────────


def retunes_after_a_conditional_drive(a, b, rounds: int):
    db = get_drive_line(b)
    rb = get_readout_line(b)
    for _ in range(rounds):
        m = readout(rb, square(200, 0.05))
        if m:
            drive(db, square(40, 0.2))
        shift_frequency(db.tone, 1e6)
    drive(db, square(40, 0.2))


@PASSES
def test_a_kept_loop_that_retunes_after_a_conditional_drive_simulates_as_written_out(passes):
    import numpy as np

    kept = _lowered(retunes_after_a_conditional_drive, 0, passes, 3)
    written_out = _lowered(retunes_after_a_conditional_drive, 1000, passes, 3)
    assert "scf.for" in kept.mlir() and "scf.for" not in written_out.mlir()
    # Where the tone is retuned decides the phase it has gained at every
    # later drive: the state after the program, not only the listing.
    assert _said(kept.export_to_controller(version=1)) == _said(
        written_out.export_to_controller(version=1)
    )
    np.testing.assert_allclose(
        pulse.simulate(kept).density_matrix,
        pulse.simulate(written_out).density_matrix,
        atol=1e-9,
    )
