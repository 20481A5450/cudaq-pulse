# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A program with coupling lines compiled for a control system, read by a
backend through the walk's tree (``backends._program_tree``): the lines
are the program's line table, the pulses are the schedule, and a backend
that plays coupling lines is given it while the exports keep refusing it."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import backends
from cudaq_pulse.controller import CouplingLine

from tests.test_coupling_lines_kernel import POLICIES, QS, A, D, detune
from tests.test_program_tree_coupling import Sequencer, as_rows, events, nodes_of, written_out

# One controller with both coupling lines, a delay on a's own; and the
# same lines on a second controller beside the drive lines' one.
ONE = pulse.ControlSystem(
    controllers=[
        pulse.Controller(drive_lines=[0, 1, 2, 3], readout_lines=[0, 1, 2, 3]).with_coupling_lines(
            [
                CouplingLine(0, amplitude_per_volt=0.52, max_volts=1.0, delay_ns=2.0),
                CouplingLine((0, 1)),
            ]
        )
    ]
)
TWO = pulse.ControlSystem(
    controllers=[
        pulse.Controller(drive_lines=[0, 1, 2, 3], readout_lines=[0, 1, 2, 3]),
        pulse.Controller().with_coupling_lines([CouplingLine(0), CouplingLine((0, 1))]),
    ]
)


@pytest.mark.parametrize(
    "system, policy",
    [
        pytest.param(ONE, "asap", marks=pytest.mark.level0),
        *[(ONE, policy) for policy in POLICIES[1:]],
        *[(TWO, policy) for policy in POLICIES],
    ],
    ids=lambda value: value if isinstance(value, str) else None,
)
def test_a_backend_reads_a_program_compiled_for_a_control_system(system, policy):
    lowered = pulse.compile(
        detune, quantum_system=QS, control_system=system, schedule=policy
    ).lower(A, D, 0.31)
    lines, nodes, definitions = backends._program_tree(Sequencer(), lowered)
    table = lowered.lines
    assert lines == [("coupling", (0,)), ("coupling", (0, 1)), ("drive", 0)]
    assert as_rows(lines) == [(line.role, line.qudits) for line in table]
    # The coupling lines are on the controller that declares them.
    coupling = 0 if system is ONE else 1
    assert [line.controller for line in table] == [coupling, coupling, 0]
    if system is ONE:
        assert (table[0].amplitude_per_volt, table[0].max_volts, table[0].delay_ns) == (
            0.52,
            1.0,
            2.0,
        )
    assert definitions == {}
    # Every pulse and wait where the schedule has it, a coupling drive of no tone.
    assert written_out(nodes) == events(lowered)
    assert [(n[2], n[3]) for n in nodes_of(nodes, ("drive",))] == [(0, -1), (2, 2), (1, -1)]
    # A backend without the opt-in is refused; the exports keep refusing it.
    with pytest.raises(backends.IncompatibleBackendError, match="does not play coupling lines"):
        backends._program_tree(Sequencer(coupling_lines=None), lowered)
    with pytest.raises(pulse.UnsupportedError, match="coupling line"):
        lowered.export_to_controller()
