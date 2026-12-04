#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""How fast a drive line's output may change: an optical modulator's rise.

Demonstrates:
  - DriveLine(0, max_slew_per_ns=...): the most a drive's envelope may change
    in one ns on the line
  - a square pulse refused at compile time with a ControllerLimitError that
    names the line, the step and the limit
  - a Gaussian of the same area that rises slowly enough, kept

The light that drives an atom passes a modulator whose output takes time to
rise and fall, so the line states how fast its output may change and the
compiler refuses a drive that steps faster. The numbers are illustrative,
not those of a device.
"""

# [start line]
# One atom whose drive line changes by at most 0.01 of full scale per ns
import math

import cudaq_pulse as pulse
from cudaq_pulse.controller import ControllerLimitError, DriveLine
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, TransmonModel

system = pulse.quantum_system(
    name="one-atom",
    clock_ghz=1.0,
    qudits={
        0: PhysicalQudit(
            0, None, t1_us={}, t2_star_us={}, drive=Drive(amplitude_scale_rad_per_ns=0.05)
        )
    },
    model=TransmonModel(levels={0: 3}),
)
laser = DriveLine(0, max_slew_per_ns=0.01)
modulator = pulse.ControlSystem(
    controllers=[pulse.Controller(drive_lines=[laser], readout_lines=[0])]
)
(atom,) = system.qudits
print(laser.max_slew_per_ns)
# [end line]


# [start slew]
# A square steps from idle to its amplitude in one sample: 0.1 per ns.
@pulse.kernel
def square_pulse(q):
    drive(get_drive_line(q), square(200, 0.1))


# A Gaussian of the same area rises over tens of ns.
SIGMA = 40.0
AMPLITUDE = 0.1 * 200 / (SIGMA * math.sqrt(2 * math.pi))


@pulse.kernel
def gaussian_pulse(q):
    drive(get_drive_line(q), gaussian(320, AMPLITUDE, SIGMA))


try:
    pulse.compile(square_pulse, quantum_system=system, control_system=modulator).lower(atom)
    raise AssertionError("the square was kept")
except ControllerLimitError as error:
    print(error.violations[0])
    (refused,) = error.exceeded  # one entry: the line, its limit and the largest step
    assert refused["limit"] == "max_slew_per_ns" and refused["value"] == 0.1

kept = pulse.compile(gaussian_pulse, quantum_system=system, control_system=modulator).lower(atom)
print(f"the Gaussian, amplitude {AMPLITUDE:.3f}: compiled, {float(kept.duration):g} ns")
# [end slew]
