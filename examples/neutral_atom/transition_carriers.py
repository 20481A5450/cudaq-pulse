#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""An atom of three levels, each of its transitions driven on a carrier of its own.

Demonstrates:
  - PhysicalQudit(0, None, ...) with no anharmonicity: no ladder, a carrier
    per transition
  - line.tone for the 0-1 transition, line.tones[(1, 2)] for the 1-2 one
  - each tone drives its transition alone, against the two-level closed form

Levels 0 and 1 are the qubit (an atom's two ground levels), level 2 its
Rydberg level. The 0-1 and the 1-2 transitions are driven by sources of
their own, so the quantum system states no frequency: every tone is an
offset from its transition's carrier, and 0 Hz is on resonance.

The numbers are illustrative, not those of a device.
"""

# [start atom]
# One atom: levels 0 and 1 the qubit, level 2 its Rydberg level
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, TransmonModel

RABI_HZ = 5.0e6  # the Rabi frequency of a drive of amplitude 1, on any transition
PI_NS = 100  # 1 / (2 RABI_HZ): a pi pulse at amplitude 1
atom = PhysicalQudit(
    0,
    None,  # no frequency: each transition has a carrier of its own
    t1_us={},
    t2_star_us={},
    label="atom",
    drive=Drive(amplitude_scale_rad_per_ns=2 * math.pi * RABI_HZ * 1e-9),
)
system = pulse.quantum_system(
    name="one-atom",
    clock_ghz=1.0,
    qudits={0: atom},
    model=TransmonModel(levels={0: 3}),
)
print(atom.frequency_hz)  # stated by no one: each transition's carrier is its own
print(system.transition_freq[0, 0, 1], system.transition_freq[0, 1, 2])  # 0 Hz from each carrier
# [end atom]


# [start drive]
# Each tone drives its own transition: line.tone the 0-1 one, line.tones[(1, 2)]
# the 1-2 one, both at 0 Hz from their carriers.
@pulse.kernel
def to_rydberg(q):
    line = get_drive_line(q)
    drive(line, square(PI_NS, 1.0))
    drive(line, square(PI_NS, 1.0), tone=line.tones[(1, 2)])


@pulse.kernel
def rydberg_tone(q, duration: int):
    line = get_drive_line(q)
    drive(line, square(duration, 1.0), tone=line.tones[(1, 2)])


def populations(kernel, *args, start=0):
    state = np.zeros(3, dtype=complex)
    state[start] = 1.0
    result = pulse.simulate(kernel, system.qudit("atom"), *args, initial_state=state)
    return np.array(result.level_populations())


for name, p, expected in (
    ("pi on 0-1, then pi on 1-2", populations(to_rydberg), [0.0, 0.0, 1.0]),
    ("pi on 1-2 alone, from 0", populations(rydberg_tone, PI_NS), [1.0, 0.0, 0.0]),
    ("pi/2 on 1-2, from 1", populations(rydberg_tone, PI_NS // 2, start=1), [0.0, 0.5, 0.5]),
):
    print(f"{name:26s} P(0, 1, 2) = {abs(p[0]):.4f} {abs(p[1]):.4f} {abs(p[2]):.4f}")
    # Each tone is a two-level Rabi rotation of its transition alone.
    assert np.allclose(p, expected, atol=1e-6)
# [end drive]
