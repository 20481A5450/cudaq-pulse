#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two atoms that meet only in their Rydberg levels: the blockade.

Demonstrates:
  - ResidualZZ((0, 1), rate_hz=V, levels=(2, 2)): the term 2 pi V |2, 2><2, 2|,
    which moves the pair state with both atoms in their Rydberg level 2 and
    no other
  - both atoms driven at once on their 1-2 tones: without the term each
    turns on its own; with it the pair cannot reach |2, 2> and turns between
    |1, 1> and the state with one atom in level 2, sqrt(2) times faster
  - the populations against the exact evolution of those three pair states

The numbers are illustrative, not those of a device.
"""

# [start pair]
# Two atoms, each with levels 0 and 1 the qubit and level 2 its Rydberg level
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, ResidualZZ, TransmonModel

# Each atom's 1-2 Rabi frequency, about 2 MHz: the pair, which turns sqrt(2)
# times as fast, makes half a turn in 175 ns.
PAIR_PI_NS = 175
OMEGA = math.pi / (math.sqrt(2) * PAIR_PI_NS)  # rad/ns
BLOCKADE_HZ = 50.0e6  # the shift of |2, 2>


def two_atoms(residual_zz):
    return pulse.quantum_system(
        name="two-atoms",
        clock_ghz=1.0,
        qudits={
            q: PhysicalQudit(
                q, None, t1_us={}, t2_star_us={}, drive=Drive(amplitude_scale_rad_per_ns=OMEGA)
            )
            for q in (0, 1)
        },
        model=TransmonModel(levels={0: 3, 1: 3}),
        residual_zz=residual_zz,
    )


blockaded = two_atoms([ResidualZZ((0, 1), rate_hz=BLOCKADE_HZ, levels=(2, 2))])
print(blockaded.residual_zz[0])
# [end pair]


# [start blockade]
# Both atoms start in level 1 and are driven at once on their 1-2 tones.
@pulse.kernel
def both_to_rydberg(a, b, duration: int):
    line_a, line_b = get_drive_line(a), get_drive_line(b)
    drive(line_a, square(duration, 1.0), tone=line_a.tones[(1, 2)])
    drive(line_b, square(duration, 1.0), tone=line_b.tones[(1, 2)])


def pair_populations(system, duration):
    """P(|1, 1>), P(one atom in level 2), P(|2, 2>); atom a is the least
    significant digit of a pair state's index."""
    start = np.zeros(9, dtype=complex)
    start[1 + 3 * 1] = 1.0
    a, b = system.qudits
    result = pulse.simulate(both_to_rydberg, a, b, duration, initial_state=start)
    p = np.real(np.diag(result.density_matrix))
    return p[1 + 3 * 1], p[1 + 3 * 2] + p[2 + 3 * 1], p[2 + 3 * 2]


def exact(duration, blockade_hz):
    """The same three populations from the three pair states alone."""
    g, v = OMEGA / 2, 2 * math.pi * blockade_hz * 1e-9
    h = np.array([[0.0, math.sqrt(2) * g, 0.0], [math.sqrt(2) * g, 0.0, math.sqrt(2) * g],
                  [0.0, math.sqrt(2) * g, v]])  # fmt: skip
    w, u = np.linalg.eigh(h)
    return np.abs(u @ (np.exp(-1j * w * duration) * u[0].conj())) ** 2


for name, system, v in (("no term", two_atoms([]), 0.0), ("blockade", blockaded, BLOCKADE_HZ)):
    found = pair_populations(system, PAIR_PI_NS)
    print(
        f"{name:8s} after {PAIR_PI_NS} ns: P(1,1) {found[0]:.4f}, "
        f"P(one in 2) {found[1]:.4f}, P(2,2) {found[2]:.4f}"
    )
    assert np.allclose(found, exact(PAIR_PI_NS, v), atol=1e-4)
# [end blockade]
