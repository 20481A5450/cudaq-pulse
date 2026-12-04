#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A static shift of one pair state: two transmons whose |2, 2> alone moves.

A tunable coupler near a two-excitation resonance can push the pair state
|2, 2> of two transmons while leaving |1, 1> almost where it was. A residual
ZZ entry with ``levels=(2, 2)`` says exactly that: the term
2 pi V |2><2| (x) |2><2| raises |2, 2> by h V and moves no other state. The
usual residual ZZ entry, without ``levels``, is V n_a n_b and moves every
state with both qudits excited.

Demonstrates:
  - ResidualZZ((0, 1), rate_hz=V, levels=(2, 2)) beside the usual ResidualZZ
  - the phase each pair state gains while the qudits idle, read from
    pulse.simulate against the closed form -2 pi V T for |2, 2> only
  - both entries on one pair, whose terms add
"""

import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import MicrowaveDrive, PhysicalQudit, ResidualZZ

LEVELS = 3
IDLE_NS = 200.0


def two_transmons(residual_zz):
    return pulse.quantum_system(
        name="transmon_pair",
        qudits={
            q: PhysicalQudit(
                q,
                frequency,
                0.0,
                0.0,
                anharmonicity_hz=-210.0e6,
                drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
            )
            for q, frequency in enumerate((4.9e9, 5.2e9))
        },
        residual_zz=residual_zz,
    )


@pulse.kernel
def idle(a, b, duration):
    wait(get_drive_line(a), duration)
    wait(get_drive_line(b), duration)


def pair_phases(residual_zz):
    """The phase each pair state |i, j> gains against |0, 0> while both qudits
    idle, beyond what it gains without *residual_zz*, by [i][j]."""
    # Every pair state at once, equally weighted; qudit a is the least
    # significant digit of the state's index.
    start = np.full(LEVELS * LEVELS, 1.0 / LEVELS, dtype=complex)
    rho = {}
    for name, entries in (("free", []), ("shifted", residual_zz)):
        qs = two_transmons(entries)
        a, b = qs.qudits
        program = pulse.compile(idle, quantum_system=qs).lower(a, b, IDLE_NS * pulse.ns)
        result = pulse.simulate(program, levels=LEVELS, initial_state=start, t_end=IDLE_NS)
        rho[name] = result.density_matrix[:, 0]
    return np.angle(rho["shifted"] / rho["free"]).reshape(LEVELS, LEVELS).T


def show(title, phases, unit_hz):
    unit = -2.0 * math.pi * unit_hz * IDLE_NS * 1e-9
    print(f"{title} (in units of -2 pi ({unit_hz / 1e6:+.2f} MHz) ({IDLE_NS:.0f} ns)):")
    print("           b=0    b=1    b=2")
    for i, row in enumerate(phases / unit):
        print(f"    a={i}  " + "  ".join(f"{x:+.3f}" for x in row))


# Only |2, 2> moves: a coupler resonance pushes it down by 1.5 MHz.
V_22 = -1.5e6
shift_22 = ResidualZZ((0, 1), rate_hz=V_22, levels=(2, 2))
only_22 = pair_phases([shift_22])
show("levels=(2, 2)", only_22, V_22)
expected = np.zeros((LEVELS, LEVELS))
expected[2, 2] = -2.0 * math.pi * V_22 * IDLE_NS * 1e-9
assert np.allclose(only_22, expected, atol=1e-6)

# The usual residual ZZ of the pair, 40 kHz, moves |i, j> by i j times it.
V_ZZ = 40.0e3
usual = pair_phases([ResidualZZ((0, 1), rate_hz=V_ZZ)])
show("\nwithout levels", usual, V_ZZ)
i, j = np.indices((LEVELS, LEVELS))
assert np.allclose(usual, -2.0 * math.pi * V_ZZ * IDLE_NS * 1e-9 * i * j, atol=1e-6)

# Both entries on one pair: their terms add.
both = pair_phases([ResidualZZ((0, 1), rate_hz=V_ZZ), shift_22])
assert np.allclose(both, usual + only_22, atol=1e-6)
print(
    f"\nboth entries: |2, 2> gains {both[2, 2]:+.4f} rad = {usual[2, 2]:+.4f} + {only_22[2, 2]:+.4f}"
)
