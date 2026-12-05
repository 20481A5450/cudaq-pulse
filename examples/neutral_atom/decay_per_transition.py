#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Decay and dephasing of an atom's levels, stated transition by transition.

Demonstrates:
  - t1_us as a mapping {(from, to): us}: the Rydberg level decays into both
    ground levels, each at its own rate
  - t2_star_us as a mapping {(lower, upper): us}: each coherence its own T2*
  - a pair that is not stated dephases through the stated pairs that join
    its levels; stating every pair of a group says how their noise is shared

An atom's levels are not a ladder: its Rydberg level 2 decays to level 0 and
to level 1, and nothing climbs from 0 to 1 to 2. So the atom states its
decay per transition, and the simulator applies exactly what is stated.

The numbers are illustrative (short, so the example runs in a moment), not
those of a device.
"""

# [start decay]
# The Rydberg level decays to each ground level in 4 us: it lives 2 us.
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, TransmonModel

T1_US = {(2, 0): 4.0, (2, 1): 4.0}
IDLE_US = 1.0


def one_atom(t2_star_us):
    atom = PhysicalQudit(
        0,
        None,
        t1_us=T1_US,
        t2_star_us=t2_star_us,
        label="atom",
        drive=Drive(amplitude_scale_rad_per_ns=0.03),
    )
    return pulse.quantum_system(
        name="one-atom", clock_ghz=1.0, qudits={0: atom}, model=TransmonModel(levels={0: 3})
    )


@pulse.kernel
def idle(q):
    wait(get_drive_line(q), IDLE_US * pulse.us)


def after_idle(system, state):
    return pulse.simulate(idle, system.qudit("atom"), initial_state=state).density_matrix


rho = after_idle(one_atom({(0, 1): 4.0, (1, 2): 2.0}), np.array([0, 0, 1], dtype=complex))
p = np.real(np.diag(rho))
left = math.exp(-IDLE_US * sum(1 / t for t in T1_US.values()))
print(f"after {IDLE_US:g} us from level 2: P(0, 1, 2) = {p[0]:.4f} {p[1]:.4f} {p[2]:.4f}")
print(f"closed form: P(2) = {left:.4f}, P(0) = P(1) = {(1 - left) / 2:.4f}")
assert np.allclose(p, [(1 - left) / 2, (1 - left) / 2, left], atol=1e-6)
# [end decay]


# [start dephasing]
# Each coherence |rho_jk| falls at 1 / T2* of its pair: the pure dephasing of
# the pair plus half the decay out of its two levels.
def coherences(t2_star_us):
    rho = after_idle(one_atom(t2_star_us), np.full(3, 1 / math.sqrt(3), dtype=complex))
    return {pair: abs(rho[pair]) * 3 for pair in ((0, 1), (1, 2), (0, 2))}


out_of = {0: 0.0, 1: 0.0, 2: sum(1 / t for t in T1_US.values())}  # decay out of each level, 1/us


def closed_form(pure):
    return {
        (j, k): math.exp(-IDLE_US * (pure[j, k] + (out_of[j] + out_of[k]) / 2))
        for j, k in ((0, 1), (1, 2), (0, 2))
    }


# Pairs (0, 1) and (1, 2) stated, each with a pure rate of 0.25 / us: (0, 2)
# is not, and dephases at the sum of their pure rates.
chain = coherences({(0, 1): 4.0, (1, 2): 2.0})
# Every pair of the group stated: (0, 2) at a T2* of its own, here the law of
# a ladder (noise that moves level 2 twice as far as level 1).
group = coherences({(0, 1): 4.0, (1, 2): 2.0, (0, 2): 0.8})
for name, found, pure in (
    ("(0, 1) and (1, 2) stated", chain, {(0, 1): 0.25, (1, 2): 0.25, (0, 2): 0.5}),
    ("every pair stated", group, {(0, 1): 0.25, (1, 2): 0.25, (0, 2): 1.0}),
):
    expected = closed_form(pure)
    print(f"{name}: " + ", ".join(f"|rho{j}{k}| {found[j, k]:.4f}" for j, k in found))
    assert all(abs(found[pair] - expected[pair]) < 1e-6 for pair in found)
# [end dephasing]
