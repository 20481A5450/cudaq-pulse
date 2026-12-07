#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The dispersive shift of a storage mode by a transmon ancilla.

Demonstrates:
  - A transmon and a linear mode coupled by exchange
  - chi from an exact diagonalization in numpy and from the perturbative formula
  - chi measured in simulation by a Ramsey of the mode, the transmon in each level

An exchange coupling between a transmon and a detuned linear mode moves the
mode's frequency with the transmon's level: by chi between the transmon in
``|0>`` and in ``|1>``, with ``chi = E11 - E10 - E01 + E00``, the number a
``ResidualZZ`` entry takes as its ``rate_hz`` (part of the literature calls
half of it chi). A cat qubit's photon-number parity is read through this
shift. Here a Ramsey of the mode, with the transmon in each level, measures
chi, and the example compares it with chi from an exact diagonalization in
numpy and with the perturbative formula
``chi = 2 g^2 alpha / (Delta (Delta + alpha))``.

The numbers are illustrative (those of the physics tests' references), not
those of a device.
"""

# [start system]
# A transmon (5 levels) and a mode (12 levels), coupled by exchange
import cmath
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    Coupling,
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

F_Q, ALPHA, F_R, G = 6.0e9, -250.0e6, 7.0e9, 80.0e6
NQ, NR = 5, 12
system = pulse.quantum_system(
    name="transmon-and-mode",
    qudits={
        0: PhysicalQudit(
            0,
            F_Q,
            0.0,
            0.0,
            anharmonicity_hz=ALPHA,
            label="ancilla",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            F_R,
            0.0,
            0.0,
            label="mode",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    },
    couplings=[Coupling((0, 1), G)],
    model=OscillatorModel(levels={0: NQ, 1: NR}),
)
ancilla, mode = system.qudit("ancilla"), system.qudit("mode")
# [end system]


# [start exact chi]
# chi from the exact energies, in numpy: the dressed states that are
# most like |transmon level, photons>, and chi = E11 - E10 - E01 + E00.
a_q = np.kron(np.diag(np.sqrt(np.arange(1, NQ)), 1), np.eye(NR))
a_r = np.kron(np.eye(NQ), np.diag(np.sqrt(np.arange(1, NR)), 1))
n_q, n_r = a_q.T @ a_q, a_r.T @ a_r
hamiltonian = (
    F_Q * n_q
    + ALPHA / 2 * n_q @ (n_q - np.eye(NQ * NR))
    + F_R * n_r
    + G * (a_q.T @ a_r + a_q @ a_r.T)
)
energies, vectors = np.linalg.eigh(hamiltonian)


def dressed(level: int, photons: int) -> float:
    return energies[np.argmax(np.abs(vectors[level * NR + photons, :]))]


chi_exact = (
    dressed(1, 1) - dressed(1, 0) - dressed(0, 1) + dressed(0, 0)
)
delta = F_Q - F_R
chi_formula = 2 * G**2 * ALPHA / (delta * (delta + ALPHA))
print(f"chi, exact energies: {chi_exact / 1e6:.4f} MHz")
print(f"chi, formula:        {chi_formula / 1e6:.4f} MHz")
# [end exact chi]


# [start ramsey]
# A Ramsey of the mode: (|0> + |1>) / sqrt(2) photons, the transmon in
# |k>, idle for T; the mode's coherence turns 2 pi chi T more with the
# transmon in |1>.
T_NS = 500.0


@pulse.kernel
def idle(q, m, wait_ns: float):
    wait(get_drive_line(q), wait_ns * pulse.ns)
    wait(get_drive_line(m), wait_ns * pulse.ns)


phases = []
for k in (0, 1):
    # Digit 0 of the state index is the transmon, digit 1 the mode.
    psi = np.zeros(NQ * NR, dtype=complex)
    psi[k] = psi[k + NQ] = 1.0 / math.sqrt(2.0)
    rho = pulse.simulate(
        idle,
        ancilla,
        mode,
        T_NS,
        levels={0: NQ, 1: NR},
        initial_state=psi,
    ).density_matrix
    phases.append(cmath.phase(rho[k, k + NQ]))
conditional = (phases[1] - phases[0] + math.pi) % (
    2 * math.pi
) - math.pi
turns = round(
    (2 * math.pi * chi_exact * T_NS * 1e-9 - conditional)
    / (2 * math.pi)
)
chi_ramsey = (conditional + 2 * math.pi * turns) / (
    2 * math.pi * T_NS * 1e-9
)
print(f"chi, simulated Ramsey: {chi_ramsey / 1e6:.4f} MHz")
assert abs(chi_ramsey / chi_exact - 1) < 1e-3
assert abs(chi_formula / chi_exact - 1) < 0.03
# [end ramsey]
