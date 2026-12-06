# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Several Qubits: Registers, Sync and Scheduling (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/several_qubits.html?target=cat-qubits

Generated from docs/tutorials/several_qubits.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A register of qubits
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

system = pulse.quantum_system(
    name="three-storage-modes",
    qudits={
        k: PhysicalQudit(
            k,
            frequency_hz,
            0.0,
            0.0,
            label=f"S{k + 1}",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
        for k, frequency_hz in enumerate((4.0e9, 4.2e9, 4.4e9))
    },
    model=OscillatorModel(levels={0: 8, 1: 8, 2: 8}),
)
data = system.qudits[0:3]


@pulse.kernel
def displace_all(qudits):
    for qudit in qudits:
        drive_line = get_drive_line(qudit)
        drive(drive_line, square(20 * pulse.ns, 0.1))


scheduled = displace_all.lower(data)

print(f"{'kind':6} {'qudit':>5} {'start':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    print(f"{event.kind:6} {event.qudit:>5} {start:>6}")

# Prints:
#   kind   qudit  start
#   drive      0      0
#   drive      1      0
#   drive      2      0


result = pulse.simulate(displace_all, data)
for qudit in data:
    label = system.physical_qudits[qudit.index].label
    levels = result.level_populations(qudit)
    photons = sum(n * population for n, population in enumerate(levels))
    print(f"{label} mean photon number: {photons:.3f}")

# Prints:
#   S1 mean photon number: 1.000
#   S2 mean photon number: 1.000
#   S3 mean photon number: 1.000


# %% Line pulses up with sync
@pulse.kernel
def uneven(first, second):
    first_drive = get_drive_line(first)
    second_drive = get_drive_line(second)
    first_readout = get_readout_line(first)
    second_readout = get_readout_line(second)
    push = square(20 * pulse.ns, 0.1)
    count = square(200 * pulse.ns, 0.05)

    for _ in range(3):
        drive(first_drive, push)
    drive(second_drive, push)

    # Both readouts start after the last pulse.
    sync(first_drive, second_drive, first_readout, second_readout)
    readout(first_readout, count)
    readout(second_readout, count)


# %% Two scheduling policies
for policy in ("alap", "asap"):
    compiled = pulse.compile(uneven, schedule=policy)
    program = compiled.lower(data[0], data[1])
    starts = []
    for event in program.schedule:
        if event.qudit == 1 and event.kind == "drive":
            starts.append(event.start_cycles)
    print(f"{policy}: second mode's pulse at cycle {starts}")

# Prints:
#   alap: second mode's pulse at cycle [80]
#   asap: second mode's pulse at cycle [0]


# %% Two coupled qubits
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

# Prints:
#   chi, exact energies: -2.5074 MHz
#   chi, formula:        -2.5600 MHz


# %% A Ramsey sequence sees it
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

# Prints:
#   chi, simulated Ramsey: -2.5078 MHz
