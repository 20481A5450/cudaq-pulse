# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budgeting a Round's Errors from Coherence and Readout (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/error_budget.html?target=cat-qubits

Generated from docs/tutorials/error_budget.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The round and its idle time
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
    ResidualZZ,
)

system = pulse.quantum_system(
    name="mode-and-ancilla",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            1000.0,
            2000.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            5.0e9,
            50.0,
            30.0,
            anharmonicity_hz=-200.0e6,
            label="ancilla",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    },
    residual_zz=[ResidualZZ((0, 1), 1.0e6)],
    model=OscillatorModel(levels={0: 20, 1: 2}),
)
names = {q.index: q.label for q in system.physical_qudits.values()}
storage, ancilla = system.qudit("storage"), system.qudit("ancilla")
quarter_ns, wait_ns = 20.0, 480.0


@pulse.kernel
def check(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    rate = (math.pi / 2) / quarter_ns
    quarter = square(quarter_ns * pulse.ns, rate)

    drive(s, square(40 * pulse.ns, 0.05))
    drive(d, quarter)
    sync(s, d)
    wait(d, wait_ns * pulse.ns)
    drive(d, quarter)

    sync(s, d, r)
    odd = readout(r, square(200 * pulse.ns, 0.05))
    sync(d, r)
    if odd:
        drive(d, square(2 * quarter_ns * pulse.ns, rate))


program = check.lower(storage, ancilla)
print(program.exposure)

# Prints:
#   qudit  loop  rounds  cycles  drive  readout  idle  idle %  exact     decay  dephasing
#       0     -       1    1560     80        0  1480    94.9    yes  7.40e-04   0.00e+00
#       1     -       1    1560     80      400  1080    69.2     no  1.07e-02   6.26e-03


# %% A budget per qubit
def budget(program, system):
    """Per qudit: idle decay, idle dephasing, the pulse-time bound and
    readout error."""
    clock_ghz = system.clock_ghz
    rows = {}
    for row in program.exposure:
        qudit = system.physical_qudits[row.qudit]
        busy_us = (
            (row.drive_cycles + row.readout_cycles) / clock_ghz / 1000
        )
        pulses = -math.expm1(-busy_us / qudit.t1_us)
        reads = 0.0
        confusion = getattr(qudit.readout, "confusion", None)
        if row.readout_cycles and confusion is not None:
            reads = max(1 - confusion[0][0], 1 - confusion[1][1])
        rows[qudit.label] = (row.decay, row.dephasing, pulses, reads)
    return rows


rows = budget(program, system)
print(
    f"{'qudit':7} {'decay':>9} {'dephase':>9} "
    f"{'pulses':>9} {'readout':>9} {'sum':>9}"
)
for label, parts in rows.items():
    print(
        f"{label:7}"
        + "".join(f" {part:9.2e}" for part in parts)
        + f" {sum(parts):9.2e}"
    )

# Prints:
#   qudit       decay   dephase    pulses   readout       sum
#   storage  7.40e-04  0.00e+00  4.00e-05  0.00e+00  7.80e-04
#   ancilla  1.07e-02  6.26e-03  4.79e-03  0.00e+00  2.18e-02


# %% A slower control system
for feedback_ns in (100, 400):
    controller = pulse.Controller(
        feedback_latency_cycles=round(2 * feedback_ns)
    )
    slower = system.replace(
        control_system=pulse.ControlSystem(controllers=[controller])
    )
    longer = check.lower(
        slower.qudit("storage"), slower.qudit("ancilla")
    )
    mode = next(
        r for r in longer.exposure if names[r.qudit] == "storage"
    )
    print(
        f"{feedback_ns} ns of feedback: {float(longer.duration):g} ns, "
        f"storage decay {mode.decay:.2e}"
    )

# Prints:
#   100 ns of feedback: 880 ns, storage decay 8.40e-04
#   400 ns of feedback: 1180 ns, storage decay 1.14e-03


# %% Many rounds
@pulse.kernel
def rounds_of(rounds: int, mode, aux):
    for _ in range(rounds):
        check(mode, aux)


many = rounds_of.lower(100, storage, ancilla)
for row in many.exposure:
    if names[row.qudit] == "storage":
        at_least_once = 1 - (1 - row.decay) ** row.rounds
        print(
            f"storage, loop {row.loop}: {row.rounds} rounds, "
            f"{row.decay:.2e} a round, "
            f"{at_least_once:.2f} at least once"
        )

# Prints:
#   storage, loop None: 1 rounds, 2.00e-05 a round, 0.00 at least once
#   storage, loop 0: 100 rounds, 7.20e-04 a round, 0.07 at least once


# %% Check the idle error against a simulation
import numpy as np

idle_cycles = next(
    r.idle_cycles
    for r in program.exposure
    if names[r.qudit] == "storage"
)
idle_ns = idle_cycles / system.clock_ghz


@pulse.kernel
def hold(mode, wait_ns: float):
    wait(get_drive_line(mode), wait_ns * pulse.ns)


beta, levels = 2.0, 20
amplitudes = np.array(
    [beta**k / math.sqrt(math.factorial(k)) for k in range(levels)]
)
start = amplitudes / np.linalg.norm(amplitudes)
number = np.diag(np.arange(levels, dtype=float))

held = hold.lower(storage, idle_ns)
rho = pulse.simulate(held, initial_state=start).density_matrix
lost = beta**2 - float(np.real(np.trace(rho @ number)))
print(
    f"idle {idle_ns:g} ns: "
    f"n x exposure {beta**2 * held.exposure[0].decay:.4e}, "
    f"simulated {lost:.4e}"
)

# Prints:
#   idle 740 ns: n x exposure 2.9589e-03, simulated 2.9591e-03
