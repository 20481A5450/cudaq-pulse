# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Budgeting a Round's Errors from Coherence and Readout (Transmons): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/error_budget.html?target=transmons

Generated from docs/tutorials/error_budget.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The round and its idle time
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS


def qpu(feedback_ns):
    """transmon_surface17 under a controller with this much feedback
    latency."""
    controller = pulse.Controller(
        feedback_latency_cycles=round(2 * feedback_ns)
    )
    control_system = pulse.ControlSystem(controllers=[controller])
    return pulse.quantum_system("transmon_surface17").replace(
        control_system=control_system
    )


system = qpu(100)
names = {q.index: q.label for q in system.physical_qudits.values()}
cz_ns = max(
    c.get_calibration(pulse.gates.CZ).duration_ns
    for c in system.couplings
)


@pulse.kernel
def check(ancilla, *data):
    a = get_drive_line(ancilla)
    r = get_readout_line(ancilla)
    lines = [get_drive_line(q) for q in data]
    half = a.get_calibration(pulse.gates.X90)

    drive(a, half)
    for line in lines:
        sync(a, line)
        wait(a, cz_ns * pulse.ns)
        wait(line, cz_ns * pulse.ns)
        sync(a, line)
    drive(a, half)
    for line in lines:
        drive(line, line.get_calibration(pulse.gates.X))

    sync(a, r)
    outcome = readout(r, r.get_calibration(pulse.gates.READOUT))
    sync(a, r)
    if outcome:
        drive(a, a.get_calibration(pulse.gates.X))


def round_on(system):
    """The round, lowered for Z2 and its data qubits on *system*."""
    ancilla = system.qudit("Z2")
    data = [
        system.qudit(names[d])
        for layer in CZ_LAYERS
        for a, d in layer
        if a == ancilla.index
    ]
    return check.lower(ancilla, *data)


program = round_on(system)
print(program.exposure)

# Prints:
#   qudit  loop  rounds  cycles  drive  readout  idle  idle %  exact     decay  dephasing
#       3     -       1    1624     80        0  1544    95.1    yes  1.29e-02   1.94e-03
#       4     -       1    1624     80        0  1544    95.1    yes  2.37e-02   2.37e-03
#       6     -       1    1624     80        0  1544    95.1    yes  2.12e-02   0.00e+00
#       7     -       1    1624     80        0  1544    95.1    yes  2.31e-02   3.48e-03
#      14     -       1    1624    160      400  1064    65.5     no  1.24e-02   4.90e-03


# %% A budget per qubit
import math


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
    f"{'qudit':5} {'decay':>9} {'dephase':>9} "
    f"{'pulses':>9} {'readout':>9} {'sum':>9}"
)
for label, parts in rows.items():
    print(
        f"{label:5}"
        + "".join(f" {part:9.2e}" for part in parts)
        + f" {sum(parts):9.2e}"
    )

# Prints:
#   qudit     decay   dephase    pulses   readout       sum
#   D4     1.29e-02  1.94e-03  6.74e-04  0.00e+00  1.55e-02
#   D5     2.37e-02  2.37e-03  1.24e-03  0.00e+00  2.73e-02
#   D7     2.12e-02  0.00e+00  1.11e-03  0.00e+00  2.23e-02
#   D8     2.31e-02  3.48e-03  1.21e-03  0.00e+00  2.77e-02
#   Z2     1.24e-02  4.90e-03  6.54e-03  1.32e-03  2.51e-02


# %% A slower control system
for feedback_ns in (100, 400):
    slower = qpu(feedback_ns)
    longer = round_on(slower)
    data_rows = [
        r for r in longer.exposure if names[r.qudit].startswith("D")
    ]
    mean = sum(r.decay for r in data_rows) / len(data_rows)
    print(
        f"{feedback_ns} ns of feedback: {float(longer.duration):g} ns, "
        f"mean data decay {mean:.2e}"
    )

# Prints:
#   100 ns of feedback: 812 ns, mean data decay 2.02e-02
#   400 ns of feedback: 1112 ns, mean data decay 2.80e-02


# %% Many rounds
@pulse.kernel
def rounds_of(rounds: int, ancilla, *data):
    for _ in range(rounds):
        check(ancilla, *data)


z2 = system.qudit("Z2")
data = [
    system.qudit(names[d])
    for layer in CZ_LAYERS
    for a, d in layer
    if a == z2.index
]
many = rounds_of.lower(100, z2, *data)
for row in many.exposure:
    if names[row.qudit] == "D5":
        at_least_once = 1 - (1 - row.decay) ** row.rounds
        print(
            f"D5, loop {row.loop}: {row.rounds} rounds, "
            f"{row.decay:.2e} a round, "
            f"{at_least_once:.2f} at least once"
        )

# Prints:
#   D5, loop None: 1 rounds, 2.37e-02 a round, 0.02 at least once
#   D5, loop 0: 99 rounds, 2.37e-02 a round, 0.91 at least once


# %% Check the idle error against a simulation
d5 = system.qudit("D5")
idle_cycles = next(
    r.idle_cycles for r in program.exposure if names[r.qudit] == "D5"
)
idle_ns = idle_cycles / system.clock_ghz


@pulse.kernel
def hold(qudit, wait_ns: float):
    wait(get_drive_line(qudit), wait_ns * pulse.ns)


held = hold.lower(d5, idle_ns)
decay = held.exposure[0].decay
thermal = system.physical_qudits[d5.index].thermal_population
relaxed = pulse.simulate(
    held, initial_state=[0.0, 1.0], levels=2
).level_population(0)
print(
    f"idle {idle_ns:g} ns: decay {decay:.4e}, "
    f"(1 - p) x decay {(1 - thermal) * decay:.4e}"
)
print(f"simulated P(0): {relaxed:.4e}")

# Prints:
#   idle 772 ns: decay 2.3690e-02, (1 - p) x decay 2.3050e-02
#   simulated P(0): 2.3050e-02
