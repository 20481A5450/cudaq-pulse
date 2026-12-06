# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Measure and React (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/measure_and_react.html?target=cat-qubits

Generated from docs/tutorials/measure_and_react.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% Outcomes and shots
import math

import numpy as np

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
            100.0,
            200.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
        1: PhysicalQudit(
            1,
            5.0e9,
            20.0,
            20.0,
            anharmonicity_hz=-200.0e6,
            label="ancilla",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        ),
    },
    residual_zz=[ResidualZZ((0, 1), 1.0e6)],
    model=OscillatorModel(levels={0: 20, 1: 2}),
)
storage, ancilla = system.qudit("storage"), system.qudit("ancilla")


@pulse.kernel
def measure_parity(mode, aux):
    storage_drive = get_drive_line(mode)
    ancilla_drive = get_drive_line(aux)
    ancilla_readout = get_readout_line(aux)
    push = square(20 * pulse.ns, 0.15)
    quarter_turn = square(20 * pulse.ns, (math.pi / 2) / 20)
    measurement = square(200 * pulse.ns, 0.05)

    drive(storage_drive, push)
    sync(storage_drive, ancilla_drive)
    drive(ancilla_drive, quarter_turn)
    wait(ancilla_drive, 480 * pulse.ns)
    drive(ancilla_drive, quarter_turn)
    sync(ancilla_drive, ancilla_readout)
    return readout(ancilla_readout, measurement)


result = pulse.simulate(
    measure_parity,
    storage,
    ancilla,
    shots_count=1000,
    seed=7,
)
records = np.asarray(result.records)

print("first five shots:", records[:5, 0].tolist())
print("fraction that read 1:", records.mean())

# Prints:
#   first five shots: [1, 1, 1, 1, 1]
#   fraction that read 1: 0.5


# %% Branch on the outcome
@pulse.kernel
def parity_and_reset(mode, aux):
    storage_drive = get_drive_line(mode)
    ancilla_drive = get_drive_line(aux)
    ancilla_readout = get_readout_line(aux)
    push = square(20 * pulse.ns, 0.15)
    quarter_turn = square(20 * pulse.ns, (math.pi / 2) / 20)
    flip = square(20 * pulse.ns, math.pi / 20)
    measurement = square(200 * pulse.ns, 0.05)

    drive(storage_drive, push)
    sync(storage_drive, ancilla_drive)
    drive(ancilla_drive, quarter_turn)
    wait(ancilla_drive, 480 * pulse.ns)
    drive(ancilla_drive, quarter_turn)
    sync(ancilla_drive, ancilla_readout)
    outcome = readout(ancilla_readout, measurement)

    sync(ancilla_drive, ancilla_readout)
    if outcome:
        drive(ancilla_drive, flip)

    sync(ancilla_drive, ancilla_readout)
    return readout(ancilla_readout, measurement)


result = pulse.simulate(
    parity_and_reset,
    storage,
    ancilla,
    shots_count=1000,
    seed=7,
)
records = np.asarray(result.records)
first, second = records.mean(axis=0)

print(f"parity readout read 1:  {first:.3f}")
print(f"second readout read 1:  {second:.3f}")
print(
    "ancilla in |0> at the end: "
    f"{result.level_populations(ancilla)[0]:.3f}"
)

# Prints:
#   parity readout read 1:  0.500
#   second readout read 1:  0.004
#   ancilla in |0> at the end: 0.994


# %% How the simulator follows both outcomes
for branch in result.branches:
    if branch.probability < 0.01:
        continue
    probability = round(branch.probability, 3)
    print(f"readouts {branch.levels}: {probability}")

# Prints:
#   readouts (0, 0): 0.5
#   readouts (1, 0): 0.494


# %% See the branch in the schedule
scheduled = parity_and_reset.lower(storage, ancilla)

print(f"{'kind':8} {'qudit':>5} {'start':>6} {'length':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {event.qudit:>5} {start:>6} {length:>6}")

# Prints:
#   kind     qudit  start length
#   drive        0      0     40
#   drive        1     40     40
#   wait         1     80    960
#   drive        1   1040     40
#   readout      1   1080    400
#   drive        1   1480     40
#   readout      1   1520    400


# %% With a controller's feedback latency
controller = pulse.Controller(feedback_latency_cycles=400)
control_system = pulse.ControlSystem(controllers=[controller])
controlled = system.replace(control_system=control_system)

compiled = pulse.compile(parity_and_reset, quantum_system=controlled)
delayed = compiled.lower(
    controlled.qudit("storage"), controlled.qudit("ancilla")
)

print(f"{'kind':8} {'qudit':>5} {'start':>6} {'length':>6}")
for event in delayed.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {event.qudit:>5} {start:>6} {length:>6}")

# Prints:
#   kind     qudit  start length
#   drive        0      0     40
#   drive        1     40     40
#   wait         1     80    960
#   drive        1   1040     40
#   readout      1   1080    400
#   drive        1   1880     40
#   readout      1   1920    400


for name, program in (
    ("no control system", scheduled),
    ("200 ns feedback", delayed),
):
    ready = pulse.simulate(program).level_populations(1)[0]
    print(f"{name:18} ancilla in |0> at the end: {ready:.4f}")

# Prints:
#   no control system  ancilla in |0> at the end: 0.9941
#   200 ns feedback    ancilla in |0> at the end: 0.9894
