# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sizing a Simulation Before It Runs (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/simulation_size.html?target=cat-qubits

Generated from docs/tutorials/simulation_size.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% What is simulated
import math

import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
    ResidualZZ,
    SimulationModel,
)


def mode_and_ancilla(levels):
    """A storage mode cut off at *levels* and a two-level ancilla."""
    return pulse.quantum_system(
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
        model=OscillatorModel(levels={0: levels, 1: 2}),
    )


quarter_ns, wait_ns = 20.0, 480.0


@pulse.kernel
def check(mode, aux):
    s = get_drive_line(mode)
    d = get_drive_line(aux)
    r = get_readout_line(aux)
    quarter = square(quarter_ns * pulse.ns, (math.pi / 2) / quarter_ns)

    drive(s, square(40 * pulse.ns, 0.05))
    drive(d, quarter)
    sync(s, d)
    wait(d, wait_ns * pulse.ns)
    drive(d, quarter)
    sync(s, d, r)
    readout(r, square(200 * pulse.ns, 0.05))


system = mode_and_ancilla(20)
names = {q.index: q.label for q in system.physical_qudits.values()}
program = check.lower(system.qudit("storage"), system.qudit("ancilla"))
model = system.model
assert isinstance(model, SimulationModel)
dims = [model.levels_of(q) for q in program.qudits]
dimension = math.prod(dims)

print([names[q] for q in program.qudits], dims)
print(dimension, "dimensions,", 16 * dimension**2 / 1e6, "MB")

# Prints:
#   ['storage', 'ancilla'] [20, 2]
#   40 dimensions, 0.0256 MB


# %% How many steps
steps = math.ceil(float(program.duration) / 0.05)
print(float(program.duration), "ns:", steps, "steps or more")

# Prints:
#   740.0 ns: 14800 steps or more


# %% How many branches
@pulse.kernel
def reads(aux, n: int):
    r = get_readout_line(aux)
    d = get_drive_line(aux)
    for _ in range(n):
        drive(
            d, square(quarter_ns * pulse.ns, (math.pi / 2) / quarter_ns)
        )
        sync(d, r)
        readout(r, square(200 * pulse.ns, 0.05))
        sync(d, r)


for n in (1, 2, 3):
    every = pulse.simulate(reads, system.qudit("ancilla"), n)
    print(n, "readouts:", len(every.branches), "branches")

# Prints:
#   1 readouts: 2 branches
#   2 readouts: 4 branches
#   3 readouts: 8 branches


# %% How long it takes
import time


@pulse.kernel
def displace(mode):
    line = get_drive_line(mode)
    drive(line, square(40 * pulse.ns, 0.05))
    wait(line, 250 * pulse.ns)


for levels in (10, 20, 40, 80):
    mode = mode_and_ancilla(levels).qudit("storage")
    started = time.perf_counter()
    pulse.simulate(displace, mode)
    seconds = time.perf_counter() - started
    print(f"{levels} levels: {seconds:.3f} s")


# %% On a GPU
gpu_bytes = 80e9
most = max(
    n for n in range(2, 100_000) if 16 * (2 * n) ** 2 <= gpu_bytes
)
print(
    f"a storage mode of up to {most:,} levels with its ancilla in 80 GB"
)

# Prints:
#   a storage mode of up to 35,355 levels with its ancilla in 80 GB


# %% A state vector instead
print(
    16 * dimension, "bytes"
)  # 640 bytes, for the mode and its ancilla
