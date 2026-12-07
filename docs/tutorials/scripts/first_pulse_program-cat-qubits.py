# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Your First Pulse Program (Cat Qubits): the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/tutorials/first_pulse_program.html?target=cat-qubits

Generated from docs/tutorials/first_pulse_program.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

import importlib.util


# Blocks under ``if VIZ:`` need matplotlib (``pip install "cudaq-pulse[viz]"``).
VIZ = importlib.util.find_spec("matplotlib") is not None


# %% Pick a quantum system
# A storage mode: a qudit with no anharmonicity, simulated with 30
# levels
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems import (
    MicrowaveDrive,
    OscillatorModel,
    PhysicalQudit,
)

LEVELS = 30
model = OscillatorModel(levels={0: LEVELS})
system = pulse.quantum_system(
    name="storage-mode",
    qudits={
        0: PhysicalQudit(
            0,
            4.0e9,
            0.0,
            0.0,
            label="storage",
            drive=MicrowaveDrive(amplitude_scale_rad_per_ns=1.0),
        )
    },
    model=model,
)
storage = system.qudit("storage")
print(model)
print(
    model.energies_hz(system.physical_qudits[0], 4)
)  # evenly spaced: a linear mode

# Prints:
#   OscillatorModel(levels={0: 30})
#   [0.0, 4000000000.0, 8000000000.0, 12000000000.0]


# %% Write a pulse kernel
@pulse.kernel
def displace(mode, amplitude: float):
    drive_line = get_drive_line(mode)
    readout_line = get_readout_line(mode)
    push = square(40 * pulse.ns, amplitude)

    drive(drive_line, push)
    # Start the readout after the drive pulse ends.
    sync(drive_line, readout_line)
    return readout(readout_line, square(200 * pulse.ns, 0.05))


# %% Simulate it
result = pulse.simulate(displace, storage, 0.1)
levels = result.level_populations(storage)

for photons, population in enumerate(levels[:8]):
    print(f"{photons} photons: {population:.3f}")
mean = sum(n * population for n, population in enumerate(levels))
print(f"mean photon number: {mean:.3f}")

# Prints:
#   0 photons: 0.018
#   1 photons: 0.073
#   2 photons: 0.147
#   3 photons: 0.195
#   4 photons: 0.195
#   5 photons: 0.156
#   6 photons: 0.104
#   7 photons: 0.060
#   mean photon number: 4.000


@pulse.kernel
def displace_only(mode, amplitude: float):
    drive(get_drive_line(mode), square(40 * pulse.ns, amplitude))


state = pulse.simulate(displace_only, storage, 0.1).density_matrix
lowering = np.diag(np.sqrt(np.arange(1, len(state))), 1)
beta = np.trace(state @ lowering)
purity = np.real(np.trace(state @ state))
print(f"<a> = {abs(beta.real):.3f} {beta.imag:+.3f}i")
print(f"purity: {purity:.6f}")

# Prints:
#   <a> = 0.000 -2.000i
#   purity: 1.000000


# %% Sweep the amplitude
import numpy as np

amplitudes = np.linspace(0, 0.15, 16)
photons = []
for amplitude in amplitudes:
    levels = pulse.simulate(
        displace, storage, amplitude
    ).level_populations(storage)
    photons.append(np.dot(np.arange(len(levels)), levels))

print("compilations:", displace.cache_info().compiled)
for amplitude, mean in zip(amplitudes[::5], photons[::5]):
    print(f"amplitude {amplitude:.2f}: mean photon number {mean:.3f}")

# Prints:
#   compilations: 1
#   amplitude 0.00: mean photon number 0.000
#   amplitude 0.05: mean photon number 1.000
#   amplitude 0.10: mean photon number 4.000
#   amplitude 0.15: mean photon number 9.000


# %% Take shots
result = pulse.simulate(
    displace,
    storage,
    0.1,
    shots_count=1000,
    seed=7,
)
outcomes = np.asarray(result.records)

print("shape:", outcomes.shape)
print("first ten shots:", outcomes[:10, 0].tolist())
print("mean photon number of the shots:", outcomes.mean())

# Prints:
#   shape: (1000, 1)
#   first ten shots: [4, 5, 2, 3, 3, 2, 3, 8, 8, 5]
#   mean photon number of the shots: 3.95


# %% See what was compiled
scheduled = displace.lower(storage, 0.1)

print(f"clock: {system.clock_ghz} GHz")
print(f"{'kind':8} {'start':>6} {'length':>6}")
for event in scheduled.schedule:
    start = event.start_cycles
    length = event.duration_cycles
    print(f"{event.kind:8} {start:>6} {length:>6}")

# Prints:
#   clock: 2.0 GHz
#   kind      start length
#   drive         0     80
#   readout      80    400


# %% Draw it
if VIZ:
    figure = scheduled.timeline()
    figure.savefig("displace_schedule.svg")


# %% The same program as MLIR
print(scheduled.mlir())

# Prints, wrapped here, with ... for text left out:
#   module @displace attributes {...} {
#     func.func @main()
#         attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
#       %cst = arith.constant 1.000000e-01 : f64
#       %cst_0 = arith.constant 5.000000e-02 : f64
#       %c400_i64 = arith.constant 400 : i64
#       %cst_1 = arith.constant 0.000000e+00 : f64
#       %c80_i64 = arith.constant 80 : i64
#       %0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
#       %line, %tone = pulse.get_drive_line %0
#           {frequency_hz = 4.000000e+09 : f64}
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %line_2, %tone_3 = pulse.get_readout_line %0
#           {frequency_hz = 4.000000e+09 : f64}
#           : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
#       %1 = pulse.square %c80_i64, %cst, %cst_1
#           : i64, f64, f64 -> !pulse.waveform
#       %updated_line, %updated_tone = pulse.drive %line, %1, %tone
#           <{duration_cycles = 80 : i64, start_cycles = 0 : i64}>
#           : !pulse.drive_line, !pulse.waveform, !pulse.tone
#           -> !pulse.drive_line, !pulse.tone
#       %2:2 = pulse.sync %updated_line, %line_2
#           : !pulse.drive_line, !pulse.readout_line
#           -> !pulse.drive_line, !pulse.readout_line
#       %3 = pulse.square %c400_i64, %cst_0, %cst_1
#           : i64, f64, f64 -> !pulse.waveform
#       %updated_line_4, %updated_tone_5, %result =
#           pulse.readout %2#1, %3, %tone_3, iq
#           <{duration_cycles = 400 : i64, start_cycles = 80 : i64}>
#           : !pulse.readout_line, !pulse.waveform, !pulse.tone
#           -> !pulse.readout_line, !pulse.tone, !pulse.measurement
#       return
#     }
#   }
