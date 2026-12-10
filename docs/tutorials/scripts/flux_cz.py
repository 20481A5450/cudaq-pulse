# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A Flux CZ in the Calibration Database: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/flux_cz.html

Generated from docs/targets/transmons/tutorials/flux_cz.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% The pair and its interaction point
import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz


AUX, DATA = 10, 3  # X2 and D4: the pair the CZ is shown on
PAIR = "X2__D4"
DRIVE = "!pulse.drive_line, !pulse.tone"
COUPLING = "!pulse.coupling_line"


# %% The gate as one definition
CZ = transmon_surface17_flux_cz()
print(CZ)

# Prints:
#   module attributes {pulse.coupling_lines} {
#     func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
#         %phase_data: f64, %plateau: i64, %edge: i64, %buffer: i64,
#         %aux: !pulse.qudit, %data: !pulse.qudit)
#             attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
#       %zero = arith.constant 0.0 : f64
#       %two_edges = arith.addi %edge, %edge : i64
#       %half = arith.addi %plateau, %edge : i64
#       %half_buffered = arith.addi %half, %buffer : i64
#       %whole = arith.addi %half_buffered, %half_buffered : i64
#       %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
#       %edges_time = pulse.duration_from_int %two_edges : (i64) -> !pulse.duration
#       %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
#       %da, %ta = pulse.get_drive_line %aux
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %dd, %td = pulse.get_drive_line %data
#           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
#       %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
#       %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
#       %minus_amplitude = arith.negf %amplitude : f64
#       %minus_transition = arith.negf %transition : f64
#       %minus_park = arith.negf %park : f64
#       %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
#       %mid_up = pulse.square %edge, %transition, %zero : i64, f64, f64 -> !pulse.waveform
#       %mid_down = pulse.square %edge, %minus_transition, %zero
#           : i64, f64, f64 -> !pulse.waveform
#       %down = pulse.square %plateau, %minus_amplitude, %zero
#           : i64, f64, f64 -> !pulse.waveform
#       %park_up = pulse.square %plateau, %park, %zero : i64, f64, f64 -> !pulse.waveform
#       %park_down = pulse.square %plateau, %minus_park, %zero
#           : i64, f64, f64 -> !pulse.waveform
#       %fd1 = pulse.wait %fd, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fd2 = pulse.drive_baseband %fd1, %up
#           <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd3 = pulse.drive_baseband %fd2, %mid_up
#           <{duration_cycles = 2 : i64, start_cycles = 70 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd4 = pulse.drive_baseband %fd3, %mid_down
#           <{duration_cycles = 2 : i64, start_cycles = 72 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd5 = pulse.drive_baseband %fd4, %down
#           <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fd6 = pulse.wait %fd5, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fa1 = pulse.wait %fa, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fa2 = pulse.drive_baseband %fa1, %park_up
#           <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fa3 = pulse.wait %fa2, %edges_time
#           <{duration_cycles = 4 : i64, start_cycles = 70 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %fa4 = pulse.drive_baseband %fa3, %park_down
#           <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
#           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
#       %fa5 = pulse.wait %fa4, %buffer_time
#           <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
#           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
#       %da1 = pulse.wait %da, %whole_time
#           <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
#           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
#       %dd1 = pulse.wait %dd, %whole_time
#           <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
#           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
#       %ta1 = pulse.shift_phase %ta, %phase_aux
#           <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
#           : !pulse.tone, f64 -> !pulse.tone
#       %td1 = pulse.shift_phase %td, %phase_data
#           <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
#           : !pulse.tone, f64 -> !pulse.tone
#       return
#     }
#   }


system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"cz": CZ})
system = pulse.QuantumSystem.from_dict(system.as_dict())  # as a system file keeps it
aux, data = system.physical_qudits[AUX], system.physical_qudits[DATA]
cz_slot = system.coupling(system.qudits[AUX], system.qudits[DATA]).get_calibration(pulse.gates.CZ)
interaction_hz = cz_slot.interaction_frequency_hz
for qudit in (aux, data):
    print(f"{qudit.label} idles at {qudit.frequency_hz / 1e9:.3f} GHz")
print(f"{aux.label}-{data.label}: interaction at {interaction_hz / 1e9:.3f} GHz")
print(f"program clock {system.clock_ghz} GHz; gates kept: {sorted(system.mlir_definitions)}")

# Prints:
#   X2 idles at 5.885 GHz
#   D4 idles at 3.878 GHz
#   X2-D4: interaction at 5.276 GHz
#   program clock 2.0 GHz; gates kept: ['cz']


# The data qubit's flux offset that puts it at the interaction frequency, and
# the auxiliary's that puts its 1-2 transition there.
amplitude = float(data.tuning.amplitude_for(interaction_hz))
park = 0.0
for _ in range(4):
    f01, anharmonicity = aux.tuning(park)
    park = float(aux.tuning.amplitude_for(interaction_hz - anharmonicity))
print(f"data {amplitude:+.4f} flux quanta, auxiliary {park:+.4f} flux quanta")
print(f"auxiliary 1-2 transition at {sum(aux.tuning(park)) / 1e9:.3f} GHz")

# Prints:
#   data -0.3015 flux quanta, auxiliary +0.2001 flux quanta
#   auxiliary 1-2 transition at 5.276 GHz


# %% A shot that calls the gate by name
# The named values of the gate on one pair, in the order the definition takes them.
FLOATS = ["amplitude", "transition", "park", "phase_aux", "phase_data"]
LENGTHS = ["plateau", "edge", "buffer"]
NAMES = [f"{PAIR}.cz.{name}" for name in FLOATS + LENGTHS]


def shot() -> str:
    """A shot of the two qudits that calls the CZ by name: its values are
    the shot's, named after the pair."""
    floats = ", ".join(f"%{name}: f64" for name in FLOATS)
    lengths = ", ".join(f"%{name}: i64" for name in LENGTHS)
    passed = ", ".join(f"%{name}" for name in FLOATS + LENGTHS)
    types = ", ".join(["f64"] * len(FLOATS) + ["i64"] * len(LENGTHS))
    names = ", ".join(f'"{name}"' for name in NAMES)
    return f"""module attributes {{pulse.coupling_lines, pulse.param_names = [{names}]}} {{
  func.func @shot({floats}, {lengths}, %aux: !pulse.qudit, %data: !pulse.qudit) {{
    %da, %ta = pulse.get_drive_line %aux : (!pulse.qudit) -> ({DRIVE})
    %dd, %td = pulse.get_drive_line %data : (!pulse.qudit) -> ({DRIVE})
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> {COUPLING}
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> {COUPLING}
    %da1, %ta1, %dd1, %td1, %fa1, %fd1 = pulse.call @cz({passed}, %da, %ta, %dd, %td, %fa, %fd)
        : ({types}, {DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
        -> ({DRIVE}, {DRIVE}, {COUPLING}, {COUPLING})
    return
  }}
}}"""


values = {
    f"{PAIR}.cz.amplitude": amplitude,
    f"{PAIR}.cz.transition": 0.948 * amplitude,
    f"{PAIR}.cz.park": park,
    f"{PAIR}.cz.phase_aux": 0.0,
    f"{PAIR}.cz.phase_data": 0.0,
    f"{PAIR}.cz.plateau": 62,
    f"{PAIR}.cz.edge": 2,
    f"{PAIR}.cz.buffer": 8,
}
pair = [system.qudits[AUX], system.qudits[DATA]]
program = pulse.load(shot(), entry="shot", qudits=pair, schedule="asap", values=values)
for event in program.schedule:
    if event.kind == "drive":
        print(event.kind, event.start_cycles, event.duration_cycles)

# Prints:
#   drive 8 62
#   drive 70 2
#   drive 72 2
#   drive 74 62
#   drive 8 62
#   drive 74 62


# %% What the simulator says
LEVELS = 3


def state(aux_level: int, data_level: int) -> np.ndarray:
    """A basis state of the two qudits; the data qubit (the lower index) is
    the first digit."""
    psi = np.zeros(LEVELS * LEVELS, dtype=complex)
    psi[data_level + LEVELS * aux_level] = 1.0
    return psi


def cz_numbers(program) -> tuple[float, float, float, float]:
    """The conditional phase, the leakage out of the qubits' states of |11>,
    and the phase each qubit gathers alone (data, then auxiliary), simulated.
    Phases are in degrees."""
    plus = (state(0, 0) + state(0, 1) + state(1, 0) + state(1, 1)) / 2
    rho = pulse.simulate(program, levels=LEVELS, initial_state=plus).density_matrix
    i00, i01, i10, i11 = (np.argmax(state(a, d)) for a, d in ((0, 0), (0, 1), (1, 0), (1, 1)))
    data_phase, aux_phase = np.angle(rho[i01, i00]), np.angle(rho[i10, i00])
    conditional = np.angle(rho[i11, i00]) - data_phase - aux_phase
    rho = pulse.simulate(program, levels=LEVELS, initial_state=state(1, 1)).density_matrix
    leakage = 1.0 - sum(rho[i, i].real for i in (i00, i01, i10, i11))
    return (
        math.degrees(conditional) % 360.0,
        leakage,
        math.degrees(data_phase) % 360.0,
        math.degrees(aux_phase) % 360.0,
    )


phase, leakage, data_phase, aux_phase = cz_numbers(program)
print(f"conditional phase {phase:.1f} degrees, leakage {leakage:.1e}")
print(f"phase gathered alone: data {data_phase:.1f} degrees, auxiliary {aux_phase:.1f} degrees")
assert abs(phase - 180.0) < 1.0 and leakage < 2e-3

# Prints:
#   conditional phase 179.8 degrees, leakage 9.3e-04
#   phase gathered alone: data 240.7 degrees, auxiliary 319.8 degrees


# %% Sweeping the named values
for fraction in (0.92, 0.948, 0.98):
    swept = program.rebind({f"{PAIR}.cz.transition": fraction * amplitude})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"transition {fraction:.3f} x amplitude: {phase:6.1f} degrees, leakage {leakage:.1e}")

# Prints:
#   transition 0.920 x amplitude:  150.1 degrees, leakage 1.6e-03
#   transition 0.948 x amplitude:  179.8 degrees, leakage 9.3e-04
#   transition 0.980 x amplitude:  210.8 degrees, leakage 1.1e-03


for offset_mhz in (-2, 0, 2):
    moved = float(aux.tuning.amplitude_for(interaction_hz - anharmonicity + offset_mhz * 1e6))
    swept = program.rebind({f"{PAIR}.cz.park": moved})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"1-2 transition {offset_mhz:+d} MHz off: {phase:6.1f} degrees, leakage {leakage:.1e}")

# Prints:
#   1-2 transition -2 MHz off:  202.7 degrees, leakage 1.2e-03
#   1-2 transition +0 MHz off:  179.8 degrees, leakage 9.3e-04
#   1-2 transition +2 MHz off:  154.5 degrees, leakage 2.2e-03


# %% A new length
same = program.rebind({f"{PAIR}.cz.transition": 0.94 * amplitude})
assert [(e.start_cycles, e.duration_cycles) for e in same.schedule] == [
    (e.start_cycles, e.duration_cycles) for e in program.schedule
]
longer = program.rebind({f"{PAIR}.cz.plateau": 64})
print(f"gate length: {float(program.duration):.0f} ns, then {float(longer.duration):.0f} ns")

# Prints:
#   gate length: 72 ns, then 74 ns
