#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A flux CZ on transmon_surface17, kept as Pulse MLIR in the system's calibrations.

On the chip of Krinner et al. (Nature 605, 669 (2022)) a CZ is made with flux
pulses: the data qubit is pulsed up to the pair's interaction frequency, and
the auxiliary qubit is parked so that its 1-2 transition sits there too. The
states |11> and |20> then swap and come back with a sign: a CZ. The data
qubit's pulse is sudden net-zero (Negirneac et al., PRL 126, 220502 (2021)):
two plateaus of opposite flux, which give the same frequency because a
transmon's frequency is even in flux about its sweet spot, joined by a short
transition section whose amplitude sets the conditional phase.

Demonstrates:
  - The CZ as one calibration definition: pulses on the coupling line of each
    qudit (its flux line), both drive lines held for the gate, and a phase
    correction of each drive tone after it
  - Every number of the gate a named value: amplitudes, the plateau, edge and
    buffer lengths, the phase corrections
  - A shot that calls the gate by name, loaded with ``pulse.load``
  - The conditional phase and the leakage, from the simulator
  - ``rebind`` of a value (nothing scheduled again) and of a length (the
    program scheduled again)
"""

# [start imports]
import math

import cudaq_pulse as pulse
import numpy as np

# [end imports]
# [start constants]
AUX, DATA = 10, 3  # X2 and D4: the pair the CZ is shown on
PAIR = "X2-D4"

TIMED = "attributes {pulse.schedule_state = #pulse.schedule_state<timed>}"
DRIVE = "!pulse.drive_line, !pulse.tone"
COUPLING = "!pulse.coupling_line"


def timed(start: int, cycles: int) -> str:
    """The start and length an operation of a scheduled definition states."""
    return f"<{{duration_cycles = {cycles} : i64, start_cycles = {start} : i64}}>"


# The gate's lengths as the definition is written: a load re-times it for the
# lengths a call passes.
PLATEAU, EDGE, BUFFER = 62, 2, 8
TOTAL = 2 * (BUFFER + PLATEAU + EDGE)
# [end constants]

# [start cz definition]
CZ = f"""module attributes {{pulse.coupling_lines}} {{
  func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
      %phase_data: f64, %plateau: i64, %edge: i64, %buffer: i64,
      %aux: !pulse.qudit, %data: !pulse.qudit) {TIMED} {{
    %zero = arith.constant 0.0 : f64
    %two_edges = arith.addi %edge, %edge : i64
    %half = arith.addi %plateau, %edge : i64
    %half_buffered = arith.addi %half, %buffer : i64
    %whole = arith.addi %half_buffered, %half_buffered : i64
    %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
    %edges_time = pulse.duration_from_int %two_edges : (i64) -> !pulse.duration
    %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
    %da, %ta = pulse.get_drive_line %aux : (!pulse.qudit) -> ({DRIVE})
    %dd, %td = pulse.get_drive_line %data : (!pulse.qudit) -> ({DRIVE})
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> {COUPLING}
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> {COUPLING}
    %minus_amplitude = arith.negf %amplitude : f64
    %minus_transition = arith.negf %transition : f64
    %minus_park = arith.negf %park : f64
    %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_up = pulse.square %edge, %transition, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_down = pulse.square %edge, %minus_transition, %zero : i64, f64, f64 -> !pulse.waveform
    %down = pulse.square %plateau, %minus_amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %park_up = pulse.square %plateau, %park, %zero : i64, f64, f64 -> !pulse.waveform
    %park_down = pulse.square %plateau, %minus_park, %zero : i64, f64, f64 -> !pulse.waveform
    %fd1 = pulse.wait %fd, %buffer_time {timed(0, BUFFER)} : ({COUPLING}, !pulse.duration) -> {COUPLING}
    %fd2 = pulse.drive_baseband %fd1, %up {timed(BUFFER, PLATEAU)} : {COUPLING}, !pulse.waveform -> {COUPLING}
    %fd3 = pulse.drive_baseband %fd2, %mid_up {timed(BUFFER + PLATEAU, EDGE)}
        : {COUPLING}, !pulse.waveform -> {COUPLING}
    %fd4 = pulse.drive_baseband %fd3, %mid_down {timed(BUFFER + PLATEAU + EDGE, EDGE)}
        : {COUPLING}, !pulse.waveform -> {COUPLING}
    %fd5 = pulse.drive_baseband %fd4, %down {timed(BUFFER + PLATEAU + 2 * EDGE, PLATEAU)}
        : {COUPLING}, !pulse.waveform -> {COUPLING}
    %fd6 = pulse.wait %fd5, %buffer_time {timed(TOTAL - BUFFER, BUFFER)}
        : ({COUPLING}, !pulse.duration) -> {COUPLING}
    %fa1 = pulse.wait %fa, %buffer_time {timed(0, BUFFER)} : ({COUPLING}, !pulse.duration) -> {COUPLING}
    %fa2 = pulse.drive_baseband %fa1, %park_up {timed(BUFFER, PLATEAU)}
        : {COUPLING}, !pulse.waveform -> {COUPLING}
    %fa3 = pulse.wait %fa2, %edges_time {timed(BUFFER + PLATEAU, 2 * EDGE)}
        : ({COUPLING}, !pulse.duration) -> {COUPLING}
    %fa4 = pulse.drive_baseband %fa3, %park_down {timed(BUFFER + PLATEAU + 2 * EDGE, PLATEAU)}
        : {COUPLING}, !pulse.waveform -> {COUPLING}
    %fa5 = pulse.wait %fa4, %buffer_time {timed(TOTAL - BUFFER, BUFFER)}
        : ({COUPLING}, !pulse.duration) -> {COUPLING}
    %da1 = pulse.wait %da, %whole_time {timed(0, TOTAL)} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %dd1 = pulse.wait %dd, %whole_time {timed(0, TOTAL)} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %ta1 = pulse.shift_phase %ta, %phase_aux {timed(TOTAL, 0)} : !pulse.tone, f64 -> !pulse.tone
    %td1 = pulse.shift_phase %td, %phase_data {timed(TOTAL, 0)} : !pulse.tone, f64 -> !pulse.tone
    return
  }}
}}"""
# [end cz definition]

# [start shot]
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


# [end shot]


# [start system]
system = pulse.quantum_system("transmon_surface17").replace(mlir_definitions={"cz": CZ})
system = pulse.QuantumSystem.from_dict(system.as_dict())  # as a system file keeps it
aux, data = system.physical_qudits[AUX], system.physical_qudits[DATA]
cz_slot = system.coupling(system.qudits[AUX], system.qudits[DATA]).get_calibration(pulse.gates.CZ)
interaction_hz = cz_slot.interaction_frequency_hz
for qudit in (aux, data):
    print(f"{qudit.label} idles at {qudit.frequency_hz / 1e9:.3f} GHz")
print(f"{aux.label}-{data.label}: interaction at {interaction_hz / 1e9:.3f} GHz")
print(f"program clock {system.clock_ghz} GHz; gates kept: {sorted(system.mlir_definitions)}")
# [end system]

# [start amplitudes]
# The data qubit's flux offset that puts it at the interaction frequency, and
# the auxiliary's that puts its 1-2 transition there.
amplitude = float(data.tuning.amplitude_for(interaction_hz))
park = 0.0
for _ in range(4):
    f01, anharmonicity = aux.tuning(park)
    park = float(aux.tuning.amplitude_for(interaction_hz - anharmonicity))
print(f"data {amplitude:+.4f} flux quanta, auxiliary {park:+.4f} flux quanta")
print(f"auxiliary 1-2 transition at {sum(aux.tuning(park)) / 1e9:.3f} GHz")
# [end amplitudes]

# [start values]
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
# [end values]

# [start measure]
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
# [end measure]

# [start sweep transition]
for fraction in (0.92, 0.948, 0.98):
    swept = program.rebind({f"{PAIR}.cz.transition": fraction * amplitude})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"transition {fraction:.3f} x amplitude: {phase:6.1f} degrees, leakage {leakage:.1e}")
# [end sweep transition]

# [start sweep park]
for offset_mhz in (-2, 0, 2):
    moved = float(aux.tuning.amplitude_for(interaction_hz - anharmonicity + offset_mhz * 1e6))
    swept = program.rebind({f"{PAIR}.cz.park": moved})
    phase, leakage, _, _ = cz_numbers(swept)
    print(f"1-2 transition {offset_mhz:+d} MHz off: {phase:6.1f} degrees, leakage {leakage:.1e}")
# [end sweep park]

# [start rebind length]
same = program.rebind({f"{PAIR}.cz.transition": 0.94 * amplitude})
assert [(e.start_cycles, e.duration_cycles) for e in same.schedule] == [
    (e.start_cycles, e.duration_cycles) for e in program.schedule
]
longer = program.rebind({f"{PAIR}.cz.plateau": 64})
print(f"gate length: {float(program.duration):.0f} ns, then {float(longer.duration):.0f} ns")
# [end rebind length]
