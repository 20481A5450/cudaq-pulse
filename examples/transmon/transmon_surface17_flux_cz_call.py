#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A flux CZ kept in the calibrations of transmon_surface17, called from a
kernel by name.

On the chip of Krinner et al. (Nature 605, 669 (2022)) a CZ is made with flux
pulses: the data qubit's coupling line drives a net-zero pulse (Negirneac et
al., PRL 126, 220502 (2021)) and the auxiliary's parks it, both drive lines
are held, and each drive tone turns by a phase correction after the gate. The
gate is one definition of the system, the one the library ships,
``transmon_surface17_flux_cz()``; a kernel runs it with ``call``.

Demonstrates:
  - ``call("cz", aux, data, ...)``: the definition run from a kernel, its
    lines fetched by the call, its values given by keyword
  - A gate called by name and a pulse written in place in one kernel: the
    quarter turn of the data qubit starts where the CZ ends
  - A kernel argument rebound by its name, and a number the call gives
    rebound by the name the call gives it, ``X2__D4.cz.<value>``
  - A length the call gives (the plateau), rebound: the kernel compiled
    again for it
"""

# [start imports]
import cudaq_pulse as pulse
from cudaq_pulse.ops import call, drive, gaussian, get_drive_line
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz

# [end imports]

# [start system]
AUX, DATA = 10, 3  # X2 and D4
system = pulse.quantum_system("transmon_surface17").replace(
    mlir_definitions={"cz": transmon_surface17_flux_cz()}
)
aux, data = system.qudits[AUX], system.qudits[DATA]
print(f"gates kept: {sorted(system.mlir_definitions)}")
# [end system]


# [start kernel]
@pulse.kernel
def cz_then_x90(aux, data, amplitude: float, transition: float, park: float):
    """The CZ of the pair, then a quarter turn of the data qubit."""
    call(
        "cz",
        aux,
        data,
        amplitude=amplitude,
        transition=transition,
        park=park,
        phase_aux=0.0,
        phase_data=0.0,
        plateau=51,
        step=2,
        ramp=32,
        buffer=8,
    )
    drive(get_drive_line(data), gaussian(40, 0.15, 10))


values = {"amplitude": -0.3015, "transition": -0.2985, "park": 0.2003}
program = pulse.compile(cz_then_x90, schedule="asap").lower(aux, data, **values)
for event in program.schedule:
    print(event.kind, event.qudit, event.start_cycles, event.duration_cycles)
print(f"values: {program.generic.parameters}")
# [end kernel]

# [start rebind]
# A kernel argument by its name; a number the call gives by the call's name.
swept = program.rebind({"transition": -0.3, "X2__D4.cz.phase_data": 0.1})
assert [e.start_cycles for e in swept.schedule] == [e.start_cycles for e in program.schedule]
print(f"rebound: {dict(zip(program.generic.parameters, swept.arguments, strict=True))}")
# A length the call gives: the kernel compiled again for it.
longer = program.rebind({"X2__D4.cz.plateau": 53})
print(
    f"gate and quarter turn: {float(program.duration):.1f} ns, then {float(longer.duration):.1f} ns"
)
# [end rebind]
