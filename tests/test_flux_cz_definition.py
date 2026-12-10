# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The flux CZ ``transmon.transmon_surface17_flux_cz()``, as
examples/transmon/transmon_surface17_flux_cz.py uses it: one calibration
definition that drives the coupling line of each of its two qudits, every
number of it a named value. Its text is read only when the function is
called.

It is kept by a system file, a shot calls it by name, ``rebind`` of a value
or a length gives what a fresh load with that value gives, and simulated it
is a CZ: a conditional phase of 180 degrees, with the leakage of |11> below
2e-3. With no flux it leaves the qubits as they idle.
"""

from __future__ import annotations

import math
import subprocess
import sys
from pathlib import Path

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz

_EXAMPLE = (
    Path(__file__).resolve().parents[1] / "examples" / "transmon" / "transmon_surface17_flux_cz.py"
)


def _definitions() -> dict:
    """The example's gate, its shot and its names, without running it."""
    source = _EXAMPLE.read_text()
    found: dict = {}
    exec(compile(source[: source.index("# [start system]")], str(_EXAMPLE), "exec"), found)
    return found


EX = _definitions()
PAIR = EX["PAIR"]
LEVELS = 3


@pytest.fixture(scope="module")
def system():
    made = pulse.quantum_system("transmon_surface17").replace(
        mlir_definitions={"cz": transmon_surface17_flux_cz()}
    )
    return pulse.QuantumSystem.from_dict(made.as_dict())


@pytest.fixture(scope="module")
def values(system):
    aux, data = system.physical_qudits[EX["AUX"]], system.physical_qudits[EX["DATA"]]
    coupling = system.coupling(system.qudits[EX["AUX"]], system.qudits[EX["DATA"]])
    interaction = coupling.get_calibration(pulse.gates.CZ).interaction_frequency_hz
    amplitude = float(data.tuning.amplitude_for(interaction))
    park = 0.0
    for _ in range(4):
        park = float(aux.tuning.amplitude_for(interaction - aux.tuning(park)[1]))
    return {
        f"{PAIR}.cz.amplitude": amplitude,
        f"{PAIR}.cz.transition": 0.948 * amplitude,
        f"{PAIR}.cz.park": park,
        f"{PAIR}.cz.phase_aux": 0.1,
        f"{PAIR}.cz.phase_data": -0.2,
        f"{PAIR}.cz.plateau": 62,
        f"{PAIR}.cz.edge": 2,
        f"{PAIR}.cz.buffer": 8,
    }


def test_the_text_is_read_only_when_the_function_is_called():
    code = (
        "import sys, cudaq_pulse as pulse\n"
        "pulse.QuantumSystem.from_dict(pulse.quantum_system('transmon_surface17').as_dict())\n"
        "name = 'cudaq_pulse.quantum_systems._transmon_surface17_flux_cz'\n"
        "assert name not in sys.modules, name\n"
        "from cudaq_pulse.quantum_systems.transmon import transmon_surface17_flux_cz\n"
        "assert transmon_surface17_flux_cz() is transmon_surface17_flux_cz()\n"
        "assert name in sys.modules\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def _load(system, values):
    pair = [system.qudits[EX["AUX"]], system.qudits[EX["DATA"]]]
    return pulse.load(EX["shot"](), entry="shot", qudits=pair, schedule="asap", values=values)


def _rows(program):
    return [(e.kind, e.start_cycles, e.duration_cycles) for e in program.schedule]


def test_a_system_file_keeps_the_cz_definition(system):
    block = system.as_dict()["calibrations"]
    assert block["format"] == "cudaq-pulse.calibrations/1"
    assert list(block["definitions"]) == ["cz"]
    assert system.mlir_definitions["cz"] == transmon_surface17_flux_cz() == EX["CZ"]
    assert pulse.QuantumSystem.from_dict(system.as_dict()) == system


def test_a_shot_calls_the_cz_by_name_and_its_numbers_are_named_values(system, values):
    program = _load(system, values)
    floats = tuple(f"{PAIR}.cz.{name}" for name in EX["FLOATS"])
    assert program.generic.parameters == floats
    assert program.arguments == tuple(values[name] for name in floats)
    # The data qubit's net-zero pulse (two plateaus, two transition
    # sections), the auxiliary's park and the gate's two drive lines held.
    drives = sorted((s, n) for kind, s, n in _rows(program) if kind == "drive")
    assert drives == [(8, 62), (8, 62), (70, 2), (72, 2), (74, 62), (74, 62)]
    assert float(program.duration) == 72.0


def test_rebind_of_a_value_keeps_the_schedule_and_equals_a_fresh_load(system, values):
    program = _load(system, values)
    name = f"{PAIR}.cz.transition"
    rebound = program.rebind({name: 0.9 * values[name]})
    fresh = _load(system, {**values, name: 0.9 * values[name]})
    assert _rows(rebound) == _rows(program) == _rows(fresh)
    assert rebound.arguments == fresh.arguments


@pytest.mark.parametrize("length", ["plateau", "edge", "buffer"])
def test_rebind_of_a_length_schedules_again_as_a_fresh_load(system, values, length):
    program = _load(system, values)
    name = f"{PAIR}.cz.{length}"
    rebound = program.rebind({name: values[name] + 2})
    fresh = _load(system, {**values, name: values[name] + 2})
    assert _rows(rebound) == _rows(fresh) != _rows(program)
    assert float(rebound.duration) == float(program.duration) + 2.0  # 2 x 2 cycles of 0.5 ns
    assert rebound.mlir() == fresh.mlir()


def _state(aux_level, data_level):
    psi = np.zeros(LEVELS * LEVELS, dtype=complex)
    psi[data_level + LEVELS * aux_level] = 1.0
    return psi


def _phase_and_leakage(program):
    plus = (_state(0, 0) + _state(0, 1) + _state(1, 0) + _state(1, 1)) / 2
    rho = pulse.simulate(program, levels=LEVELS, initial_state=plus).density_matrix
    i01, i10, i11 = 1, LEVELS, LEVELS + 1
    phase = np.angle(rho[i11, 0]) - np.angle(rho[i01, 0]) - np.angle(rho[i10, 0])
    rho = pulse.simulate(program, levels=LEVELS, initial_state=_state(1, 1)).density_matrix
    leakage = 1.0 - sum(rho[i, i].real for i in (0, i01, i10, i11))
    return math.degrees(phase) % 360.0, leakage


def test_simulated_it_is_a_cz_with_little_leakage(system, values):
    phase, leakage = _phase_and_leakage(_load(system, values))
    assert phase == pytest.approx(180.0, abs=1.0)
    assert 0.0 < leakage < 2e-3


def test_with_no_flux_it_leaves_the_qubits_alone(system, values):
    still = {**values, f"{PAIR}.cz.amplitude": 0.0, f"{PAIR}.cz.transition": 0.0}
    still[f"{PAIR}.cz.park"] = 0.0
    phase, leakage = _phase_and_leakage(_load(system, still))
    # The idle ZZ of the pair, a few kHz, over 72 ns: well under a degree;
    # and what the idle pair leaves outside the qubits' states, a tenth of the
    # CZ's leakage.
    assert min(phase, 360.0 - phase) < 0.5
    assert leakage < 2e-4
