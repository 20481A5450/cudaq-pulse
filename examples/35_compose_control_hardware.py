# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Compose control hardware from parts, and compile against what it derives.

A four-core AWG in the style of an HDAWG is declared once as a component
(each core a sequencer, two DACs, a bank of tones and a waveform memory),
beside a readout unit and a bespoke tile whose two outputs share one tone
bank and one memory. Lines run from outputs to qudits and from qudits to
the readout unit; wires carry the measured bit to the AWG core and to the
tile, one of them with a measured latency. The system derives a
``pulse.ControlSystem``, says where each number comes from, and an active
reset across instruments compiles against it: the conditional drive leaves
the core on its grid, the wire's latency after the readout ends.
"""

import math

import cudaq_pulse as pulse
from cudaq_pulse.hw import (
    ADC,
    DAC,
    Amplifier,
    Attenuator,
    Cable,
    Component,
    Discriminator,
    Input,
    Line,
    Link,
    Memory,
    Output,
    Qudit,
    Reference,
    Sequencer,
    System,
    Tones,
    Wire,
    replace,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

lab_clock = Reference(0.1)  # a 100 MHz reference every instrument locks to


class AWGCore(Component):
    """One core: a 300 MHz sequencer, I and Q DACs at 2.4 GSa/s that start
    waveforms every 16 samples and play at least 32, and four tones."""

    sequencer = Sequencer(0.3, reference=lab_clock)
    tones = Tones(4)
    memory = Memory(64_000_000)
    i = DAC(2.4, grid_samples=16, min_samples=32)
    q = DAC(2.4, grid_samples=16, min_samples=32)
    out = Output(sequencer, (i, q), tones, memory)


class FourCoreAWG(Component):
    cores = [AWGCore(), AWGCore(), AWGCore(), AWGCore()]


class ReadoutUnit(Component):
    sequencer = Sequencer(0.5, reference=lab_clock, issue_cycles=4)
    discriminator = Discriminator(140.0)
    read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, Tones(8))


class Tile(Component):
    """A bespoke tile: two outputs of one sequencer share one bank of tones
    and one waveform memory, because they are given the same objects."""

    sequencer = Sequencer(0.6, reference=lab_clock)
    tones = Tones(4)
    memory = Memory(1 << 20)
    a = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)
    b = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)


awg, qa, tile = FourCoreAWG(), ReadoutUnit(), Tile()
assert awg.cores[0].tones is not awg.cores[1].tones  # each core owns its bank
assert tile.a.tones is tile.b.tones  # the tile's outputs share theirs

# A core with a larger bank, swapped deep inside a copy; the original keeps four.
larger = replace(awg, lambda h: h.cores[3].tones, Tones(16))
assert larger.cores[3].out.tones.count == 16 and awg.cores[3].tones.count == 4

q = [Qudit(k) for k in range(3)]
dio = Wire(qa.read, awg.cores[0].sequencer, via=Link(100.0))
serdes = Wire(qa.discriminator, tile.sequencer, via=Link(30.0))
system = System(
    parts={"lab_clock": lab_clock, "awg": awg, "qa": qa, "tile": tile},
    lines=[
        Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), q[0].drive),
        Line(tile.a, Cable(10.0, loss_db=1), q[1].drive),
        Line(tile.b, Cable(10.0, loss_db=1), q[2].drive),
        *[Line(q[k].readout, Cable(16.0), Amplifier(40), qa.read) for k in range(3)],
    ],
    wires=[dio, serdes],
    measured={dio: 312.0},  # 12 ns above what the parts add up to
)
print(system.graph())
print()
print(system.explain())
print()

control_system = system.control_system
core, readout_unit, bespoke = control_system.controllers
assert core.cycles_per_timestep == 2 and core.min_pulse_cycles == 4
assert readout_unit.feedback_latency_cycles == 100  # 200 ns at 0.5 GHz
assert readout_unit.peer_latency_cycles == {0: 56, 2: 15}
assert bespoke.waveform_memory == "shared" and bespoke.max_frequencies_per_line == 4

qudits = {
    k: PhysicalQudit(k, 5.0e9 + 0.2e9 * k, 50.0, 30.0, anharmonicity_hz=-2.0e8) for k in range(3)
}
qs = pulse.quantum_system(
    name="composed", qudits=qudits, clock_ghz=3.0, control_system=control_system
)


@pulse.kernel
def active_reset(qudit):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    pi = gaussian(40 * pulse.ns, 0.5, 10.0)
    drive(drive_line, pi)
    sync(drive_line, readout_line)
    if readout(readout_line, square(400 * pulse.ns, 0.05)):
        drive(drive_line, pi)


scheduled = active_reset.lower(qs.qudits[0])
for event in scheduled.schedule:
    print(
        f"{event.kind:8} qudit {event.qudit}  {event.start / 3.0:7.2f} -> {event.end / 3.0:7.2f} ns"
    )

# Program cycles at 3 GHz. The conditional drive leaves the core 20 ns (its
# line's delay) before it reaches the qudit, on the core's grid of 2 cycles at
# 0.3 GHz (20 program cycles), at least 312 ns after the readout ends.
ended = next(e for e in scheduled.schedule if e.kind == "readout").end
conditional = [e for e in scheduled.schedule if e.kind == "drive"][-1]
leaves = conditional.start - 20 * 3
assert leaves == math.ceil((ended + 312 * 3) / 20) * 20
print(f"the conditional drive leaves the core {(leaves - ended) / 3.0:.2f} ns after the readout")
