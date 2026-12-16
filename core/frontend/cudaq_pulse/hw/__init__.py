# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Control hardware composed from parts, which derives a ``pulse.ControlSystem``.

Parts are the pieces of control electronics: a ``Sequencer``, ``DAC`` and
``ADC`` converters, a ``Tones`` bank, a waveform ``Memory``, a
``Discriminator``, a ``Reference`` clock, a ``Link``, and the ``Output`` and
``Input`` made of them. A ``Component`` is a class whose class attributes
are parts, declared once and copied by each ``Cls()``; passing one object to
two places shares it, and a ``Wire`` is an edge that carries a measured bit
over a ``Link``. A ``Line`` runs from an ``Output`` through stages
(``Cable``, ``Attenuator``, ``Amplifier``, ``Stage``) to a ``Qudit``'s
drive port, or from its readout port to an ``Input``. A ``System`` of parts,
lines, wires and measured latencies derives the ``pulse.ControlSystem`` a
quantum system compiles against, and says where each number comes from::

    import cudaq_pulse as pulse
    from cudaq_pulse.hw import (ADC, DAC, Component, Discriminator, Input, Line, Link,
                                Memory, Output, Qudit, Reference, Sequencer, System,
                                Tones, Wire)

    lab_clock = Reference(0.1)

    class AWGCore(Component):
        sequencer = Sequencer(0.3, reference=lab_clock)
        tones = Tones(4)
        memory = Memory(64_000_000)
        i = DAC(2.4, grid_samples=16)
        q = DAC(2.4, grid_samples=16)
        out = Output(sequencer, (i, q), tones, memory)

    class ReadoutUnit(Component):
        sequencer = Sequencer(0.5, reference=lab_clock)
        discriminator = Discriminator(140.0)
        read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, Tones(8))

    core, qa = AWGCore(), ReadoutUnit()
    dio = Wire(qa.read, core.sequencer, via=Link(100.0))
    system = System(
        parts={"core": core, "qa": qa},
        lines=[Line(core.out, Qudit(0).drive), Line(Qudit(0).readout, qa.read)],
        wires=[dio],
        measured={dio: 312.0},
    )
    print(system.explain())
    qs = pulse.quantum_system(..., control_system=system.control_system)

``pulse.hw`` is loaded on first use: ``import cudaq_pulse`` does not import it.
"""

from __future__ import annotations

from ._parts import (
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
    Part,
    Port,
    Qudit,
    Reference,
    Sequencer,
    Stage,
    Tones,
    Wire,
    replace,
)
from ._system import System

__all__ = [
    "Part",
    "Component",
    "Port",
    "Reference",
    "Sequencer",
    "DAC",
    "ADC",
    "Tones",
    "Memory",
    "Discriminator",
    "Link",
    "Output",
    "Input",
    "Wire",
    "Stage",
    "Cable",
    "Attenuator",
    "Amplifier",
    "Qudit",
    "Line",
    "System",
    "replace",
]
