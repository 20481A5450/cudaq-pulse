..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Control Hardware API
====================

``pulse.hw`` composes control hardware from parts and derives the
``pulse.ControlSystem`` a quantum system compiles against. It is loaded on
first use: ``import cudaq_pulse`` does not import it.
:doc:`../user_guide/hardware_composition` explains the model, and
:example:`35_compose_control_hardware.py` builds a system end to end.

The system
----------

.. autoclass:: cudaq_pulse.hw.System
   :members: control_system, explain, graph, with_measured, name_of, parts, lines, wires,
             measured

.. autoclass:: cudaq_pulse.hw.Component

.. autofunction:: cudaq_pulse.hw.replace

Instrument parts
----------------

.. autoclass:: cudaq_pulse.hw.Part

.. autoclass:: cudaq_pulse.hw.Sequencer

.. autoclass:: cudaq_pulse.hw.Reference

.. autoclass:: cudaq_pulse.hw.DAC

.. autoclass:: cudaq_pulse.hw.ADC

.. autoclass:: cudaq_pulse.hw.Tones

.. autoclass:: cudaq_pulse.hw.Memory

.. autoclass:: cudaq_pulse.hw.Discriminator

.. autoclass:: cudaq_pulse.hw.Output

.. autoclass:: cudaq_pulse.hw.Input

..
   Line and Link have no index entry: the type hints of other modules name
   cudaq_pulse.compiler.Line and cudaq_pulse.Link by their short names.

.. autoclass:: cudaq_pulse.hw.Link
   :no-index:

.. autoclass:: cudaq_pulse.hw.Wire

.. autoclass:: cudaq_pulse.hw.Port

Lines and their stages
----------------------

.. autoclass:: cudaq_pulse.hw.Qudit
   :members: drive, readout

.. autoclass:: cudaq_pulse.hw.Line
   :no-index:
   :members: kind, qudit, hardware, delay_ns, gain_db

.. autoclass:: cudaq_pulse.hw.Stage

.. autoclass:: cudaq_pulse.hw.Cable
   :members: loss_db

.. autoclass:: cudaq_pulse.hw.Attenuator
   :members: db

.. autoclass:: cudaq_pulse.hw.Amplifier
