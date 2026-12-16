..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Compose Control Hardware from Parts
===================================

This page covers ``pulse.hw``: describing control electronics as the parts
they are made of (sequencers, converters, tone banks, memories, cables,
wires) and letting the library derive the ``pulse.ControlSystem`` that
:doc:`control_systems` describes field by field. It is for people who own
the control electronics and would rather state what is in the rack than
work out each controller's limits by hand.

.. contents:: On this page
   :local:
   :depth: 1

What it derives
---------------

A ``pulse.hw.System`` of parts, lines and wires derives a
``pulse.ControlSystem``: one ``pulse.Controller`` for each sequencer that
plays a line, with these fields.

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - ``Controller`` field
     - Derived from
   * - ``clock_ghz``
     - The ``Sequencer``'s clock.
   * - ``sample_rate_ghz``
     - The rate of its ``DAC`` and ``ADC`` parts, which must agree.
   * - ``cycles_per_timestep``
     - The least common multiple of each DAC's ``grid_samples`` in
       sequencer cycles and the sequencer's ``issue_cycles``.
   * - ``min_pulse_cycles``
     - The largest ``min_samples`` of its DACs, in cycles, rounded up.
   * - ``waveform_memory_samples`` and ``waveform_memory``
     - The smallest ``Memory`` of its outputs; ``"shared"`` when two of its
       lines read one ``Memory`` object.
   * - ``max_frequencies_per_line``
     - The ``count`` of the smallest ``Tones`` bank its lines use.
   * - ``drive_lines`` and ``readout_lines``
     - A ``DriveLine`` or ``ReadoutLine`` for each ``Line``, whose
       ``delay_ns`` is the sum of the line's stages.
   * - ``feedback_latency_cycles``
     - The ADC's ``pipeline_ns`` and the ``Discriminator``'s
       ``latency_ns``, in cycles, rounded up.
   * - ``peer_latency_cycles``
     - Per ``Wire``: the cycles from the readout's end to the target's
       first chance to act, beyond the feedback latency.

The control system's ``reference_clock_ghz`` is the ``Reference`` that all
the sequencers share, when they share one. ``model`` of each controller is
the name of its sequencer, so that compile errors name the part.

Declare a component
-------------------

A component is a class whose class attributes are parts. It is declared,
never produced by a function, and passing one object to two parts means
they share it:

.. code-block:: python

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

   lab_clock = Reference(0.1)


   class AWGCore(Component):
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

Each call of the class is a new instrument. It copies the parts its class
declares, and the parts those own, keeping the sharing among them; a part
they only refer to stays the same object. A sequencer refers to its
``Reference``, so every core locks to the one ``lab_clock``:

.. code-block:: python

   awg = FourCoreAWG()
   assert awg.cores[0].tones is not awg.cores[1].tones
   assert awg.cores[0].out.tones is awg.cores[0].tones
   assert awg.cores[0].sequencer.reference is lab_clock

Parts are frozen dataclasses compared by identity, and a component is
read-only.

Swap a part
-----------

``AWGCore(tones=Tones(16))`` is a core whose declared part ``tones`` is the
given bank: every part that used the old bank, ``out`` here, uses the new
one. A swap must be of the declared part's type, and an unknown name is an
error that lists the parts.

A part deeper inside is swapped with ``pulse.hw.replace`` and a function
that selects it. It returns a changed copy, made as a call of the class
makes one:

.. code-block:: python

   larger = replace(awg, lambda h: h.cores[2].tones, Tones(16))
   assert larger.cores[2].out.tones.count == 16
   assert awg.cores[2].tones.count == 4

A selector that returns a list replaces each part in it: each gets its own
copy of the one part given, or, given a list of as many parts, the part at
the same place (the same object twice to share it).

Ports, lines and wires
----------------------

Every part a line or a wire ends on is a port or a part. A bank of tones is
indexed by tone, ``core.tones[2]``, and an index past its end is an
``IndexError`` that gives the bank's size. A qudit is reached through
``Qudit(k)``, whose ports are ``drive`` and ``readout``.

A ``Line`` runs from an ``Output`` through stages to a qudit's drive port,
or from its readout port through stages to an ``Input``. Its kind comes from
the port it ends on, and the sum of its stages' delays becomes the
``delay_ns`` of the ``DriveLine`` or ``ReadoutLine``. The stages are
``Cable``, ``Attenuator``, ``Amplifier`` and the generic ``Stage``
(``delay_ns``, ``gain_db``, ``band_hz``). Lines of one ``Output`` or
``Input`` to several qudits become one shared line, which plays as many
tones at once as it has qudits, up to the count of its bank, and must have
one delay.

A ``Wire`` carries the measured bit of an ``Input`` (or its
``Discriminator``) to a ``Sequencer`` (or an ``Output``'s) over a ``Link``.
Its latency is per wire, not per controller:

.. code-block:: python

   qa = ReadoutUnit()
   dio = Wire(qa.read, awg.cores[0].sequencer, via=Link(100.0))
   system = System(
       parts={"lab_clock": lab_clock, "awg": awg, "qa": qa},
       lines=[
           Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), Qudit(0).drive),
           Line(Qudit(0).readout, Cable(16.0), Amplifier(40), qa.read),
       ],
       wires=[dio],
       measured={dio: 312.0},
   )
   print(system.graph())

``graph()`` lists the parts that several others share, the wires and the
lines in one listing. Errors and listings name each part by where it is
reached first from ``parts``: ``awg.cores[0].tones``. Name a part that is
shared across instruments, such as the reference clock, in ``parts`` to give
it a name of its own.

Where each number comes from
----------------------------

``explain()`` gives each derived number with the parts it comes from:

.. code-block:: python

   print(system.explain())

.. code-block:: text

   awg.cores[0].sequencer -> controllers[0] at 0.3 GHz
     sample rate 2.4 GHz <- awg.cores[0].i, awg.cores[0].q
     timestep 2 cycles <- lcm of 16-sample grid of awg.cores[0].i at 8 samples per cycle = 2; ...
     shortest pulse 4 cycles <- 32 samples of awg.cores[0].i at 8 samples per cycle
     ...
   qa.sequencer -> controllers[1] at 0.5 GHz
     ...
     feedback 200 ns = 100 cycles <- ADC 60 (qa.read.adc) + discriminator 140 (qa.discriminator)
     wire qa.read -> awg.cores[0].sequencer via link 100 ns: measured 312 ns, 12 ns above the
     300 ns derived (ADC 60 + discriminator 140 + link 100); using 312 ns = 156 cycles

``control_system`` plugs into a quantum system as any control system does:

.. code-block:: python

   qs = pulse.quantum_system(
       name="composed",
       qudits={0: PhysicalQudit(0, 5.0e9, 50.0, 30.0, anharmonicity_hz=-2.0e8)},
       clock_ghz=3.0,
       control_system=system.control_system,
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


   events = active_reset.lower(qs.qudits[0]).schedule
   ended = next(e for e in events if e.kind == "readout").end
   conditional = [e for e in events if e.kind == "drive"][-1]
   leaves = conditional.start - 20 * 3  # the drive line's 20 ns, in 3 GHz cycles
   assert leaves == math.ceil((ended + 312 * 3) / 20) * 20

The conditional drive leaves the core on its grid (2 cycles at 0.3 GHz,
20 program cycles), the wire's measured 312 ns after the readout ends.

Measured latencies
------------------

What the parts add up to is a lower bound. A measured latency, in
``measured``, is the time from the end of a readout to the first cycle the
wire's target can act on its bit:

- below the bound, it is an ``InvalidValueError`` that names the wire and
  both values: a measurement or a part is wrong;
- above it, the measured value is used, and ``explain()`` reports the gap.

The derived bound counts the instruments' parts and the link; the stages
of the readout line are its delay, as on any ``ReadoutLine``.
Latencies drift: ``system.with_measured({wire: ns})`` is the same system
derived again with new values. Re-measuring them as the system runs is not
done for you.

Clock rules
-----------

They are checked when the system is made, and the error names the part:

- a sequencer's clock must be a whole multiple of its ``Reference``
  (``core.sequencer: its 0.35 GHz clock is not a whole multiple of its
  0.1 GHz reference lab_clock``);
- a DAC's sample grid must be whole cycles of its sequencer, or divide one
  cycle evenly (``core.i: a 12-sample grid at 8 samples per cycle of
  core.sequencer is 3/2 cycles; a sample grid must be whole sequencer
  cycles``);
- the converters of one sequencer run at one rate.

The program clock of the quantum system must be a whole-cycle ratio of
every controller's clock, as for any control system.

What is not checked yet
-----------------------

The derived controller is what today's ``pulse.Controller`` can state, and
no more:

- Lines that share a ``Tones`` bank are each held to the bank's count of
  tones (``max_frequencies_per_line``). The check of the tones all the
  bank's lines use at once comes in a later release, and ``explain()`` says
  so for each shared bank.
- A ``Memory`` shared by two lines makes the controller's memory
  ``"shared"``; memories of different sizes on one sequencer are held to
  the smallest.
- An output has no fine delay: a line whose delay is not a whole number of
  its controller's timesteps is a compile error, which gives the nearest
  delays that fit.
- The quantum side is a qudit's drive and readout ports. Coupling lines and
  other modalities are not composed yet.
