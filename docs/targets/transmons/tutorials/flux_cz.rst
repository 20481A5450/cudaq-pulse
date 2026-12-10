..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Flux CZ in the Calibration Database
=====================================

On a chip of flux-tunable transmons, a CZ is not a microwave pulse. Each
transmon has a flux line, a current that threads its SQUID and moves its
frequency. A CZ moves two coupled qubits for a short time to where two of
their states have the same energy, lets those states swap and
come back, and moves the qubits home. This tutorial writes that gate for one
pair of ``transmon_surface17`` as one definition of the device's calibration
database, calls it by name from a shot, and reads its conditional phase and
leakage from the simulator.

What you'll learn:

- what a flux CZ does on the chip, and which lines it uses;
- how one definition drives the coupling line of each qudit, with every
  number of the gate a named value;
- how a shot calls the gate by name, and what the simulator says of it;
- how ``rebind`` gives the gate new numbers, and new lengths.

All the code on this page is also one Python script,
:download:`flux_cz.py <../../../tutorials/scripts/flux_cz.py>`; it is the
example :example:`transmon/transmon_surface17_flux_cz.py`.

The gate on the chip
--------------------

The pair is X2 and D4 of :doc:`../transmon_surface17`. The auxiliary X2
idles above the data qubit D4, each at a sweet spot of its SQUID, where its
frequency does not change to first order in flux. The chip's CZ, as Krinner
et al. (Nature 605, 669 (2022)) run it:

- **The data qubit is pulsed up** to the pair's interaction frequency.
- **The auxiliary is parked** a little lower, so that its 1-2 transition
  is at that same frequency. Then ``|11>`` and ``|20>`` (the auxiliary doubly
  excited) have the same energy, and the coupling swaps them.
- **After a full swap and back**, ``|11>`` has gathered a sign that no other
  state has: the conditional phase of a CZ, 180 degrees. If the swap is not
  complete, some of ``|11>`` is left in ``|20>``: leakage.

The data qubit's pulse is *sudden net-zero* (Negirneac et al., PRL 126,
220502 (2021)): two plateaus of opposite flux, joined by a short
transition section. A transmon's frequency is even in flux about its sweet
spot, so both plateaus put the qubit at the same frequency. The pulse
integrates to zero, so the slow distortions of a flux line (a bias tee, long
cable tails) do not build up from gate to gate. The amplitude of the
transition section sets how the two halves of the swap add up, and so the
conditional phase.

In the library a qudit's flux line is its coupling line,
``get_coupling_line(q)``: a line with no tone that plays a real waveform at
baseband, in flux quanta here. What a pulse on it does is the qudit's
``tuning``, here the SQUID circuit the shipped calibration fits for each
qudit (:doc:`../target`).

The pair and its interaction point
----------------------------------

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start imports]
   :end-before: # [end imports]

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start constants]
   :end-before: # [end constants]

The pair's values are named after it, ``X2__D4.cz.<name>``, as the
calibration values of other devices are named after their gates' loci.

The gate as one definition
--------------------------

The gate is Pulse MLIR, one function ``@cz`` of the two qudits and of the
gate's numbers. It gets the drive line and the coupling line of each qudit,
and states the start and length of each operation:

- on the data qubit's coupling line, a plateau at ``%amplitude``, two
  transition sections at ``%transition`` and its negative, and a plateau
  at ``-%amplitude``, between two buffers;
- on the auxiliary's coupling line, ``%park`` and then ``-%park`` for the
  same plateaus;
- both drive lines held for the whole gate, so that no other pulse plays on
  the qubits while their frequencies move;
- after the gate, a turn of each drive tone, ``%phase_aux`` and
  ``%phase_data``: the single-qubit phases the gate leaves, corrected in the
  pulses that follow.

The lengths are ``i64`` values: ``%plateau``, ``%edge`` and ``%buffer``,
summed in the definition for the waits that span them. The definition is
written at plateaus of 62 cycles of the program clock, transition sections
of 2 and buffers of 8, and a load times it for the lengths a call passes.
``transmon_surface17_flux_cz()`` gives its text; a quantum system has it
only when it is given it, so a system without it reads and checks nothing
more:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start cz definition]
   :end-before: # [end cz definition]

.. code-block:: text
   :class: output

   module attributes {pulse.coupling_lines} {
     func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
         %phase_data: f64, %plateau: i64, %edge: i64, %buffer: i64,
         %aux: !pulse.qudit, %data: !pulse.qudit)
             attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
       %zero = arith.constant 0.0 : f64
       %two_edges = arith.addi %edge, %edge : i64
       %half = arith.addi %plateau, %edge : i64
       %half_buffered = arith.addi %half, %buffer : i64
       %whole = arith.addi %half_buffered, %half_buffered : i64
       %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
       %edges_time = pulse.duration_from_int %two_edges : (i64) -> !pulse.duration
       %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
       %da, %ta = pulse.get_drive_line %aux
           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %dd, %td = pulse.get_drive_line %data
           : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
       %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
       %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
       %minus_amplitude = arith.negf %amplitude : f64
       %minus_transition = arith.negf %transition : f64
       %minus_park = arith.negf %park : f64
       %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
       %mid_up = pulse.square %edge, %transition, %zero : i64, f64, f64 -> !pulse.waveform
       %mid_down = pulse.square %edge, %minus_transition, %zero
           : i64, f64, f64 -> !pulse.waveform
       %down = pulse.square %plateau, %minus_amplitude, %zero
           : i64, f64, f64 -> !pulse.waveform
       %park_up = pulse.square %plateau, %park, %zero : i64, f64, f64 -> !pulse.waveform
       %park_down = pulse.square %plateau, %minus_park, %zero
           : i64, f64, f64 -> !pulse.waveform
       %fd1 = pulse.wait %fd, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fd2 = pulse.drive_baseband %fd1, %up
           <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd3 = pulse.drive_baseband %fd2, %mid_up
           <{duration_cycles = 2 : i64, start_cycles = 70 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd4 = pulse.drive_baseband %fd3, %mid_down
           <{duration_cycles = 2 : i64, start_cycles = 72 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd5 = pulse.drive_baseband %fd4, %down
           <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fd6 = pulse.wait %fd5, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fa1 = pulse.wait %fa, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fa2 = pulse.drive_baseband %fa1, %park_up
           <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fa3 = pulse.wait %fa2, %edges_time
           <{duration_cycles = 4 : i64, start_cycles = 70 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %fa4 = pulse.drive_baseband %fa3, %park_down
           <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
           : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
       %fa5 = pulse.wait %fa4, %buffer_time
           <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
           : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
       %da1 = pulse.wait %da, %whole_time
           <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
       %dd1 = pulse.wait %dd, %whole_time
           <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
           : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
       %ta1 = pulse.shift_phase %ta, %phase_aux
           <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
           : !pulse.tone, f64 -> !pulse.tone
       %td1 = pulse.shift_phase %td, %phase_data
           <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
           : !pulse.tone, f64 -> !pulse.tone
       return
     }
   }

The quantum system keeps it under its name, and a system file keeps it in
its ``"calibrations"`` block (:doc:`../../../user_guide/calibrations`):

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. code-block:: text
   :class: output

   X2 idles at 5.885 GHz
   D4 idles at 3.878 GHz
   X2-D4: interaction at 5.276 GHz
   program clock 2.0 GHz; gates kept: ['cz']

The interaction frequency is the pair's, from the chip's calibrated CZ. The
two flux amplitudes follow from the qudits' tunings: the data qubit's puts
its 0-1 transition at the interaction frequency, and the auxiliary's puts
its 1-2 transition there.

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start amplitudes]
   :end-before: # [end amplitudes]

.. code-block:: text
   :class: output

   data -0.3015 flux quanta, auxiliary +0.2001 flux quanta
   auxiliary 1-2 transition at 5.276 GHz

A shot that calls the gate by name
----------------------------------

The shot holds no pulse of its own. It fetches the lines of its two qudits
and calls ``@cz``, which it does not define, so ``pulse.load`` runs the
system's definition there. The shot names each of the gate's numbers after
the pair in ``pulse.param_names``, and ``values=`` gives them:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start shot]
   :end-before: # [end shot]

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start values]
   :end-before: # [end values]

.. code-block:: text
   :class: output

   drive 8 62
   drive 70 2
   drive 72 2
   drive 74 62
   drive 8 62
   drive 74 62

The first four drives are the data qubit's net-zero pulse, the last two the
auxiliary's park. The transition amplitude is 0.948 of the plateau's, and
the plateaus 62 cycles: the values a calibration of the simulated gate
picked. The sweeps below vary two of them.

What the simulator says
-----------------------

The simulation runs the two qudits with three levels each, so that ``|20>``
is there to leak to. The conditional phase is read from a start in
``|++>``, as the phase ``|11>`` gathers beyond what ``|01>`` and ``|10>`` gather alone;
the leakage from a start in ``|11>``, as the population that ends outside the
four states of the qubits:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start measure]
   :end-before: # [end measure]

.. code-block:: text
   :class: output

   conditional phase 179.8 degrees, leakage 9.3e-04
   phase gathered alone: data 240.7 degrees, auxiliary 319.8 degrees

The phases each qubit gathers alone are what ``%phase_data`` and
``%phase_aux`` correct: a turn of each drive tone after the gate, so that
the gates that follow drive in the qubit's new phase. On the chip they are
measured with a Ramsey sequence on each qubit around the CZ.

Sweeping the named values
-------------------------

Each number of the gate is a value of the loaded program, so ``rebind``
gives a program with another one, without loading or scheduling it again.
The transition amplitude moves the conditional phase and leaves the
leakage small:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sweep transition]
   :end-before: # [end sweep transition]

.. code-block:: text
   :class: output

   transition 0.920 x amplitude:  150.1 degrees, leakage 1.6e-03
   transition 0.948 x amplitude:  179.8 degrees, leakage 9.3e-04
   transition 0.980 x amplitude:  210.8 degrees, leakage 1.1e-03

The auxiliary's park sets how close ``|11>`` and ``|20>`` come. A few MHz off,
the swap is no longer complete and the leakage grows:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start sweep park]
   :end-before: # [end sweep park]

.. code-block:: text
   :class: output

   1-2 transition -2 MHz off:  202.7 degrees, leakage 1.2e-03
   1-2 transition +0 MHz off:  179.8 degrees, leakage 9.3e-04
   1-2 transition +2 MHz off:  154.5 degrees, leakage 2.2e-03

These two sweeps are the two knobs a calibration of the chip's CZ turns.

A new length
------------

A value that sets a length is put into the program when it is loaded.
``rebind`` of a plateau's length loads the shot again with it and
schedules it, and the gate gets longer by twice the change, one for each
plateau. A new amplitude keeps every operation where it was:

.. literalinclude:: ../../../../examples/transmon/transmon_surface17_flux_cz.py
   :language: python
   :start-after: # [start rebind length]
   :end-before: # [end rebind length]

.. code-block:: text
   :class: output

   gate length: 72 ns, then 74 ns

On a chip with tunable couplers
-------------------------------

On chips whose pairs are joined by a tunable coupler, the CZ is a flux
pulse on the coupler instead: a line that reaches the pair, not one qudit.
The same gate name maps to that device's definition, which gets the pair's
coupling line, ``pulse.get_coupling_line %a, %b``, and drives it at
baseband as above; a shot of that device hands the call the pair's line.
A coupling whose exchange such a line turns on states it with ``control=``
(:doc:`../../../user_guide/quantum_systems`).

What this gate does not model
-----------------------------

- **The flux pulse is square on the program clock.** On the chip the
  plateaus' edges are filtered, and the flux line distorts the pulse; the
  definition's squares jump in one cycle of the program clock.
- **The calibrated ``FluxCZ`` of the system is unchanged.** It still holds
  the chip's slot and sends no pulse; this gate is the definition the shot
  calls.
