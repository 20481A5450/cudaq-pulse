..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

User Guide
==========

The guide explains each part of CUDA-Q Pulse in depth and is where to look
something up. It follows the order of the work: describe your hardware,
write kernels, compile and schedule them, lower them to your electronics,
and measure and feed back. If you would rather learn by doing, the
:doc:`../tutorials/index` teach the same subjects step by step.

The groups below are the steps of that work, not the six use cases of
:doc:`the landing page <../index>`; :doc:`../use_cases` lists the guide
pages under each use case.

Each entry says what you can do after reading the page and what kind of
page it is: an explanation, a how-to, or a reference.

Describe your hardware
----------------------

What the compiler needs to know before it can check a program: the chip and the electronics that drive it.

.. container:: guide-cards

   .. container:: guide-card

      :doc:`quantum_systems`

      State your qudits, couplings and calibrated pulses in Python or a system file, and address them from a program.

      *Explanation and reference*

   .. container:: guide-card

      :doc:`transmon_surface17`

      Read the layout, frequencies, coherence and calibrated gates of the system the tutorials run on, as a worked description.

      *Reference*

   .. container:: guide-card

      :doc:`control_systems`

      State each controller's clock, timestep, line delays, shared lines, waveform memory and limits, with every field in a table, so that a program your electronics cannot run fails when it compiles.

      *Reference*

Write kernels
-------------

The language a pulse program is written in.

.. container:: guide-cards

   .. container:: guide-card

      :doc:`kernels`

      Write kernels with arguments, loops, branches on measurements and calls to other kernels, and know which Python a kernel accepts.

      *Explanation and reference*

   .. container:: guide-card

      :doc:`operations`

      Look up every operation and waveform a kernel can use, and try each envelope in the waveform explorer.

      *Reference*

   .. container:: guide-card

      :doc:`conventions`

      Know what a bare number means, which way a phase turns a pulse and what sign an exported phase has, each with a snippet that shows it.

      *Reference*

   .. container:: guide-card

      :doc:`editors`

      Get completion and checked arguments for the operations inside a kernel.

      *How-to*

Compile and schedule
--------------------

From a kernel to a timed program.

.. container:: guide-cards

   .. container:: guide-card

      :doc:`compilation`

      Call, compile and lower kernels, read a program's schedule, MLIR and metrics, fill idle time, and load a scheduled program.

      *How-to and reference*

   .. container:: guide-card

      :doc:`scheduling`

      Pick when each operation starts: the policies, one kernel under each, and what a control system adds.

      *Explanation*

   .. container:: guide-card

      :doc:`custom_passes`

      Check a schedule in Python, or load your own MLIR passes as a plugin.

      *How-to*

Lower to your electronics
-------------------------

From a timed program to what a controller executes.

.. container:: guide-cards

   .. container:: guide-card

      :doc:`backend_program`

      Read every key of the program a backend receives: its events, its run-time expressions and the structured format.

      *Reference*

   .. container:: guide-card

      :doc:`writing_backends`

      Implement the backend interface, register the backend by its entry point and validate it against the export test corpus.

      *How-to and reference*

Measure and feed back
---------------------

Decisions during a shot.

.. container:: guide-cards

   .. container:: guide-card

      :doc:`classical_calls`

      Declare a decoder or an estimator with its latency, call it from a kernel with a deadline, read the timing report, emulate it, and calibrate while the QPU runs.

      *How-to and reference*

Simulation
----------

Running a compiled program without control electronics has a section of
its own: :doc:`../simulation/index`.

.. toctree::
   :hidden:

   quantum_systems
   kernels
   operations
   conventions
   editors
   compilation
   scheduling
   custom_passes
   classical_calls
