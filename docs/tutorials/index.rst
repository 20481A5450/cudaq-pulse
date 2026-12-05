..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Tutorials
=========

Each tutorial builds one idea from a few short snippets you can run on a
laptop, and ends by pointing to the example files that take it further.
Each page's code is also one Python script you can download from the page.

New here? Start with :doc:`../getting_started`, then
:doc:`first_pulse_program`. After that, go
to the group that matches what you are doing. Inside a group the tutorials are in reading order, and each
card's last line gives the tutorial's level and what it needs.

The group "Start" comes before the use cases of
:doc:`the landing page <../index>` and is not one of them. "Extend the
compiler" has no tutorial; it begins at :doc:`../architecture/pipeline`.

Teaching with CUDA-Q Pulse? The tutorials form a sequence that runs on a laptop CPU, and
the :ref:`Challenges <examples-challenges>` are exercises that score
themselves.

A tutorial with a tab for each type of QPU shows each step's code for
every target that runs it; pick the QPU at the top of the page, and the
other tutorials keep the choice. Its card here names each target. A
tutorial that runs on one target lives with that target's pages under
:doc:`../targets/index`, and its card here names the target. Most run on
the transmon target's built-in ``transmon_surface17`` quantum system:
:doc:`../targets/transmons/target` describes the target, and
:doc:`../targets/transmons/transmon_surface17` shows the system's layout,
frequencies and calibrated gates.


Start
-----

For everyone, after :doc:`../getting_started`. Read first:
:doc:`first_pulse_program`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: first_pulse_program
      :link-type: doc
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate it, sweep its amplitude, take shots and read the schedule

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU · Transmons · Cat Qubits

   .. grid-item-card:: Several Qubits: Registers, Sync and Scheduling
      :link: several_qubits
      :link-type: doc
      :link-alt: Several Qubits: Registers, Sync and Scheduling

      Drive a register of qudits, line pulses up with sync, compare two schedules, see a coupled neighbour's shift

      .. card-footer::

         Core · A CPU · Transmons · Cat Qubits

This group has a page of its own: :doc:`by_use_case/start`.

Bring up control electronics
----------------------------

For people who own the FPGA or AWG stack and write the backend that feeds
it. Read first: :doc:`control_electronics`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: From a Kernel to Your Control Electronics
      :link: control_electronics
      :link-type: doc
      :link-alt: From a Kernel to Your Control Electronics

      Describe a control system, compile for it and lower a program to per-channel sequencer instructions

      .. card-footer::

         :bdg-primary:`Read first` Core · A CPU; a control system you describe on the page

   .. grid-item-card:: One QPU, Several Control Systems
      :link: ../targets/transmons/tutorials/control_systems
      :link-type: doc
      :link-alt: One QPU, Several Control Systems

      Put five control systems under one chip and see what latency and limits cost

      .. card-footer::

         Core · A CPU; control systems described on the page · Transmons

   .. grid-item-card:: From Kernel to Controller
      :link: ../targets/transmons/tutorials/kernel_to_controller
      :link-type: doc
      :link-alt: From Kernel to Controller

      Read the exported program, then write, register and validate a small backend

      .. card-footer::

         Core · A CPU · Transmons

   .. grid-item-card:: Lowering to Your Controller's Instruction Set
      :link: isa_lowering
      :link-type: doc
      :link-alt: Lowering to Your Controller's Instruction Set

      Lower a program to a toy controller's instruction set, one kind of event at a time (experimental)

      .. card-footer::

         Advanced · A CPU; the toy instruction set of its example

   .. grid-item-card:: Getting More out of Your Controller's Instruction Set
      :link: isa_limits
      :link-type: doc
      :link-alt: Getting More out of Your Controller's Instruction Set

      See what the compiler does about six controller limits, so a small instruction set is enough (experimental)

      .. card-footer::

         Advanced · A CPU; "Lowering to Your Controller's Instruction Set" first

This group has a page of its own: :doc:`by_use_case/control_electronics`.

Calibrate a device
------------------

For people who tune up and characterize qubits. Read first:
:doc:`../targets/transmons/tutorials/coherence`.

Today "a device" is the simulated model: these tutorials calibrate the
model of the built-in system, and on hardware the same kernels run through
a backend. The step that puts a measured value back into the system
description is "Follow a recalibration" in :doc:`../targets/transmons/tutorials/own_quantum_system`.
"Idle Replacement" is in this group but is not a calibration step: it
protects a qubit while a neighbour is read out.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: ../targets/transmons/tutorials/coherence
      :link-type: doc
      :link-alt: Coherence: T1, Ramsey and Echo

      Measure T1, Ramsey fringes and an echo on a simulated qubit

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU · Transmons

   .. grid-item-card:: Idle Replacement: Echoing a Readout's Crosstalk
      :link: ../targets/transmons/tutorials/idle_replacement
      :link-type: doc
      :link-alt: Idle Replacement: Echoing a Readout's Crosstalk

      Protect a qubit during a neighbour's readout with echo pulses

      .. card-footer::

         Core · A CPU · Transmons

   .. grid-item-card:: Adaptive Calibration in One Program
      :link: ../targets/transmons/tutorials/adaptive_calibration
      :link-type: doc
      :link-alt: Adaptive Calibration in One Program

      Track a drifting T1 with an estimator that picks each wait during the run

      .. card-footer::

         Advanced · A CPU; "Calling Classical Code During Quantum Runtime" first · Transmons

This group has a page of its own: :doc:`by_use_case/calibration`.

Run feedback and error correction
---------------------------------

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Read first: :doc:`measure_and_react`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React
      :link: measure_and_react
      :link-type: doc
      :link-alt: Measure and React

      Branch on a readout during a shot: read a qudit out and flip it back only if it read 1

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU · Transmons · Cat Qubits

   .. grid-item-card:: Calling Classical Code During Quantum Runtime
      :link: ../targets/transmons/tutorials/classical_calls
      :link-type: doc
      :link-alt: Calling Classical Code During Quantum Runtime

      Call a decoder during a shot, with a deadline and a fallback

      .. card-footer::

         Core · A CPU · Transmons

   .. grid-item-card:: Real-Time Decoding with a Deadline
      :link: ../targets/transmons/tutorials/realtime_decoding
      :link-type: doc
      :link-alt: Real-Time Decoding with a Deadline

      Decode a repetition code's syndrome with a deadline, and fall back to a table when the decoder is late

      .. card-footer::

         Advanced · A CPU; its last section an NVIDIA GPU and CUDA-Q QEC · Transmons

   .. grid-item-card:: T-State Injection and a Heralded Repeat-Until-Success Loop
      :link: ../targets/transmons/tutorials/t_state_injection
      :link-type: doc
      :link-alt: T-State Injection and a Heralded Repeat-Until-Success Loop

      Prepare a T state, measure it by tomography and improve it with a herald

      .. card-footer::

         Advanced · A CPU; "Measure and React" and "Calling Classical Code During Quantum Runtime" first · Transmons

This group has a page of its own: :doc:`by_use_case/feedback_and_error_correction`.

Describe a QPU
--------------

For people with a device of their own. Read first:
:doc:`../targets/transmons/tutorials/own_quantum_system`.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Describe Your Own Quantum System
      :link: ../targets/transmons/tutorials/own_quantum_system
      :link-type: doc
      :link-alt: Describe Your Own Quantum System
      :columns: 12 12 8 8

      Describe qudits, a coupling and calibrated pulses from measured numbers, and save them to a file

      .. card-footer::

         :bdg-primary:`Read first` Core · A CPU · Transmons

This group has a page of its own: :doc:`by_use_case/describe_a_qpu`.

Simulate a device
-----------------

For people who run programs without control electronics; see also
:doc:`../simulation/index`. Read first: :doc:`first_pulse_program`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: first_pulse_program
      :link-type: doc
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate it, sweep its amplitude, take shots and read the schedule

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU; listed under Start · Transmons · Cat Qubits

   .. grid-item-card:: Simulating on a GPU
      :link: ../targets/transmons/tutorials/gpu_simulation
      :link-type: doc
      :link-alt: Simulating on a GPU

      Run a coupled pair on the CPU and then on a GPU (research preview)

      .. card-footer::

         Core · Linux and an NVIDIA GPU; its CPU parts run anywhere · Transmons

   .. grid-item-card:: A Storage Mode and Its Ancilla
      :link: ../targets/cat_qubits/tutorials/storage_mode
      :link-type: doc
      :link-alt: A Storage Mode and Its Ancilla

      Drive and count a storage mode, lose its photons, measure an ancilla's dispersive shift and read a cat's parity (the cat-qubit target, in development)

      .. card-footer::

         Core · A CPU · Cat Qubits

This group has a page of its own: :doc:`by_use_case/simulate`.

.. toctree::
   :hidden:

   by_use_case/start
   by_use_case/control_electronics
   by_use_case/calibration
   by_use_case/feedback_and_error_correction
   by_use_case/describe_a_qpu
   by_use_case/simulate
