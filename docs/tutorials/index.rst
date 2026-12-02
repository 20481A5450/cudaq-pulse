..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Tutorials
=========

Each tutorial builds one idea from a few short snippets you can run on a
laptop, and ends by pointing to the example files that take it further.
Each page's code is also one Python script you can download from the page.

New here? Start with :doc:`../getting_started`, then
:doc:`first_pulse_program`. After that, go to the group that matches what
you are doing. Inside a group the tutorials are in reading order, and each
row says what the tutorial needs.

The group "Start" comes before the use cases of
:doc:`the landing page <../index>` and is not one of them. "Extend the
compiler" has no tutorial; it begins at :doc:`../architecture/pipeline`.

Most tutorials run on the built-in ``transmon_surface17`` quantum system.
:doc:`../user_guide/transmon_surface17` shows its layout, frequencies and
calibrated gates.


Start
-----

For everyone, after :doc:`../getting_started`. Read first:
:doc:`first_pulse_program`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`first_pulse_program`
     - Install, write one kernel, simulate a Rabi oscillation and read the schedule
     - First steps
     - A CPU
   * - :doc:`several_qubits`
     - Drive a register of qubits, line pulses up with sync, compare two schedules
     - Core
     - A CPU

This group has a page of its own: :doc:`by_use_case/start`.

Bring up control electronics
----------------------------

For people who own the FPGA or AWG stack and write the backend that feeds
it. Read first: :doc:`control_electronics`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`control_electronics`
     - Describe a control system, compile for it and lower a program to per-channel sequencer instructions
     - Core
     - A CPU; a control system you describe on the page
   * - :doc:`control_systems`
     - Put five control systems under one chip and see what latency and limits cost
     - Core
     - A CPU; control systems described on the page
   * - :doc:`kernel_to_controller`
     - Read the exported program, then write, register and validate a small backend
     - Core
     - A CPU
   * - :doc:`isa_lowering`
     - Lower a program to a toy controller's instruction set, one kind of event at a time (experimental)
     - Advanced
     - A CPU; the toy instruction set of its example
   * - :doc:`isa_limits`
     - See what the compiler does about six controller limits, so a small instruction set is enough (experimental)
     - Advanced
     - A CPU; :doc:`isa_lowering` first

This group has a page of its own: :doc:`by_use_case/control_electronics`.

Calibrate a device
------------------

For people who tune up and characterize qubits. Read first:
:doc:`coherence`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`coherence`
     - Measure T1, Ramsey fringes and an echo on a simulated qubit
     - First steps
     - A CPU
   * - :doc:`idle_replacement`
     - Fill a qubit's idle time during a readout with echo pulses
     - Core
     - A CPU
   * - :doc:`adaptive_calibration`
     - Track a drifting T1 with an estimator that picks each wait during the run
     - Advanced
     - A CPU; :doc:`classical_calls` first

This group has a page of its own: :doc:`by_use_case/calibration`.

Run feedback and error correction
---------------------------------

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Read first: :doc:`measure_and_react`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`measure_and_react`
     - Build an active reset: read a qubit out and flip it back only if it read 1
     - First steps
     - A CPU
   * - :doc:`classical_calls`
     - Call a decoder during a shot, with a deadline and a fallback
     - Core
     - A CPU
   * - :doc:`realtime_decoding`
     - Run one round of a repetition code with a decoder that must answer in time
     - Advanced
     - A CPU; its last section an NVIDIA GPU and CUDA-Q QEC
   * - :doc:`t_state_injection`
     - Prepare a T state, measure it by tomography and improve it with a herald
     - Advanced
     - A CPU; :doc:`measure_and_react` and :doc:`classical_calls` first

This group has a page of its own: :doc:`by_use_case/feedback_and_error_correction`.

Describe a QPU
--------------

For people with a device of their own. Read first:
:doc:`own_quantum_system`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`own_quantum_system`
     - Describe qudits, a coupling and calibrated pulses from measured numbers, and save them to a file
     - Core
     - A CPU

This group has a page of its own: :doc:`by_use_case/describe_a_qpu`.

Simulation
----------

For people who run programs without control electronics; see also
:doc:`../simulation/index`. Read first: :doc:`first_pulse_program`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`first_pulse_program`
     - Install, write one kernel, simulate a Rabi oscillation and read the schedule
     - First steps
     - A CPU; listed under Start
   * - :doc:`gpu_simulation`
     - Run a coupled pair on the CPU and then on a GPU (research preview)
     - Core
     - Linux and an NVIDIA GPU; its CPU parts run anywhere

This group has a page of its own: :doc:`by_use_case/simulate`.

.. toctree::
   :hidden:

   by_use_case/start
   by_use_case/control_electronics
   by_use_case/calibration
   by_use_case/feedback_and_error_correction
   by_use_case/describe_a_qpu
   by_use_case/simulate
