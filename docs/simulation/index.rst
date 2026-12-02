..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulation
==========

A compiled program can be run without control electronics in two ways.
*Simulation* evolves the quantum system's model under the program's pulses,
on a CPU or on an NVIDIA GPU. *Emulation* runs the program's timing and its
classical calls in virtual time, without physics. This section holds what
the documentation says about both; the pages about kernels, control systems
and compiling do not depend on it.

.. toctree::
   :maxdepth: 1

   ../user_guide/gpu_execution

What you can do with a compiled program
---------------------------------------

Simulate it (``pulse.simulate``, with the NumPy reference on any machine or
on an NVIDIA GPU), or emulate it in virtual time against its classical
services (``classical.emulation.emulate``). Both take the program that a
controller backend takes; see :doc:`../tutorials/control_electronics` for
that path.

Read first: :doc:`../tutorials/first_pulse_program`, the CPU simulation
tutorial. Where to read about each:

- :doc:`../tutorials/first_pulse_program` simulates one qubit on a CPU, and
  the tutorials after it use simulation to check what their programs do.
- :doc:`../tutorials/gpu_simulation` runs the same call on a GPU, and
  :doc:`../user_guide/gpu_execution` states what GPU simulation supports.
- "Simulation" and "Emulation" in :doc:`../user_guide/classical_calls`
  cover programs that call classical functions.
- :doc:`../api/simulation` is the reference of ``pulse.simulate`` and its
  result.

.. _simulation-install:

Install for GPU simulation
--------------------------

``pip install cudaq-pulse`` installs the compiler and CPU simulation (Linux
and macOS), as :doc:`../getting_started` shows. For GPU simulation on
Linux, also install one CUDA extra, never both:

.. code-block:: bash

   # CUDA 12 libraries: NVIDIA driver 525.60.13 or newer
   pip install "cudaq-pulse[cu12]"

   # CUDA 13 libraries instead: NVIDIA driver 580 or newer
   # pip install "cudaq-pulse[cu13]"

``[gpu]`` is an alias for ``[cu12]``. Each CUDA extra installs cuDensityMat
and the CUDA runtime libraries it needs from PyPI; the two extras write the
same files, so install only one of them per environment.

.. list-table:: Supported platforms
   :header-rows: 1

   * - Platform
     - Python
     - Capabilities
   * - Linux x86_64 and aarch64, glibc 2.28 or newer
     - 3.12+
     - Compiler and CPU simulation; GPU simulation with ``[cu12]`` or
       ``[cu13]``
   * - macOS 11 or newer, arm64
     - 3.12+
     - Compiler and CPU simulation

GPU simulation additionally requires an NVIDIA GPU with compute capability 7.0
or newer and a Linux driver of at least 525.60.13 for ``[cu12]`` or 580 for
``[cu13]``. The driver is the only system requirement: no CUDA toolkit or
cuQuantum SDK installation is needed. See :doc:`../user_guide/gpu_execution`.

Every installation can trace, compile, transform, inspect and simulate
kernels, the last with the NumPy reference, and has the
``cudaq-pulse-opt`` MLIR driver on ``PATH``. Only GPU simulation needs the GPU, and it
never degrades silently; see :ref:`gpu-errors`. If something does not
work, run ``python -m cudaq_pulse.doctor`` first. Without a CUDA extra it
ends with ``Result: OK, compilation and CPU simulation work; GPU simulation
is not set up.`` and names the extra and driver that enable GPU simulation.

Two of the doctor's options are about GPU simulation; the others are in
:doc:`../getting_started`:

.. list-table:: Doctor options for GPU simulation
   :header-rows: 1

   * - Option
     - What it does
     - See
   * - ``--allow-no-gpu``
     - Succeed when compilation and CPU simulation work, even if GPU
       simulation is set up but unavailable because the build has no GPU
       runtime or no usable device or driver exists.
     - :doc:`../user_guide/gpu_execution`
   * - ``--expect-no-device``
     - Succeed only if every GPU library loads and the sole problem is
       that no usable GPU device exists.
     - :doc:`../user_guide/gpu_execution`

.. _simulation-first:

Simulate a kernel
-----------------

The kernel here is the kernel of :doc:`../getting_started`: one drive
pulse on a qubit of the built-in quantum system, then a readout.

.. code-block:: python

   import cudaq_pulse as pulse


   @pulse.kernel
   def rabi(qudit, amplitude: float):
       drive_line = get_drive_line(qudit)
       readout_line = get_readout_line(qudit)
       flip = gaussian(
           duration=32 * pulse.ns,
           amplitude=amplitude,
           sigma=8 * pulse.ns,
       )

       drive(drive_line, flip)
       # Start the readout after the drive pulse ends.
       sync(drive_line, readout_line)
       return readout(readout_line, square(300 * pulse.ns, 0.05))


   system = pulse.quantum_system("transmon_surface17")
   qubit = system.qudits[0]

A call of the kernel compiles it and simulates one shot on the CPU, no GPU
needed:

.. code-block:: python

   outcome = rabi(qubit, 0.16)
   print(outcome)   # the readout's outcome, 0 or 1

A call returns what the kernel returns, here the outcome of its readout.

For populations, many shots or other options, ``pulse.simulate`` takes the
kernel and the same arguments and returns the result:

.. code-block:: python

   result = pulse.simulate(rabi, qubit, 0.16)
   print(f"P(1) = {result.level_population(1):.3f}")

   shots = pulse.simulate(rabi, qubit, 0.16, shots_count=1000, seed=7)
   print(int((shots.records == 1).sum()), "of 1000 shots read 1")

.. code-block:: text
   :class: output

   P(1) = 0.963
   956 of 1000 shots read 1

:doc:`../tutorials/first_pulse_program` goes on from here: a sweep of the
amplitude, shots, and the schedule drawn.

How simulation lowers a program
-------------------------------

**Lower and simulate** -- ``pulse.simulate(kernel, *args)`` compiles a
call and evolves it with the NumPy reference, and
``pulse.simulate(kernel, *args, backend="gpu")`` on the GPU, through the native
Pulse -> QOp -> CuDensityMat -> LLVM lowering (``scheduled.mlir("llvm")``).
A program compiled already is simulated the same way without compiling
it again: ``pulse.simulate(program, *values)`` binds the values of its
run-time float parameters as ``program.bind(values)`` does.

GPU simulation via NVIDIA cuDensityMat is a preview capability; see
:doc:`../user_guide/gpu_execution`. The next section shows each level of
the lowering, and :doc:`../architecture/simulation_dialects` lists the
operations of its two dialects.

The simulation lowering, level by level
---------------------------------------

For GPU simulation, three dialect conversion passes lower the IR:

1. **Pulse -> QOp**: Converts pulse operations to quantum operator
   algebra (Hamiltonians, Lindbladians)
2. **QOp -> CuDensityMat**: Maps operators to cuDensityMat API calls
3. **CuDensityMat -> LLVM**: Final lowering to LLVM IR with runtime
   library calls

``mlir(level)`` on a scheduled kernel gives the program's text at the Pulse
level or at any of the three levels below it. This block lowers a kernel
that drives one qubit and prints each level (a program that measures is
lowered along a measurement-outcome path instead, as the next paragraph
says, and ``mlir`` of a level below Pulse raises for it):

.. code-block:: python

   import cudaq_pulse as pulse

   @pulse.kernel
   def two_pulses(qubit, amplitude: float, duration, sigma):
       drive_line = get_drive_line(qubit)
       drive(drive_line, gaussian(duration, amplitude, sigma))
       wait(drive_line, duration)
       drive(drive_line, gaussian(duration, amplitude, sigma))

   qs = pulse.quantum_system("transmon_surface17")
   scheduled = two_pulses.lower(qs.qudits[0], 0.16, 32 * pulse.ns, 8 * pulse.ns)
   print(scheduled.mlir("pulse"))  # the scheduled Pulse dialect
   print(scheduled.mlir("qop"))    # quantum operators: the Hamiltonian and dissipators
   print(scheduled.mlir("cudm"))   # cuDensityMat operators and evolution
   print(scheduled.mlir("llvm"))   # the LLVM dialect, ready to compile

The simulation lowering supports transmon models with any number of levels in
a rotating frame. A program that measures is lowered one interval at a time
along a measurement-outcome path, and the intervals are joined by projecting
the state. Systems without a simulation model (a quantum system whose ``model`` is
``None`` or has no simulator) and unspecialized waveforms are rejected
instead of silently approximated. See
:doc:`../user_guide/gpu_execution` for the complete model and limitations.

:example:`transmon/transmon_surface17_full_pipeline.py`
prints each stage of the lowering: the Pulse MLIR, the QOp form and the LLVM
IR.

Run the GPU tests
-----------------

``pytest tests`` on a GPU installation also runs the GPU suite (see "Running
the Tests" in :doc:`../getting_started`). The GPU tests exercise
single-qubit drive evolution, T1 decay, two-qubit XX
coupling, integrator parity, and the public compile/JIT path. Selecting them
on an installation that cannot run them stops pytest immediately and reports
which of the three GPU errors applies, rather than skipping them. They are
research regression tests, not a production numerical-accuracy
qualification.
