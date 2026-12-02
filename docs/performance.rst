..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

.. _performance-notes:

Performance and Cost
====================

What CUDA-Q Pulse costs, for people who size a control stack or a workflow
around it: how long a compile takes and what it grows with, what a second
call costs, and what checking and exporting a program for a controller
cost. Each part gives the command that measures it on your machine.

Measured numbers that the documentation and announcements quote come with
the command that measures each one again. They come from one machine and one
build, not a guarantee; times in particular move with the machine and its
load. Where this page states how a cost grows but gives no number, none has
been published yet, and the script named there measures it.

.. contents:: On this page
   :local:
   :depth: 1

What a compile grows with
-------------------------

A compile traces the kernel, builds the module, runs the passes and
schedules. It grows with the operations the kernel *holds*, not with the
operations a run *executes*:

- a loop the compiler keeps rolled holds its body once, whatever its trip
  count; a loop unrolled while tracing holds its body once per iteration
  (``Controller.max_instructions`` in :doc:`api/quantum_systems` describes
  the two);
- ``scheduled.metrics`` gives each stage's time for any program
  (``trace_ms``, ``ffi_ms``, ``passes_ms``, ``schedule_ms``, ``total_ms``;
  see "Inspecting a compilation" in :doc:`user_guide/compilation`).

The next section measures one large program, stage by stage.
``benchmarks/compiler/compile_time.py`` compiles six smaller workloads and
compares them with a stored baseline.

QEC-Scale Compilation
---------------------

``benchmarks/simulation/qec_scaling.py`` builds a synthetic syndrome
extraction cycle of a rotated surface code of distance *d* on
:math:`2d^2 - 1` qudits, then traces, builds, verifies and schedules it (no
optimization passes). Each repeat compiles from scratch; the script prints
each stage's median over the repeats:

.. code-block:: bash

   python benchmarks/simulation/qec_scaling.py --distances 31 --repeats 5

.. list-table::
   :header-rows: 1
   :widths: 16 16 16 26 26

   * - Distance
     - Qudits
     - Operations
     - Compile time, median of 5
     - Peak memory of the process
   * - 31
     - 1,921
     - 20,401
     - 263 ms
     - about 53 MB

Of the 263 ms, tracing the kernel takes 224 ms, building the module 17 ms,
verifying it 4.2 ms and scheduling 18 ms. The peak memory is the maximum
resident set size of the whole Python process, imports included, as
``getrusage`` reports it.

Host: an x86-64 Linux workstation, idle apart from the benchmark, running it
in the ``quay.io/pypa/manylinux_2_28_x86_64`` image that the wheels are built
in: Python 3.12, NumPy 2.5, and cudaq-pulse built from source there (a
development build of 0.1.0, compiler and CPU simulation). In six runs of the
command above the median compile time was 256 to 265 ms, and the fastest
single compile 256 ms. The table gives the middle run.

``--code gross`` builds the same kind of cycle for the [[144,12,12]]
bivariate bicycle ("gross") code instead: 144 data and 144 check qudits,
each check interacting with its six data qudits in turn, with any two
qudits allowed to couple. It is measured the same way:

.. code-block:: bash

   python benchmarks/simulation/qec_scaling.py --code gross --repeats 5

.. list-table::
   :header-rows: 1
   :widths: 16 16 16 26 26

   * - Code
     - Qudits
     - Operations
     - Compile time, median of 5
     - Peak memory of the process
   * - [[144,12,12]]
     - 288
     - 4,320
     - 54 ms
     - about 41 MB

Of the 54 ms, tracing the kernel takes 45 ms, building the module 3.6 ms,
verifying it 0.9 ms and scheduling 4.2 ms. These come from the host and
image above, lightly loaded, with the cudaq-pulse 0.1.0 wheels and this
script. In five runs of the command
the median compile time was 53 to 54 ms and the peak memory 40 to 41 MB;
the table gives the middle run. In the same session, the distance-31
command gave 265 ms (264 to 269 ms in five runs) and 53 MB.

Calling again with new values
-----------------------------

A kernel compiles on its first call with new arguments; later calls reuse
the compilation. ``float`` parameters stay arguments of the scheduled
module, so a call with a new value binds it and compiles nothing, and a
sweep over an amplitude compiles once ("Arguments" in
:doc:`user_guide/compilation`).

No number is published for this yet. To measure it,
``benchmarks/compiler/specialize_bench.py`` prints the median time of a new
float value on a compiled kernel against a fresh compile, for kernels of
growing size.

.. code-block:: bash

   python benchmarks/compiler/specialize_bench.py

Checking and exporting for a controller
---------------------------------------

Compiling for a control system checks the scheduled program against every
controller, and a backend then reads the program. What the guide states
about their cost ("Cost" in :doc:`user_guide/writing_backends`):

- a control system without controllers adds nothing to compilation;
- the export and the limit checks are native code;
- the default export takes time and memory linear in a program's
  executions; the structured one, and the checks, cost as much for a loop
  whose iterations repeat as its first two iterations and its last,
  whatever its trip count.

No number is published for this yet. To measure it,
``benchmarks/compiler/controller_export.py`` compiles, checks and exports
three large programs (many rounds unrolled, the same rounds in a rolled
loop, and nested rolled loops) and prints each one's compile time, export
time, export size and peak memory.

.. code-block:: bash

   python benchmarks/compiler/controller_export.py --small

What is checked on every change
-------------------------------

The ``perf-gate`` job of the continuous integration counts the work of the
cases in ``benchmarks/perf_gate/cases.py`` (compiles of small and large
kernels, binding new values, the controller export, the setup of a
simulation) and blocks a change that makes one slower; ``CONTRIBUTING.md`` at the repository root describes it.

Simulation
----------

Simulation has a section of its own, :doc:`simulation/index`. The number
below is a statistic of a simulated experiment, not a timing.

Adaptive T1 Estimation
----------------------

``benchmarks/classical/adaptive_t1_estimates.py`` runs the adaptive T1
tracker of ``examples/21_calibration_protocol.py`` (after Berritta et al.,
arXiv:2506.09576) 400 times in simulation, on a model qubit with a T1 of
160 us, assignment errors of 0.11 and 0.14 and the paper's prior, for 50
adaptive shots each, and writes every run's estimate.
``benchmarks/classical/adaptive_t1_estimates.json`` is its output for seed 1:

.. code-block:: bash

   python benchmarks/classical/adaptive_t1_estimates.py --trajectories 400 --seed 1 \
       --output benchmarks/classical/adaptive_t1_estimates.json
   python benchmarks/classical/adaptive_t1_estimates.py \
       --check benchmarks/classical/adaptive_t1_estimates.json

The median estimate is 155 us (bootstrap 95% interval 151 to 160 us), and
68% of runs fall between 123 and 195 us. The paper reports 159 us with a
68% interval of 131 to 202 us on its processor. The file holds no timings,
so the same seed and number of runs write the same estimates; ``--check``
regenerates them and compares (one run takes about a minute on the host
above).
