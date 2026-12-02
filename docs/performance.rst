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

``benchmarks/compiler/controller_export.py`` measures it on a round of
error-correction shape on 32 qudits: a drive and a phase change on every
drive line, a sync, a readout of half of the qudits, a sync. The round runs
in a loop the compiler keeps, or is written out once per round, for 10 to
100,000 rounds. Each row is five runs in fresh processes. *Check* is the
controller check a compile makes, timed again on its own. *Flat export* is
the program with every execution listed; the *kept-loop form* holds a loop
once, with its trip count.

.. code-block:: bash

   python benchmarks/compiler/controller_export.py --rounds 10 100 1000 10000 100000 --repeats 5

.. list-table:: Compile, check and export against rounds on 32 qudits; times in ms, median of 5 (lowest to highest)
   :header-rows: 1
   :widths: 9 11 11 17 15 17 10 10

   * - Rounds
     - Loop
     - Events
     - Compile
     - Check
     - Flat export
     - Flat export size
     - Kept-loop form size
   * - 10
     - kept
     - 532
     - 11.3 (11.2 to 11.4)
     - 2.4 (2.3 to 2.4)
     - 1.9 (1.8 to 1.9)
     - 191 kB
     - 21.5 kB
   * - 10
     - written out
     - 532
     - 26.6 (26.5 to 26.9)
     - 2.6 (2.6 to 2.6)
     - 2.0 (1.9 to 2.0)
     - 191 kB
     - 89.0 kB
   * - 100
     - kept
     - 5,032
     - 12.7 (12.7 to 25.9)
     - 2.7 (2.7 to 2.8)
     - 13.3 (12.2 to 13.4)
     - 1.82 MB
     - 21.6 kB
   * - 100
     - written out
     - 5,032
     - 230.6 (230.4 to 235.6)
     - 26.7 (26.2 to 26.8)
     - 13.8 (13.7 to 14.1)
     - 1.81 MB
     - 794 kB
   * - 1,000
     - kept
     - 50,032
     - 12.7 (12.4 to 12.8)
     - 2.9 (2.8 to 2.9)
     - 151.4 (149.6 to 153.7)
     - 18.3 MB
     - 21.6 kB
   * - 1,000
     - written out
     - 50,032
     - 2,735 (2,688 to 2,766)
     - 402.9 (391.6 to 419.3)
     - 176.4 (171.2 to 179.8)
     - 18.1 MB
     - 7.91 MB
   * - 10,000
     - kept
     - 500,032
     - 12.7 (12.6 to 12.8)
     - 2.8 (2.8 to 2.9)
     - 1,524 (1,486 to 1,545)
     - 185 MB
     - 21.7 kB
   * - 10,000
     - written out
     - 500,032
     - 31,018 (29,907 to 31,363)
     - 6,093 (5,729 to 6,176)
     - 2,011 (1,920 to 2,023)
     - 183 MB
     - 79.9 MB
   * - 100,000
     - kept
     - 5,000,032
     - 12.4 (12.3 to 12.7)
     - 2.8 (2.8 to 3.1)
     - 14,658 (14,503 to 14,965)
     - 1.87 GB
     - 21.8 kB
   * - 100,000
     - written out
     - 5,000,032
     - 322,516 (316,675 to 334,074)
     - 66,228 (65,411 to 67,059)
     - 20,907 (20,852 to 21,728)
     - 1.85 GB
     - 807 MB

What the table shows:

- with the loop kept, the compile and the check do not grow with the
  rounds: about 12.7 ms and 2.8 ms from 100 rounds to 100,000, and the
  kept-loop form stays near 21.7 kB;
- the flat export grows with the events, whichever way the loop is
  written: 14.7 s and 1.87 GB at 100,000 rounds with the loop kept;
- written out, the compile and the check grow with the rounds too: 322.5 s
  and 66.2 s at 100,000 rounds.

Host: a Linux x86-64 workstation with a 32-core CPU, idle apart from the
benchmark, Python 3.12, with cudaq-pulse built from source at commit
550184a63 (a development build of 0.1.1, compiler and CPU simulation). The
script's default run, without ``--rounds``, compiles and exports three
fixed programs and is what the continuous integration runs at small sizes
(``--small``).

What is checked on every change
-------------------------------

The ``perf-gate`` job of the continuous integration counts the work of the
cases in ``benchmarks/perf_gate/cases.py`` (compiles of small and large
kernels, binding new values, the controller export, the setup of a
simulation) and blocks a change that makes one slower; ``CONTRIBUTING.md`` at the repository root describes it.

Simulation
----------

Simulation has a section of its own, :doc:`simulation/index`. "How large
and how long" there holds the adaptive T1 estimation statistic.
