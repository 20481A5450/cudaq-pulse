..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

What Runs Today
===============

This page says, in one place, what CUDA-Q Pulse does on your machine today,
what it hands to software you write, and what is not available yet. It is
for anyone deciding whether the project fits their setup. The project gives
no access to a QPU: you bring the control electronics, or you simulate.

The parts and where they run
----------------------------

- **Your machine** (Linux or macOS, Python 3.12 or newer) runs the
  compiler: it traces a kernel, schedules it and checks it against a
  control system. It also runs the simulators and the emulator.
- **A control system** is described as data: its controllers, their lines
  to the qudits, and the links to classical services. The compiler checks
  every program against it.
- **A controller backend** is software that turns a scheduled program into
  one controller's instructions and runs them. Backends live outside this
  repository, in distributions of their own.
- **A classical service** (a decoder or an estimator on a GPU, a host or
  the controller) answers calls a program makes during a shot, over a link
  with a stated latency.

Status
------

.. list-table::
   :header-rows: 1
   :widths: 30 20 50

   * - What
     - Status
     - Notes
   * - Compile, schedule and check a program against a control system
     - Runs
     - Every installation. A program a controller cannot run fails to
       compile with ``ControllerLimitError``.
   * - The scheduled program for a backend
     - Runs
     - ``scheduled.schedule``, ``scheduled.segments()`` and
       ``scheduled.export_to_controller()``; see
       :doc:`tutorials/control_electronics`.
   * - A backend for a particular controller product
     - Not in this repository
     - The backend interface and its validation ship
       (``cudaq_pulse.backends``); the backends under ``examples/`` are
       teaching backends that print or list instructions.
       ``backends.available()`` lists what is installed beside
       cudaq-pulse.
   * - CPU simulation
     - Runs
     - ``pulse.simulate``, with the NumPy reference, on every
       installation.
   * - GPU simulation
     - Research preview
     - Linux, an NVIDIA GPU and one CUDA extra; see
       :doc:`user_guide/gpu_execution`.
   * - Emulation of classical calls in virtual time
     - Runs
     - ``cudaq_pulse.classical.emulation.emulate``, in process or over UDP
       to a server from ``serve_udp``; see "Emulation" in
       :doc:`user_guide/classical_calls`.
   * - Decoders of CUDA-Q QEC as classical functions
     - Runs in simulation and emulation, with CUDA-Q QEC installed
     - Linux; some decoders need an NVIDIA GPU. See "CUDA-Q QEC decoders"
       in :doc:`user_guide/classical_calls`.
   * - A channel through the CUDA-Q Realtime host library
     - Not available yet
     - ``emulation.RealtimeChannel`` raises ``UnsupportedError``. The wire
       format, the manifest and the handler signature are those of CUDA-Q
       Realtime; see "Running on hardware" in
       :doc:`user_guide/classical_calls`.
   * - Calls exported as CUDA-Q ``cc.device_call`` operations
     - Not available yet
     - ``emulation.device_call_text`` raises ``UnsupportedError``.

What is modeled in simulation
-----------------------------

The simulators evolve the quantum system's model, not a device. On the
built-in ``transmon_surface17`` system:

.. list-table::
   :header-rows: 1
   :widths: 32 68

   * - Part
     - In simulation
   * - Drives, detuning, decay and dephasing
     - Modeled, from the system's frequencies, anharmonicities, T1 and
       T2 star.
   * - Couplings between qudits
     - Modeled, always on, at the strengths the system states.
   * - Readout
     - Ideal by default; with ``pulse.simulate(..., readout="model")`` an
       outcome goes through the qudit's calibrated readout errors.
   * - Flux lines
     - Not modeled. A CZ holds its duration in a schedule and no pulse
       performs it, so a program does not entangle qudits through one.
   * - Classical functions (decoders, estimators)
     - Their Python bodies answer in process, at the latency they
       declare.

"Calibrated gates" in :doc:`user_guide/transmon_surface17` and "Physical
Model" in :doc:`user_guide/gpu_execution` give the details.

Stability
---------

CUDA-Q Pulse is an early-stage research project: expect incompatible
changes to the Python APIs, MLIR dialects and file formats between
releases. The `versioning policy
<https://github.com/NVIDIA/cudaq-pulse/blob/main/CONTRIBUTING.md#versioning-and-stability>`_
says what may change and when, and the `changelog
<https://github.com/NVIDIA/cudaq-pulse/blob/main/CHANGELOG.md>`_ lists what
changed in each release, the newest first.

Getting help
------------

Questions and bugs go to the `issue tracker
<https://github.com/NVIDIA/cudaq-pulse/issues>`_, with the output of
``python -m cudaq_pulse.doctor``; `SUPPORT.md
<https://github.com/NVIDIA/cudaq-pulse/blob/main/SUPPORT.md>`_ says what
to expect.
