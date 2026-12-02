..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Calibrate a device
==================

For people who tune up and characterize qubits. Read first:
:doc:`../coherence`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`../coherence`
     - Measure T1, Ramsey fringes and an echo on a simulated qubit
     - First steps
     - A CPU
   * - :doc:`../idle_replacement`
     - Fill a qubit's idle time during a readout with echo pulses
     - Core
     - A CPU
   * - :doc:`../adaptive_calibration`
     - Track a drifting T1 with an estimator that picks each wait during the run
     - Advanced
     - A CPU; :doc:`../classical_calls` first

All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../coherence
   ../idle_replacement
   ../adaptive_calibration
