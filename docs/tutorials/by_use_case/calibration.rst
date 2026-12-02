..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Calibrate a device
==================

For people who tune up and characterize qubits. Read first:
:doc:`../coherence`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Coherence: T1, Ramsey and Echo
      :link: ../coherence
      :link-type: doc
      :link-alt: Coherence: T1, Ramsey and Echo

      Measure T1, Ramsey fringes and an echo on a simulated qubit

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU

   .. grid-item-card:: Idle Replacement: Echoing a Readout's Crosstalk
      :link: ../idle_replacement
      :link-type: doc
      :link-alt: Idle Replacement: Echoing a Readout's Crosstalk

      Fill a qubit's idle time during a readout with echo pulses

      .. card-footer::

         Core · A CPU

   .. grid-item-card:: Adaptive Calibration in One Program
      :link: ../adaptive_calibration
      :link-type: doc
      :link-alt: Adaptive Calibration in One Program

      Track a drifting T1 with an estimator that picks each wait during the run

      .. card-footer::

         Advanced · A CPU; "Calling Classical Code During Quantum Runtime" first

All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../coherence
   ../idle_replacement
   ../adaptive_calibration
