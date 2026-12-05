..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulation
==========

For people who run programs without control electronics; see also
:doc:`../../simulation/index`. Read first: :doc:`../first_pulse_program`.

.. grid:: 1 1 2 2
   :gutter: 3

   .. grid-item-card:: Your First Pulse Program
      :link: ../first_pulse_program
      :link-type: doc
      :link-alt: Your First Pulse Program

      Install, write one kernel, simulate it, sweep its amplitude, take shots and read the schedule

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU; listed under Start · Transmons · Cat Qubits

   .. grid-item-card:: Simulating on a GPU
      :link: ../../targets/transmons/tutorials/gpu_simulation
      :link-type: doc
      :link-alt: Simulating on a GPU

      Run a coupled pair on the CPU and then on a GPU (research preview)

      .. card-footer::

         Core · Linux and an NVIDIA GPU; its CPU parts run anywhere · Transmons

   .. grid-item-card:: A Storage Mode and Its Ancilla
      :link: ../../targets/cat_qubits/tutorials/storage_mode
      :link-type: doc
      :link-alt: A Storage Mode and Its Ancilla

      Drive and count a storage mode, lose its photons, measure an ancilla's dispersive shift and read a cat's parity (the cat-qubit target, in development)

      .. card-footer::

         Core · A CPU · Cat Qubits

A card whose last line names one target leads to a tutorial of that
target, kept with the target's pages under :doc:`../../targets/index`. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../../targets/transmons/tutorials/gpu_simulation
   ../../targets/cat_qubits/tutorials/storage_mode
