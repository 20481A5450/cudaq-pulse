..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Describe a QPU
==============

For people with a device of their own. Read first:
:doc:`../../targets/transmons/tutorials/own_quantum_system`.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Describe Your Own Quantum System
      :link: ../../targets/transmons/tutorials/own_quantum_system
      :link-type: doc
      :link-alt: Describe Your Own Quantum System
      :columns: 12 12 8 8

      Describe qudits, a coupling and calibrated pulses from measured numbers, and save them to a file

      .. card-footer::

         Transmons

A card whose last line names one target leads to a tutorial of that
target. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

The calibration database
------------------------

A device's gates kept as Pulse MLIR in its system file, and the programs
that call them by name.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Keeping a Device's Gates in Its System File
      :link: ../calibration_database
      :link-type: doc
      :link-alt: Keeping a Device's Gates in Its System File
      :columns: 12 12 8 8

      Write two gates as definitions, load a shot that calls them, then give a gate a new number and a new shape

.. toctree::
   :hidden:

   ../../targets/transmons/tutorials/own_quantum_system
   ../calibration_database
