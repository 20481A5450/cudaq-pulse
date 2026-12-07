..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Calibration Database
========================

For people who keep a device's gates as Pulse MLIR in its system file, and
write programs that call them by name. Read first:
:doc:`../calibration_database`.

.. grid:: 1
   :gutter: 3

   .. grid-item-card:: Keeping a Device's Gates in Its System File
      :link: ../calibration_database
      :link-type: doc
      :link-alt: Keeping a Device's Gates in Its System File
      :columns: 12 12 8 8

      Write two gates as definitions, load a shot that calls them, then give a gate a new number and a new shape

The block itself is documented in :doc:`../../user_guide/calibrations`,
how calls of a definition are placed and copied in
:doc:`../../architecture/calibration_database`, and its Python and C++
names in :doc:`../../api/calibration_database`. All the groups are on
:doc:`../index`.

.. toctree::
   :hidden:

   ../calibration_database
