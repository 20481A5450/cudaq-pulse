..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Bring up control electronics
============================

For people who own the FPGA or AWG stack and write the backend that feeds
it. Read first: :doc:`../control_electronics`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: From a Kernel to Your Control Electronics
      :link: ../control_electronics
      :link-type: doc
      :link-alt: From a Kernel to Your Control Electronics

      Describe a control system, compile for it and lower a program to per-channel sequencer instructions

      .. card-footer::

         :bdg-primary:`Read first` Core · A CPU; a control system you describe on the page

   .. grid-item-card:: One QPU, Several Control Systems
      :link: ../../targets/transmons/tutorials/control_systems
      :link-type: doc
      :link-alt: One QPU, Several Control Systems

      Put five control systems under one chip and see what latency and limits cost

      .. card-footer::

         Core · A CPU; control systems described on the page · Transmons

   .. grid-item-card:: From Kernel to Controller
      :link: ../../targets/transmons/tutorials/kernel_to_controller
      :link-type: doc
      :link-alt: From Kernel to Controller

      Read the exported program, then write, register and validate a small backend

      .. card-footer::

         Core · A CPU · Transmons

   .. grid-item-card:: Lowering to Your Controller's Instruction Set
      :link: ../isa_lowering
      :link-type: doc
      :link-alt: Lowering to Your Controller's Instruction Set

      Lower a program to a toy controller's instruction set, one kind of event at a time (experimental)

      .. card-footer::

         Advanced · A CPU; the toy instruction set of its example

   .. grid-item-card:: Getting More out of Your Controller's Instruction Set
      :link: ../isa_limits
      :link-type: doc
      :link-alt: Getting More out of Your Controller's Instruction Set

      See what the compiler does about six controller limits, so a small instruction set is enough (experimental)

      .. card-footer::

         Advanced · A CPU; "Lowering to Your Controller's Instruction Set" first

A card whose last line names one target leads to a tutorial of that
target, kept with the target's pages under :doc:`../../targets/index`. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../control_electronics
   ../../targets/transmons/tutorials/control_systems
   ../../targets/transmons/tutorials/kernel_to_controller
   ../isa_lowering
   ../isa_limits
