..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Bring up control electronics
============================

For people who own the FPGA or AWG stack and write the backend that feeds
it. Read first: :doc:`../control_electronics`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`../control_electronics`
     - Describe a control system, compile for it and lower a program to per-channel sequencer instructions
     - Core
     - A CPU; a control system you describe on the page
   * - :doc:`../control_systems`
     - Put five control systems under one chip and see what latency and limits cost
     - Core
     - A CPU; control systems described on the page
   * - :doc:`../kernel_to_controller`
     - Read the exported program, then write, register and validate a small backend
     - Core
     - A CPU
   * - :doc:`../isa_lowering`
     - Lower a program to a toy controller's instruction set, one kind of event at a time (experimental)
     - Advanced
     - A CPU; the toy instruction set of its example
   * - :doc:`../isa_limits`
     - See what the compiler does about six controller limits, so a small instruction set is enough (experimental)
     - Advanced
     - A CPU; :doc:`../isa_lowering` first

All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../control_electronics
   ../control_systems
   ../kernel_to_controller
   ../isa_lowering
   ../isa_limits
