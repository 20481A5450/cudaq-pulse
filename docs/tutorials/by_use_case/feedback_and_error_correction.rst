..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Run feedback and error correction
=================================

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Read first: :doc:`../measure_and_react`.

.. list-table::
   :header-rows: 1
   :widths: 26 40 12 22

   * - Tutorial
     - What you do
     - Level
     - Needs
   * - :doc:`../measure_and_react`
     - Build an active reset: read a qubit out and flip it back only if it read 1
     - First steps
     - A CPU
   * - :doc:`../classical_calls`
     - Call a decoder during a shot, with a deadline and a fallback
     - Core
     - A CPU
   * - :doc:`../realtime_decoding`
     - Run one round of a repetition code with a decoder that must answer in time
     - Advanced
     - A CPU; its last section an NVIDIA GPU and CUDA-Q QEC
   * - :doc:`../t_state_injection`
     - Prepare a T state, measure it by tomography and improve it with a herald
     - Advanced
     - A CPU; :doc:`../measure_and_react` and :doc:`../classical_calls` first

All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../measure_and_react
   ../classical_calls
   ../realtime_decoding
   ../t_state_injection
