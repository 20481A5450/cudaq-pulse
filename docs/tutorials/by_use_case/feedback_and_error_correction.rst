..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Run feedback and error correction
=================================

For people who close the loop during a shot: branches on readouts, calls to
decoders and estimators. Read first: :doc:`../measure_and_react`.

.. grid:: 1 1 2 3
   :gutter: 3

   .. grid-item-card:: Measure and React
      :link: ../measure_and_react
      :link-type: doc
      :link-alt: Measure and React

      Branch on a readout during a shot: read a qudit out and flip it back only if it read 1

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU · Transmons · Cat Qubits

   .. grid-item-card:: Calling Classical Code During Quantum Runtime
      :link: ../../targets/transmons/tutorials/classical_calls
      :link-type: doc
      :link-alt: Calling Classical Code During Quantum Runtime

      Call a decoder during a shot, with a deadline and a fallback

      .. card-footer::

         Core · A CPU · Transmons

   .. grid-item-card:: Real-Time Decoding with a Deadline
      :link: ../../targets/transmons/tutorials/realtime_decoding
      :link-type: doc
      :link-alt: Real-Time Decoding with a Deadline

      Decode a repetition code's syndrome with a deadline, and fall back to a table when the decoder is late

      .. card-footer::

         Advanced · A CPU; its last section an NVIDIA GPU and CUDA-Q QEC · Transmons

   .. grid-item-card:: T-State Injection and a Heralded Repeat-Until-Success Loop
      :link: ../../targets/transmons/tutorials/t_state_injection
      :link-type: doc
      :link-alt: T-State Injection and a Heralded Repeat-Until-Success Loop

      Prepare a T state, measure it by tomography and improve it with a herald

      .. card-footer::

         Advanced · A CPU; "Measure and React" and "Calling Classical Code During Quantum Runtime" first · Transmons

A card whose last line names one target leads to a tutorial of that
target, kept with the target's pages under :doc:`../../targets/index`. A
card that names several leads to a tutorial with a tab for each: pick the
target at its top.
All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../measure_and_react
   ../../targets/transmons/tutorials/classical_calls
   ../../targets/transmons/tutorials/realtime_decoding
   ../../targets/transmons/tutorials/t_state_injection
