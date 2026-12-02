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

      Build an active reset: read a qubit out and flip it back only if it read 1

      .. card-footer::

         :bdg-primary:`Read first` First steps · A CPU

   .. grid-item-card:: Calling Classical Code During Quantum Runtime
      :link: ../classical_calls
      :link-type: doc
      :link-alt: Calling Classical Code During Quantum Runtime

      Call a decoder during a shot, with a deadline and a fallback

      .. card-footer::

         Core · A CPU

   .. grid-item-card:: Real-Time Decoding with a Deadline
      :link: ../realtime_decoding
      :link-type: doc
      :link-alt: Real-Time Decoding with a Deadline

      Decode a repetition code's syndrome with a deadline, and fall back to a table when the decoder is late

      .. card-footer::

         Advanced · A CPU; its last section an NVIDIA GPU and CUDA-Q QEC

   .. grid-item-card:: T-State Injection and a Heralded Repeat-Until-Success Loop
      :link: ../t_state_injection
      :link-type: doc
      :link-alt: T-State Injection and a Heralded Repeat-Until-Success Loop

      Prepare a T state, measure it by tomography and improve it with a herald

      .. card-footer::

         Advanced · A CPU; "Measure and React" and "Calling Classical Code During Quantum Runtime" first

All the groups are on :doc:`../index`.

.. toctree::
   :hidden:

   ../measure_and_react
   ../classical_calls
   ../realtime_decoding
   ../t_state_injection
