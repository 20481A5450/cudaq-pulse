..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Simulation Dialects
===================

The ``qop`` and ``cudm`` dialects are the simulation lowering: a scheduled
program in the ``pulse`` dialect is lowered through ``qop`` to ``cudm`` and
then to LLVM calls into the cuDensityMat runtime when it is simulated on a
GPU. A program that goes to control electronics never takes these forms; it
stays in the ``pulse`` and ``classical`` dialects, which
:doc:`dialects` describes. "The simulation lowering, level by level" in
:doc:`../simulation/index` shows a kernel at each level.

.. toctree::
   :maxdepth: 1

   dialects/qop
   dialects/cudm
