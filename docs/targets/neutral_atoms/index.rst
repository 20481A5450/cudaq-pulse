..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

Neutral Atoms
=============

Atoms held one by one in focused laser beams, a qubit in two of each
atom's ground levels and a Rydberg level above them through which two atoms
interact. The target is in development: an atom's levels and their
carriers, its decay per transition, the blockade of two atoms and the
limits of its drive lines run today, and :doc:`target` says what comes
next. It has no shipped system yet.

.. list-table:: The pages of this target
   :header-rows: 1
   :widths: 30 70

   * - Page
     - What it gives
   * - :doc:`target`
     - The atom and its lines, each part that runs today shown by an
       example and what it prints, how it maps onto the library, and the
       table of what runs today and what comes next.
   * - Examples, below
     - The examples of ``examples/neutral_atom/``.

Examples
--------

The examples of ``examples/neutral_atom/``, each checking its results
against closed forms:

- :example:`neutral_atom/transition_carriers.py`: an atom of three levels,
  each transition driven on a carrier of its own.
- :example:`neutral_atom/decay_per_transition.py`: the Rydberg level's
  decay into both ground levels, and each coherence's dephasing, stated
  transition by transition.
- :example:`neutral_atom/rydberg_blockade.py`: two atoms that meet only in
  their Rydberg levels, driven at once.
- :example:`neutral_atom/van_der_waals_blockade.py`: two atoms at sites
  under one global laser, simulated by ``NeutralAtomModel``: the blockade
  and the collective Rabi rate.
- :example:`neutral_atom/drive_line_slew.py`: a drive line that limits how
  fast its output may change.

.. toctree::
   :hidden:

   target
