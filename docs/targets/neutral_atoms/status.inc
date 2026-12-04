..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

..
   The one table of what the neutral-atom target can do today, and the
   list of what comes next. The target page and the status page include
   them, so they are kept current in this one place.

.. list-table:: The neutral-atom target: built today
   :header-rows: 1
   :widths: 40 14 46

   * - Part
     - Today
     - Where it is
   * - An atom of several levels, each transition on a carrier of its own
     - Built
     - ``PhysicalQudit(i, None, ...)`` with no ``anharmonicity_hz``, under
       ``TransmonModel``; ``line.tones[(i, j)]`` drives transition (i, j)
       alone. :example:`neutral_atom/transition_carriers.py`.
   * - Decay and dephasing stated per transition, with groups of levels
       that share their noise
     - Built
     - ``t1_us`` and ``t2_star_us`` as mappings;
       :example:`neutral_atom/decay_per_transition.py`.
   * - A pair term that moves only the state with both atoms in their
       Rydberg level: the blockade
     - Built
     - ``ResidualZZ((a, b), rate_hz=V, levels=(2, 2))``;
       :example:`neutral_atom/rydberg_blockade.py`.
   * - How fast a drive line's output may change
     - Built
     - ``DriveLine(i, max_slew_per_ns=...)`` or the controller's
       ``max_slew_per_ns``; :example:`neutral_atom/drive_line_slew.py`.

Coming next, with no date given:

- a model of its own, ``NeutralAtomModel`` (today an atom is simulated
  under ``TransmonModel``);
- sites and zones, and moving atoms between them;
- fluorescence readout;
- a shipped neutral-atom system, and its page.
