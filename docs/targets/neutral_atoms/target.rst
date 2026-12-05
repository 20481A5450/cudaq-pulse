..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

The Neutral-Atom Target
=======================

A *neutral-atom* processor holds atoms one by one in focused laser beams.
Each atom keeps a qubit in two of its ground levels, and two atoms interact
through a Rydberg level far above them. This page shows the parts of the
target that run today, each by an example of ``examples/neutral_atom/`` and
what it prints: an atom whose transitions each have a carrier of their own,
its decay and dephasing stated transition by transition, the blockade of
two atoms, and the limit on how fast a drive line's output may change. The
target is in development: the table below says what runs today, and the
list after it what comes next.

.. include:: status.inc

The numbers of the examples are illustrative, not those of a device.

What it is
----------

.. themed-figure:: figures/atom_levels.svg
   :alt: A level diagram of one atom. Levels 0 and 1, low and close together, are the qubit; level 2, far above, is its Rydberg level. A solid two-headed arrow joins levels 0 and 1, labelled line.tone, the 0-1 carrier, and another joins levels 1 and 2, labelled line.tones[(1, 2)], the 1-2 carrier. Two dashed arrows go down from level 2 to level 0 and to level 1, labelled (2, 0) and (2, 1), the decays stated by t1_us entry. A note says there is no ladder: each transition has a carrier of its own.
   :width: 100%

   One atom: its levels, the tone of each driven transition, and the
   decays its quantum system states.

An atom is one qudit of the quantum system, of three levels here:

- levels 0 and 1, two ground levels of the atom, are the **qubit**. A
  transition between them is driven by a pair of laser beams or a
  microwave source;
- level 2 is a **Rydberg level**, reached from level 1 by a laser of its
  own. Two atoms in their Rydberg levels interact strongly; one atom there
  and the other not, they do not;
- the Rydberg level **decays** back into both ground levels, and each
  coherence between two levels dephases at its own rate.

The levels are not a ladder: no single frequency and anharmonicity say
where they sit, and each transition is driven by a source of its own. So
the quantum system states no frequency for the atom, and each of its
transitions has a carrier of its own, from which every tone of the program
is an offset.

One atom: a carrier per transition
----------------------------------

A qudit that gives neither a frequency nor an anharmonicity, simulated with
three or more levels, has a carrier per transition. Its drive line's
``line.tone`` drives the 0-1 transition, ``line.tones[(1, 2)]`` the 1-2
transition, each at 0 Hz from its carrier, so every transition sits at
0 Hz:

.. literalinclude:: ../../../examples/neutral_atom/transition_carriers.py
   :language: python
   :start-after: # [start atom]
   :end-before: # [end atom]

.. code-block:: text
   :class: output

   None
   0.0 0.0

Each tone drives its transition alone, with the same strength on every
transition at the same amplitude. A pi pulse on each in turn carries the
atom from level 0 to the Rydberg level; the Rydberg tone alone leaves an
atom in level 0 where it is; half of it from level 1 splits the atom evenly
between levels 1 and 2:

.. literalinclude:: ../../../examples/neutral_atom/transition_carriers.py
   :language: python
   :start-after: # [start drive]
   :end-before: # [end drive]

.. code-block:: text
   :class: output

   pi on 0-1, then pi on 1-2  P(0, 1, 2) = 0.0000 0.0000 1.0000
   pi on 1-2 alone, from 0    P(0, 1, 2) = 1.0000 0.0000 0.0000
   pi/2 on 1-2, from 1        P(0, 1, 2) = 0.0000 0.5000 0.5000

A tone's frequency and phase change as on any line, with
``set_frequency``, ``shift_frequency`` and ``shift_phase``: each changes the
tone state of that transition alone.

Decay and dephasing, per transition
-----------------------------------

The atom states its decay as a mapping, ``t1_us={(from, to): us}``: here
the Rydberg level decays into each ground level, each entry at its own
rate, and nothing else decays. The simulator applies exactly what is
stated:

.. literalinclude:: ../../../examples/neutral_atom/decay_per_transition.py
   :language: python
   :start-after: # [start decay]
   :end-before: # [end decay]

.. code-block:: text
   :class: output

   after 1 us from level 2: P(0, 1, 2) = 0.1967 0.1967 0.6065
   closed form: P(2) = 0.6065, P(0) = P(1) = 0.1967

``t2_star_us={(lower, upper): us}`` gives each coherence its T2*: the pure
dephasing of that pair plus half the decay out of its two levels. A pair
that is not stated dephases at the sum of the pure rates of the stated
pairs that join its levels. Stating every pair of a group of levels says
how their noise is shared, and each pair of the group then dephases at its
own T2*:

.. literalinclude:: ../../../examples/neutral_atom/decay_per_transition.py
   :language: python
   :start-after: # [start dephasing]
   :end-before: # [end dephasing]

.. code-block:: text
   :class: output

   (0, 1) and (1, 2) stated: |rho01| 0.7788, |rho12| 0.6065, |rho02| 0.4724
   every pair stated: |rho01| 0.7788, |rho12| 0.6065, |rho02| 0.2865

The rules a stated group must keep, and how a pair that joins two levels
more than once is refused, are in "Stating decay per transition" of
:doc:`../../user_guide/quantum_systems`.

Two atoms: the blockade
-----------------------

.. themed-figure:: figures/atom_blockade.svg
   :alt: Pair states of two atoms both driven on their 1-2 tones, from bottom to top: |1, 1>, then the state with one atom in level 2, joined to it by a solid arrow labelled sqrt(2) times each atom's drive. Above it a dashed line marks where |2, 2> would sit without the term, and a dashed arrow to it is labelled off resonance: not reached. The level |2, 2> is drawn higher, moved up by the blockade, ResidualZZ((a, b), rate_hz=V, levels=(2, 2)).
   :width: 100%

   Two atoms driven at once: the blockade moves the state with both in
   their Rydberg level out of reach.

Two atoms interact only when both are in their Rydberg level. A
``ResidualZZ`` entry that names the levels it couples says exactly that:
``ResidualZZ((a, b), rate_hz=V, levels=(2, 2))`` raises the pair state
with both atoms in level 2 by h V and moves no other state:

.. literalinclude:: ../../../examples/neutral_atom/rydberg_blockade.py
   :language: python
   :start-after: # [start pair]
   :end-before: # [end pair]

.. code-block:: text
   :class: output

   ResidualZZ(qudits=(0, 1), rate_hz=50000000.0, levels=(2, 2))

Both atoms start in level 1 and are driven at once on their 1-2 tones.
Without the term each turns on its own, and the pair ends mostly with both
atoms in level 2. With it that state is out of reach: the pair turns
between both atoms in level 1 and one atom in level 2, faster by a factor
sqrt(2), and half a turn leaves exactly one atom in its Rydberg level. The
example checks each against the exact evolution of the three pair states:

.. literalinclude:: ../../../examples/neutral_atom/rydberg_blockade.py
   :language: python
   :start-after: # [start blockade]
   :end-before: # [end blockade]

.. code-block:: text
   :class: output

   no term  after 175 ns: P(1,1) 0.0389, P(one in 2) 0.3166, P(2,2) 0.6446
   blockade after 175 ns: P(1,1) 0.0002, P(one in 2) 0.9989, P(2,2) 0.0009

An entry without ``levels`` would be the term of a ladder, which moves
every pair state with both qudits excited; a pair may have one entry
without ``levels`` and one for each pair of levels, and their terms add.

How fast a drive line's output may change
-----------------------------------------

The light that drives an atom passes a modulator, whose output takes time
to rise and fall. A drive line states the most its drive's envelope may
change in one ns (``max_slew_per_ns``), or its controller states it for
every drive line that states none, and the compiler refuses a drive that
steps faster, naming the line, the step and the limit:

.. literalinclude:: ../../../examples/neutral_atom/drive_line_slew.py
   :language: python
   :start-after: # [start line]
   :end-before: # [end line]

.. code-block:: text
   :class: output

   0.01

.. literalinclude:: ../../../examples/neutral_atom/drive_line_slew.py
   :language: python
   :start-after: # [start slew]
   :end-before: # [end slew]

.. code-block:: text
   :class: output

   line 0 (drive of qudit 0): the drive at 0 changes by 0.1 per ns from idle at its start; the line plays at most 0.01 per ns (DriveLine.max_slew_per_ns)
   the Gaussian, amplitude 0.199: compiled, 320 ns

How each step is read, on a line several qudits share and across branches
and loops, is in "How fast a line's output may change" of
:doc:`../../user_guide/control_systems`.

How it maps onto the library
----------------------------

.. list-table::
   :header-rows: 1
   :widths: 30 70

   * - The device
     - In the library, today
   * - An atom
     - A ``PhysicalQudit`` that gives no frequency and no
       ``anharmonicity_hz``, simulated under ``TransmonModel`` with the
       levels it is given
   * - Its qubit and Rydberg transitions
     - The tones of its drive line: ``line.tone`` for 0-1,
       ``line.tones[(1, 2)]`` for 1-2, each an offset from its own carrier
   * - The Rydberg level's lifetime, each coherence's dephasing
     - ``t1_us`` and ``t2_star_us`` as mappings, per transition and per
       pair of levels
   * - The interaction of two atoms in their Rydberg levels
     - ``ResidualZZ((a, b), rate_hz=V, levels=(2, 2))``
   * - A laser's modulator
     - A ``DriveLine`` with ``max_slew_per_ns``
   * - How it is simulated
     - The density matrix of the atoms' levels, as for every target today
