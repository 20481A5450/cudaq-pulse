..
   SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
   SPDX-License-Identifier: Apache-2.0

A Storage Mode and Its Ancilla
==============================

A cat qubit lives in a *storage mode*: a microwave resonator with many
photons in it, read through a transmon ancilla. This tutorial simulates the
parts of that device that run today, with ``OscillatorModel``: a storage
mode driven into a coherent state and counted, its loss of photons, the
dispersive shift an ancilla gives it, and its photon-number parity read
through the ancilla. :doc:`../target` describes the whole
target; its table, repeated here, says what is built and what is planned.

.. include:: ../status.inc

The code of each step is a part of one of the examples under
``examples/cat/``, shown here as the examples have it. The numbers are
illustrative, those of the library's physics tests, not those of a device.
The whole tutorial runs on a laptop CPU.

Download this tutorial's code as one script:
:download:`storage_mode.py <../../../tutorials/scripts/storage_mode.py>`.

A storage mode
--------------

A storage mode is a qudit that gives no ``anharmonicity_hz``: its levels
are evenly spaced, and ``OscillatorModel`` simulates it with as many levels
as it is given, here 30.

.. literalinclude:: ../../../../examples/cat/storage_mode_displacement.py
   :language: python
   :start-after: # [start storage mode]
   :end-before: # [end storage mode]

.. code-block:: text
   :class: output

   OscillatorModel(levels={0: 30})
   [0.0, 4000000000.0, 8000000000.0, 12000000000.0]

A resonant square pulse displaces the empty mode into a coherent state:
its photon numbers follow a Poisson distribution, ``<a>`` is the
displacement, and the state stays pure.

.. literalinclude:: ../../../../examples/cat/storage_mode_displacement.py
   :language: python
   :start-after: # [start displace]
   :end-before: # [end displace]

.. code-block:: text
   :class: output

   mean photon number 4.000000 (|beta|^2 = 4)
   <a> = 0.000000 -2.000000i (beta = -2i)
   purity 1.000000000

Counting photons
----------------

A readout of the mode itself measures its photon number. Every level is an
outcome of its own, and the simulation follows each, with its probability:

.. literalinclude:: ../../../../examples/cat/storage_mode_displacement.py
   :language: python
   :start-after: # [start count]
   :end-before: # [end count]

.. code-block:: text
   :class: output

   n = 0: probability 0.0183, Poisson 0.0183
   n = 1: probability 0.0733, Poisson 0.0733
   n = 2: probability 0.1465, Poisson 0.1465
   n = 3: probability 0.1954, Poisson 0.1954
   n = 4: probability 0.1954, Poisson 0.1954
   n = 5: probability 0.1563, Poisson 0.1563
   n = 6: probability 0.1042, Poisson 0.1042
   n = 7: probability 0.0595, Poisson 0.0595
   mean of 2000 shots 4.130

Losing photons
--------------

``t1_us`` on a storage mode is the loss of one photon at a time. It keeps a
coherent state coherent: the amplitude falls as ``e^(-t / (2 T1))`` and the
photon number as ``e^(-t / T1)``. On a cat this loss is the phase flip,
since each lost photon changes the parity.

.. literalinclude:: ../../../../examples/cat/storage_mode_loss.py
   :language: python
   :start-after: # [start lossy mode]
   :end-before: # [end lossy mode]

.. literalinclude:: ../../../../examples/cat/storage_mode_loss.py
   :language: python
   :start-after: # [start coherent state]
   :end-before: # [end coherent state]

.. literalinclude:: ../../../../examples/cat/storage_mode_loss.py
   :language: python
   :start-after: # [start idle]
   :end-before: # [end idle]

.. code-block:: text
   :class: output

   t =    250 ns: <n> = 3.115203 (closed form 3.115203), <a> = 1.764994 (closed form 1.764994), purity 1.000000000
   t =    500 ns: <n> = 2.426123 (closed form 2.426123), <a> = 1.557602 (closed form 1.557602), purity 1.000000000
   t =   1000 ns: <n> = 1.471518 (closed form 1.471518), <a> = 1.213061 (closed form 1.213061), purity 1.000000000

The dispersive shift
--------------------

An ancilla reads a storage mode through the *dispersive shift*: coupled by
exchange to a detuned transmon, the mode's frequency moves with the
transmon's level, by chi between ``|0>`` and ``|1>``: the whole shift,
``chi = E11 - E10 - E01 + E00``, the number a ``residual_zz`` entry takes
as its ``rate_hz`` (part of the literature calls half of it chi). The
example first works chi out from the exact energies in numpy and from the
perturbative formula:

.. literalinclude:: ../../../../examples/cat/dispersive_shift.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. literalinclude:: ../../../../examples/cat/dispersive_shift.py
   :language: python
   :start-after: # [start exact chi]
   :end-before: # [end exact chi]

.. code-block:: text
   :class: output

   chi, exact energies: -2.5074 MHz
   chi, formula:        -2.5600 MHz

and then measures it in simulation, with a Ramsey of the mode for each
level of the transmon:

.. literalinclude:: ../../../../examples/cat/dispersive_shift.py
   :language: python
   :start-after: # [start ramsey]
   :end-before: # [end ramsey]

.. code-block:: text
   :class: output

   chi, simulated Ramsey: -2.5078 MHz

The parity, read through the ancilla
------------------------------------

A cat qubit's ``X`` is the photon-number parity of its storage. A
``residual_zz`` entry of rate chi gives the ancilla a shift of chi per
photon: a quarter turn, a wait of ``1 / (2 chi)`` and a quarter turn leave the
ancilla in ``|1>`` for an even photon number and in ``|0>`` for an odd
one.

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start system]
   :end-before: # [end system]

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start parity]
   :end-before: # [end parity]

With no stabilization built yet, the cats are given as initial states:

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start three states]
   :end-before: # [end three states]

.. code-block:: text
   :class: output

   even cat : P(ancilla reads 1) = 0.9977
   odd cat  : P(ancilla reads 1) = 0.0021
   coherent : P(ancilla reads 1) = 0.5054

``X`` as a phase change
-----------------------

A cat qubit's other single-qubit operation is free: a phase change of the
storage tone by pi, after which every pulse sees ``|beta>`` as
``|-beta>``. The same pulse that pushed the mode out then brings it back:

.. literalinclude:: ../../../../examples/cat/photon_number_parity.py
   :language: python
   :start-after: # [start phase change]
   :end-before: # [end phase change]

.. code-block:: text
   :class: output

   tone turned by 0.0000 rad: mean photon number 9.000000
   tone turned by 3.1416 rad: mean photon number 0.000000

Where to go next
----------------

- :doc:`../target`: the whole target, its stabilization,
  gates and errors, and the parts that are planned.
- The use-case tutorials with a tab for cat qubits, each opened on that
  tab: `Your First Pulse Program
  <../../../tutorials/first_pulse_program.html?target=cat-qubits>`__,
  `Several Qubits <../../../tutorials/several_qubits.html?target=cat-qubits>`__
  and `Measure and React
  <../../../tutorials/measure_and_react.html?target=cat-qubits>`__.
- The four examples this tutorial shows, each a script that checks itself:
  :example:`cat/storage_mode_displacement.py`,
  :example:`cat/storage_mode_loss.py`, :example:`cat/dispersive_shift.py`
  and :example:`cat/photon_number_parity.py`.
- :doc:`../../../simulation/index`: what the simulator models, and
  ``tests/physics/test_oscillator.py``, the closed forms it is checked
  against.
