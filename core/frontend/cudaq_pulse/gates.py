# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The gates a quantum system is calibrated for, which ``get_calibration`` takes.

In a kernel, a line gives the calibrated pulse of its qudit's gates, ready
to play::

    d = get_drive_line(q)
    drive(d, d.get_calibration(pulse.gates.X))      # a DragPulse
    drive(d, d.get_calibration(pulse.gates.T))      # a VirtualZ: a frame change
    r = get_readout_line(q)
    readout(r, r.get_calibration(pulse.gates.READOUT))  # a ReadoutPulse

Outside one, a qudit handle and a coupling give the same values:
``qs.qudits[i].get_calibration(pulse.gates.X)`` and
``qs.coupling(a, b).get_calibration(pulse.gates.CZ)`` (a ``FluxCZ``).

``X``, ``X90``, ``Y``, ``Y90``, ``Z``, ``S`` and ``T`` are the gates of a
drive line, ``READOUT`` of a readout line and ``CZ`` of a coupling. What a
quantum system does not publish is derived: an ``X`` without an amplitude
gets the one that makes its area a pi rotation, ``X90`` is ``X`` at half the
amplitude, and ``Y`` and ``Y90`` are ``X`` and ``X90`` at +90 degrees.
``Z``, ``S`` and ``T`` are virtual Z rotations by pi, pi / 2 and pi / 4
(``VirtualZ``): played, each shifts the phase of the tone's frame, which
takes no time and plays no pulse. An unpublished ``CZ`` or ``READOUT`` is a
``NotFoundError`` naming the coupling or qudit. ``transition=(1, 2)`` asks
for the calibration of another transition: its pulses must be published,
and its virtual Zs are derived as on (0, 1).

There are no inverse gates, as there is no -90 degree pulse: a
calibration's ``replace`` gives one, ``t.replace(phase_rad=-t.phase_rad)``
for the inverse of ``T``.

A gate kept in a quantum system's ``mlir_definitions`` is called from a
kernel by a name of the program's own: ``qs.gate(name)`` gives a
``StoredGate``, bound to a Python variable::

    x = qs.gate("x")
    mz = qs.gate("mz")

    @pulse.kernel
    def shot(q, amplitude: float):
        x(q, amplitude=amplitude)       # call("x", q, amplitude=amplitude)
        return mz(q, amplitude=0.1)
"""

from __future__ import annotations

import enum
from typing import TYPE_CHECKING, Any, Final

from ._errors import _hide
from .ops import call

if TYPE_CHECKING:
    from ._device import Qudit
    from ._units import Time

# pytest leaves this module's lines out of a PulseError's traceback.
__tracebackhide__ = _hide

__all__ = ["CZ", "READOUT", "S", "T", "X", "X90", "Y", "Y90", "Z", "Gate", "StoredGate"]


class Gate(enum.StrEnum):
    """A gate a quantum system is calibrated for; see the module docstring."""

    #: A drive line's pi rotation. An ``X`` without a published amplitude gets
    #: the one that makes its area a pi rotation.
    X = "x"
    #: A drive line's pi / 2 rotation, derived as ``X`` at half the amplitude
    #: unless the quantum system publishes it.
    X90 = "x90"
    #: A drive line's Y gate, derived as ``X`` at +90 degrees unless the
    #: quantum system publishes it.
    Y = "y"
    #: A drive line's Y90 gate, derived as ``X90`` at +90 degrees unless the
    #: quantum system publishes it.
    Y90 = "y90"
    #: A drive line's virtual Z rotation by pi: a frame change that takes no
    #: time and plays no pulse.
    Z = "z"
    #: A drive line's virtual Z rotation by pi / 2.
    S = "s"
    #: A drive line's virtual Z rotation by pi / 4.
    T = "t"
    #: A coupling's CZ gate; an unpublished one is a ``NotFoundError``.
    CZ = "cz"
    #: A readout line's readout pulse; an unpublished one is a
    #: ``NotFoundError``.
    READOUT = "readout"


X: Final = Gate.X
X90: Final = Gate.X90
Y: Final = Gate.Y
Y90: Final = Gate.Y90
Z: Final = Gate.Z
S: Final = Gate.S
T: Final = Gate.T
CZ: Final = Gate.CZ
READOUT: Final = Gate.READOUT


class StoredGate:
    """A gate kept in a quantum system's ``mlir_definitions``, by its name,
    as ``QuantumSystem.gate(name)`` gives it.

    Called in a kernel, ``gate(*qudits, **values)`` runs the definition
    as ``call(name, *qudits, **values)`` does (``cudaq_pulse.ops.call``):
    on the qudits in the order the definition takes them, each value by
    the name the definition gives it, a float or, for a length, an int
    number of cycles. It returns what the definition returns: ``None``,
    one measurement, or a tuple of them.

    The gate is its name: which definition runs is read when the kernel
    compiles, from the quantum system the compile binds, so a kernel
    compiled for a recalibrated system runs that system's definition, and
    one compiled for a system with no definition of the name is refused,
    naming the definitions it has. Two gates of one name are equal. A gate
    pickles, and a kernel reads it from a global, a closure or an
    argument alike.

    Called outside a kernel, it raises ``CompilationError``.
    """

    __slots__ = ("_name",)

    def __init__(self, name: str) -> None:
        if not isinstance(name, str):
            from ._errors import InvalidTypeError

            raise InvalidTypeError(f"a gate's name is a str, got {type(name).__name__}")
        self._name = name

    @property
    def name(self) -> str:
        """The name of the definition, a key of ``mlir_definitions``."""
        return self._name

    def __call__(self, *qudits: Qudit, **values: int | float | Time) -> Any:
        # A kernel inlines this: call() of the compile's system.
        return call(self._name, *qudits, **values)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, StoredGate):
            return NotImplemented
        return self._name == other._name

    def __hash__(self) -> int:
        return hash((StoredGate, self._name))

    def __repr__(self) -> str:
        return f"StoredGate({self._name!r})"

    def __reduce__(self) -> tuple[Any, ...]:
        return (StoredGate, (self._name,))
