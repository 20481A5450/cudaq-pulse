# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The neutral-atom target: atoms held in optical tweezers.

Loaded on first use (``from cudaq_pulse.quantum_systems.neutral_atom import
...``), so a program that uses no atoms pays nothing for it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from .._errors import Problem
from .base import Readout, _Field, _finite

__all__ = ["FluorescenceReadout"]


class FluorescenceReadout(Readout):
    """A readout by fluorescence imaging: the atom is lit, an atom in its
    bright state scatters photons onto a camera and one in its dark state
    does not, and the photons counted against a threshold report the level.

    ``error_1to0`` and ``error_0to1`` are the probabilities of reporting 0
    for ``|1>`` and 1 for ``|0>``, whichever of the two is bright: the
    overlap of the bright and dark counts. Imaging leaves the atom in its
    level: an atom lost or pumped out of its state while it is imaged is not
    modelled yet. ``readout="model"`` reports levels 0 and 1 through them,
    as for a ``DispersiveReadout``, and a higher level as itself;
    ``"model_with_decay"`` adds relaxation during the readout window.

    There is no resonator: a call that takes the readout's IQ points is
    refused, and so is a ``readout_crosstalk`` entry that shifts another
    qudit by its photons; the next readout need not wait after one.
    """

    __slots__ = ()
    _fields = ("error_1to0", "error_0to1")

    def __init__(self, *, error_1to0: float = 0.0, error_0to1: float = 0.0) -> None:
        object.__setattr__(self, "_values", (error_1to0, error_0to1))

    if TYPE_CHECKING:

        @property
        def error_1to0(self) -> float:
            """The probability that ``|1>`` is reported 0."""
            ...

        @property
        def error_0to1(self) -> float:
            """The probability that ``|0>`` is reported 1."""
            ...

    else:
        # In the order of _fields.
        error_1to0, error_0to1 = map(_Field, range(2))

    def _assignment_errors(self) -> tuple[float, float]:
        return self._values

    def _problems(self, where: str) -> list[Problem]:
        return [
            Problem(
                f"{value!r} is not a finite number in [0, 1]",
                path=f"{where}.readout.{field}",
                value=value,
                fix="give the assignment error as a fraction from 0 to 1",
            )
            for field, value in zip(self._fields, self._values, strict=True)
            if not (_finite(value) and 0 <= value <= 1)
        ]
