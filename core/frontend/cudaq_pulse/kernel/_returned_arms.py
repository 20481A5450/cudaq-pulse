# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""What a function returns when the arms of a measurement-conditioned if
that end it return values of their own, loaded the first time such an arm
returns one.

Each arm's value is kept as the arm's value of one name, ``RETURNED``, a
keyword, which no name of Python's can be: the if chooses between the
values as it does for any name its arms set differently (``n = 0`` in one
arm and ``n = 1`` in the other give the number the measurement chose), and
the function returns what it chose, once, from its last instruction. The
kernel is traced as the one that sets a name in each arm and returns it
after the if.
"""

from __future__ import annotations

from typing import Any

from . import _bytecode_normalize as bc
from ._return_join import _BREAK, _LOOP, returns_apart, returns_of

RETURNED = "return"


def arm_returned(emitter: Any, view: bc.DecodedCode, branch: int, value: Any) -> None:
    """Keep *value*, which an arm of the if at ``view.instrs[branch]``
    returned, as the arm's value of ``RETURNED``; or refuse the if when the
    arms can reach a return inside a for loop, or the return after a loop
    by a ``break``."""
    found = returns_of(getattr(view, "base", view)).forms(branch)
    if any(kind == _LOOP or kind == _BREAK for kind, _, _ in found):
        raise returns_apart(view, branch)
    emitter.locals[RETURNED] = value


def returned(emitter: Any, prog: bc.DecodedCode, branch: int) -> int:
    """Where the function goes on after the if at *branch*, whose arms end
    it and of which one returned a value: its last instruction, a return,
    with the value the arms chose on the stack."""
    if RETURNED not in emitter.locals:
        # One arm returned a value and the other none.
        raise returns_apart(prog, branch, none=True)
    emitter.stack.append(emitter.locals.pop(RETURNED))
    return len(prog.instrs) - 1
