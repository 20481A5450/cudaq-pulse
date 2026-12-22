# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drives that meet across the rounds of a loop kept as a loop.

Written out, back-to-back square drives of one amplitude fuse into one
(``fuse_pulses``); kept as a loop, a round's last drive and the next round's
first stay two drives. On a controller that needs its operations further
apart than such a drive lasts, the loop is refused where its rounds written
out compile. Where placing it by the limits (rcp or alap_rcp) does not
help either, such a program is built again with ``pulse-fuse-rounds`` after
``pulse-fuse-pulses``: each kept loop whose drives meet closer than a
controller allows (across rounds, or with the drive before or after the
loop) fuses as written out. A program the controller takes, placed by the
limits or not, is never built again, so it compiles as before.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._clocks import ClockPlan
    from ._programs import _Role
    from .compiler import CompileOptions, ScheduledKernel
    from .kernel.ir_builder import CompilationError

FUSE_PULSES = "pulse-fuse-pulses"


def spacing(options: CompileOptions, clocks: ClockPlan | None) -> tuple[int, ...]:
    """Per controller of *options*, the distance in program cycles below its
    least spacing that it takes (-1: none), and that least spacing: two
    operations of a line *d* cycles apart are refused where *d* is not the
    one and is below the other, as the controller check refuses them."""
    machine = options.machine
    controllers = (
        (machine.controller,)
        if machine.controller is not None
        else (() if machine._system is None else tuple(machine._system.controllers))
    )
    if clocks is None:
        ratios = [Fraction(1)] * len(controllers)
    elif len(clocks.controllers) == len(controllers):
        ratios = [c.ratio for c in clocks.controllers]
    else:
        # Lines of unknown owner: the slowest clock refuses the most.
        ratios = [min(c.ratio for c in clocks.controllers)] * len(controllers)
    found: list[int] = []
    for controller, ratio in zip(controllers, ratios, strict=True):
        issue = controller.instruction_cycles
        gap = issue + controller.min_idle_cycles
        least = math.ceil(Fraction(gap) / ratio)
        if least <= 1:
            continue
        exact = Fraction(issue) / ratio
        found += [int(exact) if exact.denominator == 1 else -1, least]
    return tuple(found)


def refused_spacing(error: CompilationError) -> bool:
    """Whether the controller check refused two operations of a line for
    being too close (``min_idle_cycles`` among its entries). The texts are
    looked at first, so that an error for other limits reads no entries."""
    from .controller import ControllerLimitError

    if not isinstance(error, ControllerLimitError):
        return False
    violations = error.violations
    texts = violations if isinstance(violations, tuple) else (str(error),)
    if not any(" cycles after the " in text for text in texts):
        return False
    from ._limits import exceeded

    # Not kept on the error: it reads its entries only when asked.
    return any(entry["limit"] == "min_idle_cycles" for entry in exceeded(violations, error.usage))


def keeps_loops(lowered: ScheduledKernel) -> bool:
    """Whether *lowered*'s module keeps a loop as a loop."""
    try:
        return bool(lowered._module.loop_timings())
    except Exception:
        return False


def passes(names: Sequence[str], round_spacing: tuple[int, ...]) -> list[str]:
    """*names* with ``pulse-fuse-rounds`` for *round_spacing* after
    ``pulse-fuse-pulses``."""
    fuse = "pulse-fuse-rounds{spacing=" + ",".join(map(str, round_spacing)) + "}"
    found: list[str] = []
    for name in names:
        found.append(name)
        if name == FUSE_PULSES:
            found.append(fuse)
    return found


def rebuilt(
    error: CompilationError,
    lowered: ScheduledKernel,
    fn: Any,
    trace_args: Sequence[Any],
    parameters: tuple[str, ...],
    target: Any,
    options: CompileOptions,
    slots: int,
    role: _Role | None,
    max_duration_cycles: int | None,
    clocks: ClockPlan | None,
) -> tuple[ScheduledKernel, Any] | None:
    """The program *error* refuses for operations of a line too close,
    built again with its kept loops' drives fused across rounds where they
    meet that close; None when it does not fuse pulses, keeps no loop, is
    refused for other limits, or is refused again."""
    from .compiler import Pass, build
    from .kernel.ir_builder import CompilationError

    if (
        Pass.FUSE_PULSES not in options.passes
        or not keeps_loops(lowered)
        or not refused_spacing(error)
    ):
        return None
    round_spacing = spacing(options, clocks)
    if not round_spacing:
        return None
    try:
        return build(
            fn,
            trace_args,
            parameters,
            target,
            options,
            slots,
            role,
            max_duration_cycles,
            round_spacing,
        )
    except CompilationError:
        # Refused again: the error is the first build's.
        return None
