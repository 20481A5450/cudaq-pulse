# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drives that meet across the rounds of a loop kept as a loop.

Written out, back-to-back square drives of one amplitude fuse into one
(``fuse_pulses``); kept as a loop, a round's last drive and the next round's
first stay two drives. On a controller that needs its operations further
apart than such a drive lasts, the loop is refused where its rounds written
out compile. Such a program is built again with ``pulse-fuse-rounds`` in
place of ``pulse-fuse-pulses``: each loop whose drives meet closer than a
controller allows (across rounds, or with the drive before or after the
loop) fuses as written out. A program the check takes is never built again,
so it stays as ``pulse-fuse-pulses`` leaves it.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from fractions import Fraction
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from ._clocks import ClockPlan
    from .compiler import CompileOptions, ScheduledKernel
    from .kernel.ir_builder import CompilationError

FUSE_PULSES = "pulse-fuse-pulses"
FUSE_ROUNDS = "pulse-fuse-rounds"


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
    being too close: read from its texts, or from the first ten its message
    shows where a rolled loop's are built only when read."""
    from .controller import ControllerLimitError

    if not isinstance(error, ControllerLimitError):
        return False
    violations = error.violations
    texts = violations if isinstance(violations, tuple) else (str(error),)
    return any(" cycles after the " in text and " needs exactly " in text for text in texts)


def passes(names: Sequence[str], module: Any, round_spacing: tuple[int, ...]) -> list[str]:
    """*names* with ``pulse-fuse-rounds`` in place of ``pulse-fuse-pulses``,
    and *module* given the spacing it fuses loops for."""
    module.set_attributes(
        "{pulse.round_spacing = array<i64: " + ", ".join(map(str, round_spacing)) + ">}"
    )
    return [FUSE_ROUNDS if name == FUSE_PULSES else name for name in names]


def rebuilt(
    error: CompilationError,
    fn: Any,
    trace_args: Sequence[Any],
    parameters: tuple[str, ...],
    target: Any,
    options: CompileOptions,
    slots: int,
    max_duration_cycles: int | None,
    clocks: ClockPlan | None,
) -> tuple[ScheduledKernel, Any] | None:
    """The program *error* refuses for drives too close, built again with
    its loops' drives fused across rounds where they meet that close; None
    when it does not fuse pulses, is built so already, has no such loop, or
    is refused again."""
    from .compiler import Pass, build

    if (
        Pass.FUSE_PULSES not in options.passes
        or options._round_spacing is not None
        or not refused_spacing(error)
    ):
        return None
    round_spacing = spacing(options, clocks)
    if not round_spacing:
        return None
    again = dataclasses.replace(options)
    object.__setattr__(again, "_round_spacing", round_spacing)
    try:
        return build(fn, trace_args, parameters, target, again, slots, None, max_duration_cycles)
    except Exception:
        # Refused again, or not built: the error is the first build's.
        return None
