# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Lines first fetched in an arm of an if.

A line a kernel first fetches in an arm of an if is that arm's own: the
tracer drops it when the if ends (``_branch_journal``), and fetched again
after the if, the program would hold the qudit's line twice, which no
schedule takes. Each first fetch made in an arm is kept here with the if
it was made in, and a later first fetch of the same line outside that if
is refused, saying to fetch the line before the if. The other arm of the
same if may fetch it again. A kept loop fetches its body's lines once,
before it (``_emitter._roll``), so a fetch inside the loop the arm's fetch
was made in is left to the loop.

The tracer calls this only on a first fetch while an if or a loop is open,
or after one recorded a fetch: a kernel without ifs runs nothing of it, and
the module loads with the first kernel that fetches a line in a region.
What is kept is the builder's ``_arm_lines``: line key to the marks of the
innermost if and loop open at the fetch, and the fetch's entry in the
tracer's log of acquisitions (``_lines.log``), with its place there. A mark
is an object kept in the region's record, which a checkpoint copies, so a
region rolled back and traced again keeps its mark. A loop body traced and
undone takes its acquisitions out of the log (``_emitter._roll``): a fetch
it recorded is gone with them, and the loop's fetches made again before it
are not refused for it. A coupling line is not in the log; a loop whose
body first fetches one is unrolled, and traced again fetches it again in
the arm before any later fetch."""

from __future__ import annotations

from typing import Any

from .._errors import CompilationError

_KINDS = {
    "get_drive_line": "drive line",
    "get_readout_line": "readout line",
    "get_coupling_line": "coupling line",
}


def _mark(region: dict[str, Any]) -> object:
    mark = region.get("mark")
    if mark is None:
        mark = region["mark"] = object()
    return mark


def _open(regions: list[dict[str, Any]], mark: object) -> bool:
    return any(region.get("mark") is mark for region in regions)


def first_fetch(emitter: Any, key: tuple[Any, str], fetch: str) -> None:
    """Records or refuses the first fetch *fetch* of the line *key* (not
    held), as the module docstring says."""
    b = emitter.b
    regions: list[dict[str, Any]] = getattr(b, "_regions", None) or []
    log: list[Any] | None = None if fetch == "get_coupling_line" else emitter._lines.log
    kept: dict[tuple[Any, str], tuple[object, object | None, int, Any]] | None = getattr(
        b, "_arm_lines", None
    )
    if kept:
        seen = kept.get(key)
        if seen is not None:
            arm, loop, place, logged = seen
            undone = logged is not None and (
                log is None or place >= len(log) or log[place] is not logged
            )
            if (
                not undone
                and not _open(regions, arm)
                and (loop is None or not _open(regions, loop))
            ):
                kind = _KINDS[fetch]
                raise CompilationError(
                    f"{fetch}(): the {kind} of this qudit was first fetched in an arm of an "
                    f"if, which holds it for that arm only; fetch it before the if, as "
                    f"{fetch}(q), so that every use takes the same line",
                    code="unsupported_construct",
                )
    arm_region = next((region for region in reversed(regions) if "if" in region), None)
    if arm_region is None:
        return
    loop_region = next((region for region in reversed(regions) if "if" not in region), None)
    if kept is None:
        kept = b._arm_lines = {}
    loop = None if loop_region is None else _mark(loop_region)
    if log:
        kept[key] = (_mark(arm_region), loop, len(log) - 1, log[-1])
    else:
        kept[key] = (_mark(arm_region), loop, 0, None)
