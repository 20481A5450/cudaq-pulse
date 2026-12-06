# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Calling Classical Code During Quantum Runtime"
tutorial that follow the qubit along each branch, beside the schedule and
latency figures of ``classical_calls.py``.

Usage: python docs/tutorials/figures/classical_calls_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the kernel the page compiles and simulates:

- ``call_wait_levels.svg``, D1's level-1 population through one shot of
  ``correct_if_needed``, along the shots of each readout outcome;
- ``call_branch_levels.svg``, how each branch of the page's simulation ends:
  what decided the π pulse, whether it was driven, and D1's levels after it.

The populations are read from ``simulate(..., t_end=...)`` at each time of
the shot and ``postselect`` of each branch. The script checks the picture
against the page: the branches' level-0 populations, weighted by their
probabilities, give the ground state the page prints.
"""

import math

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, plot_axes, save_themed, tutorial_page
from _timeline import Timeline
from matplotlib.patches import Rectangle


def fixed(value: float, digits: int) -> str:
    """*value* to *digits* decimals, when no redraw can round it the other way."""
    scaled = abs(value) * 10**digits
    assert abs(scaled - math.floor(scaled) - 0.5) > 1e-3, (value, digits)
    return f"{value:.{digits}f}"


def _outcome(branch) -> int:
    """The readout's outcome as the kernel's bit sees it: 0, or 1 for level 1 or more."""
    return min(branch.levels[0], 1)


def _groups(result) -> dict[tuple[int, bool], tuple[float, list[float]]]:
    """For each (outcome, answer in time), its probability and D1's levels."""
    found = {}
    for outcome in (0, 1):
        for in_time in (True, False):

            def keep(b, outcome=outcome, in_time=in_time):
                return _outcome(b) == outcome and bool(b.calls[0].in_time) == in_time

            if not any(keep(b) for b in result.branches):
                continue
            kept = result.postselect(keep)
            found[(outcome, in_time)] = (kept.acceptance, kept.level_populations())
    return found


def _shot(page):
    """The shot's readout, the answer's due time and the conditional pulse, in ns."""
    timeline = Timeline.of(page["scheduled"])
    (read,) = [pl for pl in timeline.pulses if pl.kind == "readout"]
    flips = {(pl.start_ns, pl.end_ns) for pl in timeline.pulses if pl.kind == "drive"}
    ((flip_start, flip_end),) = flips
    assert all(pl.conditional for pl in timeline.pulses if pl.kind == "drive")
    (call,) = timeline.calls
    assert call.due_ns == flip_start
    return read, call, flip_start, flip_end


def call_wait_levels(page) -> None:
    scheduled, start = page["scheduled"], page["equal_superposition"]
    read, call, flip_start, flip_end = _shot(page)
    times = sorted(
        set(np.linspace(0.0, read.end_ns, 7))
        | set(np.linspace(read.end_ns, flip_start, 41))
        | set(np.linspace(flip_start, flip_end, 21))
    )
    before, after = [], {0: [], 1: []}
    for t in times:
        result = pulse.simulate(scheduled, initial_state=start, latency_branching=True, t_end=t)
        if t <= read.end_ns:
            before.append(result.level_populations()[1])
        if t < read.end_ns:
            assert len(result.branches) == 1
            continue
        groups = _groups(result)
        for outcome in (0, 1):
            ontime, late = groups[(outcome, True)][1], groups[(outcome, False)][1]
            # What the caption says: an answer in time and a late one leave
            # the qubit the same, because the fallback decides the same.
            assert np.allclose(ontime, late, atol=1e-9), (t, outcome)
            after[outcome].append(ontime[1])
    split = len(before) - 1
    late_times = np.array(times[split:])
    after = {k: np.array(v) for k, v in after.items()}
    due = int(np.argmin(abs(late_times - flip_start)))
    waited = after[1][due]
    # The picture: read 0 stays near level 0, read 1 decays while it waits
    # and the π pulse turns what is left over.
    assert np.all(after[0] < 0.01)
    assert after[1][0] > 0.99 and 0.8 < waited < 0.95
    assert abs(after[1][-1] - (1 - waited)) < 0.01
    end = page["result"]
    ends = _groups(end)
    for outcome in (0, 1):
        assert np.allclose(ends[(outcome, True)][1][1], after[outcome][-1], atol=1e-9)

    def figure(p):
        fig = plt.figure(figsize=(WIDTH_IN, 3.0))
        grid = fig.add_gridspec(2, 1, height_ratios=(1, 5), hspace=0.06)
        strip = fig.add_subplot(grid[0])
        ax = fig.add_subplot(grid[1], sharex=strip)
        us = 1e-3
        strip.axis("off")
        strip.set_ylim(0, 1)
        strip.add_patch(
            Rectangle(
                (read.start_ns * us, 0.05),
                (read.end_ns - read.start_ns) * us,
                0.45,
                color=p.readout,
                lw=0,
            )
        )
        strip.plot([read.end_ns * us, flip_start * us], [0.27, 0.27], color=p.classical, lw=1.0)
        strip.add_patch(
            Rectangle(
                (flip_start * us, 0.05),
                (flip_end - flip_start) * us,
                0.45,
                fill=False,
                ec=p.drive,
                lw=1.0,
                ls=(0, (2, 1.5)),
            )
        )
        for x, word, color, ha in (
            (read.start_ns * us, "readout", p.readout, "left"),
            (
                (read.end_ns + flip_start) * us / 2,
                "waiting for decode's answer",
                p.classical,
                "center",
            ),
            (flip_end * us, "π if needed", p.drive, "right"),
        ):
            strip.text(x, 0.62, word, color=color, fontsize=8, ha=ha, va="bottom")
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.spines["bottom"].set_color(p.rule)
        ax.grid(axis="y", color=p.grid, lw=0.8)
        head = np.array(times[: split + 1]) * us
        ax.plot(head, before, color=p.muted, lw=1.2, ls=(0, (1, 1.6)))
        ax.plot(late_times * us, after[1], color=p.drive, lw=1.6)
        ax.plot(late_times * us, after[0], color=p.q, lw=1.6, ls=(0, (4, 2)))
        ax.plot([flip_start * us], [waited], "o", color=p.drive, ms=4, mec="none")
        end_label(
            ax,
            flip_start * us,
            waited,
            f"{fixed(waited, 3)} when the answer is due",
            p.drive,
            dx=-6,
            dy=8,
            ha="right",
        )
        end_label(
            ax, times[-1] * us, after[1][-1], f"read 1: π, {fixed(after[1][-1], 3)}", p.drive, dx=4
        )
        end_label(
            ax,
            times[-1] * us,
            after[0][-1],
            f"read 0: no π, {fixed(after[0][-1], 3)}",
            p.q,
            dx=4,
            dy=-2,
        )
        end_label(
            ax,
            head[split // 2],
            before[split // 2],
            "before the readout",
            p.muted,
            dy=8,
            dx=0,
            ha="center",
        )
        ax.set_xlim(-0.05, times[-1] * us + 0.05)
        ax.set_ylim(-0.04, 1.08)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlabel("time in the shot (µs)")
        ax.set_ylabel("level-1 population")
        return fig

    alt = (
        f"D1's level-1 population through one shot of correct_if_needed from the equal "
        f"superposition, along the shots of each readout outcome. Before the "
        f"{read.end_ns:g} ns readout it is {fixed(before[0], 2)}. On the shots that read 0 it "
        f"is 0 after the readout and stays below 0.01; no pi pulse is driven, and it ends at "
        f"{fixed(after[0][-1], 3)}. On the shots that read 1 or more it is 1 after the "
        f"readout and decays to {fixed(waited, 3)} by the time the answer is due at "
        f"{flip_start:g} ns; then the pi pulse is driven and leaves {fixed(after[1][-1], 3)} in "
        "level 1, the part that decayed while it waited. A late answer leaves the same curves "
        "as one in time."
    )
    save_themed(figure, "call_wait_levels", title="D1 along each outcome of one shot", desc=alt)


def call_branch_levels(page) -> None:
    result, decode = page["result"], page["decode"]
    groups = _groups(result)
    # What decided each branch's π pulse, from the calls it made: the answer
    # when it came in time, else the readout itself.
    decided = {}
    for branch in result.branches:
        (call,) = branch.calls
        outcome = call.inputs[0][0]
        assert outcome == _outcome(branch)
        if call.in_time:
            # In simulation, decode's Python body gives the answer; here it
            # decides what the fallback does.
            assert call.answer == decode([outcome]) == bool(outcome)
        flip = call.answer if call.in_time else outcome
        key = (outcome, bool(call.in_time))
        assert decided.setdefault(key, bool(flip)) == bool(flip)
    order = [(0, True), (0, False), (1, True), (1, False)]
    assert set(groups) == set(order)
    # What the caption says: the π pulse is driven exactly on the shots that read 1 or more.
    assert all(decided[key] == bool(key[0]) for key in order)
    ground = sum(groups[k][0] * groups[k][1][0] for k in order)
    # The page's result: the branches' ground states add up to what it prints.
    assert abs(ground - page["ground"]) < 1e-9
    assert f"ground state after: {ground:.3f}" in tutorial_page("classical_calls.rst").read_text()
    total = [sum(groups[k][0] * groups[k][1][n] for k in order) for n in range(3)]

    def words(key) -> str:
        outcome, in_time = key
        source = "decode's answer" if in_time else "late: the readout"
        return f"read {'0' if outcome == 0 else '1 or more'}, {source}: " + (
            "π" if decided[key] else "no π"
        )

    rows = [*order, None]

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.3)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=p.grid)
        # Level 0 filled, level 1 hatched one way, level 2 the other: told
        # apart without color.
        styles = ((p.drive, None), (p.q, "////"), (p.muted, "\\\\\\\\"))
        for r, key in enumerate(rows):
            y = -r - (0.35 if key is None else 0)
            levels = total if key is None else groups[key][1]
            left = 0.0
            for n, (color, hatch) in enumerate(styles):
                ax.barh(
                    y,
                    levels[n],
                    left=left,
                    height=0.56,
                    color=color if hatch is None else "none",
                    alpha=0.85 if hatch is None else 1.0,
                    hatch=hatch,
                    edgecolor=color,
                    lw=0 if hatch is None else 0.6,
                )
                left += levels[n]
            if r == 0:
                ax.text(0.015, y, "level 0", ha="left", va="center", fontsize=8, color=p.surface)
            if key is None:
                text = f"all shots: {fixed(levels[0], 3)} in level 0"
            else:
                text = f"{fixed(groups[key][0], 3)} of shots, {fixed(levels[0], 3)} in level 0"
            ax.text(1.02, y, text, ha="left", va="center", fontsize=8, color=p.text)
        ax.set_yticks(
            [-r - (0.35 if key is None else 0) for r, key in enumerate(rows)],
            [words(k) if k else "all shots, weighted" for k in rows],
        )
        ax.tick_params(axis="y", labelsize=8.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xlabel(
            "D1's level populations at the end of the shot: 0, then 1 (hatched /), then 2 (\\)"
        )
        return fig

    parts = []
    for key in order:
        outcome, in_time = key
        levels = groups[key][1]
        read = "0" if outcome == 0 else "1 or more"
        how = (
            "decode's answer in time decides"
            if in_time
            else "the answer is late and the readout decides"
        )
        does = "a pi pulse is driven" if decided[key] else "no pi pulse is driven"
        parts.append(
            f"read {read}, {how}, {does}: {fixed(groups[key][0], 3)} of shots, ending "
            f"{fixed(levels[0], 3)} in level 0 and {fixed(levels[1], 3)} in level 1"
        )
    alt = (
        "How each branch of the simulation ends: what decided the pi pulse, and D1's levels "
        "after the shot. "
        + "; ".join(parts)
        + f". Weighted by their shares, the shots end {fixed(total[0], 3)} in level 0, the "
        "ground state the page prints."
    )
    save_themed(figure, "call_branch_levels", title="How each branch ends", desc=alt)


def main() -> None:
    page = page_namespace("classical_calls.rst")
    call_wait_levels(page)
    call_branch_levels(page)


if __name__ == "__main__":
    main()
