# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figure of the "Real-Time Decoding with a Deadline" tutorial.

Usage: python docs/tutorials/figures/realtime_decoding.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file:

- ``repetition_syndromes.svg``, what the page's ``lookup`` corrects for each
  syndrome;
- ``qec_round_timeline.svg`` and ``qec_round_deadline.svg``, the round the
  page compiles, with a flip of data 1 and its 1 µs deadline, whole and
  close up;
- ``qec_budgets.svg``, the page's two runs with a flip of data 1 and a 1 µs
  deadline, before and after the decoder gets a budget that fits;
- ``qec_deadlines.svg``, the page's simulation of both arms over a range of
  deadlines, averaged over the page's four cases.

The page runs once, up to its second declaration of decode. Its own results
give the 1 µs point of every figure, so only the longer deadlines are
simulated here; then the page's block that declares decode again runs, for
``qec_budgets``.
"""

import contextlib
import io

import matplotlib.pyplot as plt
import numpy as np
from _style import (
    _page_blocks,
    end_label,
    page_namespace,
    plot_axes,
    save_themed,
    tutorial_page,
)
from _timeline import Timeline, busy_lanes, draw

# The page's second declaration of decode. A kernel reads the functions it
# calls when it is compiled for new values, so the sweep runs before it.
_FAST = "max_latency_ns=500"
# The longer deadlines of the sweep, in µs; the page simulates 1 µs itself.
_DEADLINES_US = (50, 66, 75)


def round_timeline(page) -> None:
    data, ancillas = page["data"], page["ancillas"]
    names = {q.index: f"data {i}" for i, q in enumerate(data)}
    names |= {q.index: f"ancilla {i}" for i, q in enumerate(ancillas)}
    deadline_ns, flipped = 1_000, 1
    timeline = Timeline.of(
        page["compiled"].lower(data, ancillas, flipped, deadline_ns=deadline_ns), names=names
    )

    # The extraction's pulses, in its two steps: in each, the first drive line
    # plays at ancilla 0's tone and the second at ancilla 1's.
    crosses = sorted(
        (pl for pl in timeline.pulses if pl.kind == "drive" and pl.end_ns - pl.start_ns > 100),
        key=lambda pl: (pl.start_ns, names_order(pl.lane, timeline)),
    )
    words = {}
    for pl in timeline.pulses:
        key = (pl.lane, round(pl.start_ns, 3))
        if pl.kind != "drive":
            words[key] = "syndrome"
        elif pl.conditional:
            words[key] = ("π if flagged", "right")
        elif pl in crosses:
            words[key] = f"at a{crosses.index(pl) % 2}"
        else:
            words[key] = "error π"
    call = timeline.calls[0]
    extraction_ns = max(pl.end_ns for pl in crosses) - min(pl.start_ns for pl in crosses)
    window = (call.due_ns - 110, call.due_ns + 40)

    def figure(p):
        return draw(timeline, p, pulse_labels=words, lane_in=0.4)

    alt = (
        "Timeline of one round of the distance-3 repetition code, with a lane for each data "
        "qubit's drive line, each ancilla's readout line and the GPU link. A π pulse flips data "
        f"1, the error. Then the extraction takes {extraction_ns:g} ns in two steps of "
        "cross-resonance pulses, each on a data qubit's drive line at an ancilla's tone: data 0 "
        "at ancilla 0's and data 1 at ancilla 1's, then data 1 at ancilla 0's and data 2 at "
        "ancilla 1's. Both ancillas are read out for 400 ns, and their outcomes go to the "
        f"decoder over the link. The answer is due at {call.due_ns:g} ns, and a correction "
        "pulse on each data qubit, which plays only if the decoder's answer or the fallback "
        "table says so, starts at that moment."
    )
    save_themed(
        figure, "qec_round_timeline", title="One QEC round with a decoder deadline", desc=alt
    )

    def close_up(p):
        return draw(
            timeline,
            p,
            pulse_labels=words,
            xlim=window,
            breakdown=True,
            only=busy_lanes(timeline, window),
            lane_in=0.4,
        )

    alt = (
        f"The last {call.due_ns - window[0]:g} ns of the round's wait. The kernel waits for the "
        f"answer with a {deadline_ns / 1000:g} microsecond timeout, plus "
        f"{call.link['feedback_ns']:g} ns of feedback on the link, so the answer is due at "
        f"{call.due_ns:g} ns. The dashed correction pulses on the data qubits start at that "
        "moment, whichever arm decides them."
    )
    save_themed(close_up, "qec_round_deadline", title="The end of the deadline", desc=alt)


def names_order(lane, timeline) -> int:
    """The place of *lane* among the timeline's lanes, top to bottom."""
    return [ln.key for ln in timeline.lanes].index(lane)


def deadlines(page) -> None:
    decode = page["decode"]
    nominal, worst = decode.nominal_latency_ns, decode.max_latency_ns
    deadline_us = np.array([1, *_DEADLINES_US])
    runs = [page["summary"](page["results"].values())]
    for d in _DEADLINES_US:
        results = [
            page["simulate_round"](page["compiled"], error, deadline_ns=d * 1000)
            for error in page["ERRORS"]
        ]
        runs.append(page["summary"](results))
    used, restored = np.array(runs).T

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.7)
        for x, word in ((nominal, "nominal"), (worst, "max")):
            ax.axvline(x / 1000, color=p.rule, lw=0.9, ls=(0, (1, 2)))
            ax.text(
                x / 1000,
                1.07,
                f"{word} {x / 1000:g} µs",
                ha="center",
                va="bottom",
                fontsize=8,
                color=p.muted,
            )
        # The two shares differ in dash and marker as well as in color, so they
        # stay apart for a reader who sees no color and in a grayscale print.
        ax.plot(deadline_us, used, "s", ls=(0, (3, 2)), color=p.classical, ms=3.6, lw=1.4)
        ax.plot(deadline_us, restored, "o-", color=p.q, ms=3.4, lw=1.4)
        # Each label sits where its curve is far from the other one.
        late = int(np.searchsorted(deadline_us, 66))
        end_label(
            ax,
            deadline_us[late],
            used[late],
            "decoder's answer used",
            p.classical,
            dy=4,
            ha="right",
            dx=-9,
        )
        end_label(ax, deadline_us[1], restored[1], "data back in 000", p.q, dy=9, ha="left", dx=6)
        ax.set_xlabel("deadline (µs)")
        ax.set_ylabel("fraction of shots")
        ax.set_ylim(0, 1.15)
        ax.set_yticks([0, 0.5, 1])
        ax.set_xlim(0, deadline_us[-1] + 2)
        return fig

    alt = (
        f"Two curves against the decoding deadline, from 1 to {deadline_us[-1]} microseconds, "
        "averaged over no error and a flip of each data qubit, simulated with "
        f"the decoder's {nominal / 1000:g} microsecond nominal and {worst / 1000:g} microsecond "
        "maximum latency. The share of shots that use the decoder's answer rises from "
        f"{used[0]:g} at 1 microsecond through {used[deadline_us == 50][0]:.2f} at 50 to "
        f"{used[deadline_us == 75][0]:g} at the maximum. The share whose data qubits end back in "
        f"000 falls from {restored[0]:.3f} at 1 microsecond to {restored[-1]:.3f} at "
        f"{deadline_us[-1]}, because "
        "a flipped qubit decays while it waits for its correction."
    )
    save_themed(figure, "qec_deadlines", title="Waiting for the decoder against decay", desc=alt)


def syndromes(page) -> None:
    lookup = page["lookup"]
    cases = [(0, 0), (1, 0), (1, 1), (0, 1)]
    fixes = [lookup(list(case)) for case in cases]

    def figure(p):
        fig, axes = plt.subplots(1, len(cases), figsize=(7.2, 1.35))
        for ax, case, fix in zip(axes, cases, fixes, strict=True):
            ax.axis("off")
            ax.set_xlim(-0.6, 4.6)
            ax.set_ylim(-0.9, 1.3)
            for i in range(3):
                flipped = bool(fix[i])
                ax.plot(
                    [2 * i],
                    [0],
                    "o",
                    ms=11,
                    color=p.drive if flipped else p.surface,
                    mec=p.drive if flipped else p.rule,
                    mew=1.2,
                )
                ax.text(2 * i, -0.62, f"d{i}", ha="center", va="center", fontsize=8, color=p.muted)
            for k, bit in enumerate(case):
                x = 2 * k + 1
                ax.plot(
                    [x],
                    [0],
                    "s",
                    ms=8,
                    color=p.readout if bit else p.surface,
                    mec=p.readout if bit else p.rule,
                    mew=1.2,
                )
                ax.text(
                    x, -0.62, f"s{k}={bit}", ha="center", va="center", fontsize=8, color=p.muted
                )
            flips = [f"d{i}" for i in range(3) if fix[i]]
            word = f"flip {flips[0]}" if flips else "no flip"
            ax.text(2, 1.0, word, ha="center", va="center", fontsize=8.5, color=p.text)
        fig.subplots_adjust(left=0.01, right=0.99, wspace=0.12)
        return fig

    alt = (
        "Four small diagrams of the three data qubits with the two syndrome bits between them, "
        "one per syndrome, with what the page's lookup corrects: "
        + "; ".join(
            f"syndrome {case}, " + (f"flip data qubit {fix.index(1)}" if any(fix) else "no flip")
            for case, fix in zip(cases, fixes, strict=True)
        )
        + "."
    )
    save_themed(figure, "repetition_syndromes", title="Each syndrome names one qubit", desc=alt)


def budgets(page) -> None:
    slow = page["summary"]([page["results"][1]])
    # The page's own block: decode declared again, compiled and simulated.
    blocks = _page_blocks()(tutorial_page("realtime_decoding.rst"))
    with contextlib.redirect_stdout(io.StringIO()):
        exec(next(code for _, code, _ in blocks if _FAST in code), page)
    fast = page["summary"]([page["in_time"]])
    names = ("62 µs decoder", "500 ns decoder")

    def figure(p):
        fig, axes = plt.subplots(1, 2, figsize=(7.2, 1.5), sharey=True)
        y = np.array([0.0, -1.0])
        panels = (
            ("decoder's answer used", 0, p.classical),
            ("data back in 000", 1, p.q),
        )
        for ax, (word, k, color) in zip(axes, panels, strict=True):
            values = [slow[k], fast[k]]
            ax.barh(y, values, height=0.45, color=color, alpha=0.85, lw=0)
            for x, yy in zip(values, y, strict=True):
                end_label(ax, x, yy, f"{x:g}", p.text, dx=5, fontsize=8)
            ax.set_xlim(0, 1.25)
            ax.set_xticks([0, 0.5, 1])
            ax.set_title(word, loc="left", fontsize=8.5, color=p.text)
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=p.grid)
            ax.spines["bottom"].set_color(p.rule)
        axes[0].set_yticks(y, names)
        fig.subplots_adjust(wspace=0.12)
        return fig

    alt = (
        "The round with a flip of data 1 and a 1 microsecond deadline, for the decoder as first "
        "declared and with a "
        f"500 ns budget. The share of shots that use the decoder's answer is {slow[0]:g} and "
        f"{fast[0]:g}; the share whose data qubits end back in 000 is {slow[1]:g} and "
        f"{fast[1]:g}."
    )
    save_themed(figure, "qec_budgets", title="Two arms, the same result", desc=alt)


def main() -> None:
    page = page_namespace("realtime_decoding.rst", stop_before=_FAST)
    syndromes(page)
    round_timeline(page)
    deadlines(page)
    budgets(page)


if __name__ == "__main__":
    main()
