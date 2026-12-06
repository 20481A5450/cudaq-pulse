# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Checking a Program Against Controller Limits" tutorial.

Usage: python docs/tutorials/figures/controller_headroom.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file:

- ``headroom_round.svg``, how much of each of the controller's limits one
  round uses, from the page's ``used``;
- ``headroom_export.svg``, the size of the program a backend receives in
  each export form, against the rounds, from the page's ``sizes``.
"""

import cudaq_pulse as pulse
from _style import end_label, page_namespace, plot_axes, save_themed
from cudaq_pulse.summary import summary


def check_notes(page) -> None:
    """The page's notes: the lanes are full and would hold five drives; the
    waveform memory is the fullest memory, on Z2's readout line; the round is
    the 712 ns one plus the controller's 100 ns of feedback latency."""
    used, names, row = page["used"], page["names"], page["row"]
    shares = {limit: value / bound for limit, (value, bound) in used.items()}
    assert shares["max_concurrent_drives"] == 1.0
    memories = ("max_pulses", "max_instructions", "waveform_memory_samples")
    assert max(memories, key=shares.get) == "waveform_memory_samples"
    fullest = max(row["lines"], key=lambda line: line["waveform_samples"])
    assert (names[fullest["qudit"]], fullest["role"], fullest["waveform_samples"]) == (
        "Z2",
        "readout",
        400,
    )
    free = pulse.quantum_system("transmon_surface17")
    handles = [free.qudit(names[q.index]) for q in page["data"]]
    alone = page["check"].lower(free.qudit("Z2"), *handles)
    assert summary(alone)["lanes"]["drive"]["peak"] == 5
    assert float(alone.duration) == 712.0
    events = list(page["program"].schedule)
    readout = next(e for e in events if e.kind == "readout")
    flip = max(e.start for e in events if e.kind == "drive" and e.qudit == page["ancilla"].index)
    assert flip - readout.end == page["box"].feedback_latency_cycles == 200
    assert row["duration_cycles"] / row["clock_ghz"] == 812.0


def headroom_round(page) -> None:
    used = page["used"]
    limits = list(used)

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.5)
        for y, limit in enumerate(reversed(limits)):
            value, bound = used[limit]
            share = 100 * value / bound
            color = p.readout if share >= 100 else p.drive
            ax.barh(y, 100, height=0.56, color="none", edgecolor=p.rule, linewidth=0.8)
            ax.barh(y, share, height=0.56, color=color, edgecolor=color, linewidth=0.8)
            end_label(ax, 100, y, f"{value:g} of {bound:g}  ({share:.0f}%)", p.text)
        ax.set_yticks(range(len(limits)))
        ax.set_yticklabels(list(reversed(limits)), color=p.text)
        ax.set_xlim(0, 100)
        ax.set_ylim(-0.6, len(limits) - 0.4)
        ax.set_xlabel("% of the limit one round uses")
        ax.grid(False)
        fig.subplots_adjust(left=0.3, right=0.72)
        return fig

    parts = "; ".join(
        f"{limit} {value:g} of {bound:g}, {100 * value / bound:.1f}%"
        for limit, (value, bound) in used.items()
    )
    desc = (
        "One bar per limit of the controller and its control system, filled to the share of "
        f"it one round uses: {parts}. The lanes are full; the round uses under half of every "
        "other limit."
    )
    save_themed(figure, "headroom_round", title="How much of each limit one round uses", desc=desc)


def headroom_export(page) -> None:
    sizes = page["sizes"]
    rounds = sorted(sizes)
    flat = [sizes[r][0] for r in rounds]
    structured = [sizes[r][1] for r in rounds]
    per_round = (sizes[1000][0] - sizes[100][0]) / 900
    assert 6.8e3 < per_round < 7.0e3
    assert all(9e3 < sizes[r][1] < 10e3 for r in rounds if r >= 10)

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.6)
        ax.plot(rounds, flat, color=p.drive, marker="o", linestyle="-")
        ax.plot(rounds, structured, color=p.q, marker="s", linestyle="--")
        end_label(
            ax,
            rounds[-1],
            flat[-1],
            f"/1, every execution: {flat[-1] / 1e6:.1f} MB",
            p.drive,
            ha="right",
            dx=-6,
            dy=8,
            va="bottom",
        )
        end_label(
            ax,
            rounds[-1],
            structured[-1],
            f"/2, loops kept: {structured[-1] / 1e3:.1f} kB",
            p.q,
            ha="right",
            dx=-6,
            dy=8,
            va="bottom",
        )
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xticks(rounds)
        ax.set_xticklabels([f"{r:,}" for r in rounds])
        ticks = [1e3, 1e4, 1e5, 1e6, 1e7]
        ax.set_yticks(ticks)
        ax.set_yticklabels(["1 kB", "10 kB", "100 kB", "1 MB", "10 MB"])
        ax.set_ylim(2e3, 3e7)
        ax.set_xlabel("rounds")
        ax.set_ylabel("JSON bytes")
        return fig

    desc = (
        "The size of the program a backend receives, as JSON, against the number of rounds, "
        f"on log axes. The flat form /1 grows from {flat[0]:,} bytes at 1 round to "
        f"{flat[-1]:,} at {rounds[-1]:,}, about {per_round / 1e3:.1f} kB a round; the "
        f"structured form /2 stays between {min(structured[1:]):,} and {max(structured):,} "
        "bytes from 10 rounds on."
    )
    save_themed(figure, "headroom_export", title="Export size against rounds", desc=desc)


def main() -> None:
    page = page_namespace("controller_headroom.rst")
    check_notes(page)
    headroom_round(page)
    headroom_export(page)


if __name__ == "__main__":
    main()
