# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Getting More out of Your Controller's Instruction
Set" tutorial that show two controllers in step and a rolled loop, beside the
animations and figures of ``isa_limits.py``.

Usage: python docs/tutorials/figures/isa_limits_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code and writes, each
with its ``-dark`` twin, next to this file:

- ``joint_sync.svg``, the parts of ``joint`` on the page's two toy
  controllers, from ``together.export_to_controller(controller=0)`` and
  ``(controller=1)``: each part's events with their indices, the sync both
  parts hold at one cycle, and how far off each start may land without a
  shared reference clock, from the compiler's refusal;
- ``train_loop.svg``, the 1000-pulse train as the structured export keeps it,
  one loop body and its trips, above the default export, which lists every
  execution.
"""

from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, page_namespace, save_themed
from _timeline import Timeline, draw, layout
from matplotlib.patches import FancyArrowPatch, Rectangle

PAGE = "isa_limits.rst"
NAMES = {0: "q0", 1: "q1", 2: "q2"}


def joint_sync(page) -> None:
    import cudaq_pulse as pulse
    from cudaq_pulse.controller import ControllerLimitError

    qpu, together = page["qpu"], page["together"]
    parts = [together.export_to_controller(controller=n) for n in range(2)]
    # The page prints each part's events: one sync, under one index, at one cycle.
    syncs = [[e for e in part["events"] if e["kind"] == "sync"] for part in parts]
    ((first,), (second,)) = syncs
    assert first["index"] == second["index"] and first["start_cycles"] == second["start_cycles"]
    at = first["start_cycles"]
    clock = parts[0]["clock_ghz"]
    try:
        pulse.compile(page["joint"], quantum_system=qpu, control_system=page["unclocked"]).lower(
            page["q0"], page["q2"]
        )
    except ControllerLimitError as error:
        refusal = error
    else:
        raise AssertionError("joint compiled without a shared clock")
    off = {(x["limit"], x["value"], x["bound"], x["cycle"]) for x in refusal.exceeded}
    ((limit, slack, tolerance, cycle),) = off
    assert limit == "alignment_tolerance_cycles" and cycle == at and slack > tolerance
    assert len(refusal.exceeded) == len(parts)
    cycles = f"{slack} cycle" + ("s" if slack != 1 else "")

    timeline = Timeline.of(together, names=NAMES)
    index_of = {}
    for part in parts:
        for e in part["events"]:
            if e["kind"] == "drive":
                index_of[(("line", e["line"]), round(e["start_cycles"] / clock, 3))] = e
    words = {}
    for pl in timeline.pulses:
        e = index_of[(pl.lane, round(pl.start_ns, 3))]
        shape = e["waveform"]["shape"]
        words[(pl.lane, round(pl.start_ns, 3))] = f"event {e['index']}: {shape}"
    assert len(words) == len(timeline.pulses) == 3
    (sync,) = timeline.syncs
    assert sync.t_ns == at / clock
    (second_line,) = (ln["line"] for ln in parts[1]["lines"])
    assert all(e["start_cycles"] >= at for e in parts[1]["events"])

    def figure(p):
        fig = draw(timeline, p, pulse_labels=words, syncs="groups", lane_in=0.55)
        (ax,) = fig.axes
        order, ys, total = layout(timeline, lane_in=0.55)
        ax.add_patch(
            Rectangle(
                ((at - slack) / clock, -total), 2 * slack / clock, total, color=p.muted,
                alpha=0.16, lw=0, zorder=0,
            )
        )  # fmt: skip
        # The second controller's lane is empty before the sync: the refusal goes there.
        base, h = ys[("line", second_line)]
        ax.text(
            (at - slack) / clock - 1, base + h * 0.3,
            f"without a shared clock: ±{cycles}, refused", ha="right", va="center",
            fontsize=8, color=p.muted,
        )  # fmt: skip
        ax.text(
            at / clock + 3.2, 0.08, f"event {first['index']} at cycle {at}, in both parts",
            ha="left", va="center", fontsize=8, color=p.muted,
        )  # fmt: skip
        return fig

    pulses = sorted(index_of.values(), key=lambda e: (e["start_cycles"], e["index"]))
    said = "; ".join(
        f"event {e['index']}, a {e['waveform']['shape']} on {NAMES[e['qudit']]} from cycle "
        f"{e['start_cycles']} to {e['end_cycles']}"
        for e in pulses
    )
    alt = (
        f"Timeline of joint on the two toy controllers, in cycles of the {clock:g} GHz clock: "
        f"{said}. The sync, event {first['index']}, is in both controllers' parts at cycle {at}, "
        f"and both sequencers start their pulse there. A band of {cycles} either side of it "
        f"marks how far off each controller's start may land without a shared reference clock, "
        f"more than the tolerance of {tolerance}, which is why the compiler refuses that "
        "control system."
    )
    save_themed(figure, "joint_sync", title="One sync in two controllers' parts", desc=alt)


@dataclass(frozen=True)
class _Envelope:
    """A pulse's samples over its time, as ``_timeline.Pulse`` keeps them."""

    start_ns: float
    end_ns: float
    t_ns: np.ndarray
    i: np.ndarray
    q: np.ndarray

    @classmethod
    def of(cls, event, clock: float) -> "_Envelope":
        start, end = event["start_cycles"] / clock, event["end_cycles"] / clock
        i = np.array([0.0, *event["samples"]["re"], 0.0])
        q = np.array([0.0, *event["samples"]["im"], 0.0])
        t = np.array([start, *(start + (np.arange(len(i) - 2) + 0.5) / clock), end])
        return cls(start, end, t, i, q)


def train_loop(page) -> None:
    flat, structured, rolled = page["flat"], page["structured"], page["rolled"]
    (loop,) = structured["events"]
    body, trips, period = loop["body"], loop["trips"], loop["period_cycles"]
    # What the page prints, and what the structured export keeps.
    assert len(flat["events"]) == trips * len(body)
    assert period == sum(e["duration_cycles"] for e in body)
    assert loop["duration_cycles"] == trips * period == max(e["end_cycles"] for e in flat["events"])
    pulse_ev, wait_ev = body
    assert pulse_ev["duration_cycles"] + wait_ev["duration_cycles"] == period
    flat_drives = [e for e in flat["events"] if e["kind"] == "drive"]
    flat_waits = [e for e in flat["events"] if e["kind"] == "wait"]
    assert [e["start_cycles"] for e in flat_drives] == [k * period for k in range(trips)]
    assert [e["start_cycles"] for e in flat_waits] == [
        k * period + pulse_ev["duration_cycles"] for k in range(trips)
    ]
    clock = flat["clock_ghz"]
    # Each pulse's samples, from the export at the clock. The program runs on
    # the looping controller alone, so it has one part.
    sampled = [e for e in rolled.export_to_controller(clock)["events"] if e["kind"] == "drive"]
    pulses = [_Envelope.of(e, clock) for e in sorted(sampled, key=lambda e: e["start_cycles"])]
    assert [pl.start_ns * clock for pl in pulses] == [e["start_cycles"] for e in flat_drives]
    shown = 5
    span = shown * period + period / 3
    total = loop["duration_cycles"]
    windows = ((0, span), (total - span, total + period / 6))

    def figure(p):
        fig = plt.figure(figsize=(WIDTH_IN, 2.2))
        axes = [
            fig.add_axes((0.22, 0.24, 0.44, 0.7)),
            fig.add_axes((0.69, 0.24, 0.29, 0.7)),
        ]
        rows = {"structured": 1.0, "flat": 0.0}
        for n, (ax, (x0, x1)) in enumerate(zip(axes, windows, strict=True)):
            for side in ("left", "top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(p.rule)
            ax.set_yticks([])
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=p.grid, lw=0.8)
            ax.set_xlim(x0, x1)
            ax.set_ylim(-0.25, 1.95)
            for y in rows.values():
                ax.axhline(y, color=p.grid, lw=0.8, zorder=0)
            ticks = [k * period for k in range(int(x0 // period), int(x1 // period) + 2)]
            ax.set_xticks([t for t in ticks if x0 <= t <= x1][:: 2 if n else 1])
            peak = max(float(np.max(np.hypot(pl.i, pl.q))) for pl in pulses)
            for pl in pulses:
                if pl.end_ns * clock < x0 or pl.start_ns * clock > x1:
                    continue
                t = np.asarray(pl.t_ns) * clock
                mag = np.hypot(pl.i, pl.q) / peak * 0.5
                ax.fill_between(t, 0, mag, color=p.drive, alpha=p.fill_alpha, lw=0)
                ax.plot(t, mag, color=p.drive, lw=1.2)
            # Break marks where the axis is cut.
            for x in (1.0,) if n == 0 else (0.0,):
                for dx in (-0.012, 0.012):
                    ax.plot([x + dx - 0.008, x + dx + 0.008], [-0.04, 0.04],
                            transform=ax.transAxes, color=p.muted, lw=1.0,
                            clip_on=False)  # fmt: skip
        left, right = axes
        # The structured export: the body once, and the counter that repeats it.
        y = rows["structured"]
        t = np.asarray(pulses[0].t_ns) * clock
        mag = np.hypot(pulses[0].i, pulses[0].q) / max(np.hypot(pulses[0].i, pulses[0].q)) * 0.5
        left.fill_between(t, y, y + mag, color=p.drive, alpha=p.fill_alpha, lw=0)
        left.plot(t, y + mag, color=p.drive, lw=1.4)
        w0, w1 = wait_ev["start_cycles"], wait_ev["start_cycles"] + wait_ev["duration_cycles"]
        left.plot([w0, w1], [y + 0.07] * 2, color=p.muted, lw=0.9)
        for x in (w0, w1):
            left.plot([x, x], [y + 0.03, y + 0.11], color=p.muted, lw=0.9)
        left.text((w0 + w1) / 2, y + 0.15, f"wait {wait_ev['duration_cycles']}", ha="left",
                  va="bottom", fontsize=8, color=p.muted)  # fmt: skip
        left.add_patch(
            FancyArrowPatch((period, y + 0.62), (0, y + 0.62),
                            connectionstyle="arc3,rad=0.45",
                            arrowstyle="-|>,head_length=4,head_width=2.2", color=p.text,
                            lw=1.0, shrinkA=0, shrinkB=0)
        )  # fmt: skip
        left.text(
            period + 6, y + 0.5, f"loop: {trips:,} trips, {period} cycles each", ha="left",
            va="center", fontsize=8.5, color=p.text,
        )  # fmt: skip
        right.plot([total, total], [y - 0.05, y + 0.4], color=p.text, lw=1.0)
        right.text(total, y + 0.5, f"ends at {total:,}", ha="right", va="bottom", fontsize=8,
                   color=p.muted)  # fmt: skip
        for e in flat_waits:
            x0, x1 = e["start_cycles"], e["end_cycles"]
            for ax, (a, b) in zip(axes, windows, strict=True):
                if a <= x0 and x1 <= b:
                    ax.plot([x0, x1], [0.07, 0.07], color=p.muted, lw=0.9)
        for name, y in rows.items():
            words = (
                f"version=2\n{len(structured['events'])} loop of {len(body)} events"
                if name == "structured"
                else f"default, /1\n{len(flat['events']):,} events"
            )
            left.text(-0.03, y + 0.25, words, transform=left.get_yaxis_transform(), ha="right",
                      va="center", fontsize=8.5, color=p.text, linespacing=1.3)  # fmt: skip
        left.set_xlabel("cycles", loc="right", labelpad=1)
        return fig

    alt = (
        f"The train of {trips:,} pulses in two exports, in cycles of the {clock:g} GHz clock, "
        f"its start and its end with the long middle cut out. With version=2 it is one loop: "
        f"its body of {len(body)} events, a pulse of {pulse_ev['duration_cycles']} cycles and a "
        f"wait of {wait_ev['duration_cycles']}, drawn once, and {trips:,} trips of {period} "
        f"cycles, ending at cycle {total:,}. The default export lists all {len(flat['events']):,} "
        f"events, a pulse every {period} cycles from 0 to {flat_drives[-1]['start_cycles']:,}."
    )
    save_themed(figure, "train_loop", title="A rolled loop and its unrolled export", desc=alt)


def main() -> None:
    page = page_namespace(PAGE)
    joint_sync(page)
    train_loop(page)


if __name__ == "__main__":
    main()
