# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Idle Replacement" tutorial that show its window in
time, beside the bar chart of ``idle_replacement.py``.

Usage: python docs/tutorials/figures/idle_replacement_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the kernel and the fills the page defines:

- ``idle_window.svg``, the schedule of ``data_beside_readout`` with the idle
  window the page lists shaded;
- ``echo_fill-choice01.svg`` to ``echo_fill-choice04.svg``, the stills of the
  ``choose-figure`` that follows D5's conditional phase through the window
  for each fill: none, then 1, 2 and 4 flips.

The phase is read from ``simulate(..., t_end=...)`` at each time into the
window: the angle of D5's coherence with Z2 excited less the angle with Z2 in
its ground state, measured from where it stands when the window opens. The
script checks the picture against the page: at the window's end it is the
conditional phase the page prints for that fill.
"""

import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, save_themed
from _timeline import Timeline, draw, layout
from matplotlib.patches import Rectangle

FILLS = (0, 1, 2, 4)
STEP_NS = 5.0


def _fill_name(count: int) -> str:
    return "no fill" if count == 0 else f"{count} flip{'s' if count > 1 else ''}"


def idle_window(page) -> None:
    system, d5, z2 = page["system"], page["d5"], page["z2"]
    program = page["listed"].lower(d5, z2, 0, 0)
    (window,) = program.idle_windows
    start, end = window.start / system.clock_ghz, window.end / system.clock_ghz
    timeline = Timeline.of(program)
    (probe,) = (pl for pl in timeline.pulses if pl.kind == "readout")
    turns = sorted((pl for pl in timeline.pulses if pl.kind == "drive"), key=lambda pl: pl.start_ns)
    # What the caption says: the window runs from the end of D5's first
    # quarter turn to the start of its second, over the readout and the wait.
    assert (start, end) == (turns[0].end_ns, turns[1].start_ns)
    assert probe.start_ns == start and probe.end_ns < end
    lane = turns[0].lane
    words = {(pl.lane, round(pl.start_ns, 3)): "X90" for pl in turns}
    words[(probe.lane, round(probe.start_ns, 3))] = "readout"

    def figure(p):
        fig = draw(timeline, p, pulse_labels=words, syncs="none")
        ax = fig.axes[0]
        base, h = layout(timeline)[1][lane]
        ax.add_patch(
            Rectangle((start, base), end - start, h * 0.92, color=p.muted, alpha=0.13, lw=0)
        )
        ax.text(
            (start + end) / 2,
            base + h * 0.36,
            f"idle window, {end - start:g} ns",
            ha="center",
            va="center",
            fontsize=8,
            color=p.text,
        )
        return fig

    alt = (
        f"Timeline of data_beside_readout on D5's drive line and Z2's readout line. D5 plays an "
        f"X90 pulse from {turns[0].start_ns:g} to {turns[0].end_ns:g} ns, then nothing: its idle "
        f"window runs from {start:g} to {end:g} ns, the {end - start:g} ns the page lists, while "
        f"Z2's readout plays from {probe.start_ns:g} to {probe.end_ns:g} ns and its resonator "
        f"rings down. D5's second X90 pulse starts at {end:g} ns."
    )
    save_themed(figure, "idle_window", title="D5's idle window", desc=alt)


def _reduced(rho, qudits, which):
    """The state of qudit *which* alone, of a two-qudit state of two levels each."""
    rho = np.asarray(rho).reshape(2, 2, 2, 2)
    return (
        np.trace(rho, axis1=0, axis2=2)
        if qudits.index(which) == 0
        else np.trace(rho, axis1=1, axis2=3)
    )


def _window(page) -> tuple[float, float]:
    """The length of D5's idle window and of Z2's readout in it, in ns."""
    system, d5, z2 = page["system"], page["d5"], page["z2"]
    program = page["listed"].lower(d5, z2, 0, 0)
    (window,) = program.idle_windows
    (probe,) = (pl for pl in Timeline.of(program).pulses if pl.kind == "readout")
    return (window.end - window.start) / system.clock_ghz, probe.end_ns - probe.start_ns


def _trace(page, compiled, length):
    """The fill's π pulses, as (start, end) in ns into the window, the times
    sampled, and the phase gathered at each, in degrees."""
    pulse, d5, z2 = page["pulse"], page["d5"], page["z2"]
    runs = []
    for flip in (0, 1):
        program = compiled.lower(d5, z2, flip, 0)
        timeline = Timeline.of(program)
        (probe,) = (pl for pl in timeline.pulses if pl.kind == "readout")
        flips = [
            (pl.start_ns - probe.start_ns, pl.end_ns - probe.start_ns)
            for pl in timeline.pulses
            if pl.kind == "drive" and pl.lane != probe.lane and probe.start_ns <= pl.start_ns
        ][:-1]
        runs.append((program, probe.start_ns, flips))
    assert runs[0][2] == runs[1][2]
    flips = runs[0][2]
    taus = [
        t for t in np.arange(0.0, length + 1e-9, STEP_NS) if not any(a < t < b for a, b in flips)
    ]
    taus = sorted(set(taus) | {b for _, b in flips} | {a for a, _ in flips})
    angles = []
    for tau in taus:
        pair = []
        for program, start, _ in runs:
            rho = pulse.simulate(program, dt_ns=0.02, levels=2, t_end=start + tau).density_matrix
            pair.append(np.angle(_reduced(rho, list(program.qudits), d5.index)[0, 1]))
        angles.append(pair[1] - pair[0])
    gathered = np.degrees(np.unwrap(np.array(angles) - angles[0]))
    return flips, np.array(taus), gathered


def echo_fill(page) -> None:
    pulse, compiled, d5 = page["pulse"], page["compiled"], page["d5"]
    measure, spaced = page["conditional_phase"], page["evenly_spaced"]
    length, readout_ns = _window(page)
    traces = {}
    for count in FILLS:
        filled = compiled
        if count:
            rule = pulse.IdleReplacement(spaced(count), threshold=160 * pulse.ns, qudits=[d5])
            filled = compiled.replace_idle(rule)
        flips, taus, gathered = _trace(page, filled, length)
        printed = measure(filled)
        assert len(flips) == count
        # The page's result: where the phase ends is what the page prints.
        assert abs(gathered[-1] - printed) < 0.02, (count, gathered[-1], printed)
        # What the caption says: each π pulse turns the phase gathered so far around.
        for a, b in flips:
            before = gathered[list(taus).index(a)]
            after = gathered[list(taus).index(b)]
            if abs(before) > 0.1:
                assert before * after < 0, (count, a, before, after)
        traces[count] = (flips, taus, gathered, printed)
    lo = min(min(t[2]) for t in traces.values())
    hi = max(max(t[2]) for t in traces.values())
    _, plain_taus, plain, _ = traces[0]

    for k, count in enumerate(FILLS, start=1):
        flips, taus, gathered, printed = traces[count]
        name = _fill_name(count)

        def figure(p, flips=flips, taus=taus, gathered=gathered, printed=printed, count=count):
            fig = plt.figure(figsize=(WIDTH_IN, 3.0))
            grid = fig.add_gridspec(2, 1, height_ratios=(1, 4.2), hspace=0.08)
            strip = fig.add_subplot(grid[0])
            strip.axis("off")
            strip.set_xlim(-4, length + 4)
            strip.set_ylim(0, 2.2)
            strip.add_patch(Rectangle((0, 0.15), readout_ns, 0.7, color=p.readout, lw=0))
            strip.text(
                readout_ns / 2,
                0.5,
                "Z2 readout",
                color=p.surface,
                fontsize=8,
                ha="center",
                va="center",
            )
            strip.text(-6, 0.5, "Z2", color=p.text, fontsize=8, ha="right", va="center")
            strip.text(-6, 1.6, "D5", color=p.text, fontsize=8, ha="right", va="center")
            strip.plot([0, length], [1.6, 1.6], color=p.rule, lw=0.8)
            for a, b in flips:
                strip.add_patch(Rectangle((a, 1.25), b - a, 0.7, color=p.drive, lw=0))
                strip.text(
                    (a + b) / 2, 1.6, "π", color=p.surface, fontsize=8, ha="center", va="center"
                )
            ax = fig.add_subplot(grid[1], sharex=strip)
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(p.rule)
            ax.axhline(0, color=p.rule, lw=0.8)
            if count:
                ax.plot(plain_taus, plain, color=p.muted, lw=1.1, ls=(0, (1, 1.6)))
                end_label(ax, plain_taus[-1], plain[-1], "no fill", p.muted, dx=4)
            # A line per stretch between π pulses; a π pulse turns the phase
            # around while it plays, so a dotted line joins its two ends.
            edges = [0.0, *[x for ab in flips for x in ab], length]
            for a, b in zip(edges[0::2], edges[1::2], strict=True):
                part = (taus >= a - 1e-9) & (taus <= b + 1e-9)
                ax.plot(taus[part], gathered[part], color=p.drive, lw=1.6)
            for a, b in flips:
                ia, ib = list(taus).index(a), list(taus).index(b)
                ax.plot([a, b], [gathered[ia], gathered[ib]], color=p.drive, lw=1, ls=(0, (1, 2)))
            text = f"{printed:+.2f}°".replace("-", "\u2212")
            end_label(ax, taus[-1], gathered[-1], text, p.drive, dx=4, dy=0 if count else 9)
            ax.set_xlim(-4, length + 4)
            ax.set_ylim(lo - 0.25, hi + 0.35)
            ax.set_xlabel("time into D5's idle window (ns)")
            ax.set_ylabel("conditional phase (degrees)")
            ax.grid(axis="y", color=p.grid, lw=0.8)
            return fig

        if count:
            ends = [
                (a, gathered[list(taus).index(a)], gathered[list(taus).index(b)]) for a, b in flips
            ]
            turned = "; ".join(
                f"at {a:g} ns from {x:+.2f} to {y:+.2f}" for a, x, y in ends if abs(x) > 0.1
            )
            early = [f"{a:g}" for a, x, _ in ends if abs(x) <= 0.1]
            which = "The pi pulse turns" if count == 1 else "A pi pulse turns"
            what = f"{which} the phase gathered so far around ({turned})"
            if early:
                one = len(early) == 1
                what += (
                    f"; the {'one' if one else 'ones'} at {' and '.join(early)} ns "
                    f"{'comes' if one else 'come'} while it is within a tenth of a degree of zero"
                )
            what += ". The window without a fill is dotted for comparison."
        else:
            what = "With no fill, the phase only grows."
        alt = (
            f"D5's conditional phase gathered since its idle window opened, in degrees, against "
            f"the time into the {length:g} ns window, with {name}. Z2's readout plays for the "
            f"first {readout_ns:g} ns. {what} It ends at {printed:+.2f} degrees, as the page "
            f"prints for {name}."
        )
        save_themed(
            figure,
            f"echo_fill-choice{k:02d}",
            title=f"D5's conditional phase through its idle window: {name}",
            desc=alt,
        )


def main() -> None:
    page = page_namespace("idle_replacement.rst")
    idle_window(page)
    echo_fill(page)


if __name__ == "__main__":
    main()
