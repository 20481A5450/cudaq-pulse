# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Simulating on a GPU" tutorial that follow the
coupled pair in time, beside the figures of ``gpu_simulation.py``.

Usage: python docs/tutorials/figures/gpu_simulation_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from ``evolve_pair`` simulated on the CPU with the page's
step, read with ``pulse.simulate(..., t_end=...)``:

- ``pair_populations.svg``, the excited populations of X1 and D2 through
  the program;
- ``pair_ripple.svg``, X1's excited population over two nanoseconds of the
  CZ slot, at every step, where the coupling makes it ripple.

Runs on any machine; nothing here needs a GPU. The script checks the
pictures against the page: the excited populations it prints, and that the
ripple turns at the rate the pair's frequencies give.
"""

import re

import matplotlib.pyplot as plt
import numpy as np
from _style import end_label, page_namespace, plot_axes, save_themed, tutorial_page
from _timeline import Timeline

# The page's step, in ns, and how often the first figure reads the state.
DT_NS = 0.02
SAMPLE_NS = 2.0
# The stretch of the CZ slot the second figure shows, in ns.
WINDOW_NS = (60.0, 62.0)


def _page_text() -> str:
    return tutorial_page("gpu_simulation.rst").read_text()


def _slot(page):
    """The CZ slot of ``evolve_pair``: the wait on both lines after the pulses."""
    names = {page["x1"].index: "X1", page["d2"].index: "D2"}
    timeline = Timeline.of(page["evolve_pair"].lower(page["x1"], page["d2"]), names=names)
    slot = timeline.waits[0]
    assert len(timeline.waits) == 2
    assert all((w.start_ns, w.end_ns) == (slot.start_ns, slot.end_ns) for w in timeline.waits)
    assert all(pl.end_ns <= slot.start_ns for pl in timeline.pulses)
    return slot


def _excited(page, t_ns: float) -> tuple[float, float]:
    pulse, x1, d2 = page["pulse"], page["x1"], page["d2"]
    result = pulse.simulate(page["evolve_pair"], x1, d2, dt_ns=DT_NS, t_end=t_ns)
    return result.level_populations(x1)[1], result.level_populations(d2)[1]


def pair_populations(page) -> None:
    x1, d2, cpu = page["x1"], page["d2"], page["cpu"]
    slot = _slot(page)
    assert f"dt_ns={DT_NS:g}" in _page_text()
    times = np.arange(0.0, slot.end_ns + 1e-9, SAMPLE_NS)
    assert times[-1] == slot.end_ns
    x, d = np.array([_excited(page, float(t)) for t in times]).T
    # The page's result: the state at the end is the CPU result it prints.
    assert abs(x[-1] - cpu.level_populations(x1)[1]) < 1e-9
    assert abs(d[-1] - cpu.level_populations(d2)[1]) < 1e-9
    shown = dict(re.findall(r"(X1|D2) excited: ([\d.]+)", _page_text()))
    assert (f"{x[-1]:.4f}", f"{d[-1]:.4f}") == (shown["X1"], shown["D2"])
    at = int(np.flatnonzero(times == slot.start_ns)[0])
    # What the caption says: the pulses leave X1 half excited and D2 nearly
    # fully, and in the slot both lose a little to decay.
    assert abs(x[at] - 0.5) < 0.01 and d[at] > 0.99
    assert x[-1] < x[at] and d[-1] < d[at]

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.6)
        ax.axvspan(slot.start_ns, slot.end_ns, color=p.muted, alpha=0.1, lw=0)
        ax.text(
            (slot.start_ns + slot.end_ns) / 2,
            1.1,
            f"CZ slot, {slot.length_ns:g} ns: nothing is driven",
            color=p.text,
            fontsize=8,
            ha="center",
            va="center",
        )
        ax.text(slot.start_ns / 2, 1.1, "pulses", color=p.drive, fontsize=8, ha="center")
        ax.plot(times, d, color=p.q, lw=1.5, ls=(0, (4, 2)))
        ax.plot(times, x, color=p.drive, lw=1.6)
        for values, color, dy in ((x, p.drive, 9), (d, p.q, -9)):
            ax.plot([times[at]], [values[at]], "o", ms=4, mfc="none", mec=color, mew=1.0)
            end_label(ax, times[at], values[at], f"{values[at]:.4f}", color, dx=4, dy=dy)
        end_label(ax, times[-1], x[-1], f"X1: {x[-1]:.4f}", p.drive, dx=4)
        end_label(ax, times[-1], d[-1], f"D2: {d[-1]:.4f}", p.q, dx=4)
        ax.set_xlim(0, times[-1])
        ax.set_ylim(0, 1.17)
        ax.set_yticks([0, 0.25, 0.5, 0.75, 1])
        ax.set_xlabel("time (ns)")
        ax.set_ylabel("excited-state population")
        return fig

    alt = (
        f"The excited-state populations of X1 and D2 through evolve_pair, simulated on the CPU "
        f"with dt_ns = {DT_NS:g} and read at t_end every {SAMPLE_NS:g} ns. During the pulses "
        f"X1 rises to {x[at]:.4f} and D2 to {d[at]:.4f}. In the CZ's {slot.length_ns:g} ns "
        f"slot nothing is driven and both fall a little, to the {x[-1]:.4f} and {d[-1]:.4f} "
        "the page prints."
    )
    save_themed(figure, "pair_populations", title="The pair's levels in time", desc=alt)


def pair_ripple(page) -> None:
    system, x1, d2 = page["system"], page["x1"], page["d2"]
    slot = _slot(page)
    low, high = system.physical_qudits[x1.index], system.physical_qudits[d2.index]
    detuning = low.frequency_hz - high.frequency_hz
    # With D2 excited, the exchange of |11> with |02> turns fastest: at the
    # detuning plus D2's anharmonicity.
    rate_ghz = (detuning + abs(high.anharmonicity_hz)) / 1e9
    times = np.round(np.arange(WINDOW_NS[0], WINDOW_NS[1] + 1e-9, DT_NS), 6)
    assert slot.start_ns < times[0] and times[-1] < slot.end_ns
    x = np.array([_excited(page, float(t))[0] for t in times])
    # The ripple is one turn at that rate, over a slow decay: a sinusoid on a
    # line explains nearly all of it, best at that rate.
    centred = times - times.mean()
    fits = []
    for f in np.arange(1.5, 3.0, 0.0005):
        basis = np.column_stack(
            [
                np.ones_like(times),
                centred,
                np.cos(2 * np.pi * f * times),
                np.sin(2 * np.pi * f * times),
            ]
        )
        c, *_ = np.linalg.lstsq(basis, x, rcond=None)
        fits.append((float(np.sum((basis @ c - x) ** 2)), float(f), c))
    residual, best, c = min(fits, key=lambda fit: fit[0])
    trend = np.polyval(np.polyfit(centred, x, 1), centred)
    assert abs(best - rate_ghz) / rate_ghz < 0.01, (best, rate_ghz)
    assert residual / float(np.sum((x - trend) ** 2)) < 0.05
    # The page gives the rate the step resolves as this one.
    assert f"turns at {rate_ghz:.2f} GHz" in " ".join(_page_text().split())
    period_ns = 1 / rate_ghz
    # The first crest of the fit at least 0.3 ns into the window.
    turns = np.arctan2(c[3], c[2]) / (2 * np.pi)
    peak = (turns + np.ceil((times[0] + 0.3) * best - turns)) / best
    span = float(x.max() - x.min())

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.5)
        ax.plot(times, x, color=p.drive, lw=1.0)
        ax.plot(times, x, "o", color=p.drive, ms=2.4, mec="none")
        top = x.max() + 0.12 * span
        ax.annotate(
            "",
            (peak + period_ns, top),
            (peak, top),
            arrowprops={
                "arrowstyle": "<->",
                "color": p.text,
                "lw": 0.9,
                "shrinkA": 0,
                "shrinkB": 0,
            },
        )
        ax.text(
            peak + period_ns / 2,
            top + 0.06 * span,
            f"one turn, {period_ns:.3f} ns: about {period_ns / DT_NS:.0f} steps",
            color=p.text,
            fontsize=8,
            ha="center",
            va="bottom",
        )
        ax.set_xlim(times[0], times[-1])
        ax.set_ylim(x.min() - 0.1 * span, x.max() + 0.4 * span)
        ax.yaxis.set_major_formatter(plt.FormatStrFormatter("%.5f"))
        ax.set_xlabel(f"time in the CZ slot (ns); a point every {DT_NS:g} ns")
        ax.set_ylabel("X1's excited population")
        return fig

    alt = (
        f"X1's excited population over {times[-1] - times[0]:g} ns inside the CZ slot, from "
        f"{times[0]:g} to {times[-1]:g} ns, read at t_end every {DT_NS:g} ns, the step the page "
        f"simulates with. It ripples by about {span * 1e6:.0f} millionths around "
        f"{x.mean():.4f}, at {rate_ghz:.2f} GHz: the pair's {detuning / 1e9:.3f} GHz detuning "
        f"plus D2's {abs(high.anharmonicity_hz) / 1e6:.0f} MHz anharmonicity, as D2 is excited. "
        f"Each turn spans about {period_ns / DT_NS:.0f} of the steps."
    )
    save_themed(figure, "pair_ripple", title="The coupling's ripple, step by step", desc=alt)


def main() -> None:
    page = page_namespace("gpu_simulation.rst")
    pair_populations(page)
    pair_ripple(page)


if __name__ == "__main__":
    main()
