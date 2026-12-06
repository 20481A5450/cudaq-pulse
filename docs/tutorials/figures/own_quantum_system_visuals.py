# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Describe Your Own Quantum System" tutorial that
show what its calibrated π pulse does in time, beside the figures of
``own_quantum_system.py``.

Usage: python docs/tutorials/figures/own_quantum_system_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the pair and the kernel the page defines:

- ``excite_levels-choice01.svg`` and ``excite_levels-choice02.svg``, the
  stills of the ``choose-figure`` that follows the levels of each qudit
  through ``excite``, from ``pulse.simulate(..., t_end=...)``.

The script checks the pictures against the page: the excited population it
prints for each qudit.
"""

import re

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, save_themed, tutorial_page
from _timeline import Timeline
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator


def printed(pattern: str) -> list:
    """What the page's output blocks show, as *pattern* matches it."""
    return re.findall(pattern, tutorial_page("own_quantum_system.rst").read_text())


def excite_levels(page) -> None:
    excite, qudits = page["excite"], list(page["pair"].qudits)
    runs = {}
    for qudit in qudits:
        timeline = Timeline.of(excite.lower(qudit))
        (flip,) = (pl for pl in timeline.pulses if pl.kind == "drive")
        (probe,) = (pl for pl in timeline.pulses if pl.kind == "readout")
        assert flip.start_ns == 0 and probe.start_ns == flip.end_ns
        during = np.arange(0.0, flip.end_ns + 1e-9, 1.0)
        after = np.arange(flip.end_ns, probe.end_ns + 1e-9, 10.0)
        levels = {
            name: np.array(
                [pulse.simulate(excite, qudit, t_end=float(t)).level_populations(qudit) for t in ts]
            )
            for name, ts in (("during", during), ("after", after))
        }
        end = pulse.simulate(excite, qudit).level_populations(qudit)
        assert np.max(np.abs(levels["after"][-1] - end)) < 1e-12
        runs[qudit.index] = (flip, probe, during, after, levels)
    # The page's result: the excited population it prints for each qudit,
    # the first time it prints them (excite's).
    shown = {}
    for index, value in printed(r"qudit (\d) excited: ([\d.]+)"):
        shown.setdefault(int(index), value)
    assert sorted(shown) == sorted(runs)
    for index, (_, _, _, _, levels) in runs.items():
        landed, last = levels["during"][-1], levels["after"][:, 1]
        assert f"{last[-1]:.3f}" == shown[index]
        # What the caption says: the π pulse lands within 1% of level 1, the
        # readout's decay takes the rest, and level 2 stays below a percent.
        assert landed[1] > 0.99 and np.all(np.diff(last) < 0)
        assert levels["during"][:, 2].max() < 0.01 and landed[2] < 1e-3
    lo = min(r[4]["after"][-1, 1] for r in runs.values())
    hi = max(r[4]["after"][0, 1] for r in runs.values())

    for k, qudit in enumerate(qudits, start=1):
        flip, probe, during, after, levels = runs[qudit.index]
        (other,) = [i for i in runs if i != qudit.index]
        theirs = runs[other]

        def figure(p, during=during, after=after, levels=levels, theirs=theirs, other=other):
            fig = plt.figure(figsize=(WIDTH_IN, 2.7))
            grid = fig.add_gridspec(1, 2, width_ratios=(1, 1.25), wspace=0.32)
            ax = fig.add_subplot(grid[0])
            ax.spines["bottom"].set_color(p.rule)
            styles = ((p.q, (0, (4, 2))), (p.drive, "-"), (p.muted, (0, (1, 1.6))))
            for n, (color, ls) in enumerate(styles):
                # A log axis has no 0: a level still empty starts where it fills.
                shown = np.where(levels["during"][:, n] > 1e-6, levels["during"][:, n], np.nan)
                ax.plot(during, shown, color=color, ls=ls, lw=1.5)
            peak = int(np.argmax(levels["during"][:, 2]))
            landed = levels["during"][-1]
            end_label(ax, during[-1], landed[1], "level 1", p.drive, dx=-2, dy=7, ha="right")
            end_label(ax, during[0], 1.0, "level 0", p.q, dx=2, dy=7, ha="left")
            end_label(ax, during[-1], landed[0], f"{landed[0]:.3f}", p.q, dx=-2, dy=-7, ha="right")
            end_label(
                ax,
                during[peak],
                levels["during"][peak, 2],
                f"level 2, at most {levels['during'][peak, 2]:.4f}",
                p.muted,
                dx=10,
                dy=6,
                ha="right",
                va="bottom",
            )
            ax.set_yscale("log")
            ax.yaxis.set_major_locator(FixedLocator((0.0001, 0.001, 0.01, 0.1, 1)))
            ax.yaxis.set_minor_locator(NullLocator())
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            ax.set_xlim(0, during[-1])
            ax.set_ylim(3e-5, 2.2)
            ax.set_xlabel("time in the π pulse (ns)")
            ax.set_ylabel("population")

            bx = fig.add_subplot(grid[1])
            bx.spines["bottom"].set_color(p.rule)
            bx.plot(theirs[3], theirs[4]["after"][:, 1], color=p.muted, lw=1.1, ls=(0, (1, 1.6)))
            bx.plot(after, levels["after"][:, 1], color=p.drive, lw=1.6)
            last = levels["after"][-1, 1]
            end_label(bx, after[-1], last, f"{last:.3f}", p.drive, dx=4)
            end_label(bx, theirs[3][-1], theirs[4]["after"][-1, 1], f"qudit {other}", p.muted, dx=4)
            bx.set_xlim(after[0], after[-1])
            bx.set_ylim(lo - 0.0015, hi + 0.001)
            bx.yaxis.set_major_formatter(plt.FormatStrFormatter("%.3f"))
            bx.set_xlabel("time in the readout (ns)")
            bx.set_ylabel("level 1")
            return fig

        landed = levels["during"][-1]
        peak = int(np.argmax(levels["during"][:, 2]))
        last = levels["after"][-1, 1]
        alt = (
            f"Populations of qudit {qudit.index}'s three levels through excite. During the "
            f"{flip.end_ns - flip.start_ns:g} ns pi pulse, on a log scale, level 0 falls from 1 to "
            f"{landed[0]:.3f} and level 1 rises to {landed[1]:.4f}; level 2 peaks at "
            f"{levels['during'][peak, 2]:.4f} at {during[peak]:g} ns and ends at "
            f"{landed[2]:.4f}. Through the {probe.end_ns - probe.start_ns:g} ns readout level 1 "
            f"decays from {landed[1]:.4f} to {last:.3f}, the {last:.3f} the page prints; "
            f"dotted, qudit {other}'s, which ends at {theirs[4]['after'][-1, 1]:.3f}."
        )
        save_themed(
            figure,
            f"excite_levels-choice{k:02d}",
            title=f"The levels of qudit {qudit.index} through excite",
            desc=alt,
        )


def main() -> None:
    page = page_namespace("own_quantum_system.rst")
    excite_levels(page)


if __name__ == "__main__":
    main()
