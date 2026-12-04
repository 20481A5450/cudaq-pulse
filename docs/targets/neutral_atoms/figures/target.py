# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the neutral-atom page.

Usage: python docs/targets/neutral_atoms/figures/target.py

Needs matplotlib (the ``[viz]`` extra). It draws, each with its ``-dark``
twin, next to this file:

- ``atom_levels.svg``, the levels of one atom, the tone of each of its
  driven transitions and the decays its quantum system states;
- ``atom_blockade.svg``, the pair states of two atoms driven at once, the
  state with both in their Rydberg level moved out of reach.

With ``$PULSE_FIGURES_DIR`` set, the figures go to that folder instead
(``tests/test_neutral_atoms_page.py`` compares them with the committed
files).
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "tutorials" / "figures"))
from _style import WIDTH_IN, Palette, save_themed  # noqa: E402


def _canvas(p: Palette, height_in: float):
    fig = plt.figure(figsize=(WIDTH_IN, height_in))
    # Data units are inches, so text and lines keep their sizes.
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.axis("off")
    ax.set_xlim(0, WIDTH_IN)
    ax.set_ylim(0, height_in)
    return fig, ax


def _level(ax, p, x, y, w, name, color):
    ax.plot([x, x + w], [y, y], color=color, lw=2.2, solid_capstyle="butt")
    ax.text(x - 0.1, y, name, ha="right", va="center", fontsize=9, color=p.text)


def _arrow(ax, start, end, color, *, both=False, dashed=False, lw=1.3):
    ax.annotate(
        "",
        end,
        start,
        arrowprops=dict(
            arrowstyle="<|-|>" if both else "-|>",
            color=color,
            lw=lw,
            ls=(0, (4, 2.5)) if dashed else "solid",
            shrinkA=0,
            shrinkB=0,
        ),
    )


def _note(ax, p, x, y, text, *, ha="left", color=None):
    ax.text(x, y, text, ha=ha, va="center", fontsize=8, color=color or p.muted, linespacing=1.3)


# ── One atom ────────────────────────────────────────────────────────────────


def levels() -> None:
    def figure(p: Palette):
        fig, ax = _canvas(p, 3.0)
        y0, y1, y2 = 0.45, 0.85, 2.55
        _level(ax, p, 1.3, y0, 1.1, "level 0", p.q)
        _level(ax, p, 2.7, y1, 1.1, "level 1", p.q)
        _level(ax, p, 1.9, y2, 1.4, "level 2 (Rydberg)", p.readout)
        # The two driven transitions, each on its own carrier.
        _arrow(ax, (1.95, y0), (3.0, y1), p.drive, both=True)
        _note(ax, p, 2.55, 0.3, "line.tone: the 0-1 carrier", ha="left", color=p.drive)
        _arrow(ax, (3.3, y1), (2.95, y2), p.drive, both=True)
        _note(ax, p, 3.25, 1.75, "line.tones[(1, 2)]: the 1-2 carrier", color=p.drive)
        # The stated decays out of the Rydberg level.
        _arrow(ax, (2.15, y2), (1.55, y0), p.muted, dashed=True)
        _arrow(ax, (2.45, y2), (2.85, y1 + 0.05), p.muted, dashed=True)
        _note(ax, p, 1.8, 1.5, "(2, 0)", ha="right")
        _note(ax, p, 2.74, 1.5, "(2, 1)")
        _note(
            ax, p, 4.55, 0.65,
            "levels 0 and 1: the qubit\nno ladder: each transition\nhas a carrier of its own\n"
            "dashed: decays, by t1_us entry",
        )  # fmt: skip
        return fig

    save_themed(
        figure,
        "atom_levels",
        title="The levels of one atom and its tones",
        desc=(
            "A level diagram of one atom. Levels 0 and 1, low and close together, are the "
            "qubit; level 2, far above, is its Rydberg level. A solid two-headed arrow joins "
            "levels 0 and 1, labelled line.tone, the 0-1 carrier, and another joins levels 1 "
            "and 2, labelled line.tones[(1, 2)], the 1-2 carrier. Two dashed arrows go down "
            "from level 2 to level 0 and to level 1, labelled (2, 0) and (2, 1), the decays "
            "stated by t1_us entry. A note says there is no ladder: each transition has a "
            "carrier of its own."
        ),
        directory=HERE,
    )


# ── Two atoms ───────────────────────────────────────────────────────────────


def blockade() -> None:
    def figure(p: Palette):
        fig, ax = _canvas(p, 3.0)
        y11, ymid, y22, shifted = 0.4, 1.3, 2.2, 2.75
        _level(ax, p, 1.6, y11, 1.2, "|1, 1>", p.q)
        _level(ax, p, 1.6, ymid, 1.2, "one atom in 2", p.drive)
        ax.plot([1.6, 2.8], [y22, y22], color=p.rule, lw=1.2, ls=(0, (4, 2.5)))
        ax.text(1.5, y22, "|2, 2> without the term", ha="right", va="center", fontsize=8,
                color=p.muted)  # fmt: skip
        _level(ax, p, 1.6, shifted, 1.2, "|2, 2>", p.readout)
        _arrow(ax, (2.2, y11), (2.2, ymid), p.drive, both=True)
        _note(ax, p, 2.3, (y11 + ymid) / 2, "sqrt(2) times each atom's drive", color=p.drive)
        _arrow(ax, (2.2, ymid), (2.2, y22), p.rule, both=True, dashed=True)
        _note(ax, p, 2.3, (ymid + y22) / 2, "off resonance: not reached")
        _arrow(ax, (3.1, y22), (3.1, shifted), p.readout, both=True, lw=1.1)
        _note(
            ax, p, 3.2, (y22 + shifted) / 2,
            "the blockade: ResidualZZ((a, b), rate_hz=V, levels=(2, 2))", color=p.readout,
        )  # fmt: skip
        return fig

    save_themed(
        figure,
        "atom_blockade",
        title="The pair states of two atoms under a blockade",
        desc=(
            "Pair states of two atoms both driven on their 1-2 tones, from bottom to top: "
            "|1, 1>, then the state with one atom in level 2, joined to it by a solid arrow "
            "labelled sqrt(2) times each atom's drive. Above it a dashed line marks where "
            "|2, 2> would sit without the term, and a dashed arrow to it is labelled off "
            "resonance: not reached. The level |2, 2> is drawn higher, moved up by the "
            "blockade, ResidualZZ((a, b), rate_hz=V, levels=(2, 2))."
        ),
        directory=HERE,
    )


def main() -> None:
    levels()
    blockade()


if __name__ == "__main__":
    main()
