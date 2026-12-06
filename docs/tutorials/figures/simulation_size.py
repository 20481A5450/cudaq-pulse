# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Sizing a Simulation Before It Runs" tutorial.

Usage: python docs/tutorials/figures/simulation_size.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from sizes alone (no time is measured for a figure):

- ``simulation_size_qudits.svg``, the memory of a density matrix of 1 to 17
  transmons at 2 and 3 levels, and of a state vector at 3;

and, from the cat-qubit tab:

- ``simulation_size_modes.svg``, the memory of a storage mode and its
  ancilla against the storage's cut-off.
"""

import math

from _style import end_label, page_namespace, plot_axes, save_themed

_LAPTOP, _GPU = 16e9, 80e9


def _references(ax, p, left):
    for bound, text, dy, va in (
        (_LAPTOP, "16 GB, a laptop's memory", -3, "top"),
        (_GPU, "80 GB, a GPU's memory", 3, "bottom"),
    ):
        ax.axhline(bound, color=p.muted, linewidth=0.8, linestyle=":")
        end_label(ax, left, bound, text, p.muted, ha="left", dx=2, dy=dy, va=va)


def _bytes_ticks(ax, top):
    ticks = [10.0**k for k in range(0, int(math.log10(top)) + 1, 3)]
    names = {0: "1 B", 3: "1 kB", 6: "1 MB", 9: "1 GB", 12: "1 TB", 15: "1 PB", 18: "1 EB"}
    ax.set_yticks(ticks)
    ax.set_yticklabels([names[round(math.log10(t))] for t in ticks])


def simulation_size_qudits(page) -> None:
    qudits = list(range(1, 18))
    dense = {levels: [16 * (levels**k) ** 2 for k in qudits] for levels in (2, 3)}
    vector = [16 * 3**k for k in qudits]
    most = {levels: max(k for k in qudits if 16 * (levels**k) ** 2 <= _GPU) for levels in (2, 3)}
    assert most == {2: 16, 3: 10}
    dimension = page["dimension"]
    assert dimension == 3**5 and 16 * dimension**2 == dense[3][4]

    def figure(p):
        fig, ax = plot_axes(p, height_in=3.0)
        ax.plot(qudits, dense[3], color=p.drive, marker="o", markersize=3.5, linestyle="-")
        ax.plot(qudits, dense[2], color=p.q, marker="s", markersize=3.5, linestyle="--")
        ax.plot(qudits, vector, color=p.muted, marker="D", markersize=3, linestyle=":")
        end_label(
            ax,
            11,
            dense[3][10],
            "density matrix, 3 levels",
            p.drive,
            dx=-6,
            ha="right",
            va="bottom",
            dy=4,
        )
        end_label(
            ax,
            17,
            dense[2][16],
            "density matrix, 2 levels",
            p.q,
            ha="right",
            dx=-8,
            dy=6,
            va="bottom",
        )
        end_label(
            ax, 12, vector[11], "state vector, 3 levels", p.muted, ha="left", dx=4, dy=-10, va="top"
        )
        ax.plot([5], [dense[3][4]], marker="o", markersize=7, markerfacecolor="none", color=p.text)
        end_label(
            ax,
            5,
            dense[3][4],
            f"the round: {dense[3][4] / 1e6:.2f} MB",
            p.text,
            dx=-7,
            dy=6,
            ha="right",
            va="bottom",
        )
        _references(ax, p, 0.6)
        ax.set_yscale("log")
        _bytes_ticks(ax, dense[3][-1])
        ax.set_xticks(qudits)
        ax.set_xlim(0.5, 17.5)
        ax.set_xlabel("transmons simulated")
        ax.set_ylabel("bytes")
        return fig

    desc = (
        "The memory a simulation's state takes against the number of transmons simulated, 1 to "
        "17, on a log axis: a density matrix of 16 * D * D bytes at 3 levels and at 2, and a state "
        "vector of 16 * D bytes at 3, beside 16 GB and 80 GB. The density matrix of the round's 5 "
        f"qudits at 3 levels takes {dense[3][4] / 1e6:.2f} MB; 80 GB holds up to {most[3]} qudits "
        f"at 3 levels and {most[2]} at 2; the whole chip of 17 at 3 levels would take "
        f"{dense[3][-1] / 1e15:,.0f} PB, and its state vector {vector[-1] / 1e9:.2f} GB."
    )
    save_themed(
        figure, "simulation_size_qudits", title="The memory of a simulation's state", desc=desc
    )


def simulation_size_modes(page) -> None:
    levels = [10, 20, 40, 80, 160, 320, 640, 1280, 2560, 5120, 10240, 20480, 40960]
    dense = [16 * (2 * n) ** 2 for n in levels]
    vector = [16 * 2 * n for n in levels]
    most = max(n for n in range(2, 100_000) if 16 * (2 * n) ** 2 <= _GPU)
    assert most == 35_355
    assert page["dimension"] == 40 and 16 * 40**2 == dense[1]

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.8)
        ax.plot(levels, dense, color=p.drive, marker="o", markersize=3.5, linestyle="-")
        ax.plot(levels, vector, color=p.muted, marker="D", markersize=3, linestyle=":")
        end_label(
            ax,
            levels[-1],
            dense[-1],
            "density matrix",
            p.drive,
            ha="right",
            dx=-8,
            dy=4,
            va="bottom",
        )
        end_label(
            ax,
            levels[-1],
            vector[-1],
            "state vector",
            p.muted,
            ha="right",
            dx=-8,
            dy=6,
            va="bottom",
        )
        ax.plot([20], [dense[1]], marker="o", markersize=7, markerfacecolor="none", color=p.text)
        end_label(
            ax,
            20,
            dense[1],
            f"20 levels: {dense[1] / 1e3:.1f} kB",
            p.text,
            dx=-8,
            ha="right",
            va="center",
        )
        _references(ax, p, 3.2)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(3, 6e4)
        ax.set_xticks([10, 100, 1000, 10000])
        ax.set_xticklabels(["10", "100", "1,000", "10,000"])
        _bytes_ticks(ax, dense[-1] * 10)
        ax.set_xlabel("levels of the storage mode, with a two-level ancilla")
        ax.set_ylabel("bytes")
        return fig

    desc = (
        "The memory of the state of a storage mode and its two-level ancilla against the "
        f"storage's cut-off, {levels[0]} to {levels[-1]:,} levels, on log axes: a density matrix "
        "of 16 * D * D bytes and a state vector of 16 * D, beside 16 GB and 80 GB. At 20 levels "
        f"the density matrix takes {dense[1] / 1e3:.1f} kB; 80 GB holds a cut-off of up to "
        f"{most:,} levels."
    )
    save_themed(
        figure, "simulation_size_modes", title="The memory of a storage mode's state", desc=desc
    )


def main() -> None:
    simulation_size_qudits(page_namespace("simulation_size.rst"))


def cat_qubits() -> None:
    simulation_size_modes(page_namespace("simulation_size.rst", target="cat-qubits"))


if __name__ == "__main__":
    main()
    cat_qubits()
