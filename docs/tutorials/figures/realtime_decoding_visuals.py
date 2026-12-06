# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Real-Time Decoding with a Deadline" tutorial that
show the chain and what the extraction does to its ancillas, beside the
schedules and sweeps of ``realtime_decoding.py``.

Usage: python docs/tutorials/figures/realtime_decoding_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the chain and the kernels the page defines:

- ``chain_frequencies.svg``, the five transmons of ``CHAIN`` at their
  frequencies, with their couplings;
- ``syndrome_turns-choice01.svg`` to ``syndrome_turns-choice04.svg``, the
  stills of the ``choose-figure`` that follows both ancillas' Bloch vectors
  through ``extract``, with no flip and with a flip of each data qubit;
- ``syndrome_shares.svg``, the share of each syndrome the readouts give for
  each flip, from the page's simulated rounds.

The Bloch vectors are read from ``simulate(..., t_end=...)`` of the round the
page compiles, at each time through the extraction. Each cross-resonance
pulse is driven at its ancilla's tone, so the ancilla's own reference is the
tone's and the vectors are shown as the simulator reports them. The script
checks the picture against the page: where each ancilla ends gives the
syndrome the page prints for that flip.
"""

import math

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, page_namespace, save_themed, tutorial_page
from matplotlib.patches import FancyArrowPatch

# The page's second declaration of decode; the figures need the page only up to it.
_FAST = "max_latency_ns=500"
STEP_NS = 10.0


def bloch(rho) -> np.ndarray:
    """The Bloch vector of levels 0 and 1 of the one-qudit state *rho*."""
    r = np.asarray(rho)[:2, :2]
    return np.array([2 * r[0, 1].real, -2 * r[0, 1].imag, (r[0, 0] - r[1, 1]).real])


def reduced(result, index: int) -> np.ndarray:
    """The state of quantum system qudit *index* alone, of a simulated *result*."""
    dims, qudits = result.dims, list(result.qudits)
    n = len(dims)
    rho = np.asarray(result.density_matrix).reshape(tuple(dims[::-1]) * 2)
    axis = n - 1 - qudits.index(index)
    rows = [chr(97 + k) for k in range(n)]
    cols = [rows[k] if k != axis else chr(97 + n + k) for k in range(n)]
    return np.einsum(f"{''.join(rows)}{''.join(cols)}->{rows[axis]}{cols[axis]}", rho)


def fixed(value: float, digits: int) -> str:
    """*value* to *digits* decimals, when no redraw can round it the other way."""
    scaled = abs(value) * 10**digits
    assert abs(scaled - math.floor(scaled) - 0.5) > 1e-3, (value, digits)
    return f"{value:.{digits}f}"


def _names(page) -> dict[int, str]:
    names = {q.index: f"data {i}" for i, q in enumerate(page["data"])}
    return names | {q.index: f"ancilla {i}" for i, q in enumerate(page["ancillas"])}


def chain_frequencies(page) -> None:
    chain, qudits, couplings = page["CHAIN"], page["qudits"], page["couplings"]
    names = _names(page)
    ghz = [qudits[i].frequency_hz / 1e9 for i in chain]
    spacing = {round((b - a) * 1e3, 6) for a, b in zip(ghz, ghz[1:], strict=False)}
    strengths = {c.strength_hz for c in couplings}
    # What the caption says: neighbours are one spacing apart and coupled at
    # one strength, and each ancilla sits between a data qubit below it in
    # frequency and one above.
    assert len(spacing) == 1 and len(strengths) == 1
    assert [tuple(c.qudits) for c in couplings] == list(zip(chain, chain[1:], strict=False))
    ancillas = [q.index for q in page["ancillas"]]
    for index in ancillas:
        k = chain.index(index)
        below, above = chain[k - 1], chain[k + 1]
        assert names[below].startswith("data") and names[above].startswith("data")
        assert qudits[below].frequency_hz < qudits[index].frequency_hz
        assert qudits[above].frequency_hz > qudits[index].frequency_hz
    (mhz,) = spacing
    (coupling,) = strengths

    def figure(p):
        fig = plt.figure(figsize=(WIDTH_IN, 2.5))
        ax = fig.add_axes((0.11, 0.17, 0.86, 0.78))
        ax.spines[["top", "right"]].set_visible(False)
        ax.spines["bottom"].set_color(p.rule)
        ax.spines["left"].set_visible(False)
        ax.grid(axis="y", color=p.grid, lw=0.8)
        xs = np.arange(len(chain))
        ax.plot(xs, ghz, color=p.rule, lw=1.0, zorder=1)
        for x, index, f in zip(xs, chain, ghz, strict=True):
            data = names[index].startswith("data")
            ax.plot(
                [x],
                [f],
                "o" if data else "s",
                ms=11 if data else 9,
                color=p.surface,
                mec=p.drive if data else p.readout,
                mew=1.6,
                zorder=3,
            )
            ax.text(
                x,
                f + 0.016,
                f"{names[index]}\nqudit {index}",
                ha="center",
                va="bottom",
                fontsize=8,
                color=p.text,
                linespacing=1.15,
            )
        for (a, b), _ in zip(zip(xs, xs[1:], strict=False), couplings, strict=True):
            fa, fb = ghz[a], ghz[b]
            ax.text(
                (a + b) / 2 + 0.06,
                (fa + fb) / 2 - 0.008,
                f"{coupling / 1e6:g} MHz",
                ha="left",
                va="top",
                fontsize=8,
                color=p.muted,
            )
        ax.set_xticks(xs, [f"position {x}" for x in xs])
        ax.set_xlim(-0.45, len(chain) - 0.45)
        ax.set_ylim(ghz[0] - 0.02, ghz[-1] + 0.06)
        ax.set_yticks(ghz, [f"{f:.2f}" for f in ghz])
        ax.set_ylabel("frequency (GHz)")
        return fig

    listed = ", ".join(
        f"{names[i]} (qudit {i}) at {f:.2f} GHz" for i, f in zip(chain, ghz, strict=True)
    )
    alt = (
        f"The five transmons of the chain, in order along it and by frequency: {listed}. "
        f"Neighbours are {mhz:g} MHz apart and each pair is coupled at {coupling / 1e6:g} MHz. "
        "Each ancilla sits between a data qubit below it in frequency and one above it."
    )
    save_themed(figure, "chain_frequencies", title="The five transmons by frequency", desc=alt)


def _crosses(page, program) -> list[tuple[int, int, float, float]]:
    """The extraction's cross-resonance pulses: (data qudit, ancilla qudit,
    start, end in ns), read from the export: a data qubit's drive line driven
    at the frequency of an ancilla's own drive line."""
    system = page["system"]
    export = program.export_to_controller(system.clock_ghz)
    ghz = export["clock_ghz"]
    tones = {
        round(line["native_frequency_hz"], 3): line["qudit"]
        for line in export["lines"]
        if line["role"] == "drive"
    }
    ancillas = {q.index for q in page["ancillas"]}
    found = []
    for event in export["events"]:
        if event["kind"] != "drive" or event["qudit"] in ancillas:
            continue
        target = tones.get(round(event["frequency_hz"], 3))
        if target in ancillas:
            found.append(
                (event["qudit"], target, event["start_cycles"] / ghz, event["end_cycles"] / ghz)
            )
    return sorted(found, key=lambda c: (c[2], c[1]))


def _flip_name(page, error: int) -> str:
    return "no flip" if error == page["NO_ERROR"] else f"data {error} flipped"


def _side(ax, p, label: str) -> None:
    """A disc seen along x: y to the right, level 0 at the top."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.75, 1.75)
    ax.set_ylim(-1.42, 1.38)
    ring = np.linspace(0, 2 * np.pi, 121)
    ax.plot(np.cos(ring), np.sin(ring), color=p.rule, lw=0.9)
    ax.plot([-1, 1], [0, 0], color=p.grid, lw=0.8)
    ax.plot([0, 0], [-1, 1], color=p.grid, lw=0.8)
    ax.text(0, 1.06, "0", color=p.muted, fontsize=8.5, ha="center", va="bottom")
    ax.text(0, -1.06, "1", color=p.muted, fontsize=8.5, ha="center", va="top")
    ax.text(1.05, 0.04, "+y", color=p.muted, fontsize=8, ha="left", va="bottom")
    ax.text(-1.05, 0.04, "−y", color=p.muted, fontsize=8, ha="right", va="bottom")
    ax.text(-1.75, 1.38, label, color=p.text, fontsize=9, va="top")


def _trail(ax, p, points: np.ndarray, color, ls, text: str, below: bool) -> None:
    """The path of *points* seen along x, an arrowhead halfway along it, and
    *text* outside the circle there; *below* puts it under a label already
    at that place."""
    ys, zs = points[:, 1], points[:, 2]
    ax.plot(ys, zs, color=color, lw=1.6, ls=ls, solid_capstyle="round")
    mid = len(ys) // 2
    ax.add_patch(
        FancyArrowPatch(
            (ys[mid - 1], zs[mid - 1]),
            (ys[mid + 1], zs[mid + 1]),
            arrowstyle="-|>,head_length=4,head_width=2.4",
            color=color,
            lw=0,
            shrinkA=0,
            shrinkB=0,
        )
    )
    y, z = ys[mid], zs[mid]
    r = math.hypot(y, z) or 1.0
    ax.annotate(
        text,
        (1.1 * y / r, 1.1 * z / r),
        xytext=(0, -6 if below else 2),
        textcoords="offset points",
        color=color,
        fontsize=8,
        ha="left" if y > 0 else "right",
        va="top" if below else "bottom",
    )


def _overlap(a: np.ndarray, b: np.ndarray) -> bool:
    """Whether the paths *a* and *b* are halfway along within 30 degrees of each other."""
    u, v = a[len(a) // 2, 1:], b[len(b) // 2, 1:]
    return float(u @ v) > math.cos(math.radians(30)) * np.linalg.norm(u) * np.linalg.norm(v)


def syndrome_turns(page) -> None:
    compiled, data, ancillas = page["compiled"], page["data"], page["ancillas"]
    errors, results, read = page["ERRORS"], page["results"], page["syndrome_read"]
    names = _names(page)
    text = tutorial_page("realtime_decoding.rst").read_text()
    runs = {}
    for error in errors:
        program = compiled.lower(data, ancillas, error, deadline_ns=1_000)
        crosses = _crosses(page, program)
        steps = sorted({c[2] for c in crosses})
        assert len(crosses) == 4 and len(steps) == 2
        start, middle = steps
        end = max(c[3] for c in crosses)
        assert all(c[3] == middle for c in crosses if c[2] == start)
        # What the page says: step 0 has data 0 turn ancilla 0 and data 1
        # ancilla 1; step 1 has data 1 turn ancilla 0 and data 2 ancilla 1.
        pairs = [[(names[d], names[a]) for d, a, s, _ in crosses if s == t] for t in steps]
        assert pairs == [
            [("data 0", "ancilla 0"), ("data 1", "ancilla 1")],
            [("data 1", "ancilla 0"), ("data 2", "ancilla 1")],
        ], pairs
        times = sorted(set(np.arange(start, end + 1e-9, STEP_NS)) | {middle, end})
        trace = {a.index: [] for a in ancillas}
        for t in times:
            result = pulse.simulate(program, levels=2, dt_ns=1.0, t_end=float(t))
            for a in ancillas:
                trace[a.index].append(bloch(reduced(result, a.index)))
        trace = {k: np.array(v) for k, v in trace.items()}
        at = times.index(middle)
        (syndrome, share) = read(results[error])
        runs[error] = (crosses, np.array(times), at, trace, syndrome, share)

        for k, a in enumerate(ancillas):
            path = trace[a.index]
            turned_by = [d for d, anc, _, _ in crosses if anc == a.index]
            flipped = [d == error for d in turned_by]
            # The picture: the ancilla turns in the y-z plane, a quarter turn
            # per step, toward -y from a neighbour in 0 and toward +y from one
            # in 1; equal neighbours bring it back to 0, unequal take it to 1.
            assert np.max(np.abs(path[:, 0])) < 0.08, (error, k)
            assert abs(path[at, 2]) < 0.1 and abs(path[at, 1]) > 0.95, (error, k, path[at])
            assert (path[at, 1] > 0) == flipped[0], (error, k)
            ends_in_one = path[-1, 2] < 0
            assert abs(path[-1, 2]) > 0.9
            assert ends_in_one == (flipped[0] != flipped[1]), (error, k)
            # The page's result: the level it ends in is the syndrome bit read.
            assert int(ends_in_one) == syndrome[k], (error, k, syndrome)
        # The page prints this syndrome and share for the flip, in its own format.
        flipped = "none" if error == page["NO_ERROR"] else f"data {error}"
        row = f"{flipped:7}  ({syndrome[0]}, {syndrome[1]})    {share:.3f}"
        assert row in text, row
        # And the page's lookup flips the qubit that was flipped.
        fix = page["lookup"](list(syndrome))
        assert [i for i in range(3) if fix[i]] == ([] if error < 0 else [error])

    for k, error in enumerate(errors, start=1):
        crosses, times, at, trace, syndrome, share = runs[error]
        name = _flip_name(page, error)

        def figure(p, crosses=crosses, at=at, trace=trace, syndrome=syndrome, share=share):
            fig = plt.figure(figsize=(WIDTH_IN, 3.0))
            grid = fig.add_gridspec(1, 2, wspace=0.05, left=0, right=1, bottom=0.08, top=1)
            for j, a in enumerate(ancillas):
                ax = fig.add_subplot(grid[0, j])
                _side(ax, p, names[a.index])
                path = trace[a.index]
                first, second = [names[d] for d, anc, _, _ in crosses if anc == a.index]
                stacked = _overlap(path[: at + 1], path[at:])
                _trail(ax, p, path[: at + 1], p.drive, "-", f"step 0: {first}", below=False)
                _trail(ax, p, path[at:], p.q, (0, (4, 2)), f"step 1: {second}", below=stacked)
                ax.plot([path[0, 1]], [path[0, 2]], "o", color=p.text, ms=3.5, mec="none")
                ax.annotate(
                    "",
                    (path[-1, 1], path[-1, 2]),
                    (0, 0),
                    arrowprops={
                        "arrowstyle": "-|>",
                        "color": p.text,
                        "lw": 1.3,
                        "mutation_scale": 9,
                    },
                )
                level = (1 - path[-1, 2]) / 2
                ax.text(
                    0,
                    -1.36,
                    f"ends in 1 with probability {fixed(level, 2)}",
                    color=p.text,
                    fontsize=8,
                    ha="center",
                    va="top",
                )
            fig.text(
                0.5,
                0.0,
                f"readouts: syndrome ({syndrome[0]}, {syndrome[1]}) on {share:.3f} of shots",
                color=p.readout,
                fontsize=8.5,
                ha="center",
                va="top",
            )
            return fig

        ends = []
        for a in ancillas:
            path = trace[a.index]
            first, second = [names[d] for d, anc, _, _ in crosses if anc == a.index]
            side = "plus y" if path[at, 1] > 0 else "minus y"
            again = "back to level 0" if path[-1, 2] > 0 else "on to level 1"
            ends.append(
                f"{names[a.index].capitalize()}: {first} turns it a quarter turn to {side}, "
                f"then {second} "
                f"turns it {again}, and it ends in level 1 with probability "
                f"{fixed((1 - path[-1, 2]) / 2, 2)}"
            )
        what = "With no data qubit flipped" if error < 0 else f"With data {error} flipped"
        alt = (
            f"{what}, the Bloch vectors of both ancillas through the "
            f"{times[-1] - times[0]:g} ns extraction, seen along x, with level 0 at the top. "
            + ". ".join(ends)
            + f". The readouts then give syndrome ({syndrome[0]}, {syndrome[1]}) on "
            f"{share:.3f} of shots, as the page prints."
        )
        save_themed(
            figure,
            f"syndrome_turns-choice{k:02d}",
            title=f"The ancillas through the extraction: {name}",
            desc=alt,
        )


def syndrome_shares(page) -> None:
    errors, results = page["ERRORS"], page["results"]
    syndromes = [(0, 0), (1, 0), (1, 1), (0, 1)]
    shares = {}
    for error in errors:
        row = dict.fromkeys(syndromes, 0.0)
        for branch in results[error].branches:
            row[tuple(branch.levels)] += branch.probability
        shares[error] = row
    likeliest = {}
    for error in errors:
        (syndrome, share) = page["syndrome_read"](results[error])
        assert abs(shares[error][syndrome] - share) < 1e-12
        # What the caption says: each flip reads the table's syndrome on most shots.
        fix = page["lookup"](list(syndrome))
        assert [i for i in range(3) if fix[i]] == ([] if error < 0 else [error])
        likeliest[error] = syndrome

    def label(x: float) -> str:
        return "<0.001" if x < 0.0005 else fixed(x, 3)

    def figure(p):
        fig = plt.figure(figsize=(WIDTH_IN, 2.5))
        ax = fig.add_axes((0.2, 0.04, 0.78, 0.78))
        ax.axis("off")
        ax.set_xlim(-0.6, len(syndromes) - 0.4)
        ax.set_ylim(-len(errors) + 0.45, 0.62)
        for c, s in enumerate(syndromes):
            ax.text(
                c,
                0.55,
                f"({s[0]}, {s[1]})",
                ha="center",
                va="bottom",
                fontsize=8.5,
                color=p.readout,
            )
        ax.text(
            len(syndromes) / 2 - 0.5,
            0.95,
            "syndrome read",
            ha="center",
            va="bottom",
            fontsize=8.5,
            color=p.muted,
            transform=ax.transData,
        )
        for r, error in enumerate(errors):
            y = -r
            ax.text(
                -0.62,
                y,
                _flip_name(page, error),
                ha="right",
                va="center",
                fontsize=8.5,
                color=p.text,
            )
            ax.plot([-0.5, len(syndromes) - 0.5], [y - 0.5, y - 0.5], color=p.grid, lw=0.8)
            for c, s in enumerate(syndromes):
                x = shares[error][s]
                table = s == likeliest[error]
                size = 4 + 20 * math.sqrt(x)
                ax.plot(
                    [c - 0.2],
                    [y],
                    "o",
                    ms=size,
                    color=p.readout if table else p.surface,
                    mec=p.readout if table else p.muted,
                    mew=1.0,
                    alpha=0.9 if table else 1.0,
                )
                ax.text(
                    c + 0.02,
                    y,
                    label(x),
                    ha="left",
                    va="center",
                    fontsize=8,
                    color=p.text if table else p.muted,
                    fontweight="bold" if table else "normal",
                )
        return fig

    parts = []
    for error in errors:
        row = shares[error]
        main = likeliest[error]
        others = sorted((s for s in syndromes if s != main), key=lambda s: -row[s])
        nxt = others[0]
        parts.append(
            f"{_flip_name(page, error)}, ({main[0]}, {main[1]}) on {fixed(row[main], 3)} and "
            f"next ({nxt[0]}, {nxt[1]}) on {fixed(row[nxt], 3)}"
        )
    alt = (
        "A grid of the share of shots that read each syndrome, a row per flip and a column per "
        "syndrome, from the page's simulated rounds with the 1 microsecond deadline. Each row's "
        "largest share is the syndrome of the page's table: "
        + "; ".join(parts)
        + ". The rest of each row is the extraction's own error."
    )
    save_themed(figure, "syndrome_shares", title="Which syndrome each flip reads", desc=alt)


def main() -> None:
    page = page_namespace("realtime_decoding.rst", stop_before=_FAST)
    chain_frequencies(page)
    syndrome_turns(page)
    syndrome_shares(page)


if __name__ == "__main__":
    main()
