# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "One QPU, Several Control Systems" tutorial that
show how each setup splits the chip and what a limit on drives does to a
round, beside the figures of ``control_systems.py``.

Usage: python docs/tutorials/figures/control_systems_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code and writes, each
with its ``-dark`` twin, next to this file:

- ``control_partition-choice01.svg`` to ``control_partition-choice05.svg``,
  the stills of the ``choose-figure`` that shows, for each setup of the
  page's ``setups``, which controller drives and which reads each qudit of
  ``transmon_surface17``, the way Z4's outcome goes to its flip, and the
  page's table row;
- ``qec_round_lanes.svg``, the drives and readouts of one round of
  ``qec_round`` under one controller and under six drive lanes, with the 17
  pulses between the round's two halves marked in each.

Each controller's qudits are its lines as the setup states them; the script
checks the way Z4's outcome takes against the compiled reset, and the round
against the lengths the page prints.
"""

import math

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, _rc, page_namespace, save_themed
from _surface17 import GROUPS, MARKERS, PLURALS, color, group, labels, lattice
from _timeline import Timeline
from matplotlib.patches import Rectangle
from matplotlib.path import Path

PAGE = "control_systems.rst"
# How far, in lattice pitches, a controller's patch reaches from its couplings:
# the qudits it drives are filled to FILL, those it reads outlined at READ.
FILL, READ = 0.27, 0.33


def wiring(control_system, count: int) -> list[tuple[list[int], list[int]]]:
    """Each controller's driven and read qudits, in the order its lines list
    them. One controller that lists no lines has every line."""
    controllers = list(control_system.controllers)
    if len(controllers) == 1 and not (controllers[0].drive_lines or controllers[0].readout_lines):
        everything = list(range(count))
        return [(everything, everything)]
    return [
        (
            [q for line in c.drive_lines for q in line.qudits],
            [q for line in c.readout_lines for q in line.qudits],
        )
        for c in controllers
    ]


def control_partition(page) -> None:
    base, kernel, rows = page["base"], page["active_reset"], page["rows"]
    names = labels(base)
    index = {name: i for i, name in names.items()}
    where = lattice(base)
    count = len(names)
    z4 = index["Z4"]
    clock = base.clock_ghz
    by_name = {r[0]: r for r in rows}
    setups = list(page["setups"].items())
    assert [name for name, _ in setups] == [r[0] for r in rows]

    found = []
    for name, (control_system, schedule) in setups:
        wired = wiring(control_system, count)
        # Every qudit is driven by one controller and read by one.
        assert sorted(q for drives, _ in wired for q in drives) == list(range(count))
        assert sorted(q for _, reads in wired for q in reads) == list(range(count))
        driver = next(k for k, (drives, _) in enumerate(wired) if z4 in drives)
        reader = next(k for k, (_, reads) in enumerate(wired) if z4 in reads)
        system = base.replace(control_system=control_system)
        compiled = pulse.compile(kernel, quantum_system=system, schedule=schedule)
        timeline = Timeline.of(compiled.lower(system.qudit("Z4")))
        (forward,) = timeline.forwards
        sender = control_system.controllers[reader]
        # The outcome's way to the flip: the reader's latency, and a hop when
        # another controller sends the flip.
        assert forward.feedback_ns == sender.feedback_latency_cycles / clock
        assert (forward.peer_ns > 0) == (driver != reader)
        if forward.peer_ns:
            assert forward.peer_ns == sender.peer_latency_cycles / clock
        end = max(pl.end_ns for pl in timeline.pulses)
        assert end == by_name[name][1]
        found.append((name, control_system, schedule, wired, driver, reader, forward))

    def listed(qudits) -> str:
        if len(qudits) == count:
            return f"all {count}"
        return " ".join(names[q] for q in qudits) if qudits else "none"

    def lines_of(wired) -> list[str]:
        said = []
        for k, (drives, reads) in enumerate(wired):
            if drives == reads:
                said.append(f"controller {k} drives and reads {listed(drives)}")
            else:
                parts = [
                    f"drives {listed(drives)}" if drives else "",
                    f"reads {listed(reads)}" if reads else "",
                ]
                said.append(f"controller {k} " + " and ".join(w for w in parts if w))
        return said

    grid = np.meshgrid(np.linspace(-1.2, 3.2, 177), np.linspace(-1.2, 3.2, 177))
    partners: dict[int, list[int]] = {}
    for coupling in base.couplings:
        partners.setdefault(coupling.qudits[0], []).append(coupling.qudits[1])
    assert all(group(names[a]) != "D" for a in partners)

    def near(qudits):
        """The distance from each point of the grid to the nearest of *qudits*,
        or of the couplings between two of them."""
        gx, gy = grid
        mine = set(qudits)
        inside = [c.qudits for c in base.couplings if set(c.qudits) <= mine]
        # A controller's qudits are joined by couplings of their own.
        assert len(mine) == 1 or {q for pair in inside for q in pair} == mine
        best = np.full(gx.shape, np.inf)
        for q in mine:
            best = np.minimum(best, np.hypot(gx - where[q][0], gy - where[q][1]))
        for pair in inside:
            (x0, y0), (x1, y1) = (where[q] for q in pair)
            dx, dy = x1 - x0, y1 - y0
            t = np.clip(((gx - x0) * dx + (gy - y0) * dy) / (dx * dx + dy * dy), 0, 1)
            best = np.minimum(best, np.hypot(gx - x0 - t * dx, gy - y0 - t * dy))
        # A stabilizer whose qudits are all the controller's is inside, as a whole.
        points = np.column_stack([gx.ravel(), gy.ravel()])
        for auxiliary, coupled in partners.items():
            if {auxiliary, *coupled} <= mine:
                cx, cy = where[auxiliary]
                corners = [where[auxiliary], *(where[d] for d in coupled)]
                if len(coupled) > 2:
                    turns = [math.atan2(where[d][1] - cy, where[d][0] - cx) for d in coupled]
                    corners = [where[d] for _, d in sorted(zip(turns, coupled, strict=True))]
                patch = Path([*corners, corners[0]], closed=True)
                best[patch.contains_points(points).reshape(gx.shape)] = 0.0
        return best

    # The outlines of two controllers' parts of the chip never meet.
    for _, _, _, wired, *_ in found:
        parts = [near(reads) for _, reads in wired if 0 < len(reads) < count]
        for a in range(len(parts)):
            for b in range(a + 1, len(parts)):
                assert not np.any((parts[a] <= READ) & (parts[b] <= READ))

    def figure(p, entry):
        name, control_system, schedule, wired, driver, reader, forward = entry
        _, reset_ns, ground, round_ns, error = by_name[name]
        with plt.rc_context(_rc(p)):
            fig = plt.figure(figsize=(WIDTH_IN, 3.1))
        ax = fig.add_axes((0.0, 0.0, 0.46, 1.0))
        ax.axis("off")
        ax.set_aspect("equal")
        ax.set_xlim(-1.25, 3.25)
        ax.set_ylim(3.25, -1.1)
        whole = all(len(d) == count or len(r) == count for d, r in wired)
        middle = [sum(xy[n] for xy in where.values()) / count for n in (0, 1)]
        for k, (drives, reads) in enumerate(wired):
            role = "" if drives and reads else " drives" if drives else " reads"
            words = f"controller {k}{role}"
            # Each set of qudits as one patch: everything near the couplings
            # between its own qudits.
            if drives:
                ax.contourf(grid[0], grid[1], near(drives), levels=[-1, FILL],
                            colors=[p.drive], alpha=p.fill_alpha * 1.2, zorder=1)  # fmt: skip
            if reads:
                ax.contour(grid[0], grid[1], near(reads), levels=[READ],
                           colors=[p.readout], linewidths=1.2, linestyles=[(0, (4, 2))],
                           zorder=1)  # fmt: skip
            mine = sorted(set(drives) | set(reads))
            xs = [where[q][0] + s for q in mine for s in (-READ, READ)]
            ys = [where[q][1] + s for q in mine for s in (-READ, READ)]
            if whole:
                # The controllers of the whole chip, one above it and one below.
                above = k == 0
                y = min(ys) - 0.06 if above else max(ys) + 0.06
                ax.text(middle[0], y, words, ha="center", va="bottom" if above else "top",
                        fontsize=8.5, color=p.text)  # fmt: skip
                continue
            qudits = mine
            dx = sum(where[q][0] for q in qudits) / len(qudits) - middle[0]
            dy = sum(where[q][1] for q in qudits) / len(qudits) - middle[1]
            cx, cy = (min(xs) + max(xs)) / 2, (min(ys) + max(ys)) / 2
            if abs(dx) > abs(dy):
                x = min(xs) - 0.06 if dx < 0 else max(xs) + 0.06
                ax.text(x, cy, words, ha="right" if dx < 0 else "left", va="center",
                        rotation=90, fontsize=8.5, color=p.text)  # fmt: skip
            else:
                y = min(ys) - 0.06 if dy < 0 else max(ys) + 0.06
                ax.text(cx, y, words, ha="center", va="bottom" if dy < 0 else "top",
                        fontsize=8.5, color=p.text)  # fmt: skip
        for coupling in base.couplings:
            (x0, y0), (x1, y1) = (where[q] for q in coupling.qudits)
            ax.plot([x0, x1], [y0, y1], color=p.rule, lw=0.8, zorder=2)
        for q, label in names.items():
            x, y = where[q]
            shade = color(p, label)
            ax.plot([x], [y], MARKERS[group(label)], ms=17 if group(label) != "Z" else 14,
                    mfc=p.surface, mec=shade, mew=1.4, zorder=3)  # fmt: skip
            ax.text(x, y, label, ha="center", va="center", fontsize=8, color=p.text, zorder=4)
        x, y = where[z4]
        ax.plot([x], [y], "o", ms=22, mfc="none", mec=p.text, mew=1.0, zorder=3)

        text = fig.add_axes((0.48, 0.0, 0.52, 1.0))
        text.axis("off")
        text.set_xlim(0, 1)
        text.set_ylim(0, 3.1)
        said = [(name, p.text, "bold")]
        said += [(line, p.text, "normal") for line in lines_of(wired)]
        latency = [c.feedback_latency_cycles for c in control_system.controllers]
        fb = max(latency) / clock
        peers = {c.peer_latency_cycles for c in control_system.controllers if c.peer_latency_cycles}
        words = f"feedback latency {fb:g} ns"
        if peers and len(wired) > 1:
            words += f"; {max(peers) / clock:g} ns to another controller"
        said.append((words, p.muted, "normal"))
        if control_system.max_concurrent_drives:
            limit = control_system.max_concurrent_drives
            said.append(
                (f'at most {limit} drives at once, schedule="{schedule}"', p.muted, "normal")
            )
        said.append(("", p.text, "normal"))
        if forward.peer_ns:
            path = (
                f"Z4 is read by controller {reader} and flipped by controller {driver}: "
                f"its flip waits {forward.feedback_ns:g} + {forward.peer_ns:g} ns"
            )
        else:
            path = (
                f"Z4 is read and flipped by controller {driver}: its flip waits "
                f"{forward.feedback_ns:g} ns"
            )
        for part in _wrap(path, 52):
            said.append((part, p.text, "normal"))
        said.append((f"reset of Z4: {reset_ns:.0f} ns, P(0) = {ground:.4f}", p.text, "normal"))
        said.append((f"one round: {round_ns:.0f} ns, idle error {error:.2%}", p.text, "normal"))
        y = 2.85
        for line, shade, weight in said:
            text.text(0.0, y, line, fontsize=8.5, color=shade, fontweight=weight, va="center")
            y -= 0.22 if line else 0.12
        return fig

    for k, entry in enumerate(found, start=1):
        name, control_system, schedule, wired, driver, reader, forward = entry
        _, reset_ns, ground, round_ns, error = by_name[name]
        if forward.peer_ns:
            path = (
                f"Z4 is read by controller {reader} and flipped by controller {driver}, so its "
                f"flip waits {forward.feedback_ns:g} ns of feedback latency and "
                f"{forward.peer_ns:g} ns between controllers"
            )
        else:
            path = (
                f"Z4 is read and flipped by controller {driver}, so its flip waits "
                f"{forward.feedback_ns:g} ns of feedback latency"
            )
        limit = control_system.max_concurrent_drives
        extra = f" It runs at most {limit} drives at once." if limit else ""
        desc = (
            f"The {count} qudits of transmon_surface17 on their lattice, with the controllers of "
            f'the setup "{name}": ' + "; ".join(lines_of(wired)) + f".{extra} {path}. The reset of "
            f"Z4 takes {reset_ns:.0f} ns and leaves P(0) = {ground:.4f}; one round takes "
            f"{round_ns:.0f} ns, with an idle error of {error:.2%} per data qubit."
        )
        save_themed(
            lambda p, entry=entry: figure(p, entry),
            f"control_partition-choice{k:02d}",
            title=f"Control system: {name}",
            desc=desc,
        )


def _wrap(text: str, width: int) -> list[str]:
    words, lines = text.split(), [""]
    for word in words:
        if lines[-1] and len(lines[-1]) + 1 + len(word) > width:
            lines.append(word)
        else:
            lines[-1] = f"{lines[-1]} {word}".strip()
    return lines


def _round(page, name):
    base = page["base"]
    control_system, schedule = page["setups"][name]
    system = base.replace(control_system=control_system)
    compiled = pulse.compile(page["qec_round"], quantum_system=system, schedule=schedule)
    count = len(labels(base))
    return Timeline.of(compiled.lower(system.qudits[:count], page["cz_ns"]))


def _at_once(pulses) -> tuple[int, float]:
    """The most drives that run at once, and when that starts."""
    edges = sorted([(pl.start_ns, 1) for pl in pulses] + [(pl.end_ns, -1) for pl in pulses])
    best, when, active = 0, 0.0, 0
    for t, step in edges:
        active += step
        if active > best:
            best, when = active, t
    return best, when


def qec_round_lanes(page) -> None:
    base, rows = page["base"], page["rows"]
    names = labels(base)
    one, six = "one controller, 100 ns feedback", "six drive lanes"
    limit = page["setups"][six][0].max_concurrent_drives
    lengths = {r[0]: r[3] for r in rows}
    timelines = {name: _round(page, name) for name in (one, six)}
    lane_label = {
        name: {ln.key: ln.label for ln in timeline.lanes} for name, timeline in timelines.items()
    }

    def qudit_of(name, pl) -> str:
        return lane_label[name][pl.lane].split()[0]

    drives = {n: [pl for pl in t.pulses if pl.kind == "drive"] for n, t in timelines.items()}
    for name, timeline in timelines.items():
        assert max(pl.end_ns for pl in timeline.pulses) == lengths[name]
    peak, when = _at_once(drives[one])
    assert _at_once(drives[six])[0] <= limit < peak

    # The pulses at the peak, and the same pulses (the same place on each
    # qudit's line) under the limit: they go out in batches.
    def ordinal(name, pl):
        mine = sorted((x for x in drives[name] if x.lane == pl.lane), key=lambda x: x.start_ns)
        return mine.index(pl)

    crowd = [pl for pl in drives[one] if pl.start_ns <= when < pl.end_ns]
    assert len(crowd) == peak == len(names)
    assert sorted(qudit_of(one, pl) for pl in crowd) == sorted(names.values())
    same = []
    for pl in crowd:
        mine = sorted((x for x in drives[six] if x.lane == pl.lane), key=lambda x: x.start_ns)
        same.append(mine[ordinal(one, pl)])
    batches = sorted({pl.start_ns for pl in same})
    sizes = [sum(1 for pl in same if pl.start_ns == t) for t in batches]
    assert sum(sizes) == peak and max(sizes) <= limit and len(batches) == math.ceil(peak / limit)
    assert len({pl.start_ns for pl in crowd}) == 1

    order = [
        label
        for g in GROUPS
        for label in sorted((n for n in names.values() if group(n) == g), key=lambda n: (len(n), n))
    ]
    pitch = 0.075
    gap = 0.06
    rows_y, y = {}, 0.0
    for k, label in enumerate(order):
        if k and group(label) != group(order[k - 1]):
            y -= gap
        y -= pitch
        rows_y[label] = y
    depth = -y + pitch * 0.5
    end = max(lengths[one], lengths[six])

    def figure(p):
        height = 2 * (depth + 0.42) + 0.5
        fig = plt.figure(figsize=(WIDTH_IN, height))
        top = height
        axes = []
        for k, name in enumerate((one, six)):
            top -= 0.36
            ax = fig.add_axes((0.17, (top - depth) / height, 0.81, depth / height))
            top -= depth + 0.06
            axes.append(ax)
            for side in ("left", "top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(p.rule)
            ax.set_yticks([])
            ax.grid(axis="y", visible=False)
            ax.grid(axis="x", color=p.grid, lw=0.8)
            ax.set_xlim(0, end * 1.01)
            ax.set_ylim(-depth, 0)
            marked = crowd if name == one else same
            if name == one:
                note = f"{peak} drives at once at the dotted line"
            else:
                batched = ", ".join(map(str, sizes))
                note = f"the same {peak} in batches of {batched} at the dotted lines"
            ax.set_title(f"{name}: {lengths[name]:g} ns; {note}", loc="left", fontsize=8.5,
                         color=p.text, pad=3)  # fmt: skip
            for pl in timelines[name].pulses:
                yy = rows_y[qudit_of(name, pl)]
                colour = p.drive if pl.kind == "drive" else p.readout
                ax.add_patch(
                    Rectangle((pl.start_ns, yy - pitch * 0.38), pl.end_ns - pl.start_ns,
                              pitch * 0.76, fc=colour if not pl.conditional else "none",
                              ec=colour if pl.conditional else "none", lw=0.8,
                              alpha=0.85 if pl.kind == "drive" else 0.7,
                              ls=(0, (2, 1)) if pl.conditional else "solid")
                )  # fmt: skip
            for g in GROUPS:
                members = [label for label in order if group(label) == g]
                mid = (rows_y[members[0]] + rows_y[members[-1]]) / 2
                ax.text(-0.015, mid, f"{PLURALS[g]}\n{members[0]}–{members[-1]}",
                        transform=ax.get_yaxis_transform(), ha="right", va="center", fontsize=8,
                        color=color(p, members[0]), linespacing=1.2)  # fmt: skip
            for t in sorted({pl.start_ns for pl in marked}):
                ax.plot([t, t], [-depth, 0], color=p.text, lw=0.8, ls=(0, (1, 1.6)), zorder=0)
            if k == 0:
                ax.tick_params(axis="x", labelbottom=False)
            else:
                ax.set_xlabel("time (ns)", loc="right", labelpad=1)
        return fig

    alt = (
        f"Two rasters of one round of qec_round on transmon_surface17, a row per qudit, data "
        f'qudits then X and Z auxiliaries, with each drive and readout as a bar. With "{one}", '
        f"the round takes {lengths[one]:g} ns, and {peak} drives run at once, one on every "
        f'qudit, from {when:g} ns. With "{six}", no more than {limit} run at once: the same '
        f"{peak} pulses go out in {len(batches)} batches of "
        + ", ".join(str(n) for n in sizes)
        + ", from "
        + ", ".join(f"{t:g}" for t in batches)
        + f" ns, and the round takes {lengths[six]:g} ns. Dashed bars are the resets that run "
        "only when an auxiliary read 1."
    )
    save_themed(
        figure,
        "qec_round_lanes",
        title="One round under one controller and six drive lanes",
        desc=alt,
    )


def main() -> None:
    page = page_namespace(PAGE)
    control_partition(page)
    qec_round_lanes(page)


if __name__ == "__main__":
    main()
