# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "From a Kernel to Your Control Electronics" tutorial.

Usage: python docs/tutorials/figures/control_electronics_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code, with the
sequencer backend of ``examples/controller_backend/sequencer_backend.py`` it
shows, and writes, each with its ``-dark`` twin, next to this file:

- ``controller_box.svg``, the page's ``box`` and the one-qubit system it
  drives: every number is a field of the controller or of the system;
- ``active_reset_schedule.svg``, the scheduled reset from its controller
  export, with where its conditional pulse would start with no control
  system;
- ``controller_refusals.svg``, the two programs the page has refused: the
  42-cycle pulse on the box's timestep, and the reset against ``slower``;
- ``reset_listing-step01.svg`` to ``reset_listing-step07.svg``, the stills
  of the ``step-figure`` that places the reset's ``listing`` on its
  channels one instruction at a time;
- ``runtime_wait-choice01.svg`` and ``runtime_wait-choice02.svg``, the
  stills of the ``choose-figure`` that places ``wait_listing`` in time for
  each outcome of the readout.

Each instruction is placed by walking its channel's list, as ``read_back``
does; the script checks that walk against ``read_back`` and against the
program's export, and each figure against what the page prints.
"""

import math
from dataclasses import dataclass

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, page_namespace, save_themed
from _timeline import Timeline, draw, layout
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle


@dataclass(frozen=True)
class Placed:
    """One instruction of a listing, where it acts on its channel, in clock cycles."""

    channel: str
    text: str
    guard: str
    op: str
    start: int
    length: int

    @property
    def end(self) -> int:
        return self.start + self.length


def walk(listing, registers: dict[str, float] | None = None) -> list[Placed]:
    """Each instruction of *listing* at the cycle its channel reaches it: every
    instruction but ``idle``, a pulse and a wait starts where the one before
    it ended. A ``wait_reg`` lasts its register's value from *registers*, in
    clock cycles, or its lowest length, as the schedule places it."""
    placed = []
    for name, instructions in listing.channels.items():
        unit = 1 if name.startswith("link:") else listing.timestep
        cursor = 0
        for text in instructions:
            assert " else: " not in text, text
            guard, body = text.split(": ", 1) if text.startswith("if ") else ("", text)
            op, *args = body.split()
            if op in ("set_freq", "recv"):
                length = 0
            elif op == "idle":
                length = int(args[0]) * unit
            elif op == "wait_reg":
                register = args[0].split("/")[0]
                low = int(args[1].removeprefix("min=")) * unit
                value = (registers or {}).get(register)
                length = low if value is None else int(value)
            else:
                length = int(body.split(" for ")[1].split()[0]) * unit
            placed.append(Placed(name, text, guard, op, cursor, length))
            cursor += length
    return placed


def _timed(placed: list[Placed]) -> list[tuple]:
    """What ``read_back`` gives, from a walk: (start, kind, channel, length)."""
    kinds = {"drive": "drive", "acquire": "readout", "wait_reg": "wait", "send": "submit"}
    found = [(i.start, kinds[i.op], i.channel, i.length) for i in placed if i.op in kinds]
    found += [(i.start, "answer", i.channel, 0) for i in placed if i.op == "recv"]
    return sorted(found, key=lambda t: t[0])


def _check_walk(page, listing, exported) -> list[Placed]:
    placed = walk(listing)
    back = page["read_back"](listing)
    mine = [(t[0], t[1], listing.lines[t[2]], t[3]) for t in _timed(placed)]
    assert sorted(mine) == sorted(
        (e["start_cycles"], e["kind"], e["line"], e["duration_cycles"]) for e in back
    ), (mine, back)
    # The listing acts where the schedule put each step.
    steps = {
        (e["start_cycles"], e["kind"], e["duration_cycles"])
        for e in exported["events"]
        if e["kind"] in ("drive", "readout", "submit", "wait")
    }
    assert {(t[0], t[1], t[3]) for t in mine if t[1] != "answer"} == steps, (mine, steps)
    return placed


def _block(ax, p, x, y, w, h, title, lines, edge=None):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.02,rounding_size=0.06",
            fc="none",
            ec=edge or p.rule,
            lw=1.1,
        )
    )
    ax.text(x + w / 2, y + h - 0.14, title, ha="center", va="center", fontsize=8.5, color=p.text)
    for k, line in enumerate(lines):
        ax.text(
            x + w / 2, y + h - 0.36 - 0.19 * k, line, ha="center", va="center", fontsize=8,
            color=p.muted,
        )  # fmt: skip


def _arrow(ax, start, end, color, lw=1.1, style="-|>", ls="solid"):
    ax.annotate(
        "",
        end,
        start,
        arrowprops=dict(
            arrowstyle=f"{style},head_length=0.5,head_width=0.25",
            color=color,
            lw=lw,
            ls=ls,
            shrinkA=0,
            shrinkB=0,
        ),
    )


def _arrow_pt(ax, p, start, end, corner: bool = False):
    """A classical arrow from *start* to *end*, its head sized in points; with
    *corner*, across first and then up."""
    ax.add_patch(
        FancyArrowPatch(
            start,
            end,
            arrowstyle="-|>,head_length=3.6,head_width=2",
            connectionstyle="angle,angleA=0,angleB=90,rad=0" if corner else "arc3",
            color=p.classical,
            lw=1.1,
            shrinkA=0,
            shrinkB=0,
            zorder=5,
        )
    )


def _ghz(value: float) -> str:
    return f"{value:g} GHz"


# ── The box and its qubit ────────────────────────────────────────────


def controller_box(page) -> None:
    box, system, control_system = page["box"], page["system"], page["control_system"]
    (qudit,) = system.physical_qudits.values()
    exported = page["scheduled"].export_to_controller()
    lines = {line["role"]: line for line in exported["lines"]}
    # The page prints these.
    assert len(control_system.controllers) == 1 and control_system.controllers[0] is box
    assert system.clock_ghz == box.clock_ghz == 1.0
    assert set(lines) == {"drive", "readout"} and {ln["qudit"] for ln in lines.values()} == {0}
    ns_per_cycle = 1 / box.clock_ghz
    step = box.cycles_per_timestep
    memory = box.waveform_memory_samples
    tones = box.max_frequencies_per_line
    feedback = box.feedback_latency_cycles
    rate = _ghz(box.sample_rate_ghz)
    clock = _ghz(box.clock_ghz)
    qubit = _ghz(qudit.frequency_hz / 1e9)

    def figure(p):
        fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.0))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.axis("off")
        ax.set_xlim(0, WIDTH_IN)
        ax.set_ylim(0, 3.0)
        ax.set_aspect("equal")
        ax.add_patch(
            FancyBboxPatch(
                (0.12, 0.12), 4.78, 2.76, boxstyle="round,pad=0.02,rounding_size=0.1",
                fc="none", ec=p.rule, lw=1.4,
            )
        )  # fmt: skip
        ax.text(0.3, 2.7, "box = pulse.Controller(...)", fontsize=8.5, color=p.text, va="center")
        _block(ax, p, 0.3, 1.62, 1.5, 0.8, "clock", [clock, f"a cycle is {ns_per_cycle:g} ns"])
        _block(
            ax, p, 0.3, 0.3, 1.5, 1.0, "sequencer",
            [f"starts every {step} cycles", f"pulses of {box.min_pulse_cycles} cycles", "or more"],
        )  # fmt: skip
        _block(ax, p, 2.0, 1.62, 1.35, 0.8, "waveform memory", [f"{memory} samples", "per line"])
        _block(
            ax, p, 3.55, 1.45, 1.2, 0.97, "converters out",
            [f"samples at {rate}", f"amplitude ≤ {box.max_amplitude:g}", f"≤ {tones} tones a line"],
        )  # fmt: skip
        _block(ax, p, 3.55, 0.3, 1.2, 0.8, "converters in", [f"samples at {rate}", "an outcome"])
        _arrow(ax, (1.05, 1.62), (1.05, 1.32), p.muted)
        _arrow(ax, (1.8, 1.15), (2.65, 1.62), p.muted)
        _arrow(ax, (3.35, 2.02), (3.55, 2.02), p.muted)
        # The outcome back to the sequencer, after the feedback latency.
        _arrow(ax, (3.55, 0.62), (1.82, 0.62), p.readout, lw=1.3)
        ax.text(
            2.68, 0.7, f"{feedback} cycles after", ha="center", va="bottom", fontsize=8,
            color=p.readout,
        )  # fmt: skip
        ax.text(
            2.68, 0.54, "the readout ends", ha="center", va="top", fontsize=8, color=p.readout
        )  # fmt: skip
        # The lines to the qubit and back.
        cx, cy, r = 6.25, 1.35, 0.3
        for role, (a, b), color, style, va in (
            ("drive", ((4.75, 1.95), (cx - r, cy + 0.12)), p.drive, "solid", "bottom"),
            ("readout", ((4.75, 0.7), (cx - r, cy - 0.12)), p.readout, (0, (4, 2)), "top"),
        ):
            ax.plot([a[0], b[0]], [a[1], b[1]], color=color, lw=1.6, ls=style)
            angle = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
            ax.text(
                (a[0] + b[0]) / 2, (a[1] + b[1]) / 2 + (0.05 if va == "bottom" else -0.05),
                f"line {lines[role]['line']}: {role}", fontsize=8, color=color, ha="center",
                va=va, rotation=angle, rotation_mode="anchor",
            )  # fmt: skip
        ax.add_patch(Circle((cx, cy), r, fc="none", ec=p.text, lw=1.4))
        ax.text(cx, cy, str(qudit.index), ha="center", va="center", color=p.text)
        ax.text(
            cx, cy - r - 0.12, f"qudit {qudit.index}, {qubit}", ha="center", va="top",
            fontsize=8, color=p.muted,
        )  # fmt: skip
        ax.text(
            cx, 2.55, f"system {system.name}", ha="center", va="center", fontsize=8.5,
            color=p.text,
        )  # fmt: skip
        ax.text(
            cx, 2.36, f"clock {_ghz(system.clock_ghz)}", ha="center", va="center", fontsize=8,
            color=p.muted,
        )  # fmt: skip
        return fig

    alt = (
        f"Diagram of the controller box and the {system.name} system it belongs to. The box "
        f"has a {clock} clock, so a cycle is {ns_per_cycle:g} ns. Its sequencer starts an "
        f"instruction every {step} cycles and sends no pulse shorter than "
        f"{box.min_pulse_cycles} cycles; its waveform memory holds {memory} samples per line; "
        f"its converters take samples at {rate}, at amplitudes up to {box.max_amplitude:g}, "
        f"with up to {tones} tone frequencies per line. Line {lines['drive']['line']}, a drive "
        f"line, runs from the converters to qudit {qudit.index} at {qubit}, and line "
        f"{lines['readout']['line']}, its readout line, comes back. An outcome reaches the "
        f"sequencer {feedback} cycles after its readout ends."
    )
    save_themed(figure, "controller_box", title="The box and the qubit it drives", desc=alt)


# ── The scheduled reset ──────────────────────────────────────────────


def _no_control_system(page):
    """The page's reset, compiled for the same qubit with no control system."""
    bare = pulse.quantum_system(name="one-qubit", qudits={0: page["qudit"]}, clock_ghz=1.0)
    return page["active_reset"].lower(
        bare.qudits[0],
        flip_duration=40 * pulse.ns,
        flip_sigma=10 * pulse.ns,
        flip_amplitude=0.5,
        readout_duration=200 * pulse.ns,
    )


def active_reset_schedule(page) -> None:
    box, scheduled = page["box"], page["scheduled"]
    timeline = Timeline.of(scheduled)
    flip, again = sorted(
        (pl for pl in timeline.pulses if pl.kind == "drive"), key=lambda pl: pl.start_ns
    )
    (probe,) = (pl for pl in timeline.pulses if pl.kind == "readout")
    (forward,) = timeline.forwards
    clock = scheduled.quantum_system.clock_ghz
    # What the page prints, and its notes: whole timesteps, and the feedback wait.
    printed = [(e.kind, e.line, e.start, e.end) for e in scheduled.schedule]
    assert [(k, s, e) for k, _, s, e in printed] == [
        ("drive", flip.start_ns, flip.end_ns),
        ("readout", probe.start_ns, probe.end_ns),
        ("drive", again.start_ns, again.end_ns),
    ]
    step_ns = box.cycles_per_timestep / clock
    assert all(t % step_ns == 0 for pl in timeline.pulses for t in (pl.start_ns, pl.end_ns))
    assert again.conditional and not flip.conditional
    assert (
        again.start_ns - probe.end_ns == box.feedback_latency_cycles / clock == forward.feedback_ns
    )
    bare = Timeline.of(_no_control_system(page))
    (bare_again,) = (pl for pl in bare.pulses if pl.kind == "drive" and pl.conditional)
    (bare_probe,) = (pl for pl in bare.pulses if pl.kind == "readout")
    assert bare_again.start_ns == bare_probe.end_ns == probe.end_ns

    words = {
        (flip.lane, round(flip.start_ns, 3)): "flip",
        (probe.lane, round(probe.start_ns, 3)): "readout",
        (again.lane, round(again.start_ns, 3)): ("flip if it read 1", "left"),
    }

    def figure(p):
        fig = draw(timeline, p, pulse_labels=words, syncs="all")
        (ax,) = fig.axes
        base, h = layout(timeline)[1][again.lane]
        width = bare_again.end_ns - bare_again.start_ns
        ax.add_patch(
            Rectangle(
                (bare_again.start_ns, base), width, h * 0.6, fc="none", ec=p.muted, lw=1.0,
                ls=(0, (1, 1.6)),
            )
        )  # fmt: skip
        ax.text(
            bare_again.start_ns + 4, base - 0.05, "with no control system", ha="left",
            va="top", fontsize=8, color=p.muted,
        )  # fmt: skip
        return fig

    alt = (
        f"Timeline of the scheduled active_reset on qudit 0's drive and readout lines, with a "
        f"lane for the outcome, in ns of the {clock:g} GHz clock. The flip runs from "
        f"{flip.start_ns:g} to {flip.end_ns:g} ns and the readout from {probe.start_ns:g} to "
        f"{probe.end_ns:g} ns. The outcome is ready {forward.feedback_ns:g} ns after the readout "
        f"ends, the box's feedback latency, and the flip that is sent only if the qubit read 1 "
        f"runs from {again.start_ns:g} to {again.end_ns:g} ns. A dotted outline at "
        f"{bare_again.start_ns:g} ns marks where that flip starts when the system has no "
        f"control system. Every time is a whole number of {box.cycles_per_timestep}-cycle "
        "timesteps."
    )
    save_themed(figure, "active_reset_schedule", title="The scheduled active reset", desc=alt)


# ── What the compiler refuses ────────────────────────────────────────


def controller_refusals(page) -> None:
    box, slower, scheduled = page["box"], page["slower"], page["scheduled"]
    step = box.cycles_per_timestep
    asked = 42
    try:
        page["active_reset"].lower(
            page["system"].qudits[0],
            flip_duration=asked * pulse.ns,
            flip_sigma=10 * pulse.ns,
            flip_amplitude=0.5,
            readout_duration=200 * pulse.ns,
        )
    except pulse.CompilationError as error:
        refusal = error
    else:
        raise AssertionError("the 42 ns pulse compiled")
    down, up = asked // step * step, math.ceil(asked / step) * step
    assert refusal.exceeded[0]["value"] == asked and refusal.exceeded[0]["bound"] == step
    assert all(f"gives {up}, or {down} rounding down" in v for v in refusal.violations)

    exported = scheduled.export_to_controller()
    drives = [e for e in exported["events"] if e["kind"] == "drive"]
    (readout,) = (e for e in exported["events"] if e["kind"] == "readout")
    length = drives[0]["duration_cycles"]
    ends = readout["end_cycles"]
    flip_at = drives[1]["start_cycles"]
    needed = ends + slower.feedback_latency_cycles
    found = list(page["controller"].check(scheduled, slower))
    # The page's three messages: the pulse length twice, the feedback latency once.
    shorter = [v for v in found if f"none shorter than {slower.min_pulse_cycles}" in v]
    assert len(found) == 3 and len(shorter) == len(drives) == 2
    assert all(f"lasts {length} cycles" in v for v in shorter)
    (late,) = (v for v in found if v not in shorter)
    assert f"at {flip_at} depends on the readout ending at {ends}" in late
    assert f"needs {slower.feedback_latency_cycles} cycles" in late
    assert f"start at {needed} or later" in late
    assert length >= box.min_pulse_cycles and flip_at - ends == box.feedback_latency_cycles

    def figure(p):
        fig = plt.figure(figsize=(WIDTH_IN, 2.15))
        left = fig.add_axes((0.2, 0.22, 0.27, 0.62))
        right = fig.add_axes((0.56, 0.22, 0.43, 0.62))
        for ax in (left, right):
            for side in ("left", "top", "right"):
                ax.spines[side].set_visible(False)
            ax.spines["bottom"].set_color(p.rule)
            ax.set_yticks([])
            ax.grid(False)
        left.set_xlim(0, 72)
        left.set_ylim(-0.6, 2.6)
        for x in range(0, 73, step):
            left.axvline(x, color=p.grid, lw=0.7, zorder=0)
        left.set_xticks(range(0, 73, 4 * step))
        left.set_xlabel(f"cycles; a line every {step}, one timestep", loc="right")
        rows = [
            (2, "the page's flip", length, "solid"),
            (1, f"flip_duration={asked}", asked, (0, (3, 1.8))),
            (0, "on slower", length, "solid"),
        ]
        for y, label, cycles, style in rows:
            left.add_patch(
                Rectangle(
                    (0, y - 0.25), cycles, 0.5, fc=p.drive if style == "solid" else "none",
                    alpha=p.fill_alpha * 2 if style == "solid" else 1, ec="none", lw=0,
                )
            )  # fmt: skip
            left.add_patch(
                Rectangle((0, y - 0.25), cycles, 0.5, fc="none", ec=p.drive, lw=1.2, ls=style)
            )
            left.text(-3, y, label, ha="right", va="center", fontsize=8.5, color=p.text)
        left.text(length + 2, 2, f"{length}: fits", va="center", fontsize=8, color=p.muted)
        left.text(
            asked + 2, 1, f"{asked}: off the grid,\n{down} or {up} fit", va="center",
            fontsize=8, color=p.muted,
        )  # fmt: skip
        left.plot(
            [0, slower.min_pulse_cycles], [-0.42, -0.42], color=p.muted, lw=1.0, ls=(0, (1, 1.6))
        )
        left.plot([slower.min_pulse_cycles] * 2, [-0.52, -0.32], color=p.muted, lw=1.0)
        left.text(
            slower.min_pulse_cycles - 1, -0.1, f"needs {slower.min_pulse_cycles}", ha="right",
            va="bottom", fontsize=8, color=p.muted,
        )  # fmt: skip
        left.set_title("pulse lengths", loc="left", fontsize=8.5, color=p.text, pad=4)

        right.set_xlim(0, needed + 80)
        right.set_ylim(-0.6, 1.6)
        right.set_xlabel("cycles", loc="right")
        right.set_title(
            "the outcome and the flip that tests it", loc="left", fontsize=8.5, color=p.text,
            pad=4,
        )  # fmt: skip
        right.axhline(1, color=p.grid, lw=0.8, zorder=0)
        right.axhline(0, color=p.grid, lw=0.8, zorder=0)
        right.text(-12, 1.15, "drive", ha="right", va="center", fontsize=8.5, color=p.text)
        right.text(-12, 0.15, "readout", ha="right", va="center", fontsize=8.5, color=p.text)
        r0, r1 = readout["start_cycles"], ends
        right.add_patch(
            Rectangle((r0, 0), r1 - r0, 0.32, fc=p.readout, alpha=p.fill_alpha * 2, lw=0)
        )
        right.add_patch(Rectangle((r0, 0), r1 - r0, 0.32, fc="none", ec=p.readout, lw=1.2))
        for e in drives:
            dashed = bool(e["conditions"])
            right.add_patch(
                Rectangle(
                    (e["start_cycles"], 1), e["duration_cycles"], 0.32, fc="none", ec=p.drive,
                    lw=1.2, ls=(0, (3, 1.8)) if dashed else "solid",
                )
            )  # fmt: skip
        right.add_patch(
            Rectangle((needed, 1), length, 0.32, fc="none", ec=p.muted, lw=1.0, ls=(0, (1, 1.6)))
        )
        for y, until, words, style in (
            (0.7, flip_at, f"box: {box.feedback_latency_cycles}", "solid"),
            (0.48, needed, f"slower: {slower.feedback_latency_cycles}", (0, (1, 1.6))),
        ):
            right.plot([ends, until], [y, y], color=p.muted, lw=1.0, ls=style)
            right.plot([until, until], [y - 0.06, y + 0.06], color=p.muted, lw=1.0)
            right.text(until + 8, y, words, va="center", fontsize=8, color=p.muted)
        right.text(
            needed + length / 2, 1.42, f"{needed} or later", ha="center", va="bottom",
            fontsize=8, color=p.muted,
        )  # fmt: skip
        right.text(
            flip_at + length / 2, 1.42, f"{flip_at}", ha="center", va="bottom", fontsize=8,
            color=p.drive,
        )  # fmt: skip
        right.set_xticks(sorted({0, ends, flip_at, needed}))
        return fig

    alt = (
        f"Two panels of the programs the compiler and the check refuse. Pulse lengths on the "
        f"box's grid of {step}-cycle timesteps: the page's flip lasts {length} cycles and fits; "
        f"a flip_duration of {asked} cycles ends between grid lines and is refused, as "
        f"{down} or {up} would fit; on slower, the {length}-cycle flip is shorter than the "
        f"{slower.min_pulse_cycles} cycles it needs. The outcome and the flip that tests it: the "
        f"readout ends at cycle {ends} and the conditional flip starts at {flip_at}, "
        f"{box.feedback_latency_cycles} cycles later, as the box needs; slower needs "
        f"{slower.feedback_latency_cycles}, so the flip would have to start at {needed} or "
        "later."
    )
    save_themed(figure, "controller_refusals", title="Two refused programs", desc=alt)


# ── The listing on its channels ──────────────────────────────────────


def _lane(ax, p, placed: list[Placed], listing, base: float, h: float, *, current=None):
    """Draw the instructions *placed* on the lane at *base*: pulses with the
    envelope of their waveform at their gain, idles as a bracket, frequency
    settings as a diamond; *current* in full and the rest a little lighter."""
    peak = {}
    for i in placed:
        if i.op in ("drive", "acquire"):
            words = dict(w.split("=") for w in i.text.split() if "=" in w)
            wave = listing.waveforms[int(i.text.split(" w")[1].split()[0])]
            peak[i.op] = max(
                peak.get(i.op, 0.0), float(np.max(np.abs(wave))) * float(words["gain"])
            )
    for i in placed:
        weight = 1.0 if i is current or current is None else 0.75
        color = p.drive if i.channel.startswith("drive") else p.readout
        if i.op in ("drive", "acquire"):
            words = dict(w.split("=") for w in i.text.split() if "=" in w)
            wave = listing.waveforms[int(i.text.split(" w")[1].split()[0])]
            mag = np.abs(wave) * float(words["gain"]) / peak[i.op] * 0.62 * h
            t = i.start + (np.arange(len(mag)) + 0.5) * i.length / len(mag)
            t = np.concatenate([[i.start], t, [i.end]])
            mag = np.concatenate([[0.0], mag, [0.0]])
            dashed = bool(i.guard)
            ax.fill_between(
                t, base, base + mag, color=color, lw=0,
                alpha=p.fill_alpha * (0.5 if dashed else 1.0) * weight,
            )  # fmt: skip
            ax.plot(
                t, base + mag, color=color, lw=1.4 if i is current else 1.1,
                ls=(0, (3, 1.8)) if dashed else "solid", alpha=weight,
            )  # fmt: skip
        elif i.op in ("idle", "wait_reg"):
            y = base + h * 0.14
            style = "solid" if i.op == "idle" else (0, (2, 1.5))
            ax.plot([i.start, i.end], [y, y], color=p.muted, lw=0.9, ls=style, alpha=weight)
            for x in (i.start, i.end):
                ax.plot([x, x], [y - h * 0.07, y + h * 0.07], color=p.muted, lw=0.9, alpha=weight)
        elif i.op == "set_freq":
            ax.plot(
                [i.start], [base], marker="D", ms=4.5, color=color, mec="none", zorder=4,
                clip_on=False, alpha=weight,
            )  # fmt: skip


def reset_listing(page) -> None:
    box, listing, scheduled = page["box"], page["listing"], page["scheduled"]
    exported = scheduled.export_to_controller()
    placed = _check_walk(page, listing, exported)
    step = listing.timestep
    assert step == box.cycles_per_timestep
    channels = list(listing.channels)
    order = sorted(placed, key=lambda i: (i.start, channels.index(i.channel)))
    (acquire,) = (i for i in placed if i.op == "acquire")
    (tested,) = (i for i in placed if i.guard)
    register = acquire.text.split(" into ")[1]
    (readout,) = (e for e in exported["events"] if e["kind"] == "readout")
    # The register names the readout's event, and the test waits out the latency.
    assert register == f"m{readout['index']}" and tested.guard == f"if {register}"
    assert tested.start - acquire.end == box.feedback_latency_cycles
    (idle,) = (i for i in placed if i.op == "idle" and i.channel == tested.channel)
    assert idle.length == acquire.length + box.feedback_latency_cycles
    # Each table entry: its length in samples, one per cycle at the converters' rate.
    shapes = {
        i.text.split()[1 if not i.guard else 3] for i in placed if i.op in ("drive", "acquire")
    }
    assert len(shapes) == len(listing.waveforms) == 2
    end = max(i.end for i in placed)
    ticks = sorted({i.start for i in placed} | {i.end for i in placed})
    head = listing.text().splitlines()
    heads = [h for h in head if not h.startswith("    ") and "(times in" not in h]

    def ts(cycles: int) -> str:
        return f"{cycles // step:g}"

    def meaning(i: Placed) -> str:
        if i.op == "set_freq":
            return f"sets {i.channel}'s oscillator to {int(i.text.split()[1]) / 1e9:g} GHz"
        if i.op == "idle":
            return f"lets {ts(i.length)} timesteps pass, to timestep {ts(i.end)}"
        wave = i.text.split(" w")[1].split()[0]
        samples = len(listing.waveforms[int(wave)])
        said = (
            f"starts waveform w{wave}, {samples} samples, and lasts {ts(i.length)} timesteps, "
            f"to timestep {ts(i.end)}"
        )
        if i.op == "acquire":
            said += f", then writes the outcome into register {register}"
        if i.guard:
            said = (
                f"{said}, but only when {register} is set: {register} was written at timestep "
                f"{ts(acquire.end)}, {tested.start - acquire.end} cycles earlier, the box's "
                "feedback latency"
            )
        return said

    def figure(p, k: int):
        current = order[k]
        done = order[: k + 1]
        fig = plt.figure(figsize=(WIDTH_IN, 3.25))
        ax = fig.add_axes((0.14, 0.53, 0.84, 0.44))
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(p.rule)
        ax.set_yticks([])
        ax.grid(axis="x", color=p.grid, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-2, end + 2)
        ax.set_ylim(-1.05, 0.2)
        ax.set_xticks(ticks, [ts(t) for t in ticks])
        ax.set_xlabel(f"timesteps of {step} cycles", loc="right", labelpad=1)
        h = 0.45
        bases = {name: -h - 0.55 * n for n, name in enumerate(channels)}
        for name, base in bases.items():
            ax.axhline(base, color=p.grid, lw=0.8, zorder=0)
            ax.text(-0.015, base + h * 0.3, name, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8.5, color=p.text)  # fmt: skip
            mine = [i for i in done if i.channel == name]
            _lane(ax, p, mine, listing, base, h, current=current)
            for i in mine:
                if i.op == "idle" and i.length:
                    ax.text((i.start + i.end) / 2, base + h * 0.24, i.text, ha="center",
                            va="bottom", fontsize=8, color=p.muted)  # fmt: skip
        if acquire in done:
            base = bases[acquire.channel]
            ax.text(acquire.end + 1, base + h * 0.3, register, ha="left", va="center",
                    fontsize=8, color=p.classical)  # fmt: skip
        if tested in done:
            lo, hi = bases[acquire.channel] + h * 0.3, bases[tested.channel] + h * 0.05
            # Clear of the register's name: a quarter of an inch on the time axis.
            x = acquire.end + 0.25 * (end + 4) / (0.84 * WIDTH_IN)
            _arrow_pt(ax, p, (x, lo), (tested.start, hi), corner=True)
            ax.text(
                (x + tested.start) / 2, lo + 0.03,
                f"if {register}: {tested.start - acquire.end} cycles later", ha="center",
                va="bottom", fontsize=8, color=p.classical,
            )  # fmt: skip
        ax.axvline(current.start, color=p.text, lw=1.0, alpha=0.55, zorder=5)

        text = fig.add_axes((0.02, 0.0, 0.96, 0.4))
        text.axis("off")
        text.set_xlim(0, 1)
        text.set_ylim(0, 1)
        text.text(0.0, 0.93, "   ".join(heads), fontsize=8, color=p.muted, va="center")
        for n, name in enumerate(channels):
            x = 0.0 + 0.5 * n
            unit = "clock cycles" if name.startswith("link:") else "timesteps"
            text.text(x, 0.76, f"{name} (times in {unit}):", fontsize=8.5, color=p.text,
                      va="center")  # fmt: skip
            for row, i in enumerate(i for i in placed if i.channel == name):
                on, seen = i is current, i in done
                text.text(
                    x, 0.6 - 0.15 * row, ("▸ " if on else "   ") + i.text, fontsize=8.5,
                    va="center", color=p.text if seen else p.muted,
                    fontweight="bold" if on else "normal",
                )  # fmt: skip
        return fig

    pulses = [i for i in placed if i.op in ("drive", "acquire")]
    whole = "; ".join(
        f"{i.channel} {i.text.split(' for ')[0]} from timestep {ts(i.start)} to {ts(i.end)}"
        for i in sorted(pulses, key=lambda i: i.start)
    )
    for k, current in enumerate(order):
        said = (
            f"The reset's listing placed on its channels drive0 and readout0, in timesteps of "
            f"{step} cycles, through instruction {k + 1} of {len(order)}. {current.channel} "
            f"reaches '{current.text}' at timestep {ts(current.start)}: it {meaning(current)}."
        )
        if k == len(order) - 1:
            said += (
                f" With every instruction placed: {whole}. In cycles these are the schedule's "
                + ", ".join(f"{i.start} to {i.end}" for i in sorted(pulses, key=lambda i: i.start))
                + "."
            )
        save_themed(
            lambda p, k=k: figure(p, k),
            f"reset_listing-step{k + 1:02d}",
            title=f"The reset's listing on its channels, instruction {k + 1} of {len(order)}",
            desc=said,
        )


# ── A wait of run-time length ────────────────────────────────────────


def runtime_wait(page) -> None:
    box, waiting, listing = page["box"], page["waiting"], page["wait_listing"]
    pick, evaluate = page["pick_wait"], page["evaluate_expression"]
    exported = waiting.export_to_controller()
    placed = _check_walk(page, listing, exported)
    (wait,) = (e for e in exported["events"] if e["kind"] == "wait")
    (answer,) = (e for e in exported["events"] if e["kind"] == "answer")
    (readout,) = (e for e in exported["events"] if e["kind"] == "readout")
    (after,) = (e for e in exported["events"] if e["kind"] == "drive")
    opened = {s.index: s for s in waiting.segments()}[after["segment"]]
    assert opened.opened_by == "wait" and opened.start_cycles == wait["end_cycles"]
    register = f"r{answer['index']}"
    (wait_reg,) = (i for i in placed if i.op == "wait_reg")
    (send,) = (i for i in placed if i.op == "send")
    (recv,) = (i for i in placed if i.op == "recv")
    assert wait_reg.text.startswith(f"wait_reg {register}/{listing.timestep} ")
    assert send.start == readout["end_cycles"] + box.feedback_latency_cycles
    assert recv.start == answer["start_cycles"] == wait_reg.start
    low, high = wait["min_cycles"], wait["max_cycles"]
    clock = exported["clock_ghz"]
    runs = []
    for bit in (0, 1):
        value = float(pick.implementation([bit]))
        cycles = evaluate(wait["length"], {}, {answer["index"]: [value]})
        # The register holds the answer in ns; on this clock, that is its cycles.
        assert cycles == value * clock and low <= cycles <= high
        moved = walk(listing, {register: cycles})
        (drive,) = (i for i in moved if i.op == "drive")
        shift = drive.start - opened.start_cycles
        assert drive.start == wait_reg.start + cycles
        assert opened.min_shift_cycles <= shift <= opened.max_shift_cycles
        runs.append((bit, value, cycles, moved, drive, shift))
    # The schedule's answer is the lowest; the other is the most the segment may shift.
    assert runs[0][5] == 0 and runs[0][4].start == after["start_cycles"]
    assert runs[1][5] == opened.max_shift_cycles
    channels = list(listing.channels)
    assert [c.split(":")[0].rstrip("0123456789") for c in channels] == ["drive", "readout", "link"]
    end = max(r[4].end for r in runs) + 40
    ready = readout["end_cycles"]

    def figure(p, run):
        bit, value, cycles, moved, drive, shift = run
        fig = plt.figure(figsize=(WIDTH_IN, 2.5))
        ax = fig.add_axes((0.15, 0.17, 0.83, 0.8))
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(p.rule)
        ax.set_yticks([])
        ax.grid(axis="x", color=p.grid, lw=0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlim(-10, end)
        h = 0.5
        bases = {name: -h - 0.62 * n for n, name in enumerate(channels)}
        ax.set_ylim(min(bases.values()) - 0.2, 0.42)
        ticks = sorted({0, readout["end_cycles"], send.start, recv.start, drive.start, drive.end})
        ax.set_xticks(ticks)
        ax.set_xlabel(f"clock cycles, {1 / clock:g} ns each", loc="right", labelpad=1)
        # The stretch the wait may end in, from its bounds.
        wb = bases[wait_reg.channel]
        ax.add_patch(
            Rectangle((recv.start + low, wb), high - low, h, color=p.muted, alpha=0.1, lw=0)
        )
        ax.text(
            recv.start + (low + high) / 2, wb + h + 0.07,
            f"{wait_reg.text.split()[0]} {register}/{listing.timestep}: {cycles} of {low} to "
            f"{high} cycles", ha="center", va="center", fontsize=8, color=p.muted,
        )  # fmt: skip
        words = f"segment {opened.index} starts: {opened.start_cycles} + {shift}"
        width = len(words) * 8 * 0.56 / 72 * (end + 10) / (0.83 * WIDTH_IN)
        right = drive.start + 6 + width < end
        ax.text(
            drive.start + (6 if right else -6), wb + h + 0.25, words,
            ha="left" if right else "right", va="center", fontsize=8, color=p.text,
        )  # fmt: skip
        for name, base in bases.items():
            ax.axhline(base, color=p.grid, lw=0.8, zorder=0)
            color = p.classical if name.startswith("link:") else p.text
            ax.text(-0.015, base + h * 0.3, name, transform=ax.get_yaxis_transform(),
                    ha="right", va="center", fontsize=8.5, color=color)  # fmt: skip
            mine = [i for i in moved if i.channel == name]
            if name.startswith("link:"):
                for i in mine:
                    if i.op == "idle":
                        _lane(ax, p, [i], listing, base, h)
                # The outcome passes the feedback latency before the link sends it.
                ax.add_patch(
                    Rectangle((ready, base + h * 0.22), send.start - ready, h * 0.42,
                              color=p.classical, alpha=0.45, lw=0)
                )  # fmt: skip
                ax.text((ready + send.start) / 2, base + h * 0.43,
                        f"feedback {box.feedback_latency_cycles}", ha="center", va="center",
                        fontsize=8, color=p.surface)  # fmt: skip
                ax.add_patch(
                    Rectangle((send.start, base + h * 0.1), max(send.length, 6), h * 0.6,
                              color=p.classical, lw=0)
                )  # fmt: skip
                ax.text(send.start, base - 0.04, send.text, ha="center", va="top", fontsize=8,
                        color=p.classical)  # fmt: skip
                ax.plot([recv.start] * 2, [base + h * 0.05, base + h * 0.7], color=p.classical,
                        lw=1.3)  # fmt: skip
                ax.text(recv.start + 6, base + h * 0.33, f"recv {register} = {value:g}",
                        ha="left", va="center", fontsize=8, color=p.classical)  # fmt: skip
                (first,) = (i for i in mine if i.op == "idle" and i.end == send.start)
                ax.text((first.start + ready) / 2, base + h * 0.24, first.text,
                        ha="center", va="bottom", fontsize=8, color=p.muted)  # fmt: skip
            else:
                _lane(ax, p, mine, listing, base, h)
            for i in mine:
                if i.op == "idle" and i.length > 150 and not name.startswith("link:"):
                    ax.text((i.start + i.end) / 2, base + h * 0.24, i.text, ha="center",
                            va="bottom", fontsize=8, color=p.muted)  # fmt: skip
        rb, lb = bases[channels[1]], bases[channels[2]]
        _arrow_pt(ax, p, (ready, rb), (ready, lb + h * 0.64))
        _arrow_pt(ax, p, (recv.start, lb + h * 0.7), (recv.start, wb + h * 0.02))
        ax.text(ready + 6, rb - 0.06, "m0", ha="left", va="top", fontsize=8, color=p.classical)
        ax.plot(
            [drive.start] * 2, [min(bases.values()), wb + h + 0.18], color=p.text, lw=0.9,
            ls=(0, (1, 2)), alpha=0.7, zorder=1,
        )  # fmt: skip
        return fig

    for k, run in enumerate(runs, start=1):
        bit, value, cycles, moved, drive, shift = run
        most = ", the most it may shift" if shift == opened.max_shift_cycles else ""
        said = (
            f"Timeline of wait_listing in clock cycles when the readout's outcome m0 is {bit}. "
            f"readout0 acquires w0 from 0 to {readout['end_cycles']} into m0. The link idles "
            f"until cycle {send.start}, {box.feedback_latency_cycles} cycles after the readout, "
            f"sends {send.text.split(' for ')[0].removeprefix('send ')} for {send.length} cycles "
            "and takes the answer "
            f"into {register} at cycle {recv.start}: {register} = {value:g}. drive0 idles to "
            f"cycle {wait_reg.start}, then waits {register}/{listing.timestep}, "
            f"{cycles / listing.timestep:g} timesteps or {cycles} cycles, within its bounds of "
            f"{low} to {high}; the drive after it starts at cycle {drive.start}, where segment "
            f"{opened.index} starts: {opened.start_cycles} in the schedule and {shift} cycles "
            f"later in this run{most}."
        )
        save_themed(
            lambda p, run=run: figure(p, run),
            f"runtime_wait-choice{k:02d}",
            title=f"The run-time wait when m0 = {bit}: {register} = {value:g}",
            desc=said,
        )


def main() -> None:
    page = page_namespace("control_electronics.rst")
    controller_box(page)
    active_reset_schedule(page)
    controller_refusals(page)
    reset_listing(page)
    runtime_wait(page)


if __name__ == "__main__":
    main()
