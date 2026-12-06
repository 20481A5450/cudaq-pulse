# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "T-State Injection" tutorial that show the state
against the tone, the CNOT as it turns the target, and the injection, beside
the figures of ``t_state_injection.py``.

Usage: python docs/tutorials/figures/t_state_injection_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file, from the kernels the page defines:

- ``t_reference.svg``, the Bloch vectors of ``with_t`` and ``without_t``, in
  D5's own reference and against the drive's tone;
- ``cnot_turns-step01.svg`` to ``cnot_turns-step06.svg``, the stills of the
  ``step-figure`` that follows the target's Bloch vector through
  ``cnot_check`` to the first qubit, with the control in 0 and in 1;
- ``injection_timeline.svg``, the schedule of ``injected_t`` with at most two
  attempts;
- ``injection_settings.svg``, the share in the code space, the parity along
  T and the fidelity of the injected state, with the ideal readout and the
  readout model.

The simulator reports a state in the qudit's own reference. A pulse acts
relative to the phase of its tone, so ``t_reference`` turns each vector by
the phase the kernel left its tone at, as the example's ``tone_bloch`` does;
the script checks that the turned vector is the one the page's tomography
measures. The CNOT's pulses are driven at the target's tone, which stays at the
target's frequency, so its stills show the target in its own reference.
"""

import math

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import WIDTH_IN, end_label, page_namespace, plot_axes, save_themed, tutorial_page
from _timeline import Timeline, draw, layout
from matplotlib.patches import Rectangle

STEP_NS = 5.0


def bloch(rho) -> np.ndarray:
    """The Bloch vector of levels 0 and 1 of the one-qudit state *rho*."""
    r = np.asarray(rho)[:2, :2]
    return np.array([2 * r[0, 1].real, -2 * r[0, 1].imag, (r[0, 0] - r[1, 1]).real])


def against_tone(vector: np.ndarray, phase_rad: float) -> np.ndarray:
    """*vector* turned by the phase its tone has gained, as the next pulse sees it."""
    c, s = math.cos(phase_rad), math.sin(phase_rad)
    return np.array([c * vector[0] - s * vector[1], s * vector[0] + c * vector[1], vector[2]])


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
    # A value that rounds to zero is zero, not minus zero.
    return f"{value:.{digits}f}" if round(value, digits) else f"{0:.{digits}f}"


def _degrees(v) -> float:
    return math.degrees(math.atan2(v[1], v[0]))


def _top(ax, p, label: str) -> None:
    """A disc seen from above the pole: x to the right, y up."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.3, 1.5)
    ring = np.linspace(0, 2 * np.pi, 121)
    ax.plot(np.cos(ring), np.sin(ring), color=p.rule, lw=0.9)
    ax.plot([-1, 1], [0, 0], color=p.grid, lw=0.8)
    ax.plot([0, 0], [-1, 1], color=p.grid, lw=0.8)
    ax.text(1.05, -0.04, "+x", color=p.muted, fontsize=8, ha="left", va="top")
    ax.text(0.04, 1.05, "+y", color=p.muted, fontsize=8, ha="left", va="bottom")
    ax.text(-1.6, 1.5, label, color=p.text, fontsize=9, va="top")


def _arrow(ax, p, v, color, lw=1.6) -> None:
    ax.annotate(
        "",
        (v[0], v[1]),
        (0, 0),
        arrowprops={"arrowstyle": "-|>", "color": color, "lw": lw, "mutation_scale": 10},
    )


def t_reference(page) -> None:
    q, ground = page["qubit"], page["ground"]
    with_t, without_t = page["with_t"], page["without_t"]
    # The phase each kernel leaves the tone at: the T gate's shift, from the
    # schedule, and none for plus.
    shifts = {}
    for name in ("prepare_t", "plus"):
        export = page[name].lower(q).export_to_controller(page["system"].clock_ghz)
        shifts[name] = sum(
            e["value"]
            for e in export["events"]
            if e["kind"] == "frame_update" and e["op"] == "shift_phase"
        )
    assert shifts["plus"] == 0.0 and math.isclose(shifts["prepare_t"], page["t_gate"].phase_rad)
    own = {"with_t": bloch(with_t.density_matrix), "without_t": bloch(without_t.density_matrix)}
    # The page's result: the state is the same with and without T.
    assert np.allclose(own["with_t"], own["without_t"])
    seen = {
        "with_t": against_tone(own["with_t"], shifts["prepare_t"]),
        "without_t": against_tone(own["without_t"], shifts["plus"]),
    }
    # The sign of the turn, checked against the page: the tomography, whose
    # pulses act against the tone, measures the turned vector.
    component, tomography = page["bloch_component"], page["t_tomography"]
    measured = np.array(
        [
            component(pulse.simulate(tomography, q, axis, initial_state=ground))
            for axis in (page["X_AXIS"], page["Y_AXIS"], page["Z_AXIS"])
        ]
    )
    assert np.allclose(seen["with_t"], measured, atol=0.01), (seen["with_t"], measured)
    assert abs(_degrees(seen["with_t"]) - 45) < 1 and abs(_degrees(seen["without_t"])) < 1
    assert abs(_degrees(own["with_t"])) < 1

    def figure(p):
        fig = plt.figure(figsize=(WIDTH_IN, 2.9))
        grid = fig.add_gridspec(1, 2, wspace=0.05, left=0, right=1, bottom=0, top=1)
        left = fig.add_subplot(grid[0, 0])
        _top(left, p, "in D5's own reference")
        _arrow(left, p, own["with_t"], p.drive)
        left.text(
            1.12, 0.12, "with_t and\nwithout_t", color=p.drive, fontsize=8, ha="left", va="bottom"
        )
        right = fig.add_subplot(grid[0, 1])
        _top(right, p, "against the drive's tone")
        _arrow(right, p, seen["without_t"], p.q)
        _arrow(right, p, seen["with_t"], p.drive)
        right.text(
            1.12, 0.12, "without_t:\ntone at 0", color=p.q, fontsize=8, ha="left", va="bottom"
        )
        v = seen["with_t"]
        right.text(
            1.1 * v[0],
            1.1 * v[1],
            "with_t: tone\nadvanced by π/4",
            color=p.drive,
            fontsize=8,
            ha="left",
            va="bottom",
        )
        arc = np.linspace(0, math.atan2(v[1], v[0]), 30)
        right.plot(0.35 * np.cos(arc), 0.35 * np.sin(arc), color=p.drive, lw=1.0)
        right.text(0.42, 0.16, f"{_degrees(v):.0f}°", color=p.drive, fontsize=8, va="center")
        return fig

    alt = (
        "The Bloch vectors of with_t and without_t seen from above the pole, in two references. "
        "In D5's own reference, where the simulator reports them, both point along plus x, "
        f"x {fixed(own['with_t'][0], 2)}: one state. Against the drive's tone, which the T "
        f"gate advanced by pi/4, with_t points {_degrees(seen['with_t']):.0f} degrees from plus "
        f"x, at x {fixed(seen['with_t'][0], 2)} and y {fixed(seen['with_t'][1], 2)}, the vector "
        "the tomography measures; without_t still points along plus x."
    )
    save_themed(figure, "t_reference", title="One state, two references", desc=alt)


def _side(ax, p, label: str) -> None:
    """A disc seen along x: y to the right, level 0 at the top."""
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_xlim(-1.6, 1.6)
    ax.set_ylim(-1.42, 1.42)
    ring = np.linspace(0, 2 * np.pi, 121)
    ax.plot(np.cos(ring), np.sin(ring), color=p.rule, lw=0.9)
    ax.plot([-1, 1], [0, 0], color=p.grid, lw=0.8)
    ax.plot([0, 0], [-1, 1], color=p.grid, lw=0.8)
    ax.text(0, 1.06, "0", color=p.muted, fontsize=8.5, ha="center", va="bottom")
    ax.text(0, -1.06, "1", color=p.muted, fontsize=8.5, ha="center", va="top")
    ax.text(1.05, 0.04, "+y", color=p.muted, fontsize=8, ha="left", va="bottom")
    ax.text(-1.05, 0.04, "−y", color=p.muted, fontsize=8, ha="right", va="bottom")
    ax.text(-1.6, 1.42, label, color=p.text, fontsize=9, va="top")


def _gate(page, excite: int):
    """The pulses of ``cnot_check`` from the source to the first qubit, from its
    export, each named: the control's X that prepares 1, the cross-resonance
    halves, the control's π pulses and the target's quarter turn."""
    source, first, chain = page["source"], page["first"], page["chain"]
    amplitude, axis_rad = page["cnots"]["first"]
    program = page["cnot_check"].lower(source, first, excite, amplitude, axis_rad)
    export = program.export_to_controller(chain.clock_ghz)
    ghz = export["clock_ghz"]
    tone = {line["qudit"]: line["native_frequency_hz"] for line in export["lines"]}
    pulses = []
    for e in sorted(
        (e for e in export["events"] if e["kind"] == "drive"), key=lambda e: e["start_cycles"]
    ):
        start, end = e["start_cycles"] / ghz, e["end_cycles"] / ghz
        if e["qudit"] == first.index:
            name = "X90"
        elif e["frequency_hz"] == tone[first.index]:
            # A cross-resonance half: the control's line at the target's tone.
            name = "CR" if e["amplitude"]["re"] > 0 else "−CR"
        else:
            assert e["frequency_hz"] == tone[source.index] and end - start == 40
            name = "π"
        pulses.append((name, start, end))
    names = [n for n, _, _ in pulses]
    # What the page says: the turn is driven twice, the second time reversed, with
    # a π pulse on the control before and after the second; then the target's
    # quarter turn. A control in 1 is put there by one more π pulse first.
    assert names == ["π"] * excite + ["CR", "π", "−CR", "π", "X90"], names
    if excite:
        pulses[0] = ("X", *pulses[0][1:])
    return pulses


def cnot_turns(page) -> None:
    source, first, chain_options = page["source"], page["first"], page["CHAIN"]
    amplitude, axis_rad = page["cnots"]["first"]
    text = tutorial_page("t_state_injection.rst").read_text()
    pair = np.zeros(4)
    pair[0] = 1.0
    runs = {}
    for excite in (0, 1):
        pulses = _gate(page, excite)
        gate = pulses[excite:]
        stops = [gate[0][1]] + [end for _, _, end in gate]
        times = sorted(set(np.arange(stops[0], stops[-1] + 1e-9, STEP_NS)) | set(stops))
        target, control = [], []
        for t in times:
            result = pulse.simulate(
                page["cnot_check"],
                source,
                first,
                excite,
                amplitude,
                axis_rad,
                initial_state=pair,
                t_end=float(t),
                **chain_options,
            )
            target.append(bloch(reduced(result, first.index)))
            control.append(bloch(reduced(result, source.index)))
        target, control = np.array(target), np.array(control)
        index = [times.index(s) for s in stops]
        flipped = page["target_excited"](page["cnot_check"], first, excite, amplitude, axis_rad)
        # The page's result: where the target ends is how often it is flipped.
        assert abs((1 - target[-1, 2]) / 2 - flipped) < 1e-6
        runs[excite] = (pulses, np.array(times), target, control, index, flipped)
    printed = f"{runs[0][5]:18.3f}  {runs[1][5]:9.3f}"
    assert printed in text, printed

    # What the caption says, at each stop: halfway through the first half the
    # target leans one way with the control in 0 and the other with it in 1;
    # the control's π pulses flip it between the halves; after the reversed
    # half the target is on the equator, each way, and the second π changes
    # only the control; the quarter turn takes it back to 0 or on to 1.
    sides = []
    for excite in (0, 1):
        _, _, target, control, index, _ = runs[excite]
        start = 1 if excite == 0 else -1
        assert control[index[0], 2] * start > 0.9
        assert abs(target[index[1], 2] - math.cos(math.pi / 4)) < 0.1
        assert control[index[2], 2] * start < -0.9
        assert abs(target[index[3], 2]) < 0.05 and abs(target[index[3], 1]) > 0.8
        assert np.linalg.norm(target[index[4]] - target[index[3]]) < 0.05
        assert control[index[4], 2] * start > 0.9
        assert target[index[5], 2] * start > 0.98
        sides.append(np.sign(target[index[3], 1]))
    assert sides[0] == -sides[1]

    stills = [
        "The start",
        "After the first cross-resonance half",
        "After the control's first pi pulse",
        "After the reversed half",
        "After the control's second pi pulse",
        "After the target's quarter turn",
    ]
    end_ns = max(r[0][-1][2] for r in runs.values())
    for k, moment in enumerate(stills):

        def figure(p, k=k):
            fig = plt.figure(figsize=(WIDTH_IN, 3.7))
            grid = fig.add_gridspec(
                2, 2, height_ratios=(5, 1.25), hspace=0.08, wspace=0.08, left=0, right=1
            )
            for excite in (0, 1):
                pulses, times, target, control, index, _ = runs[excite]
                at = index[k]
                ax = fig.add_subplot(grid[0, excite])
                _side(ax, p, f"control prepared in {excite}")
                ys, zs = target[: at + 1, 1], target[: at + 1, 2]
                ax.plot(ys, zs, color=p.drive, lw=1.6)
                ax.plot([target[0, 1]], [target[0, 2]], "o", color=p.text, ms=3.5, mec="none")
                _arrow_side(ax, p, target[at])
                now = 0 if control[at, 2] > 0 else 1
                ax.text(
                    0,
                    -1.3,
                    f"control now in {now}",
                    color=p.text,
                    fontsize=8,
                    ha="center",
                    va="top",
                )
                strip = fig.add_subplot(grid[1, excite])
                _strip(strip, p, pulses, times[at], end_ns)
            return fig

        words = []
        for excite in (0, 1):
            _, _, target, control, index, flipped = runs[excite]
            v = target[index[k]]
            now = 0 if control[index[k], 2] > 0 else 1
            words.append(
                f"with the control prepared in {excite} (now in {now}), the target is at "
                f"y {fixed(v[1], 2)}, z {fixed(v[2], 2)}"
            )
        alt = (
            f"{moment} of the CNOT from the middle qubit to the first. The target's Bloch "
            "vector projected on the y-z plane, seen along x, the axis of its quarter turn, "
            "with level 0 at the top and its path so far: " + "; ".join(words) + "."
        )
        if k == len(stills) - 1:
            alt += (
                f" The target ends flipped on {runs[0][5]:.3f} and {runs[1][5]:.3f} of shots, "
                "as the page prints."
            )
        save_themed(
            figure,
            f"cnot_turns-step{k + 1:02d}",
            title=f"CNOT, step {k + 1} of {len(stills)}: {moment[0].lower() + moment[1:]}",
            desc=alt,
        )


def _arrow_side(ax, p, v) -> None:
    ax.annotate(
        "",
        (v[1], v[2]),
        (0, 0),
        arrowprops={"arrowstyle": "-|>", "color": p.text, "lw": 1.3, "mutation_scale": 9},
    )


def _strip(ax, p, pulses, t_ns: float, end_ns: float) -> None:
    ax.axis("off")
    ax.set_xlim(-0.06 * end_ns, 1.02 * end_ns)
    ax.set_ylim(-2.1, 1.3)
    for y, word in ((0.0, "control"), (-1.3, "target")):
        ax.plot([0, end_ns], [y, y], color=p.rule, lw=0.8)
        ax.text(-0.012 * end_ns, y, word, color=p.muted, fontsize=8, ha="right", va="center")
    for name, start, end in pulses:
        y = -1.3 if name == "X90" else 0.0
        cross = "CR" in name
        ax.add_patch(
            Rectangle(
                (start, y - 0.35),
                end - start,
                0.7,
                color=p.drive,
                alpha=0.45 if cross else 1.0,
                lw=0,
            )
        )
        ax.text(
            (start + end) / 2, y + 0.45, name, color=p.drive, fontsize=8, ha="center", va="bottom"
        )
    ax.plot([t_ns, t_ns], [-1.8, 0.45], color=p.text, lw=1.3)


def injection_timeline(page) -> None:
    source, first, second = page["source"], page["first"], page["second"]
    names = {first.index: "first", source.index: "source", second.index: "second"}
    program = page["compiled_injection"].lower(
        source,
        first,
        second,
        2,
        *page["cnots"]["first"],
        *page["cnots"]["second"],
        page["T_AXIS"],
    )
    timeline = Timeline.of(program, names=names)
    export = program.export_to_controller(page["chain"].clock_ghz)
    ghz = export["clock_ghz"]
    drive_line = {ln["qudit"]: ln["line"] for ln in export["lines"] if ln["role"] == "drive"}
    tone = {
        ln["qudit"]: ln["native_frequency_hz"] for ln in export["lines"] if ln["role"] == "drive"
    }

    def spans(kind, test):
        return sorted(
            {
                (e["line"], e["start_cycles"] / ghz, e["end_cycles"] / ghz)
                for e in export["events"]
                if e["kind"] == kind and test(e)
            },
            key=lambda s: s[1],
        )

    # Each CNOT: its two cross-resonance halves, the source's line at the
    # target's tone, then the target's quarter turn, its first pulse.
    words, cnots = {}, []
    for target in (first, second):
        cross = spans(
            "drive",
            lambda e, t=target: e["qudit"] == source.index and e["frequency_hz"] == tone[t.index],
        )
        assert len(cross) == 2, cross
        on_target = spans("drive", lambda e, t=target: e["qudit"] == t.index)
        # The quarter turn, then the T setting's turn: two pulses on each target.
        assert len(on_target) == 2 and on_target[0][1] >= cross[-1][2]
        quarter = on_target[0]
        cnots.append((target, cross, quarter))
        for (line, start, _), word in zip(
            cross, (f"to {names[target.index]}", "reversed"), strict=True
        ):
            words[(("line", line), round(start, 3))] = word
        words[(("line", quarter[0]), round(quarter[1], 3))] = "X90"
    # The source's own π pulses: one between the halves of each turn, one at its end.
    own = spans(
        "drive",
        lambda e: e["qudit"] == source.index and e["frequency_hz"] == tone[source.index],
    )
    for _, cross, _ in cnots:
        assert len([s for s in own if cross[0][1] <= s[1] <= cross[-1][2]]) == 2
    # The source's Y90 ends where the first CNOT starts.
    assert any(s[2] == cnots[0][1][0][1] for s in own)
    text = tutorial_page("t_state_injection.rst").read_text()
    start, finish = cnots[0][1][0][1], max(q[2] for _, _, q in cnots)
    # What the page says: the two CNOTs take almost a microsecond; the second
    # turn starts where the first ends.
    assert "The two CNOTs take almost a microsecond" in text and 900 < finish - start < 1000
    assert cnots[1][1][0][1] >= cnots[0][1][-1][2]
    heralds = spans("readout", lambda e: e["qudit"] == source.index)
    last = heralds[-1]
    finals = spans("readout", lambda e: e["start_cycles"] / ghz == last[1])
    assert len(finals) == 3 and len(heralds) == 3
    calls = sorted(timeline.calls, key=lambda c: c.submit_ns)
    assert [round(c.source[1], 3) for c in calls] == [round(h[2], 3) for h in heralds[:2]]
    for h, w in zip(heralds[:2], ("herald", "herald 2"), strict=True):
        words[(("line", h[0]), round(h[1], 3))] = w
    words |= {(("line", f[0]), round(f[1], 3)): "read" for f in finals}

    def figure(p):
        fig = draw(timeline, p, lane_in=0.42, pulse_labels=words)
        ax = fig.axes[0]
        base, h = layout(timeline, lane_in=0.42)[1][("line", drive_line[source.index])]
        y = base + h * 1.02
        ax.plot([start, finish], [y, y], color=p.text, lw=0.9)
        for x in (start, finish):
            ax.plot([x, x], [y - h * 0.1, y], color=p.text, lw=0.9)
        ax.text(
            (start + finish) / 2,
            y + h * 0.04,
            f"the two CNOTs, {finish - start:g} ns",
            ha="center",
            va="bottom",
            fontsize=8,
            color=p.text,
        )
        return fig

    end = max(pl.end_ns for pl in timeline.pulses)
    halves = "; ".join(
        f"the source's line at the {names[t.index]} qubit's tone from {cross[0][1]:g} to "
        f"{cross[-1][2]:g} ns"
        for t, cross, _ in cnots
    )
    alt = (
        "Timeline of injected_t with at most two attempts, on the drive and readout lines of "
        "the first, source and second qubits and the controller link. The source's herald "
        f"readout runs from {heralds[0][1]:g} to {heralds[0][2]:g} ns and herald's answer is due "
        f"at {calls[0].due_ns:g} ns; a rejected shot takes a pi pulse and a second herald "
        f"readout, from {heralds[1][1]:g} to {heralds[1][2]:g} ns, answered at "
        f"{calls[1].due_ns:g} ns. On the shots that succeed, the source's Y90 pulse and the two "
        f"CNOTs follow, from {start:g} to {finish:g} ns: {halves}, each in two "
        "cross-resonance halves with the source's pi pulses, and then both targets' X90 "
        f"quarter turns together, ending at {finish:g} ns. Then the T setting's turns, and the "
        f"three readouts from {last[1]:g} to {last[2]:g} ns. Dashed pulses are driven only on the "
        "shots that take their arm."
    )
    assert end == last[2]
    assert len({q[1] for _, _, q in cnots}) == 1
    save_themed(figure, "injection_timeline", title="The injection's schedule", desc=alt)


def injection_settings(page) -> None:
    text = tutorial_page("t_state_injection.rst").read_text()
    code, parity, fidelity = page["in_code_space"], page["parity"], page["encoded_fidelity"]
    rows = {}
    for mode, z, t in (
        ("ideal readout", page["z_setting"], page["t_setting"]),
        ("readout model", page["z_model"], page["t_model"]),
    ):
        values = (code(z), parity(t), fidelity(z, t))
        # The fidelity is half the other two, and the page prints all three.
        assert abs(values[2] - (values[0] + values[1]) / 2) < 1e-12
        for word, value in zip(
            ("in the code space:   ", "parity along T:      ", "fidelity with |T_L>: "),
            values,
            strict=True,
        ):
            assert f"{word} {fixed(value, 3)}" in text, (word, value)
        rows[mode] = values
    labels = ("in the code space", "parity along T", "fidelity with |T_L⟩")

    def figure(p):
        fig, ax = plot_axes(p, height_in=1.9)
        ax.grid(axis="y", visible=False)
        ax.grid(axis="x", color=p.grid)
        y = -np.arange(len(labels))
        styles = {"ideal readout": (p.drive, "o", 4), "readout model": (p.q, "s", -4)}
        ideal, model = rows["ideal readout"], rows["readout model"]
        ax.hlines(y, model, ideal, color=p.grid, lw=2.4, zorder=1)
        for mode, values in rows.items():
            color, marker, dy = styles[mode]
            ax.plot(values, y, marker, color=color, ms=6, mec="none", ls="none", zorder=3)
            for x, yy in zip(values, y, strict=True):
                ax.annotate(
                    fixed(x, 3),
                    (x, yy),
                    xytext=(0, 7),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=color,
                )
        end_label(ax, ideal[0], y[0], "ideal readout", p.drive, dx=8)
        end_label(ax, model[0], y[0], "readout model", p.q, dx=-8, ha="right")
        ax.set_yticks(y, labels)
        ax.set_ylim(y[-1] - 0.5, 0.7)
        ax.set_xlim(0.9, 1.0)
        ax.set_xticks([0.9, 0.925, 0.95, 0.975, 1.0])
        ax.xaxis.set_major_formatter(lambda v, _: f"{v:g}")
        return fig

    parts = [
        f"{label.replace('⟩', '>')}, {fixed(rows['ideal readout'][k], 3)} with the ideal readout "
        f"and {fixed(rows['readout model'][k], 3)} through the readout model"
        for k, label in enumerate(labels)
    ]
    alt = (
        "The injected state's three numbers after the shots that succeeded, on a scale from 0.9 "
        "to 1: " + "; ".join(parts) + ". Each fidelity is half the sum of the other two."
    )
    save_themed(figure, "injection_settings", title="The injected state, two readouts", desc=alt)


def main() -> None:
    page = page_namespace("t_state_injection.rst")
    t_reference(page)
    cnot_turns(page)
    injection_timeline(page)
    injection_settings(page)
    plt.close("all")


if __name__ == "__main__":
    main()
