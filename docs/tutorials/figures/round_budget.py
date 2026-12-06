# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figure of the "Breaking a Feedback Round into Its Stages" tutorial.

Usage: python docs/tutorials/figures/round_budget.py

Needs matplotlib (the ``[viz]`` extra). Writes, with its ``-dark`` twin,
next to this file:

- ``round_stages.svg``, the round split into its stages, as the page splits
  it, for three settings of feedback latency and timeout.
"""

from _style import page_namespace, plot_axes, save_themed

_STAGES = (
    "turn Z2 to the X basis",
    "four CZs",
    "turn Z2 back",
    "read Z2 out",
    "feedback latency",
    "decoder's answer",
    "correction",
)
_SHORT = {
    "four CZs": "CZs",
    "read Z2 out": "readout",
    "feedback latency": "feedback",
    "decoder's answer": "answer",
}
_SETTINGS = ((100, 1000), (100, 600), (400, 1000))


def stages_of(program, system):
    """The page's stages of *program*, (start, end) in cycles, as the page reads them."""
    events = list(program.schedule)
    z2 = system.qudit("Z2").index
    z2_pulses = [e for e in events if e.kind == "drive" and e.qudit == z2]
    z2_waits = [e for e in events if e.kind == "wait" and e.qudit == z2]
    measured = next(e for e in events if e.kind == "readout")
    flip = next(e for e in events if e.kind == "drive" and e.qudit != z2)
    call = program.classical_report()[0]
    return dict(
        zip(
            _STAGES,
            (
                (z2_pulses[0].start, z2_pulses[0].end),
                (z2_waits[0].start, z2_waits[-1].end),
                (z2_pulses[1].start, z2_pulses[1].end),
                (measured.start, measured.end),
                (measured.end, call.submit_cycles),
                (call.submit_cycles, call.due_cycles),
                (flip.start, flip.end),
            ),
            strict=True,
        )
    )


def round_stages(page) -> None:
    assert stages_of(page["program"], page["system"]) == page["stages"]
    rows = {}
    for feedback_ns, timeout_ns in _SETTINGS:
        system = page["qpu"](feedback_ns)
        program = page["round_on"](system, timeout_ns)
        found = stages_of(program, system)
        clock = system.clock_ghz
        spans = list(found.values())
        # One chain: each stage starts where the one before it ends.
        assert spans[0][0] == 0
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:], strict=False))
        assert spans[-1][1] / clock == float(program.duration)
        assert (
            found["decoder's answer"][1] - found["decoder's answer"][0]
        ) / clock == timeout_ns + 50.5
        rows[feedback_ns, timeout_ns] = {k: (s / clock, e / clock) for k, (s, e) in found.items()}
    first = rows[_SETTINGS[0]]
    assert max(first, key=lambda k: first[k][1] - first[k][0]) == "decoder's answer"

    def figure(p):
        colors = {
            "turn Z2 to the X basis": (p.drive, None),
            "four CZs": ("none", "////"),
            "turn Z2 back": (p.drive, None),
            "read Z2 out": (p.readout, None),
            "feedback latency": ("none", "...."),
            "decoder's answer": (p.classical, None),
            "correction": (p.drive, None),
        }
        fig, ax = plot_axes(p, height_in=2.2)
        labels = []
        for y, setting in enumerate(reversed(_SETTINGS)):
            for stage, (start, end) in rows[setting].items():
                face, hatch = colors[stage]
                edge = p.rule if face == "none" else face
                ax.barh(
                    y,
                    end - start,
                    left=start,
                    height=0.56,
                    color=face,
                    edgecolor=edge,
                    hatch=hatch,
                    linewidth=0.8,
                )
                if end - start >= 150:
                    text = p.text if face == "none" else p.surface
                    ax.text(
                        (start + end) / 2,
                        y,
                        _SHORT.get(stage, ""),
                        ha="center",
                        va="center",
                        color=text,
                        fontsize=8,
                    )
            feedback_ns, timeout_ns = setting
            end = rows[setting]["correction"][1]
            ax.annotate(
                f"{end:g} ns",
                (end, y),
                xytext=(5, 0),
                textcoords="offset points",
                va="center",
                color=p.text,
                fontsize=8.5,
            )
            labels.append(f"feedback {feedback_ns} ns,\ntimeout {timeout_ns} ns")
        ax.set_yticks(range(len(_SETTINGS)))
        ax.set_yticklabels(labels, color=p.text, fontsize=8.5)
        ax.set_xlim(0, max(r["correction"][1] for r in rows.values()) * 1.12)
        ax.set_ylim(-0.6, len(_SETTINGS) - 0.4)
        ax.set_xlabel(
            "ns; solid green: Z2's pulses and the correction, hatched: CZs, "
            "dotted: feedback latency"
        )
        ax.grid(False)
        return fig

    parts = []
    for (feedback_ns, timeout_ns), found in rows.items():
        stages = ", ".join(f"{k} {e - s:g} ns" for k, (s, e) in found.items())
        parts.append(
            f"With {feedback_ns} ns of feedback latency and a {timeout_ns} ns timeout the round is "
            f"{found['correction'][1]:g} ns: {stages}."
        )
    desc = (
        "The round as one chain of stages, one bar per setting of the controller's feedback "
        "latency and the decoder call's timeout. " + " ".join(parts) + " The decoder's stage is "
        "the timeout plus the link's 50 ns and half a nanosecond to send the request."
    )
    save_themed(figure, "round_stages", title="The stages of the round", desc=desc)


def main() -> None:
    round_stages(page_namespace("round_budget.rst"))


if __name__ == "__main__":
    main()
