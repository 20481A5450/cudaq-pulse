# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figure of the "From Kernel to Controller" tutorial that goes
through the text backend, beside the figures of ``kernel_to_controller.py``.

Usage: python docs/tutorials/figures/kernel_to_controller_visuals.py

Needs matplotlib (the ``[viz]`` extra). Runs the page's code, with the
backend of ``examples/controller_backend/text_backend.py`` it shows, and
writes ``text_backend-step01.svg`` to ``text_backend-step05.svg``, each with
its ``-dark`` twin, next to this file: the stills of the ``step-figure``
that takes the page's exported program through ``TextBackend.emit``, a check
of its format and then one event at a time, and then through ``run``.

What ``emit`` does with each event is asked of ``emit`` itself, with a
program of that event alone; the script checks that the lines it gives make
the page's artifact, and that ``run`` gives them back for the one shot.
"""

import matplotlib.pyplot as plt
from _style import WIDTH_IN, page_namespace, save_themed
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

PAGE = "kernel_to_controller.rst"


def _decide(backend, program, event, refused_error) -> tuple[str, list[str]]:
    """What ``emit`` does with *event*: ``"describe"`` and its line, ``"skip"``,
    or ``"refuse"``."""
    try:
        lines = backend.emit({**program, "events": [event]})
    except refused_error:
        return "refuse", []
    return ("describe", lines) if lines else ("skip", [])


def text_backend(page) -> None:
    program, artifact = page["program"], page["artifact"]
    backend, describe = page["backend"], page["describe"]
    refused_error, fmt = page["IncompatibleBackendError"], page["FORMAT"]
    events = program["events"]
    assert program["format"] == fmt
    newer = f"{fmt.rsplit('/', 1)[0]}/{int(fmt.rsplit('/', 1)[1]) + 1}"
    try:
        backend.emit({**program, "format": newer})
    except refused_error:
        pass
    else:
        raise AssertionError("emit read a newer format")

    decisions = [_decide(backend, program, e, refused_error) for e in events]
    lines = [line for _, got in decisions for line in got]
    # The lines make the page's artifact, one per drive and readout, and run
    # gives them back for its one shot.
    assert (
        lines
        == list(artifact)
        == [describe(e) for e in events if e["kind"] in ("drive", "readout")]
    )
    assert [d for d, _ in decisions] == [
        "skip" if e["kind"] in ("wait", "sync") else "describe" for e in events
    ]
    shots = backend.run(artifact)
    assert shots == [list(artifact)]
    refused = [(name, why) for status, name, why in page["report"].lines if status == "REFUSED"]
    ((_, branch_why),) = [(n, w) for n, w in refused if n == "branch"]

    boxes = [
        ("the format", [f"{fmt}: read on", "any other: refused"]),
        ("a drive or a readout", ["with no condition:", "describe(event), one line"]),
        ("a wait or a sync", ["takes no instruction:", "skipped"]),
        ("anything else", [
            "IncompatibleBackendError;",
            f"{len(refused)} corpus programs, such as",
            f"branch: {branch_why}",
        ]),
    ]  # fmt: skip
    taken_box = {"describe": 1, "skip": 2, "refuse": 3}

    def row(e) -> str:
        where = f"line {e['line']}" if e["line"] is not None else f"lines {e['lines']}"
        return f"{e['index']}  {e['kind']}, {where}, cycle {e['start_cycles']}"

    stills = [("format", None)] + [("event", k) for k in range(len(events))] + [("run", None)]

    def figure(p, s: int):
        what, k = stills[s]
        fig, ax = plt.subplots(figsize=(WIDTH_IN, 3.2))
        fig.subplots_adjust(0, 0, 1, 1)
        ax.axis("off")
        ax.set_xlim(0, WIDTH_IN)
        ax.set_ylim(0, 3.2)
        top = 3.0
        ax.text(0.05, top, "the export", fontsize=8.5, color=p.text, va="center")
        ax.text(2.5, top, "TextBackend.emit", fontsize=8.5, color=p.text, va="center")
        ax.text(5.15, top, "the artifact", fontsize=8.5, color=p.text, va="center")
        rows = [f"format {program['format']}"] + [row(e) for e in events]
        at = 0 if what == "format" else (k + 1 if what == "event" else None)
        ys = [top - 0.32 - 0.25 * n for n in range(len(rows))]
        for n, (text, y) in enumerate(zip(rows, ys, strict=True)):
            on = n == at
            seen = what == "run" or (at is not None and n <= at)
            ax.text(0.05, y, ("▸ " if on else "   ") + text, fontsize=8.5, va="center",
                    color=p.text if seen else p.muted,
                    fontweight="bold" if on else "normal")  # fmt: skip
        taken = None
        if what == "format":
            taken = 0
        elif what == "event":
            taken = taken_box[decisions[k][0]]
        bh = [0.54, 0.54, 0.54, 0.7]
        by = [top - 0.24 - sum(bh[: n + 1]) - 0.08 * n for n in range(len(boxes))]
        for n, ((title, words), y, h) in enumerate(zip(boxes, by, bh, strict=True)):
            on = n == taken
            ax.add_patch(
                FancyBboxPatch((2.5, y), 2.35, h, boxstyle="round,pad=0.02,rounding_size=0.05",
                               fc="none", ec=p.text if on else p.rule, lw=1.5 if on else 0.9)
            )  # fmt: skip
            ax.text(2.58, y + h - 0.11, title, fontsize=8, va="center",
                    color=p.text, fontweight="bold" if on else "normal")  # fmt: skip
            for m, word in enumerate(words):
                ax.text(2.58, y + h - 0.27 - 0.15 * m, word, fontsize=8, va="center",
                        color=p.text if on else p.muted)  # fmt: skip
        arrow = dict(arrowstyle="-|>,head_length=4,head_width=2.2", lw=1.0, shrinkA=0, shrinkB=0)
        if taken is not None:
            y0 = ys[at]
            ax.add_patch(
                FancyArrowPatch((2.3, y0), (2.48, by[taken] + bh[taken] - 0.11),
                                color=p.muted, **arrow)
            )  # fmt: skip
        made = []
        if what == "event":
            made = [line for _, got in decisions[: k + 1] for line in got]
        elif what == "run":
            made = list(artifact)
        for n, line in enumerate(made):
            new = what == "event" and decisions[k][1] == [line]
            ax.text(5.15, ys[1] - 0.25 * n, ("▸ " if new else "   ") + line, fontsize=8.5,
                    va="center", color=p.text,
                    fontweight="bold" if new else "normal")  # fmt: skip
            if new:
                ax.add_patch(
                    FancyArrowPatch((4.87, by[1] + bh[1] / 2), (5.12, ys[1] - 0.25 * n),
                                    color=p.drive, **arrow)
                )  # fmt: skip
        run_y = 0.3
        on = what == "run"
        ax.add_patch(
            FancyBboxPatch((5.15, run_y - 0.18), 1.95, 0.5,
                           boxstyle="round,pad=0.02,rounding_size=0.05", fc="none",
                           ec=p.text if on else p.rule, lw=1.5 if on else 0.9)
        )  # fmt: skip
        ax.text(5.23, run_y + 0.2, "run(artifact)", fontsize=8, va="center", color=p.text,
                fontweight="bold" if on else "normal")  # fmt: skip
        ax.text(5.23, run_y + 0.03, f"{len(shots)} shot: its {len(shots[0])} lines" if on
                else "gives the lines once per shot", fontsize=8, va="center",
                color=p.text if on else p.muted)  # fmt: skip
        if on:
            ax.add_patch(
                FancyArrowPatch((6.1, ys[1] - 0.25 * len(made) + 0.1), (6.1, run_y + 0.34),
                                color=p.muted, **arrow)
            )  # fmt: skip
        return fig

    def said(s: int) -> str:
        what, k = stills[s]
        if what == "format":
            return (
                f"emit first checks the program's format: {program['format']} is the one it "
                "reads, so it reads on; a program in any other format is refused with "
                "IncompatibleBackendError."
            )
        if what == "event":
            e = events[k]
            decision, got = decisions[k]
            if decision == "describe":
                done = f"is a {e['kind']} with no condition, so describe gives its line: {got[0]}"
            elif decision == "skip":
                done = f"is a {e['kind']}, which takes no instruction, so emit skips it"
            else:
                done = "has no instruction here, so emit refuses the program"
            return f"Event {e['index']} of the export, at cycle {e['start_cycles']}, {done}."
        return (
            f"The artifact is the {len(artifact)} lines emit gave: "
            + "; ".join(artifact)
            + f". run gives them back once per shot, here for {len(shots)} shot. The export's "
            f"{len(events)} events went through emit's checks: its format was read, the drive and "
            "the readout each gave a line and the sync was skipped. Anything else, such as a "
            f"pulse inside a branch, is refused, as {len(refused)} of the validation corpus's "
            "programs are."
        )

    for s in range(len(stills)):
        save_themed(
            lambda p, s=s: figure(p, s),
            f"text_backend-step{s + 1:02d}",
            title=f"The text backend, step {s + 1} of {len(stills)}",
            desc=said(s),
        )


def main() -> None:
    page = page_namespace(PAGE)
    text_backend(page)


if __name__ == "__main__":
    main()
