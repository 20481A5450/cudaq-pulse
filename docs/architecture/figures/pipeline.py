# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the pipeline figure of the architecture pages.

Usage: python docs/architecture/figures/pipeline.py

Needs matplotlib (the ``[viz]`` extra). Writes ``pipeline.svg`` and its
``-dark`` twin next to this file: the stages of the compilation pipeline
with one kernel followed through them to the scheduled program, and the two
ways on from there, to control electronics and to a simulator. The kernel is
the one ``pipeline.rst`` compiles for a control system, run as that page has
it; the operations counted are those of ``scheduled.mlir()``, the
length is the scheduled program's, and the events are those of its
``schedule``.
"""

import contextlib
import io
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "tutorials" / "figures"))
from _style import WIDTH_IN, _page_blocks, save_themed  # noqa: E402

PAGE = HERE.parent / "pipeline.rst"


def page_namespace() -> dict:
    """The names of the page's block that compiles its kernel, run as the page has it."""
    (code,) = (code for _, code, _ in _page_blocks()(PAGE) if "def measure_and_flip(" in code)
    namespace: dict = {"__name__": "guide"}
    with contextlib.redirect_stdout(io.StringIO()):
        exec(code, namespace)
    return namespace


def operations(text: str, dialect: str) -> int:
    """How many operations of *dialect* the MLIR *text* holds: the lines that an
    operation of the dialect starts, after its results if it has any."""
    return len(re.findall(rf'^\s*(?:[%\w:#, ]+ = )?"?{dialect}\.[a-z_][\w.]*', text, re.M))


def pipeline(page) -> None:
    scheduled = page["scheduled"]
    name = "measure_and_flip"
    assert f"module @{name} " in scheduled.mlir()
    counts = {"pulse": operations(scheduled.mlir(), "pulse")}
    assert counts["pulse"], counts
    length = scheduled.duration
    events = len(scheduled.schedule)
    # The trunk. Each row: the step that leads to it, what exists after it,
    # and the page's kernel there.
    trunk = [
        (None, "@pulse.kernel function", f"{name}()"),
        ("1. bytecode tracing", "packed int64 buffer", "a numpy array"),
        ("2. one zero-copy FFI call", "Pulse dialect, in memory", ""),
        ("3. the passes of passes=", "optimized Pulse dialect", ""),
        (
            "4. the schedule of the policy",
            "scheduled program",
            f"{counts['pulse']} pulse operations, {length}: kernel.lower(...)",
        ),
    ]
    # The two ways on. Each row: what exists, and the call that gives it.
    electronics = [
        ("checked against the control system", "controller.check(...)"),
        ("read by a controller backend", f"scheduled.schedule: {events} timed events"),
        ("the controller's instructions", "Backend.emit(...)"),
        ("run on the control electronics", "Backend.run(...)"),
    ]
    simulator = [
        ("simulation of the model", "pulse.simulate(...): the Simulation section"),
    ]
    assert len(electronics) >= len(simulator)

    def figure(p):
        step, box_h, box_w = 0.62, 0.36, 2.3
        # A step of the two columns: its box, the call under it, the arrow.
        column_step, column_w = 0.8, 3.0
        height = step * (len(trunk) + 1) + column_step * len(electronics) + 0.3
        fig, ax = plt.subplots(figsize=(WIDTH_IN, height))
        ax.axis("off")
        ax.set_xlim(0, WIDTH_IN)
        ax.set_ylim(0, height)
        middle = WIDTH_IN / 2

        def box(x, y, what, color, dashed=False, width=box_w):
            ax.add_patch(
                FancyBboxPatch(
                    (x, y),
                    width,
                    box_h,
                    boxstyle="round,pad=0.0,rounding_size=0.06",
                    fc="none",
                    ec=color,
                    lw=1.2,
                    ls=(0, (4, 2)) if dashed else "solid",
                )
            )
            ax.text(x + width / 2, y + box_h / 2, what, ha="center", va="center", color=p.text)

        def arrow(start, end):
            ax.annotate("", end, start, arrowprops=dict(arrowstyle="-|>", color=p.muted, lw=1.0))

        x = middle - box_w / 2
        y = height
        for via, what, here in trunk:
            y -= step
            box(x, y, what, p.drive)
            if here:
                side = x + box_w + 0.14
                ax.text(side, y + box_h / 2, here, va="center", fontsize=8, color=p.muted)
            if via:
                arrow((middle, y + step - 0.01), (middle, y + box_h + 0.01))
                ax.text(
                    x - 0.12,
                    y + (box_h + step) / 2,
                    via,
                    ha="right",
                    va="center",
                    fontsize=8,
                    color=p.muted,
                )
        split = y
        columns = (
            (WIDTH_IN * 0.25, "5. to control electronics", electronics, p.drive, False),
            (WIDTH_IN * 0.75, "6. to a simulator", simulator, p.q, True),
        )
        for centre, heading, steps, color, dashed in columns:
            left = centre - column_w / 2
            y = split - step
            ax.text(
                centre,
                y + box_h / 2,
                heading,
                ha="center",
                va="center",
                color=p.text,
                weight="bold",
            )
            arrow((middle, split - 0.01), (centre, y + box_h + 0.02))
            y += box_h + 0.02
            for k, (what, call) in enumerate(steps):
                y -= column_step
                box(left, y, what, color, dashed, column_w)
                ax.text(centre, y - 0.13, call, ha="center", va="center", fontsize=8, color=p.muted)
                if k:
                    arrow((centre, y + column_step - 0.24), (centre, y + box_h + 0.01))
        return fig

    save_themed(
        figure,
        "pipeline",
        title="The compilation pipeline, with one kernel followed through it",
        desc=(
            f"The pipeline as a column of stages, with the kernel {name} of this page "
            "followed through it, the steps numbered as the page's stages. A @pulse.kernel "
            "function is traced from its bytecode (1) into a packed int64 buffer, a numpy "
            "array, which one zero-copy FFI call (2) builds into the Pulse dialect in memory. "
            "The passes of passes= (3) give the optimized Pulse dialect, and the schedule of "
            f"the policy (4) the scheduled program: {counts['pulse']} pulse operations, "
            f"{length}, what kernel.lower(...) returns. From the scheduled program two columns "
            "go on, side by side, four steps on the left and one on the right. On the left, "
            "to control electronics (5), "
            "outlined solid: the program is checked against the control system, "
            f"controller.check; read by a controller backend, scheduled.schedule with {events} "
            "timed events; turned into the controller's instructions, Backend.emit; and run "
            "on the control electronics, Backend.run. On the right, to a simulator (6), "
            "outlined dashed, one box: the simulation of the model, pulse.simulate, which "
            "the Simulation section describes."
        ),
        directory=HERE,
    )


def main() -> None:
    pipeline(page_namespace())


if __name__ == "__main__":
    main()
