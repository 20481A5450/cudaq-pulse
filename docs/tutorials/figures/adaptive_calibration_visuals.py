# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Draw the figures of the "Adaptive Calibration in One Program" tutorial that
follow the estimate shot by shot, beside the figures of
``adaptive_calibration.py``.

Usage: python docs/tutorials/figures/adaptive_calibration_visuals.py

Needs matplotlib (the ``[viz]`` extra). Writes, each with its ``-dark`` twin,
next to this file:

- ``adaptive_steps-step01.svg`` to ``adaptive_steps-step04.svg``, the stills
  of the ``step-figure`` that follows the estimator's distribution over T1
  along the likeliest branch of the page's three-shot simulation, with the
  wait each shot took and the next one;
- ``adaptive_runs.svg``, the estimate after each shot of the 400 runs behind
  the page's histogram, from the simulation of
  ``benchmarks/classical/adaptive_t1_estimates.py``, which reproduces its
  JSON file.

The script checks the picture against the page: the estimates and waits of
the steps are those the page prints, each moves as ``cal.adaptive_t1_update``
moves it for the shot's readout, and the runs' last estimates are the
histogram's.
"""

import json
import math
import runpy

import cudaq_pulse as pulse
import matplotlib.pyplot as plt
import numpy as np
from _style import HERE, WIDTH_IN, end_label, page_namespace, plot_axes, save_themed, tutorial_page
from matplotlib.patches import Rectangle

_BENCHMARKS = HERE.parents[2] / "benchmarks" / "classical"


def fixed(value: float, digits: int, margin: float = 1e-3) -> str:
    """*value* to *digits* decimals, when no redraw can round it the other way:
    it is *margin* (in units of its last digit) away from a rounding edge."""
    scaled = abs(value) * 10**digits
    assert abs(scaled - math.floor(scaled) - 0.5) > margin, (value, digits)
    return f"{value:.{digits}f}"


def exact(value: float) -> str:
    """An estimate or wait to 0.1 µs, as the page prints it. The estimator's
    arithmetic on a branch's readouts gives it, the same on every machine to
    within rounding of a float, so the page's own digit is the one to show."""
    return fixed(value, 1, margin=1e-6)


def _t1_density(shape: float, rate: float, t1_us: np.ndarray) -> np.ndarray:
    """The density over T1 (µs) of a gamma distribution over 1/T1 (per ns)."""
    t1_ns = t1_us * 1000
    decay = 1 / t1_ns
    log = shape * math.log(rate) - math.lgamma(shape) + (shape - 1) * np.log(decay) - rate * decay
    return np.exp(log) / t1_ns**2 * 1000


def adaptive_steps(page) -> None:
    cal = page["cal"]
    result = pulse.simulate(page["three_shots"], levels=2)
    # The page's own pick: the likeliest branch.
    likeliest = max(result.branches, key=lambda branch: branch.probability)
    calls = [c for c in likeliest.calls if c.function == "update_t1"]
    # The first call takes the prior and the first wait the page lowers.
    beliefs = [tuple(calls[0].inputs[1:])] + [tuple(c.answer) for c in calls]
    text = tutorial_page("adaptive_calibration.rst").read_text()
    shots = []
    for k, call in enumerate(calls):
        bit, shape, rate, wait_ns = call.inputs
        before = beliefs[k]
        # Each shot waited the wait the last answer gave, and the estimator
        # moved as the calibration module's update moves it for that readout.
        assert (shape, rate) == before[:2] and abs(wait_ns - before[2]) < 1.0
        assert bit == [likeliest.levels[k]]
        moved = cal.adaptive_t1_update(
            shape, rate, bit[0], wait_ns, error_1to0=0.11, error_0to1=0.14
        )
        assert np.allclose(moved, call.answer[:2], rtol=1e-12)
        shots.append((wait_ns, bit[0]))
        # The page prints this row.
        t1_us, wait_us = call.answer[1] / call.answer[0] / 1000, call.answer[2] / 1000
        assert f"{t1_us:8.1f} µs  {wait_us:7.1f} µs" in text, (t1_us, wait_us)
    # What the page says: along this branch each readout found the qubit
    # decayed, so the estimate falls and the next wait shortens.
    assert all(level == 0 for _, level in shots)
    estimates = [b / a / 1000 for a, b, _ in beliefs]
    waits = [w / 1000 for _, _, w in beliefs]
    assert all(x > y for x, y in zip(estimates, estimates[1:], strict=False))
    assert all(x > y for x, y in zip(waits[1:], waits[2:], strict=False))
    model_t1 = page["system"].physical_qudits[page["qubit"].index].t1_us
    t1_us = np.linspace(4, 420, 209)
    curves = [_t1_density(a, b, t1_us) for a, b, _ in beliefs]
    peak = max(c.max() for c in curves)
    longest = max(w for w, _ in shots) / 1000
    longest = max(longest, *waits)

    count = len(beliefs)
    for k in range(count):

        def figure(p, k=k):
            fig = plt.figure(figsize=(WIDTH_IN, 3.25))
            grid = fig.add_gridspec(2, 1, height_ratios=(4, 1.35), hspace=0.42)
            ax = fig.add_subplot(grid[0])
            ax.spines[["top", "right", "left"]].set_visible(False)
            ax.spines["bottom"].set_color(p.rule)
            ax.set_yticks([])
            ax.grid(False)
            if k:
                ax.plot(t1_us, curves[k - 1] / peak, color=p.muted, lw=1.1, ls=(0, (1, 1.6)))
            ax.fill_between(t1_us, 0, curves[k] / peak, color=p.drive, alpha=p.fill_alpha, lw=0)
            ax.plot(t1_us, curves[k] / peak, color=p.drive, lw=1.6)
            x = estimates[k]
            ax.plot([x, x], [0, 1.06], color=p.drive, lw=1.1)
            ax.text(
                x + 4, 1.06, f"estimate {exact(x)} µs", color=p.drive, fontsize=8.5, va="center"
            )
            # Above the distributions and the estimate's label.
            ax.plot([model_t1, model_t1], [0, 1.2], color=p.text, lw=1.0, ls=(0, (1, 2)))
            ax.text(
                model_t1 + 4,
                1.2,
                f"model's T1 {model_t1:g} µs",
                color=p.text,
                fontsize=8,
                va="center",
            )
            if k:
                # On the dotted tail, where it lies above the new distribution.
                at = int(0.62 * len(t1_us))
                end_label(
                    ax,
                    t1_us[at],
                    curves[k - 1][at] / peak,
                    "before this shot",
                    p.muted,
                    dx=0,
                    dy=5,
                    va="bottom",
                )
            ax.set_xlim(0, t1_us[-1])
            ax.set_ylim(0, 1.15)
            ax.set_xlabel("T1 (µs): the estimator's distribution")
            strip = fig.add_subplot(grid[1])
            strip.axis("off")
            gap = 0.04 * longest
            width = sum(w / 1000 for w, _ in shots) + waits[-1] + gap * (len(shots) + 1)
            strip.set_xlim(-gap, width)
            strip.set_ylim(-1.1, 1.0)
            # The shots taken so far, then the next wait: the estimator's answer.
            left = 0.0
            for j in range(k + 1):
                w = waits[j]
                if j < k:
                    strip.add_patch(
                        Rectangle((left, -0.25), w, 0.5, color=p.classical, alpha=0.35, lw=0)
                    )
                    strip.text(
                        left + w / 2,
                        0.42,
                        f"shot {j + 1}: wait {exact(w)} µs",
                        color=p.text,
                        fontsize=8,
                        ha="center",
                    )
                    strip.text(
                        left + w / 2,
                        -0.45,
                        f"read {shots[j][1]}",
                        color=p.readout,
                        fontsize=8,
                        ha="center",
                        va="top",
                    )
                else:
                    strip.add_patch(
                        Rectangle(
                            (left, -0.25),
                            w,
                            0.5,
                            fill=False,
                            ec=p.classical,
                            lw=0.9,
                            ls=(0, (2, 1.5)),
                        )
                    )
                    strip.text(
                        left + w / 2,
                        0.42,
                        f"next wait {exact(w)} µs",
                        color=p.muted,
                        fontsize=8,
                        ha="center",
                    )
                left += w + gap
            return fig

        if k == 0:
            moment = "Before any shot"
            say = (
                f"the prior puts the estimate at {exact(estimates[0])} microseconds, and the "
                f"first shot waits {exact(waits[0])}"
            )
        else:
            moment = f"After shot {k}"
            say = (
                f"shot {k} waited {exact(waits[k - 1])} microseconds and read "
                f"{shots[k - 1][1]}, so the distribution moves toward shorter T1: the estimate "
                f"falls from {exact(estimates[k - 1])} to {exact(estimates[k])} "
                f"microseconds and the next wait is {exact(waits[k])}"
            )
        alt = (
            f"{moment} along the likeliest branch of the three-shot simulation: {say}. The "
            "estimator's distribution over T1 is drawn against T1, with the model qubit's "
            f"{model_t1:g} microseconds marked, and the shots' waits below it."
        )
        save_themed(
            figure,
            f"adaptive_steps-step{k + 1:02d}",
            title=f"The estimate, step {k + 1} of {count}: {moment[0].lower() + moment[1:]}",
            desc=alt,
        )


def adaptive_runs() -> None:
    saved = json.loads((_BENCHMARKS / "adaptive_t1_estimates.json").read_text())
    bench = runpy.run_path(str(_BENCHMARKS / "calibration_protocol.py"), run_name="figure")
    clock = bench["CLOCK"]
    qs = bench["_att_target"]()
    scheduled = pulse.compile(
        bench["att_paper"], quantum_system=qs, control_system=bench["P"]["control_system"]
    ).lower(qs.qudits[0])
    count = saved["trajectories"]
    # The run of adaptive_t1_estimates.py: its kernel, system, shots and seed.
    result = pulse.simulate(
        scheduled,
        shots_count=count,
        seed=saved["seed"],
        branches="sampled",
        readout="model",
        levels=2,
    )
    runs, weights = [], []
    for branch in result.branches:
        answers = [c.answer for c in branch.calls if c.function == "adaptive_t1"]
        runs.append([b / a / clock / 1e3 for a, b, _ in answers])
        weights.append(round(branch.probability * count))
    runs = np.array(runs)
    shots = runs.shape[1]
    assert shots == saved["quantum_system"]["adaptive_shots"] and sum(weights) == count
    # The picture holds the histogram: after the last shot the runs give the
    # JSON's estimates, its median and its 68% spread.
    finals = np.repeat(runs[:, -1], weights)
    assert np.allclose(finals, saved["estimates_us"], rtol=1e-9)
    every = np.repeat(runs, weights, axis=0)
    prior = saved["quantum_system"]["prior_shape_and_mean_t1_us"]
    first = prior[1] / prior[0]
    every = np.hstack([np.full((count, 1), first), every])
    median = np.median(every, axis=0)
    lo, hi = np.quantile(every, [0.16, 0.84], axis=0)
    assert abs(median[-1] - saved["median_t1_us"]) < 1e-9
    assert np.allclose([lo[-1], hi[-1]], saved["spread_16_84_us"], rtol=1e-9)
    true_t1 = saved["quantum_system"]["t1_us"]
    one = np.concatenate([[first], runs[0]])
    x = np.arange(shots + 1)
    at10 = 10

    def figure(p):
        fig, ax = plot_axes(p, height_in=2.7)
        ax.fill_between(x, lo, hi, color=p.drive, alpha=p.fill_alpha, lw=0)
        ax.plot(x, median, color=p.drive, lw=1.7)
        ax.plot(x, one, color=p.q, lw=1.1, ls=(0, (4, 2)), marker="s", ms=2.4, mec="none")
        ax.axhline(true_t1, color=p.text, lw=1.0, ls=(0, (1, 2)))
        ax.text(
            0.5 * shots,
            true_t1 + 4,
            f"model T1 {true_t1:g} µs",
            color=p.text,
            fontsize=8,
            ha="center",
            va="bottom",
        )
        end_label(ax, x[-1], median[-1], f"median {fixed(median[-1], 0)} µs", p.drive, dx=5)
        end_label(
            ax,
            x[-1],
            hi[-1],
            f"middle 68%: {fixed(lo[-1], 0)} to {fixed(hi[-1], 0)}",
            p.drive,
            dx=5,
            dy=4,
        )
        end_label(ax, x[-1], one[-1], f"one run: {fixed(one[-1], 0)} µs", p.q, dx=5)
        ax.set_xlim(0, shots)
        ax.set_ylim(0, max(hi.max(), one.max()) * 1.08)
        ax.set_xticks([0, 10, 20, 30, 40, 50])
        ax.set_xlabel("shots so far")
        ax.set_ylabel("T1 estimate (µs)")
        return fig

    alt = (
        f"The T1 estimate after each of the {shots} shots of the {count} simulated runs behind "
        f"the histogram, on the model qubit with a T1 of {true_t1:g} microseconds, from the "
        f"prior's {first:g}. After {at10} shots their middle 68% spans {fixed(lo[at10], 0)} to "
        f"{fixed(hi[at10], 0)} microseconds; after {shots} it has narrowed to {fixed(lo[-1], 0)} "
        f"to {fixed(hi[-1], 0)}, around a median of {fixed(median[-1], 0)}. One run, dashed, "
        f"ends at {fixed(one[-1], 0)}."
    )
    save_themed(figure, "adaptive_runs", title="400 adaptive runs, shot by shot", desc=alt)


def main() -> None:
    page = page_namespace("adaptive_calibration.rst")
    adaptive_steps(page)
    adaptive_runs()
    plt.close("all")


if __name__ == "__main__":
    main()
