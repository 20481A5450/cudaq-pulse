#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sweep benchmark: one swept ``pulse.simulate`` against a loop of single ones.

Simulates the Rabi kernel of the getting-started page over ``--members``
amplitudes twice: as a Python loop of one ``pulse.simulate`` per amplitude,
and as one call with the array of amplitudes, whose members run stacked on
the CPU backend. Each is timed ``--repeats`` times, with the propagator
cache cleared before each run, and the best time kept. The rows print both
times and the loop's time over the sweep's, and check that the two give the
same density matrices to the integrator's tolerance.

Only the ratio is meant to be read: no machine's timings are quoted, and
nothing is gated. This measures, it does not fail a build (unless the two
disagree).

Usage:
  python benchmarks/simulation/sweep_batching.py [--members 41 401] [--repeats 3] [--json]
"""

from __future__ import annotations

import argparse
import json
import time

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.runtime import _propagate


@pulse.kernel
def rabi(qudit, amplitude: float):
    drive_line = get_drive_line(qudit)
    readout_line = get_readout_line(qudit)
    flip = gaussian(duration=32 * pulse.ns, amplitude=amplitude, sigma=8 * pulse.ns)
    drive(drive_line, flip)
    sync(drive_line, readout_line)
    return readout(readout_line, square(300 * pulse.ns, 0.05))


def _best(run, repeats: int) -> tuple[float, object]:
    best, result = float("inf"), None
    for _ in range(repeats):
        _propagate.clear_cache()
        start = time.perf_counter()
        result = run()
        best = min(best, time.perf_counter() - start)
    return best, result


def _positive_int(raw: str) -> int:
    value = int(raw)
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be at least 1, got {value}")
    return value


def main() -> None:
    parser = argparse.ArgumentParser(
        description="A swept pulse.simulate against a loop of single ones",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--members",
        type=_positive_int,
        nargs="+",
        default=[41, 401],
        help="Numbers of amplitudes to sweep, one row each.",
    )
    parser.add_argument(
        "--repeats",
        type=_positive_int,
        default=3,
        help="Timed runs of each; the best is kept.",
    )
    parser.add_argument(
        "--json", action="store_true", default=False, help="Print the rows as JSON."
    )
    args = parser.parse_args()

    qubit = pulse.quantum_system("transmon_surface17").qudits[0]
    pulse.simulate(rabi, qubit, 0.16)  # compiled and warmed before any timing
    rows = []
    for members in args.members:
        amplitudes = np.linspace(0.0, 0.4, members)
        loop_s, looped = _best(
            lambda a=amplitudes: [pulse.simulate(rabi, qubit, x) for x in a], args.repeats
        )
        sweep_s, swept = _best(lambda a=amplitudes: pulse.simulate(rabi, qubit, a), args.repeats)
        each = np.array([r.density_matrix for r in looped])
        difference = float(np.abs(swept.density_matrix - each).max())
        assert difference < 1e-9, f"the sweep differs from the loop by {difference:.1e}"
        rows.append(
            {
                "members": members,
                "loop_s": loop_s,
                "sweep_s": sweep_s,
                "loop_over_sweep": loop_s / sweep_s,
                "max_difference": difference,
            }
        )
    if args.json:
        print(json.dumps(rows, indent=2))
        return
    print(
        f"{'members':>8} {'loop (s)':>10} {'sweep (s)':>10} {'loop / sweep':>13} {'max |diff|':>11}"
    )
    for row in rows:
        print(
            f"{row['members']:8d} {row['loop_s']:10.3f} {row['sweep_s']:10.3f}"
            f" {row['loop_over_sweep']:12.2f}x {row['max_difference']:11.1e}"
        )


if __name__ == "__main__":
    main()
