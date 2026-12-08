# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A DRAG x90 built from ``derivative()`` and a readout built from a probe
and its acquisition windows.

The x90 is a raised-cosine envelope with its own exact time derivative on Q,
``amp * envelope + 1j * beta * derivative(envelope)``: DRAG for any shape,
written with the operators on waveforms. The readout is ``probe()``, the
pulse the readout line plays, and ``acquire()``, a window of the signal the
line receives, anchored to the probe by an offset, integrated against
weights given as I and Q, and discriminated by a threshold on I.

It prints the x90's samples as a controller plays them, and the probe and
its window as a backend reads them from ``ScheduledKernel.detail()``, and
checks both against what they are written to be.
"""

import math

import cudaq_pulse as pulse
import numpy as np
from cudaq_pulse.controller import sample_waveform

X90_CYCLES = 40


@pulse.kernel
def x90_then_measure(qudit, amp: float, beta: float, threshold: float):
    """A DRAG x90 on the qudit's drive line, then a probe of 400 cycles and
    a window of 320 cycles starting 64 cycles into it."""
    drive_line = get_drive_line(qudit)
    envelope = cosine(X90_CYCLES, 1.0)
    drive(drive_line, amp * envelope + 1j * beta * derivative(envelope))
    readout_line = get_readout_line(qudit)
    sync(drive_line, readout_line)
    p = probe(readout_line, square(400, 0.05))
    weights = (square(320, 1.0), square(320, 0.0))
    return acquire(p, 64, weights, ((0.0, 0.0, threshold), (1.0, 0.0, 0.0)))


def main():
    qs = pulse.quantum_system("transmon_surface17")
    amp, beta, threshold = 0.21, -0.35, 0.002
    program = pulse.compile(x90_then_measure, quantum_system=qs).lower(
        qs.qudits[0], amp, beta, threshold
    )
    detail = program.detail()
    (window,) = detail.acquisitions
    probe_pulse = window.probe

    # The detail's record of a drive is that of the probe: a pulse.
    (x90,) = [
        event
        for event in detail.events
        if isinstance(event, type(probe_pulse)) and event.kind == "drive"
    ]
    assert x90.waveform is not None
    samples = sample_waveform(x90.waveform, X90_CYCLES, at=0.5)
    print(f"x90: {x90.duration_cycles} cycles from cycle {x90.start_cycles}")
    for k in (0, 10, 20, 30, 39):
        print(f"  sample {k:2d}: I {samples[k].real:+.6f}  Q {samples[k].imag:+.6f}")
    # I is amp times the raised cosine, Q beta times its slope per cycle.
    t = np.arange(X90_CYCLES) + 0.5
    cosine_samples = 0.5 * (1 - np.cos(2 * math.pi * t / X90_CYCLES))
    slope = math.pi / X90_CYCLES * np.sin(2 * math.pi * t / X90_CYCLES)
    assert np.allclose(samples.real, amp * cosine_samples, rtol=0, atol=1e-12)
    assert np.allclose(samples.imag, beta * slope, rtol=0, atol=1e-12)

    assert probe_pulse.frequency_hz is not None
    print(
        f"probe: {probe_pulse.duration_cycles} cycles from cycle {probe_pulse.start_cycles} "
        f"on line {probe_pulse.line} ({detail.lines[probe_pulse.line]['role']}), "
        f"at {probe_pulse.frequency_hz / 1e9:.4f} GHz"
    )
    print(
        f"window: {window.window_cycles} cycles from cycle {window.window_start_cycles} "
        f"({window.offset_cycles} after the probe starts), levels {window.levels}"
    )
    assert probe_pulse.kind == "probe" and probe_pulse.duration_cycles == 400
    assert probe_pulse.start_cycles >= x90.start_cycles + x90.duration_cycles
    assert window.window_start_cycles == probe_pulse.start_cycles + 64
    assert window.window_cycles == 320
    assert window.levels == ((0.0, 0.0, threshold), (1.0, 0.0, 0.0))
    weights = sample_waveform(window.weights, window.window_cycles)
    assert np.abs(weights - 1.0).max() == 0.0

    # A new threshold and new DRAG numbers are a rebind: nothing compiles again.
    again = program.rebind({"beta": 0.1, "threshold": -0.004})
    assert again.detail().acquisitions[0].levels[0] == (0.0, 0.0, -0.004)
    print("rebound threshold:", again.detail().acquisitions[0].levels[0][2])


if __name__ == "__main__":
    main()
