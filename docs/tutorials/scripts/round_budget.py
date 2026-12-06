# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Breaking a Feedback Round into Its Stages: the code of the tutorial, as one script.

https://nvidia.github.io/cudaq-pulse/targets/transmons/tutorials/round_budget.html

Generated from docs/targets/transmons/tutorials/round_budget.rst by tools/tutorial-scripts.py: edit
the page, not this file.
"""

# %% A round with a decoder
import cudaq_pulse as pulse
from cudaq_pulse.quantum_systems.transmon import CZ_LAYERS


@pulse.classical(
    link="decoder",
    min_latency_ns=300,
    nominal_latency_ns=400,
    max_latency_ns=500,
)
def decode(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


def qpu(feedback_ns):
    """transmon_surface17 under a controller with this much feedback
    latency."""
    control_system = pulse.ControlSystem(
        controllers=[
            pulse.Controller(feedback_latency_cycles=round(2 * feedback_ns))
        ],
        links={"decoder": pulse.Link(feedback_ns=50)},
    )
    return pulse.quantum_system("transmon_surface17").replace(
        control_system=control_system
    )


system = qpu(100)
names = {q.index: q.label for q in system.physical_qudits.values()}
cz_ns = max(
    c.get_calibration(pulse.gates.CZ).duration_ns for c in system.couplings
)


@pulse.kernel
def corrected(timeout_ns: int, ancilla, *data):
    a = get_drive_line(ancilla)
    r = get_readout_line(ancilla)
    lines = [get_drive_line(q) for q in data]
    half = a.get_calibration(pulse.gates.X90)

    drive(a, half)
    for line in lines:
        sync(a, line)
        wait(a, cz_ns * pulse.ns)
        wait(line, cz_ns * pulse.ns)
        sync(a, line)
    drive(a, half)

    sync(a, r)
    outcome = readout(r, r.get_calibration(pulse.gates.READOUT))
    in_time, answer = decode.submit([outcome]).result(
        timeout=timeout_ns * pulse.ns
    )
    sync(a, r, *lines)
    if answer if in_time else outcome:
        drive(lines[0], lines[0].get_calibration(pulse.gates.X))


def round_on(system, timeout_ns):
    """The round, lowered for Z2 and its data qubits on *system*."""
    ancilla = system.qudit("Z2")
    data = [
        system.qudit(names[d])
        for layer in CZ_LAYERS
        for a, d in layer
        if a == ancilla.index
    ]
    return pulse.compile(corrected, quantum_system=system).lower(
        timeout_ns, ancilla, *data
    )


program = round_on(system, 1000)
print(float(program.duration), "ns")  # 1862.5 ns


# %% The round's stages
clock = system.clock_ghz
events = list(program.schedule)
z2 = system.qudit("Z2").index
z2_pulses = [e for e in events if e.kind == "drive" and e.qudit == z2]
z2_waits = [e for e in events if e.kind == "wait" and e.qudit == z2]
measured = next(e for e in events if e.kind == "readout")
flip = next(e for e in events if e.kind == "drive" and e.qudit != z2)
call = program.classical_report()[0]

stages = {
    "turn Z2 to the X basis": (z2_pulses[0].start, z2_pulses[0].end),
    "four CZs": (z2_waits[0].start, z2_waits[-1].end),
    "turn Z2 back": (z2_pulses[1].start, z2_pulses[1].end),
    "read Z2 out": (measured.start, measured.end),
    "feedback latency": (measured.end, call.submit_cycles),
    "decoder's answer": (call.submit_cycles, call.due_cycles),
    "correction": (flip.start, flip.end),
}
for stage, (start, end) in stages.items():
    print(f"{stage:23} {(end - start) / clock:7.1f} ns")
print(
    f"{'the round':23} "
    f"{sum(end - start for start, end in stages.values()) / clock:7.1f} ns"
)

# Prints:
#   turn Z2 to the X basis     40.0 ns
#   four CZs                  392.0 ns
#   turn Z2 back               40.0 ns
#   read Z2 out               200.0 ns
#   feedback latency          100.0 ns
#   decoder's answer         1050.5 ns
#   correction                 40.0 ns
#   the round                1862.5 ns


# %% The deadline
print(program.timing)
print("slack:", call.slack_cycles, "cycles")

# Prints:
#   exact: no point where timing can move
#   reserved for answers, part of the schedule:
#     decode: 2101 cycles from submit to answer
#   slack: 0 cycles


# %% What each latency costs
lengths = {}
for feedback_ns in (100, 200, 400):
    for timeout_ns in (1000, 600, 400):
        lengths[feedback_ns, timeout_ns] = float(
            round_on(qpu(feedback_ns), timeout_ns).duration
        )
        print(
            f"feedback {feedback_ns} ns, timeout {timeout_ns} ns: "
            f"{lengths[feedback_ns, timeout_ns]:g} ns"
        )

# Prints:
#   feedback 100 ns, timeout 1000 ns: 1862.5 ns
#   feedback 100 ns, timeout 600 ns: 1462.5 ns
#   feedback 100 ns, timeout 400 ns: 1262.5 ns
#   feedback 200 ns, timeout 1000 ns: 1962.5 ns
#   feedback 200 ns, timeout 600 ns: 1562.5 ns
#   feedback 200 ns, timeout 400 ns: 1362.5 ns
#   feedback 400 ns, timeout 1000 ns: 2162.5 ns
#   feedback 400 ns, timeout 600 ns: 1762.5 ns
#   feedback 400 ns, timeout 400 ns: 1562.5 ns
