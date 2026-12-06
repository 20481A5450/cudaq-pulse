# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The check of a program that holds a coupling line reads a long kept loop
from a few of its rounds: random programs with coupling lines, measured
branches and long kept loops are checked against random controller limits
as the check of every execution checks them, violation for violation."""

from __future__ import annotations

import random

import cudaq_pulse as pulse
import cudaq_pulse._coupling_limits as coupling_limits
import pytest
from cudaq_pulse.controller import CouplingLine, ReadoutLine
from cudaq_pulse.ops import (
    drive,
    get_coupling_line,
    get_drive_line,
    get_readout_line,
    readout,
    square,
)
from cudaq_pulse.quantum_systems import Coupling, PhysicalQudit
from cudaq_pulse.quantum_systems.tuning import ExchangeControl, FluxTuning

_TUNING = FluxTuning(ec_hz=1.65e8, ej_max_hz=2.6e10, asymmetry=0.47, idle_flux=0.0)
_EXCHANGE = ExchangeControl(
    unit="flux_quantum", amplitudes=(-0.4, 0.0, 0.4), exchange_hz=(9.0e6, 4.0e6, 9.0e6)
)


def _system(*controllers):
    return pulse.quantum_system(
        name="pair",
        qudits={
            i: PhysicalQudit(
                i, 5.0e9 + 1.0e8 * i, 50.0, 30.0, anharmonicity_hz=-3.0e8, tuning=_TUNING
            )
            for i in range(2)
        },
        couplings=[Coupling((0, 1), 4.0e6, control=_EXCHANGE)],
        clock_ghz=1.0,
        control_system=pulse.ControlSystem(controllers=list(controllers)),
    )


# Lines: 0 the coupling line of qudit 0, 1 the drive line of qudit 1, 2 its
# readout line, 3 the drive line of qudit 0.
COUPLING, DRIVE, READOUT, OTHER = range(4)
POLICIES = ("asap", "alap", "rcp")


def _op(rng: random.Random, depth: int) -> tuple:
    kinds = ["couple", "couple", "couple", "drive", "wait", "sync", "readout", "phase"]
    if depth < 2:
        kinds += ["if", "loop"]
    kind = rng.choice(kinds)
    if kind == "couple":
        return ("couple", rng.choice([8, 16, 32]), rng.choice([0.1, -0.2, 0.31, 0.6, "x"]))
    if kind == "drive":
        return ("drive", rng.choice([DRIVE, OTHER]), rng.choice([16, 24]))
    if kind == "wait":
        return ("wait", rng.choice([COUPLING, DRIVE]), rng.choice([4, 12]))
    if kind == "sync":
        return ("sync",)
    if kind == "phase":
        return ("phase", rng.choice([0.5, 1.0]))
    if kind == "readout":
        return ("readout", rng.choice([16, 32]))
    if kind == "if":
        then = tuple(_op(rng, depth + 1) for _ in range(rng.randrange(1, 3)))
        other = tuple(_op(rng, depth + 1) for _ in range(rng.randrange(0, 2)))
        return ("if", rng.choice([16, 32]), then, other)
    body = tuple(_op(rng, depth + 1) for _ in range(rng.randrange(1, 4)))
    return ("loop", rng.choice([3, 70, 70, 100]), body)


def _program(rng: random.Random) -> tuple:
    program = [_op(rng, 1) for _ in range(rng.randrange(0, 2))]
    # A long kept loop, of coupling pulses alone or with others.
    if rng.random() < 0.3:
        body = tuple(_op(rng, 2) for _ in range(rng.randrange(1, 4)))
        body = tuple(op for op in body if op[0] in ("couple", "wait")) or (("couple", 16, 0.2),)
    else:
        body = tuple(_op(rng, 1) for _ in range(rng.randrange(1, 5)))
    program.append(("loop", rng.choice([70, 100, 1000]), body))
    program.extend(_op(rng, 1) for _ in range(rng.randrange(0, 2)))
    return tuple(program)


def _lines(item: tuple, indent: int, out: list[str], names: list[int]) -> None:
    pad = "    " * indent
    kind = item[0]
    if kind == "couple":
        amplitude = "x" if item[2] == "x" else item[2]
        out.append(f"{pad}drive(c, square({item[1]}, {amplitude}))")
    elif kind == "phase":
        out.append(f"{pad}shift_phase(d.tone, {item[1]})")
    elif kind == "drive":
        line = "d" if item[1] == DRIVE else "e"
        out.append(f"{pad}drive({line}, gaussian({item[2]}, 0.1, {item[2] / 4}))")
    elif kind == "wait":
        out.append(f"{pad}wait({'c' if item[1] == COUPLING else 'd'}, {item[2]})")
    elif kind == "sync":
        out.append(f"{pad}sync(c, d)")
    elif kind == "readout":
        out.append(f"{pad}readout(r, square({item[1]}, 0.05))")
    elif kind == "if":
        names.append(len(names))
        m = f"m{names[-1]}"
        out.append(f"{pad}{m} = readout(r, square({item[1]}, 0.05))")
        out.append(f"{pad}if {m}:")
        for inner in item[2]:
            _lines(inner, indent + 1, out, names)
        if item[3]:
            out.append(f"{pad}else:")
            for inner in item[3]:
                _lines(inner, indent + 1, out, names)
    else:
        out.append(f"{pad}for _ in range({item[1]}):")
        for inner in item[2]:
            _lines(inner, indent + 1, out, names)


def _kernel(program: tuple, folder, seed: int):
    """The kernel of *program*, written as source (a kernel is traced from it)."""
    import importlib.util

    out = [
        "from cudaq_pulse import kernel",
        "from cudaq_pulse.ops import (drive, gaussian, get_coupling_line, get_drive_line,",
        "    get_readout_line, readout, shift_phase, square, sync, wait)",
        "",
        "",
        "@kernel",
        "def fuzzed(a, b, x: float):",
        "    c = get_coupling_line(a)",
        "    d = get_drive_line(b)",
        "    r = get_readout_line(b)",
        "    e = get_drive_line(a)",
    ]
    names: list[int] = []
    for item in program:
        _lines(item, 1, out, names)
    path = folder / f"fuzzed_{seed}.py"
    path.write_text("\n".join(out) + "\n")
    spec = importlib.util.spec_from_file_location(f"fuzzed_{seed}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fuzzed


def _controller(rng: random.Random):
    line = {}
    if rng.random() < 0.6:
        line["amplitude_per_volt"] = rng.choice([0.5, 1.0])
        line["max_volts"] = rng.choice([0.5, 1.0])
        if rng.random() < 0.7:
            line["max_volts_per_ns"] = rng.choice([0.05, 0.3, 1.0])
    if rng.random() < 0.3:
        line["min_idle_cycles"] = rng.choice([0, 8])
    if rng.random() < 0.3:
        line["min_pulse_cycles"] = rng.choice([8, 16])
    if rng.random() < 0.2:
        line["waveform_memory_samples"] = rng.choice([40, 400])
    if rng.random() < 0.2:
        line["cycles_per_timestep"] = rng.choice([4, 8])
    limits: dict = {}
    if rng.random() < 0.5:
        limits["max_pulses"] = rng.choice([4, 50, 10**6])
    if rng.random() < 0.3:
        limits["min_pulse_cycles"] = rng.choice([12, 20])
    if rng.random() < 0.2:
        limits["max_pulse_cycles"] = 24
    if rng.random() < 0.3:
        limits["instruction_cycles"] = 4
        limits["min_idle_cycles"] = rng.choice([4, 24])
    if rng.random() < 0.3:
        limits["waveform_memory_samples"] = rng.choice([60, 2000])
        if rng.random() < 0.5:
            limits["waveform_memory"] = "shared"
    if rng.random() < 0.4:
        limits["feedback_latency_cycles"] = rng.choice([8, 40])
    if rng.random() < 0.15:
        limits["max_program_duration"] = rng.choice([500, 10**9])
    if rng.random() < 0.2:
        limits["supports"] = rng.choice([["readout", "wait", "loop"], ["play", "readout", "loop"]])
    if rng.random() < 0.2:
        limits["cycles_per_timestep"] = 4
    shape = rng.random()
    if shape < 0.25:
        # Two controllers: the drive and readout of qudit 1 on the first.
        supports = rng.choice([None, ["play", "readout", "wait", "loop"]])
        first = pulse.Controller(
            drive_lines=[1],
            readout_lines=[1],
            supports=supports,
            max_pulses=limits.get("max_pulses"),
        )
        limits.pop("supports", None)
        second = pulse.Controller(drive_lines=[0], **limits).with_coupling_lines(
            [CouplingLine(0, **line)]
        )
        return (first, second)
    if shape < 0.4:
        limits["clock_ghz"] = rng.choice([0.5, 2.0])
    return (
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1], **limits).with_coupling_lines(
            [CouplingLine(0, **line)]
        ),
    )


def _checked(kernel, controllers: tuple, policy: str) -> list:
    """What the check finds of *kernel* for *controllers*, called with an
    amplitude a call gives that fits and with one that may not."""
    qs = _system(*controllers)
    out: list = []
    try:
        compiled = pulse.compile(kernel, quantum_system=qs, schedule=policy, unroll_threshold=0)
        for value in (0.2, 0.9):
            try:
                lowered = compiled.lower(*qs.qudits, value)
                out.append(["checked", *pulse.controller.check(lowered)])
            except pulse.controller.ControllerLimitError as error:
                out.append(["refused", *error.violations])
    except pulse.controller.ControllerLimitError as error:
        out.append(["refused", *error.violations])
    except (pulse.UnsupportedError, pulse.CompilationError, ValueError) as error:
        out.append(["error", type(error).__name__, str(error)])
    return out


def _compare(seeds: range, folder) -> tuple[int, int]:
    """Checks each seed's program both ways; how many were compared and how
    many of those the summary read."""
    summarized = 0
    compared = 0
    made = coupling_limits._violations_of

    def counting(lowered, source, *args):
        nonlocal summarized
        found = made(lowered, source, *args)
        summarized += isinstance(source, coupling_limits._Summary)
        return found

    coupling_limits._violations_of = counting
    try:
        for seed in seeds:
            rng = random.Random(seed)
            program = _program(rng)
            controllers = _controller(rng)
            policy = rng.choice(POLICIES)
            kernel = _kernel(program, folder, seed)
            coupling_limits._SUMMARIZE = True
            before = summarized
            fast = _checked(kernel, controllers, policy)
            took = summarized > before
            coupling_limits._SUMMARIZE = False
            slow = _checked(kernel, controllers, policy)
            assert fast == slow, (seed, program, controllers, policy)
            compared += 1
            summarized = before + took
    finally:
        coupling_limits._SUMMARIZE = True
        coupling_limits._violations_of = made
    return compared, summarized


@pytest.mark.level1
def test_the_summary_finds_what_every_execution_finds(tmp_path):
    compared, summarized = _compare(range(60), tmp_path)
    assert summarized >= compared // 2, (compared, summarized)


@pytest.mark.level2
def test_the_summary_finds_what_every_execution_finds_on_many_programs(tmp_path):
    compared, summarized = _compare(range(60, 1060), tmp_path)
    assert summarized >= compared // 2, (compared, summarized)


@pulse.kernel
def _fallback(a, b, x: float):
    c = get_coupling_line(a)
    d = get_drive_line(b)
    r = get_readout_line(b)
    q = get_readout_line(a)
    m = readout(r, square(16, 0.05))
    readout(q, square(16, 0.05))
    if m:
        for _ in range(10):
            readout(q, square(16, 0.05))
            readout(r, square(16, 0.05))
            drive(d, square(16, 0.3))
            drive(c, square(16, 0.6))
    else:
        drive(c, square(50000, 0.1))


_SLEW = {"amplitude_per_volt": 1.0, "max_volts": 1.0, "max_volts_per_ns": 0.05}


@pytest.mark.parametrize("shared", [True, False])
@pytest.mark.parametrize("slew", [True, False])
@pytest.mark.parametrize("shortest", [0, 20])
def test_check_for_another_controller_lists_what_compiling_for_it_lists(shared, slew, shortest):
    # A shared feedline's violation comes first, then the plain lines'
    # (pulses shorter than *shortest*), the coupling line's, and a drive
    # line's slew last, in both lists.
    permissive = pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])
    other = pulse.Controller(
        drive_lines=[0, 1],
        readout_lines=[ReadoutLine([0, 1], max_concurrent_tones=1)] if shared else [0, 1],
        max_slew_per_ns=0.05 if slew else None,
        max_pulses=50,
        min_pulse_cycles=shortest,
    ).with_coupling_lines([CouplingLine(0, **_SLEW)])
    here = _system(permissive.with_coupling_lines([CouplingLine(0)]))
    lowered = pulse.compile(_fallback, quantum_system=here, unroll_threshold=0).lower(
        *here.qudits, 0.1
    )
    there = _system(other)
    with pytest.raises(pulse.controller.ControllerLimitError) as raised:
        pulse.compile(_fallback, quantum_system=there, unroll_threshold=0).lower(*there.qudits, 0.1)
    listed = list(raised.value.violations)
    assert any("(coupling of qudit 0)" in v for v in listed)
    assert list(pulse.controller.check(lowered, other)) == listed


def _ordered_controller(rng: random.Random):
    """A controller of random limits, with a shared readout line or not."""
    line: dict = {}
    if rng.random() < 0.7:
        line["amplitude_per_volt"] = rng.choice([0.5, 1.0])
        line["max_volts"] = rng.choice([0.5, 1.0])
        if rng.random() < 0.7:
            line["max_volts_per_ns"] = rng.choice([0.05, 0.3, 1.0])
    if rng.random() < 0.3:
        line["min_idle_cycles"] = rng.choice([0, 8])
    if rng.random() < 0.3:
        line["min_pulse_cycles"] = rng.choice([8, 16])
    if rng.random() < 0.2:
        line["waveform_memory_samples"] = rng.choice([40, 400])
    limits: dict = {}
    if rng.random() < 0.6:
        limits["max_pulses"] = rng.choice([4, 50, 300, 10**6])
    if rng.random() < 0.5:
        limits["max_slew_per_ns"] = rng.choice([0.01, 0.05, 0.5])
    if rng.random() < 0.3:
        limits["min_pulse_cycles"] = rng.choice([12, 20])
    if rng.random() < 0.2:
        limits["max_pulse_cycles"] = 24
    if rng.random() < 0.3:
        limits["waveform_memory_samples"] = rng.choice([60, 2000])
    readouts: list = [0, 1]
    if rng.random() < 0.6:
        readouts = [ReadoutLine([0, 1], max_concurrent_tones=rng.choice([1, 1, 2]))]
    return pulse.Controller(
        drive_lines=[0, 1], readout_lines=readouts, **limits
    ).with_coupling_lines([CouplingLine(0, **line)])


def _ordered_kernel(seed: int, folder):
    """A random program of *seed* with readouts on both qudits, some at once
    on the shared line; its controller and schedule policy."""
    import importlib.util

    rng = random.Random(seed)
    program = _program(rng)
    controller = _ordered_controller(rng)
    policy = rng.choice(("asap", "alap", "rcp"))
    body: list[str] = []
    names: list[int] = []
    for item in program:
        _lines(item, 1, body, names)
    lines = []
    for line in body:
        if "readout(r," in line and rng.random() < 0.4:
            pad = line[: len(line) - len(line.lstrip())]
            if rng.random() < 0.5:
                lines.append(line.replace("readout(r,", "readout(q,"))
            else:
                lines += [f"{pad}sync(q, r)", f"{pad}readout(q, square(16, 0.05))", line]
        else:
            lines.append(line)
    if rng.random() < 0.5:
        lines += [
            "    sync(q, r)",
            "    readout(q, square(32, 0.05))",
            "    readout(r, square(32, 0.05))",
        ]
    head = [
        "from cudaq_pulse import kernel",
        "from cudaq_pulse.ops import (drive, gaussian, get_coupling_line, get_drive_line,",
        "    get_readout_line, readout, shift_phase, square, sync, wait)",
        "",
        "",
        "@kernel",
        "def fuzzed(a, b, x: float):",
        "    c = get_coupling_line(a)",
        "    d = get_drive_line(b)",
        "    r = get_readout_line(b)",
        "    e = get_drive_line(a)",
        "    q = get_readout_line(a)",
    ]
    path = folder / f"ordered_{seed}.py"
    path.write_text("\n".join(head + lines) + "\n")
    spec = importlib.util.spec_from_file_location(f"ordered_{seed}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fuzzed, controller, policy


# Programs that never drive their coupling line, checked by the plain check,
# and programs that do, with a shared line's and a plain line's violations.
@pytest.mark.parametrize("seed", [28, 54, 259, 582])
def test_check_lists_a_shared_lines_violation_first_as_compiling_does(seed, tmp_path):
    kernel, controller, policy = _ordered_kernel(seed, tmp_path)
    permissive = pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1])
    here = _system(permissive.with_coupling_lines([CouplingLine(0)]))
    there = _system(controller)
    compared = 0
    for x in (0.2, 0.9):
        try:
            pulse.compile(kernel, quantum_system=there, schedule=policy, unroll_threshold=0).lower(
                *there.qudits, x
            )
            listed: list[str] = []
        except pulse.controller.ControllerLimitError as error:
            listed = list(error.violations)
        lowered = pulse.compile(
            kernel, quantum_system=here, schedule=policy, unroll_threshold=0
        ).lower(*here.qudits, x)
        assert list(pulse.controller.check(lowered, controller)) == listed
        compared += bool(listed)
    assert compared
