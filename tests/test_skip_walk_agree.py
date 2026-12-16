# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The schedule passes give the same schedule, or the same refusal, whether
they leave loop iterations out or walk every one of them.

The passes leave out the iterations of a loop once they repeat, and move what
follows by as much as the iterations left out would have. With
CUDAQ_PULSE_TEST_WALK_LOOPS set as the library loads, they simulate every
iteration instead: none left out, no loop regrouped or peeled for repeating.
The walked side runs in a process of its own. Each program here is scheduled
both ways and gives the same events, or the same refusal, both ways:

- programs that differed (tests/skip_walk_cases/), under the policies and
  limits they differed under and the others;
- a loop that states its period in a loop that states one, as simple as it
  gets (it was refused under every policy);
- random programs of loops that state their period, alone and nested (on the
  inner loop, the outer one or both), over controllers whose lines have
  delays, with calls, readouts and lines held late around them, and a line
  the loop plays on used right after it, under the four policies.
"""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

import pytest
from cudaq_pulse._native import _cudaq_pulse_native as native

POLICIES = ("asap", "alap", "rcp", "alap_rcp")
CASES = Path(__file__).parent / "skip_walk_cases"

# The policy and limits under which each program differed, before the fixes.
_DIFFERED = {
    "s923": ("alap_rcp", {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}),
    "s581": ("rcp", {"max_drives": 2, "max_readouts": 2}),
    "s466": ("alap_rcp", {"max_drives": 2, "max_readouts": 2, "switch_penalty": 1}),
    "s738": ("rcp", {"max_drives": 2, "max_readouts": 1, "readout_latency": 30}),
    "s615": ("alap_rcp", {"max_drives": 2, "max_readouts": 2, "switch_penalty": 4}),
    "s750": ("alap", {}),
    "s686": ("alap_rcp", {"max_drives": 2, "max_readouts": 2, "switch_penalty": 1}),
    "s1312": ("rcp", {"max_drives": 2, "max_readouts": 1, "switch_penalty": 1}),
    "u3064": ("rcp", {"max_drives": 3, "max_readouts": 1}),
    "u3510": ("alap_rcp", {"max_drives": 2, "max_readouts": 1}),
    "t464": ("alap_rcp", {"max_drives": 3, "max_readouts": 2}),
}
_RCP = {"max_drives": 2, "max_readouts": 1, "switch_penalty": 2}


def case_list(name: str) -> list[tuple[str, dict]]:
    """The policy and limits `name` differed under, then the other policies."""
    policy, limits = _DIFFERED[name]
    rcp = limits or _RCP
    others = [(other, rcp if "rcp" in other else {}) for other in POLICIES if other != policy]
    return [(policy, limits), *others]


# A gate on one drive line, scheduled on its own: a phase change, a drive and a phase change.
_DEFINITIONS = """\
  func.func private @h(%amplitude: f64, %l0: !d, %t0: !t) -> (!d, !t)
      attributes {pulse.length_cycles = 40 : i64,
                  pulse.schedule_state = #pulse.schedule_state<timed>} {
    %c = arith.constant 1.5707963267948966 : f64
    %t1 = pulse.shift_phase %t0, %c <{duration_cycles = 0 : i64, start_cycles = 0 : i64}>
        : !t, f64 -> !t
    %n = arith.constant 40 : i64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %amplitude, %z : i64, f64, f64 -> !w
    %l1, %t2 = pulse.drive %l0, %w, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
        : !d, !w, !t -> !d, !t
    %t3 = pulse.shift_phase %t2, %c <{duration_cycles = 0 : i64, start_cycles = 40 : i64}>
        : !t, f64 -> !t
    return %l1, %t3 : !d, !t
  }
"""

_ALIASES = """\
!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
"""

_D, _R, _T, _W = "!d", "!r", "!t", "!w"
Key = tuple[str, int]
State = dict[Key, tuple[str, str]]


def nested(inner: int | None, outer: int | None) -> str:
    """Three rounds of two rounds of a 40-cycle call on one drive line, each loop
    stating `inner` or `outer` where not None."""
    stated = {
        name: "" if period is None else f" {{pulse.period_cycles = {period} : i64}}"
        for name, period in (("inner", inner), ("outer", outer))
    }
    return f"""{_ALIASES}module attributes {{pulse.control_system =
    #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0], controller = 0>]>}} {{
{_DEFINITIONS}  func.func @kernel() {{
    %q = pulse.qudit_alloc {{qudit = 0 : i64}} : !pulse.qudit
    %l, %t = pulse.get_drive_line %q : (!pulse.qudit) -> ({_D}, {_T})
    %c0 = arith.constant 0 : index
    %c1 = arith.constant 1 : index
    %c2 = arith.constant 2 : index
    %c3 = arith.constant 3 : index
    %a = arith.constant 0.25 : f64
    %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l0 = %l, %t0 = %t) -> ({_D}, {_T}) {{
      %p:2 = scf.for %j = %c0 to %c2 step %c1 iter_args(%l1 = %l0, %t1 = %t0) -> ({_D}, {_T}) {{
        %r:2 = pulse.call @h(%a, %l1, %t1) : (f64, {_D}, {_T}) -> ({_D}, {_T})
        scf.yield %r#0, %r#1 : {_D}, {_T}
      }}{stated["inner"]}
      scf.yield %p#0, %p#1 : {_D}, {_T}
    }}{stated["outer"]}
    return
  }}
}}
"""


class _Writer:
    """The kernel of one random program, line by line."""

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.lines: list[str] = []
        self.count = 0
        self.indent = "    "

    def name(self) -> str:
        self.count += 1
        return f"%v{self.count}"

    def op(self, text: str) -> None:
        self.lines.append(self.indent + text)

    def constant(self, value: float, kind: str) -> str:
        out = self.name()
        self.op(f"{out} = arith.constant {value} : {kind}")
        return out

    def square(self, cycles: int, amplitude: float) -> str:
        n, amp = self.constant(cycles, "i64"), self.constant(amplitude, "f64")
        zero, wave = self.constant(0.0, "f64"), self.name()
        self.op(f"{wave} = pulse.square {n}, {amp}, {zero} : i64, f64, f64 -> {_W}")
        return wave

    def drive(self, state: State, key: Key, cycles: int) -> None:
        (line, tone), wave = state[key], self.square(cycles, 0.25)
        out, out_tone = self.name(), self.name()
        self.op(
            f"{out}, {out_tone} = pulse.drive {line}, {wave}, {tone}"
            f" : {_D}, {_W}, {_T} -> {_D}, {_T}"
        )
        state[key] = (out, out_tone)

    def call(self, state: State, key: Key) -> None:
        (line, tone), amp, out = state[key], self.constant(0.125, "f64"), self.name()
        self.op(
            f"{out}:2 = pulse.call @h({amp}, {line}, {tone}) : (f64, {_D}, {_T}) -> ({_D}, {_T})"
        )
        state[key] = (f"{out}#0", f"{out}#1")

    def readout(self, state: State, key: Key, cycles: int) -> None:
        (line, tone), wave = state[key], self.square(cycles, 0.2)
        out, out_tone, bit = self.name(), self.name(), self.name()
        self.op(
            f"{out}, {out_tone}, {bit} = pulse.readout {line}, {wave}, {tone}, iq"
            f" : {_R}, {_W}, {_T} -> {_R}, {_T}, !pulse.measurement"
        )
        state[key] = (out, out_tone)

    def wait(self, state: State, key: Key, cycles: int) -> None:
        (line, tone), n = state[key], self.constant(cycles, "i64")
        length, out, kind = self.name(), self.name(), _D if key[0] == "d" else _R
        self.op(f"{length} = pulse.duration_from_int {n} : (i64) -> !pulse.duration")
        self.op(f"{out} = pulse.wait {line}, {length} : ({kind}, !pulse.duration) -> {kind}")
        state[key] = (out, tone)

    def shift(self, state: State, key: Key, phase: str) -> None:
        (line, tone), out = state[key], self.name()
        self.op(f"{out} = pulse.shift_phase {tone}, {phase} : {_T}, f64 -> {_T}")
        state[key] = (line, out)

    def loop(
        self,
        state: State,
        keys: list[Key],
        phase: str,
        trips: int,
        period: int | None,
        body: Callable[[State, str], None],
    ) -> str:
        """An scf.for of `trips` rounds over the lines `keys` and the phase `phase`,
        stating `period` where it is not None; `body` writes a round. The phase after."""
        zero, one = self.constant(0, "index"), self.constant(1, "index")
        count = self.constant(trips, "index")
        inner = {key: (self.name(), self.name()) for key in keys}
        carried, out, index = self.name(), self.name(), self.name()
        kinds = ", ".join(f"{_D if key[0] == 'd' else _R}, {_T}" for key in keys) + ", f64"
        args = ", ".join(f"{inner[key][i]} = {state[key][i]}" for key in keys for i in (0, 1))
        self.op(
            f"{out}:{2 * len(keys) + 1} = scf.for {index} = {zero} to {count} step {one}"
            f" iter_args({args}, {carried} = {phase}) -> ({kinds}) {{"
        )
        self.indent += "  "
        step = self.constant(round(self.rng.uniform(0.01, 0.5), 3), "f64")
        after = self.name()
        self.op(f"{after} = arith.addf {carried}, {step} : f64")
        round_state = dict(inner)
        body(round_state, carried)
        yields = ", ".join(f"{round_state[key][0]}, {round_state[key][1]}" for key in keys)
        self.op(f"scf.yield {yields}, {after} : {kinds}")
        self.indent = self.indent[:-2]
        self.op("}" + (f" {{pulse.period_cycles = {period} : i64}}" if period else ""))
        for i, key in enumerate(keys):
            state[key] = (f"{out}#{2 * i}", f"{out}#{2 * i + 1}")
        return f"{out}#{2 * len(keys)}"


def program(seed: int) -> tuple[str, list[tuple[str, dict]]]:
    """A random program of loops that state their period, nested or alone, and the
    cases it is scheduled under."""
    rng = random.Random(seed)
    controllers = rng.choice([1, 2, 2])
    grids = [rng.choice([1, 2, 3, 4]) for _ in range(controllers)]
    uncertain = rng.random() < 0.5
    qudits = rng.choice([3, 4])
    lines = []
    for q in range(qudits):
        for kind in ("drive", "readout"):
            delay = f", delay_cycles = {rng.choice([1, 3, 7])}" if rng.random() < 0.35 else ""
            lines.append(
                f"#pulse.line<{kind}, qudits = [{q}], controller = {q % controllers}{delay}>"
            )
    ctrls = []
    for grid in grids:
        facts = [f"grid_cycles = {grid}"] if grid > 1 else []
        if uncertain:
            facts.append(f"start_uncertainty_cycles = {rng.choice([1, 2, 3])}")
        ctrls.append("#pulse.controller<" + ", ".join(facts) + ">")
    system = (
        "#pulse.control_system<clock_period_fs = 1000000, "
        f"lines = [{', '.join(lines)}], controllers = [{', '.join(ctrls)}]>"
    )
    w = _Writer(rng)
    state: State = {}
    for q in range(qudits):
        w.op(f"%q{q} = pulse.qudit_alloc {{qudit = {q} : i64}} : !pulse.qudit")
    for q in range(qudits):
        for kind, fetch, line_type in (("d", "get_drive_line", _D), ("r", "get_readout_line", _R)):
            line, tone = w.name(), w.name()
            w.op(f"{line}, {tone} = pulse.{fetch} %q{q} : (!pulse.qudit) -> ({line_type}, {_T})")
            state[(kind, q)] = (line, tone)
    drives = [("d", q) for q in range(qudits)]
    readouts = [("r", q) for q in range(qudits)]

    def hold(at: State, among: list[Key] | None = None) -> None:
        """A line held late: a wait, then a drive or a readout."""
        key = rng.choice(among or sorted(at))
        w.wait(at, key, rng.choice([300, 700, 2000]) + rng.choice([0, 1, 2]))
        if key[0] == "d":
            w.drive(at, key, rng.choice([24, 40]))
        else:
            w.readout(at, key, 40)

    def round_body(keys: list[Key]) -> Callable[[State, str], None]:
        def body(at: State, phase: str) -> None:
            w.shift(at, keys[0], phase)
            if rng.random() < 0.3:
                w.call(at, keys[0])
            else:
                w.drive(at, keys[0], 40)
            w.drive(at, keys[1], rng.choice([16, 24, 40]))
            for key in keys[2:]:
                w.readout(at, key, rng.choice([40, 100]))

        return body

    def outer_body(keys: list[Key], inner: int | None) -> Callable[[State, str], None]:
        def body(at: State, phase: str) -> None:
            if rng.random() < 0.5:
                w.drive(at, keys[0], 40)
            w.loop(at, keys, phase, rng.choice([12, 20, 40, 120]), inner, round_body(keys))
            read = [key for key in readouts if key in at]
            if read and rng.random() < 0.5:
                w.readout(at, rng.choice(read), 100)

        return body

    phase = w.constant(0.0, "f64")
    if rng.random() < 0.5:
        hold(state)
    for _ in range(rng.choice([1, 2, 3])):
        keys = rng.sample(drives, 2)
        if rng.random() < 0.4:
            keys.append(rng.choice(readouts))
        # A drive line held while the first rounds run: they share the drives that may
        # play at once with it, and the rounds after it do not.
        if rng.random() < 0.5:
            hold(state, [key for key in drives if key not in keys])
        if rng.random() < 0.6:
            # A nest: a loop in an outer loop of a few rounds, a period stated on
            # either or both.
            stated = rng.choice(["inner"] * 9 + ["outer"] * 8 + ["both"] * 3)
            inner = rng.choice([120, 240, 600]) if stated != "outer" else None
            outer = rng.choice([120000, 360000]) if stated != "inner" else None
            around = sorted(set(keys) | {rng.choice(drives + readouts)})
            phase = w.loop(
                state, around, phase, rng.choice([2, 3, 4]), outer, outer_body(keys, inner)
            )
        else:
            trips, period = rng.choice([20, 60, 300]), rng.choice([120, 240, 600])
            phase = w.loop(state, keys, phase, trips, period, round_body(keys))
        # A line the loop played on, used right after it; a line held late.
        if rng.random() < 0.6:
            if rng.random() < 0.3:
                w.call(state, keys[0])
            else:
                w.drive(state, keys[0], 40)
        if rng.random() < 0.5:
            hold(state)
    body = "\n".join(w.lines)
    definitions = _DEFINITIONS if "pulse.call @h" in body else ""
    kernel = f"  func.func @kernel() {{\n{body}\n    return\n  }}\n"
    text = f"{_ALIASES}module attributes {{pulse.control_system = {system}}} {{\n"
    text += f"{definitions}{kernel}}}\n"
    limits = {"max_drives": rng.choice([2, 3]), "max_readouts": rng.choice([1, 2])}
    if rng.random() < 0.5:
        limits["switch_penalty"] = rng.choice([1, 2, 4])
    return text, [(policy, limits if "rcp" in policy else {}) for policy in POLICIES]


def outcome(text: str, policy: str, limits: dict) -> list:
    """The sorted events of `text` scheduled under `policy`, which pulse-verify
    accepts, or the refusal."""
    try:
        module = native.MLIRPipeline().parse_to_module(text)
        module.schedule(policy, **limits)
        module.run_passes(["pulse-verify"])
        written = native.MLIRPipeline().parse_to_module(module.print())
        written.run_passes(["pulse-expand-calls"])
        return sorted(list(event) for event in written.events())
    except RuntimeError as error:
        lines = str(error).splitlines()
        return ["refused", next((line.strip() for line in lines if "loc(" in line), str(error))]


def programs(spec: list) -> list[tuple[str, str, dict]]:
    """The cases of `spec`: ["file", name], ["nested", inner, outer] or ["seed", n]."""
    out = []
    for kind, *args in spec:
        if kind == "file":
            text = (CASES / f"{args[0]}.mlir").read_text()
            out += [(text, policy, limits) for policy, limits in case_list(args[0])]
        elif kind == "nested":
            text = nested(*args)
            out += [(text, policy, _RCP if "rcp" in policy else {}) for policy in POLICIES]
        else:
            text, cases = program(args[0])
            out += [(text, policy, limits) for policy, limits in cases]
    return out


def outcomes(spec: list) -> list[list]:
    return [outcome(text, policy, limits) for text, policy, limits in programs(spec)]


def walked(spec: list) -> list[list]:
    """outcomes(spec) in a process whose passes walk every iteration."""
    run = subprocess.run(
        [sys.executable, __file__, json.dumps(spec)],
        env=dict(os.environ, CUDAQ_PULSE_TEST_WALK_LOOPS="1"),
        capture_output=True,
        text=True,
        check=True,
        timeout=1800,
    )
    return json.loads(run.stdout)


def compare(spec: list) -> None:
    skipped, walk = outcomes(spec), walked(spec)
    names = [(tuple(entry), policy) for entry in spec for _, policy, _ in programs([entry])]
    differ = [name for name, one, other in zip(names, skipped, walk, strict=True) if one != other]
    assert not differ, f"{len(differ)} of {len(names)} differ skipped and walked: {differ[:10]}"


# Walked, these unroll or peel a loop, and the tone-change pass then places a
# tone change of the copies before the tone's previous operation: the walked
# side is the wrong one, and the fix is that pass's.
_TONE_CHANGE_PLACEMENT = {"s686", "s1312"}


@pytest.mark.parametrize(
    "name",
    [
        pytest.param(
            name,
            marks=pytest.mark.xfail(
                reason="a walked copy's tone change is placed before the tone is free"
            ),
        )
        if name in _TONE_CHANGE_PLACEMENT
        else name
        for name in sorted(_DIFFERED)
    ],
)
def test_programs_that_differed_schedule_alike_skipped_and_walked(name):
    compare([["file", name]])


def test_stated_loop_in_a_stated_loop_keeps_both_periods():
    # Each round of the outer loop starts 300 cycles after the one before, and
    # each round of the inner loop 100 cycles after the one before in it.
    events = outcome(nested(100, 300), "asap", {})
    assert [event[3] for event in events if event[0] == "drive"] == [0, 100, 300, 400, 600, 700]
    compare([["nested", inner, outer] for inner, outer in ((100, 300), (100, 200), (40, 80))])


def test_stated_period_nests_schedule_alike_skipped_and_walked():
    compare([["seed", seed] for seed in range(320, 360)])


@pytest.mark.level2
def test_more_stated_period_nests_schedule_alike_skipped_and_walked():
    compare([["seed", seed] for seed in [*range(320), *range(360, 400)]])


if __name__ == "__main__":
    print(json.dumps(outcomes(json.loads(sys.argv[1]))))
