# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A loop that is left while the program runs: ``break`` in one arm of an
``if`` on a value known only then, directly in ``for _ in range(budget)``.

The trace keeps a loop over the unroll threshold as one loop and writes
``pulse.leave_if`` at the ``if``: the flag, and each value the loop carries
as it is there. Read here on the traced IR, the in-memory one and the module
the packed program builds. A loop under the threshold is refused.
"""

from __future__ import annotations

import subprocess
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse._native import MLIRPipeline, PulseModuleBuilder
from cudaq_pulse.classical import Link
from cudaq_pulse.kernel.bytecode_bridge import _trace_kernel_with_builder
from cudaq_pulse.kernel.ir_builder import UNDEFINED_VID, CompilationError
from cudaq_pulse.kernel.packed_ir_builder import PackedIRBuilder
from cudaq_pulse.ops import (
    drive,
    get_drive_line,
    get_readout_line,
    readout,
    square,
    sync,
    wait,
)

from tests._ir import python_ir

QS = pulse.quantum_system("transmon_surface17")
Q0 = QS.qudits[0]
CS = pulse.ControlSystem(links={"controller": Link(fixed_ns=4, feedback_ns=8, slots=4)})


@pulse.classical(max_latency_ns=200, link="controller")
def stop(syndrome: pulse.Bits) -> bool:
    return bool(syndrome[0])


@pulse.classical(max_latency_ns=200, link="controller")
def released() -> bool:
    return False


@pulse.kernel
def prepare_until_heralded(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    half = d.get_calibration(pulse.gates.X90)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        drive(d, half)
        sync(d, r)
        herald = readout(r, ro)
        sync(d, r)
        if not herald:
            break


@pulse.kernel
def reset_until_zero(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(tries):
        m = readout(r, ro)
        sync(d, r)
        if not m:
            break
        drive(d, flip)
        sync(d, r)


@pulse.kernel
def rounds_until_released(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        readout(r, ro)
        sync(d, r)
        if released.submit().result():
            break
    drive(d, flip)


@pulse.kernel
def rounds_until_decoder_stops(qudit, budget: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    flip = d.get_calibration(pulse.gates.X)
    ro = r.get_calibration(pulse.gates.READOUT)
    for _ in range(budget):
        drive(d, flip)
        sync(d, r)
        s = readout(r, ro)
        sync(d, r)
        if stop.submit([s]).result():
            break


FOUR = [
    prepare_until_heralded,
    reset_until_zero,
    rounds_until_released,
    rounds_until_decoder_stops,
]


def module_text(kernel, *args, unroll_threshold=None) -> str:
    """The module *kernel* traces to, before any pass: what ``compile``
    builds from the packed program."""
    fn = kernel.__wrapped__
    builder = PackedIRBuilder(name=fn.__name__, clock_ghz=QS.clock_ghz)
    if unroll_threshold is not None:
        builder.unroll_threshold = unroll_threshold
    builder.line_tones = QS._line_tones
    builder.machine = CS._machine
    # compile() refuses such a loop where its trace meets it, unless it is
    # told what to do with one; this builder says it keeps the op.
    builder.keeps_left_loops = True
    _trace_kernel_with_builder(fn, builder, args)
    _, freq, readout_freqs = QS._frequency_tables(builder.qudit_count)
    module = PulseModuleBuilder().build_from_packed(
        builder.get_buffer(),
        QS.clock_ghz,
        builder.qudit_count,
        freq,
        name=fn.__name__,
        readout_freqs=readout_freqs,
    )
    text = module.print()
    # The module is valid: parsing it runs every op's verifier.
    MLIRPipeline().parse_to_module(text)
    return text


def rolled(budget: int) -> int | None:
    """The unroll threshold to trace a loop of *budget* rounds with: 0,
    which keeps every loop one loop, for a loop short enough to be written
    out."""
    return 0 if budget < 16 else None


def ops_of(ir) -> list:
    """The ops of a traced kernel, without the loops of no iterations that
    the in-memory program holds where a result that a loop's round rebinds
    is held elsewhere too (kernel/_loop_entries.py): they are not loops of
    the kernel."""
    kept, skipping = [], 0
    for op in ir.ops:
        if skipping:
            skipping += (op.kind == "scf.for") - (op.kind == "scf.for_end")
        elif op.kind == "scf.for" and op.attrs.get("ub") == 0:
            skipping = 1
        else:
            kept.append(op)
    return kept


def kinds(ir) -> list[str]:
    return [op.kind for op in ops_of(ir)]


def the_loop(ir):
    """(ops of the one loop's round, its end) of a traced kernel."""
    ops = ops_of(ir)
    names = [op.kind for op in ops]
    assert names.count("scf.for") == 1
    start, end = names.index("scf.for"), names.index("scf.for_end")
    return ops[start + 1 : end], ops[end]


# ── The four kernels ─────────────────────────────────────────────────


_BUDGETS = [1, 2, pytest.param(16, marks=pytest.mark.level0), 1024]


@pytest.mark.parametrize("kernel", FOUR, ids=lambda k: k.__name__)
@pytest.mark.parametrize("budget", _BUDGETS)
def test_the_loop_is_kept_and_left_at_one_place(kernel, budget):
    text = module_text(kernel, Q0, budget, unroll_threshold=rolled(budget))
    assert text.count("scf.for") == 1 and text.count("pulse.leave_if") == 1
    assert "scf.if" not in text
    (loop,) = lines_of(text, "scf.for")
    bound = loop.split(" to ")[1].split(" ")[0]
    assert f"{bound} = arith.constant {budget} : index" in text


def lines_of(text: str, word: str) -> list[str]:
    return [line.strip() for line in text.splitlines() if word in line]


@pulse.kernel
def reset(qudit, tries: int):
    """reset_until_zero with waveforms the in-memory builder can trace."""
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)
    wait(d, 8)


@pytest.mark.parametrize("budget", _BUDGETS)
def test_reset_leaves_in_the_middle_of_the_round_when_the_readout_is_zero(budget):
    ir = python_ir(reset, Q0, budget, unroll_threshold=rolled(budget))
    names = kinds(ir)
    assert names.count("scf.for") == 1 and names.count("scf.if") == 0
    begin = ops_of(ir)[names.index("scf.for")]
    assert (begin.attrs["lb"], begin.attrs["ub"], begin.attrs["step"]) == (0, budget, 1)
    round_ops, end = the_loop(ir)
    assert [op.kind for op in round_ops] == [
        "pulse.square",
        "pulse.readout",
        "pulse.sync",
        "pulse.leave_if",
        "pulse.square",
        "pulse.drive",
        "pulse.sync",
        "scf.yield",
    ]
    _, read, first_sync, leave, _, flip, _, _ = round_ops
    # `if not m: break`: left when the measurement does not hold.
    assert leave.attrs == {"negated": True}
    assert leave.operands[0] is read.results[2]
    # The flag, then one value per value the loop carries, each as it is at
    # the break: the lines after the sync, the readout's tone and result,
    # the drive's tone as it entered the round.
    labels = end.attrs["iter_args"]
    assert len(leave.operands) == 1 + len(labels) == 1 + len(end.operands)
    carried = dict(zip(labels, leave.operands[1:], strict=True))
    assert carried["d"] is first_sync.results[0]
    assert carried["r"] is first_sync.results[1]
    assert carried["r.tone"] is read.results[1]
    assert carried["m"] is read.results[2]
    assert carried["d.tone"] is end.operands[labels.index("d.tone")]
    assert flip.operands[0] is first_sync.results[0]
    # What follows the loop takes the loop's results.
    after = ops_of(ir)[names.index("scf.for_end") + 1]
    assert after.kind == "pulse.wait"
    assert after.operands[0] is end.results[labels.index("d")]


@pytest.mark.level0
def test_the_module_holds_the_op_where_the_round_is_left():
    text = module_text(reset_until_zero, Q0, 16)
    body = text[text.index("scf.for") : text.index("scf.yield")]
    order = [
        word
        for line in body.splitlines()
        for word in ("pulse.readout", "pulse.sync", "pulse.is_set", "arith.xori", "pulse.leave_if")
        if f" {word} " in line or f"= {word}" in line
    ]
    assert order == [
        "pulse.readout",
        "pulse.sync",
        "pulse.is_set",
        "arith.xori",
        "pulse.leave_if",
        "pulse.sync",
    ]
    (leave_line,) = lines_of(text, "pulse.leave_if")
    results, taken = leave_line.split(" = pulse.leave_if ")
    name, count = results.split(":")
    assert int(count) == 5 and taken.split(" : ")[0].count("%") == 6
    # The flip and what follows it take what the op gives back, and so does
    # the round's end.
    (flip_line,) = lines_of(body, "pulse.drive ")
    assert f"pulse.drive {name}#" in flip_line
    (yield_line,) = lines_of(text, "scf.yield")
    assert yield_line.count(f"{name}#") == 2


@pytest.mark.level0
def test_the_flag_is_the_condition_as_one_bit():
    # A measurement that does not hold, a boolean answer.
    text = module_text(prepare_until_heralded, Q0, 16)
    assert len(lines_of(text, "arith.xori")) == 1 and len(lines_of(text, "pulse.is_set")) == 1
    text = module_text(rounds_until_released, Q0, 16)
    assert not lines_of(text, "arith.xori") and not lines_of(text, "pulse.is_set")
    (leave,) = lines_of(text, "pulse.leave_if")
    (answer,) = lines_of(text, "classical.wait")
    flag = leave.split("pulse.leave_if ")[1].split(",")[0]
    assert flag in answer.split(" = ")[0]
    # The link the round sends on is one of the values the loop carries.
    assert "!classical.link" in leave


@pulse.kernel
def returns_where_the_loop_ends(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            return
        drive(d, square(16, 0.1))
        sync(d, r)


@pulse.kernel
def breaks_where_the_loop_ends(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)


def test_a_return_that_is_the_same_instructions_leaves_the_loop_too():
    """Nothing follows the loop: the interpreter's compiler writes ``break``
    and ``return`` there as the same instructions."""
    returned = kinds(python_ir(returns_where_the_loop_ends, Q0, 16))
    assert returned.count("pulse.leave_if") == 1
    assert returned == kinds(python_ir(breaks_where_the_loop_ends, Q0, 16))


@pulse.kernel
def break_first(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    m = readout(r, square(64, 0.05))
    for _ in range(tries):
        if m:
            break
        drive(d, square(16, 0.1))
        sync(d, r)
        m = readout(r, square(64, 0.05))
    wait(d, 8)


def test_the_break_may_be_the_first_statement_of_the_round():
    ir = python_ir(break_first, Q0, 4)
    round_ops, end = the_loop(ir)
    assert round_ops[0].kind == "pulse.leave_if" and round_ops[0].attrs == {"negated": False}
    # Nothing ran yet in the round: each value is as it entered it.
    assert list(round_ops[0].operands[1:]) == list(end.operands)
    text = module_text(break_first, Q0, 4)
    assert text.count("pulse.leave_if") == 1


@pulse.kernel
def break_or_continue(qudit, tries: int):
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        if m:
            break
        else:
            continue


def test_the_other_arm_may_be_a_continue():
    assert kinds(python_ir(break_or_continue, Q0, 16)).count("pulse.leave_if") == 1
    assert module_text(break_or_continue, Q0, 16).count("pulse.leave_if") == 1


@pulse.kernel
def inner_loop_is_left(qudit, rounds: int, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(rounds):
        for _ in range(tries):
            m = readout(r, square(64, 0.05))
            sync(d, r)
            if not m:
                break
            drive(d, square(16, 0.1))
            sync(d, r)
        drive(d, square(16, 0.2))
        sync(d, r)


def test_a_loop_that_is_left_inside_a_kept_loop():
    names = kinds(python_ir(inner_loop_is_left, Q0, 12, 3))
    assert names.count("scf.for") == 2 and names.count("pulse.leave_if") == 1
    # The op stands in the inner loop.
    assert names.index("pulse.leave_if") < names.index("scf.for_end")
    text = module_text(inner_loop_is_left, Q0, 12, 3)
    assert text.count("scf.for") == 2 and text.count("pulse.leave_if") == 1


@pulse.kernel
def bound_after_the_break(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if m:
            break
        again = readout(r, square(64, 0.05))  # noqa: F841
        sync(d, r)
    if m:
        drive(d, square(16, 0.1))


def test_a_name_bound_after_the_break_enters_the_op_as_it_entered_the_round():
    ir = python_ir(bound_after_the_break, Q0, 4)
    round_ops, end = the_loop(ir)
    leave = next(op for op in round_ops if op.kind == "pulse.leave_if")
    carried = dict(zip(end.attrs["iter_args"], leave.operands[1:], strict=True))
    assert carried["again"].vid == UNDEFINED_VID
    first = next(op for op in round_ops if op.kind == "pulse.readout")
    assert carried["m"] is first.results[2]
    # A value read before the break is the loop's result after it.
    names = kinds(ir)
    branch = ops_of(ir)[names.index("scf.if")]
    assert names.index("scf.if") > names.index("scf.for_end")
    assert branch.operands[0] is end.results[end.attrs["iter_args"].index("m")]
    module_text(bound_after_the_break, Q0, 4)


# ── What is refused, by name ─────────────────────────────────────────


def _kernel(body: str):
    scope = dict(vars(pulse))
    scope.update(stop=stop, released=released)
    source = (
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n" + "".join(f"    {line}\n" for line in body.splitlines())
    )
    exec(compile(source, "<kernel>", "exec"), scope)
    return pulse.kernel(scope["k"])


REFUSED = {
    "the arm that leaves does more": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        drive(d, square(16, 0.1))
        break
drive(d, square(16, 0.1))""",
        r"the arm of the if at line 7 that leaves the loop also runs other statements "
        r"\(line 8\); an arm that leaves a loop when the program runs may hold only `break`",
        "runtime_value",
    ),
    "a return that skips code": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if not m:
        return
    drive(d, square(16, 0.1))
    sync(d, r)
drive(d, square(16, 0.1))""",
        r"this return skips the rest of the kernel \(line 11\) only when the program runs; "
        "leave the loop with `break` and branch after the loop",
        "runtime_value",
    ),
    "for else": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    if m:
        break
else:
    drive(d, square(16, 0.1))
wait(d, 8)""",
        r"`for ... else` on a loop that is left when the program runs is not supported: the "
        r"break of line 6 would skip the else block only then; test the condition again",
        "unsupported_construct",
    ),
    "the loop variable read in the round": (
        """\
for i in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        break
    wait(d, 8 * (i + 1))""",
        r"this loop is left when the program runs \(line 7\), so it must stay one loop, and it "
        r"cannot: .* its body reads the loop variable 'i'",
        "runtime_value",
    ),
    "the loop variable read after the loop": (
        """\
for i in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        break
wait(d, 8 * (i + 1))""",
        r"the loop variable 'i' is read after a loop that is left when the program runs "
        r"\(line 7\): how many rounds ran is known only then",
        "unassigned_name",
    ),
    "a name first assigned after the break, read after the loop": (
        """\
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if m:
        break
    again = readout(r, square(64, 0.05))
    sync(d, r)
if again:
    drive(d, square(16, 0.1))""",
        r"'again' is first assigned after the if that leaves the loop \(line 7\), so it has no "
        "value after the loop when the loop is left in its first round",
        "unassigned_name",
    ),
    "a condition of two values": (
        """\
for _ in range(tries):
    a = readout(r, square(64, 0.05))
    b = readout(r, square(64, 0.05))
    if a and not b:
        break
    drive(d, square(16, 0.1))
    sync(d, r)""",
        r"the loop is left \(line 7\) on a condition of several values \(`and`, `or`, or an if "
        r"inside an if .*\), which is not supported yet: a loop is left on one measurement "
        "result or one boolean answer, with or without `not`",
        "runtime_value",
    ),
    "an if inside an if": (
        """\
for _ in range(tries):
    a = readout(r, square(64, 0.05))
    b = readout(r, square(64, 0.05))
    if a:
        if b:
            break
    drive(d, square(16, 0.1))
    sync(d, r)""",
        r"the loop is left \(line 8\) on a condition of several values",
        "runtime_value",
    ),
    "two breaks": (
        """\
for _ in range(tries):
    a = readout(r, square(64, 0.05))
    if a:
        break
    b = readout(r, square(64, 0.05))
    if b:
        break
    drive(d, square(16, 0.1))
    sync(d, r)""",
        r"this loop is left when the program runs at two places \(lines 6 and 9\); a loop is "
        "left at one place",
        "runtime_value",
    ),
    "a round that changes a Python value": (
        """\
count = 0
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    if m:
        break
    count = count + 1
    wait(d, 8 * count)""",
        r"this loop is left when the program runs \(line 7\), so it must stay one loop, and it "
        "cannot: .*a round changes a Python value the next round reads",
        "runtime_value",
    ),
    "a loop over a list": (
        """\
for length in [8, 16, 24]:
    m = readout(r, square(64, 0.05))
    if m:
        break
    wait(d, length)""",
        r"this loop is left when the program runs \(line 6\), so it must stay one loop, and it "
        "cannot: it does not run over a range",
        "runtime_value",
    ),
}


# Read off the instructions' layout, which each Python version writes its
# own way: at level 0, so every version's leg runs them.
_BY_LAYOUT = ("the arm that leaves does more", "a return that skips code", "for else")


@pytest.mark.parametrize(
    "case",
    [pytest.param(c, marks=pytest.mark.level0) if c in _BY_LAYOUT else c for c in REFUSED],
    ids=list(REFUSED),
)
def test_refused(case):
    body, message, code = REFUSED[case]
    with pytest.raises(CompilationError, match=message) as refused:
        python_ir(_kernel(body), Q0, 12)
    assert refused.value.code == code
    with pytest.raises(CompilationError, match=message):
        module_text(_kernel(body), Q0, 12)


# ── Kernels without such a loop ──────────────────────────────────────


@pulse.kernel
def left_on_a_python_value(qudit, tries: int):
    d = get_drive_line(qudit)
    for i in range(tries):
        if i == 3:
            break
        drive(d, square(16, 0.1))


@pulse.kernel
def goes_on_in_both_arms(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            continue
        drive(d, square(16, 0.1))
        sync(d, r)


def test_a_break_on_a_value_known_while_tracing_is_python_as_before():
    names = kinds(python_ir(left_on_a_python_value, Q0, 16))
    assert names.count("pulse.drive") == 3 and "pulse.leave_if" not in names


def test_a_continue_keeps_its_if():
    names = kinds(python_ir(goes_on_in_both_arms, Q0, 16))
    assert names.count("scf.if") == 1 and "pulse.leave_if" not in names


def test_a_kernel_without_such_a_loop_does_not_load_the_module():
    script = """
import sys
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, get_readout_line, readout, square, sync

@pulse.kernel
def k(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if m:
            drive(d, square(16, 0.1))
        sync(d, r)

q = pulse.quantum_system("transmon_surface17").qudits[0]
pulse.compile(k).lower(q, 16)
pulse.compile(k).lower(q, 2)
assert "cudaq_pulse.kernel._loop_exit" not in sys.modules, "loaded"
print("not loaded")
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "not loaded", done.stderr


def test_compiling_is_refused_unless_the_compilation_says_what_to_do():
    with pytest.raises(
        CompilationError,
        match=r"this loop is left when the program runs \(line \d+\), and the control system "
        "cannot leave a counted loop early",
    ) as refused:
        pulse.compile(reset_until_zero, control_system=CS).lower(Q0, 16)
    assert refused.value.code == "control_system"
    # What the trace refuses is refused as it is.
    body, message, _ = REFUSED["a condition of two values"]
    with pytest.raises(CompilationError, match=message):
        pulse.compile(_kernel(body)).lower(Q0, 12)


# ── A kernel is traced once ──────────────────────────────────────────

_ONCE = """\
{before}
for _ in range(tries):
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if not m:
        {leave}
    drive(d, square(16, 0.1))
    sync(d, r)"""


def _once(before: str, leave: str, scope: dict):
    source = (
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        + "".join(f"    {line}\n" for line in _ONCE.format(before=before, leave=leave).splitlines())
    )
    scope = dict(vars(pulse)) | scope
    exec(compile(source, "<once>", "exec"), scope)
    return pulse.kernel(scope["k"])


def _amplitudes(ir) -> list[float]:
    return [op.attrs["amplitude"] for op in ir.ops if op.kind == "pulse.square"]


@pytest.mark.parametrize("budget", [1, pytest.param(2, marks=pytest.mark.level0), 16])
@pytest.mark.parametrize("leave", ["break", "continue"])
def test_host_code_before_the_loop_runs_once(budget, leave):
    """An iterator read before the loop gives the trace its first value and
    stands at its second afterwards, with a break as with a continue."""
    amps = iter([0.11, 0.22, 0.33, 0.44])
    calls: list[int] = []

    def host() -> int:
        calls.append(1)
        return 8

    kernel = _once(
        "drive(d, square(40, next(AMPS)))\nwait(d, host())", leave, {"AMPS": amps, "host": host}
    )
    ir = python_ir(kernel, Q0, budget, unroll_threshold=rolled(budget))
    assert _amplitudes(ir)[0] == 0.11
    assert next(amps) == 0.22
    assert calls == [1]
    assert ("pulse.leave_if" in kinds(ir)) == (leave == "break")


@pytest.mark.parametrize("budget", [2, 16])
def test_a_helper_kernel_with_such_a_loop_is_traced_once(budget):
    amps = iter([0.11, 0.22, 0.33])
    inner = _once("drive(d, square(40, next(AMPS)))", "break", {"AMPS": amps})

    @pulse.kernel
    def outer(qudit, tries: int):
        inner(qudit, tries)

    ir = python_ir(outer, Q0, budget, unroll_threshold=rolled(budget))
    assert _amplitudes(ir)[0] == 0.11 and next(amps) == 0.22
    assert kinds(ir).count("pulse.leave_if") == 1


def test_a_break_on_a_python_value_traces_as_before():
    """Its round does not come to an if on a value known only when the
    program runs, so nothing of this is asked: the loop is written out (or
    kept) as a loop with any other if."""
    for budget in (2, 16):
        flagged = _once("stop_now = False", "pass\n    if stop_now:\n        break", {})
        plain = _once("stop_now = False", "pass\n    if stop_now:\n        wait(d, 8)", {})
        assert kinds(python_ir(flagged, Q0, budget)) == kinds(python_ir(plain, Q0, budget))


def test_many_loops_that_are_left_trace_in_the_time_of_plain_ones():
    """128 textually separate loops: within 4 times the same loops with a
    continue (one more trace of each round, never of the kernel)."""
    import time

    def many(leave: str):
        body = "\n".join(
            f"for _ in range(tries):\n    m = readout(r, square(64, 0.05))\n    sync(d, r)\n"
            f"    if not m:\n        {leave}\n    drive(d, square(16, 0.1))\n    sync(d, r)"
            for _ in range(128)
        )
        return _kernel(body)

    def seconds(kernel) -> float:
        python_ir(kernel, Q0, 16)
        best = 1e9
        for _ in range(3):
            start = time.perf_counter()
            python_ir(kernel, Q0, 16)
            best = min(best, time.perf_counter() - start)
        return best

    left, plain = seconds(many("break")), seconds(many("continue"))
    assert left < 4 * plain, (left, plain)


def test_unit_warnings_before_the_loop_are_issued_once():
    kernel = _once("wait(d, 40)", "break", {})
    with (
        pytest.warns(pulse.UnitWarning) as issued,
        pytest.raises(CompilationError, match="cannot leave a counted loop early"),
    ):
        pulse.compile(kernel, unit_warnings=True).lower(Q0, 16)
    # The wait before the loop (the kernel's fourth line) warns once.
    assert sum(1 for warning in issued if warning.lineno == 4) == 1, [
        (warning.lineno, str(warning.message)) for warning in issued
    ]


@pulse.kernel
def calls_itself(qudit, tries: int, depth: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
        if depth:
            calls_itself(qudit, tries, depth - 1)


@pytest.mark.level0
def test_a_kernel_that_calls_itself_in_the_round_of_its_left_loop():
    """The call's loop has the same code and header as the loop around it,
    and is kept and left on its own."""
    plain = kinds(python_ir(calls_itself, Q0, 16, 0))
    assert plain.count("scf.for") == 1 and plain.count("pulse.leave_if") == 1
    for depth in (1, 2):
        names = kinds(python_ir(calls_itself, Q0, 16, depth))
        assert names.count("scf.for") == depth + 1
        assert names.count("pulse.leave_if") == depth + 1
        text = module_text(calls_itself, Q0, 16, depth)
        assert text.count("pulse.leave_if") == depth + 1


def test_a_run_time_if_around_a_python_if_that_holds_the_break_is_several_values():
    body, message, _ = REFUSED["a condition of two values"]
    with pytest.raises(CompilationError, match=message):
        python_ir(_kernel(body), Q0, 12)


# ── A break is what it does, whatever jump the interpreter wrote ──────

_RESET = """\
for _ in range(tries):
    m = readout(r, ro)
    sync(d, r)
    if not m:
        break
    drive(d, flip)
    sync(d, r)"""


def _indented(text: str) -> str:
    return "".join(f"    {line}\n" for line in text.splitlines())


# By shape: the body, and the loops and ops it traces to.
SHAPES = {
    # The break jumps back to the header of the loop around.
    "the reset last in the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n" + _indented(_RESET),
        (2, 1),
    ),
    "the reset before a statement of the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n"
        + _indented(_RESET)
        + "    wait(d, 8)",
        (2, 1),
    ),
    "three loops, each last in the one around": (
        "for _ in range(rounds):\n    for _ in range(rounds):\n" + _indented(_indented(_RESET)),
        (3, 1),
    ),
    "two resets in a round, the second last": (
        "for _ in range(rounds):\n" + _indented(_RESET) + _indented(_RESET),
        (3, 2),
    ),
    "last in a loop over a list": ("for amp in [0.1, 0.2]:\n" + _indented(_RESET), (2, 2)),
    "a continue and a break, last in the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n"
        "    for _ in range(tries):\n        m = readout(r, ro)\n        sync(d, r)\n"
        "        if m:\n            continue\n        break",
        (2, 1),
    ),
    # The break is the end of the function.
    "last in the kernel": (_RESET, (1, 1)),
    "last in the kernel, a return after it": (_RESET + "\nreturn", (1, 1)),
    # The break jumps across the end of an if around the loop.
    "in a Python if, code after it": (
        "if rounds > 1:\n" + _indented(_RESET) + "drive(d, flip)",
        (1, 1),
    ),
    "in a Python if, nothing after it": ("if rounds > 1:\n" + _indented(_RESET), (1, 1)),
    # The break is the else arm of its if.
    "in the else arm of its if": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if m:\n"
        "        drive(d, flip)\n    else:\n        break\n    sync(d, r)",
        (1, 1),
    ),
    "in the else arm of its if, code after the loop": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if m:\n"
        "        drive(d, flip)\n    else:\n        break\n    sync(d, r)\nwait(d, 8)",
        (1, 1),
    ),
    # A loop over a list in the round.
    "a loop over a list before the if": (
        "for _ in range(tries):\n    for amp in [0.1, 0.2]:\n        drive(d, square(16, amp))\n"
        "    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n        break",
        (1, 1),
    ),
    "a loop over a list after the if": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n"
        "        break\n    for amp in [0.1, 0.2]:\n        drive(d, square(16, amp))",
        (1, 1),
    ),
}
# A result that the round carries into the next round, or that is held
# elsewhere too as the loop begins: the tracer gives such a name a value of
# its own before it traces the round (kernel/_loop_entries.py), in its own
# attempt at the loop and again in the trace of the loop that is left.
_READ = "m = readout(r, ro)\nsync(d, r)\n"
_UNTIL = (
    "for _ in range(tries):\n    if not m:\n        break\n    drive(d, flip)\n"
    "    sync(d, r)\n    m = readout(r, ro)\n    sync(d, r)"
)
SHAPES |= {
    "the flag is the last round's result": (_READ + _UNTIL, (1, 1)),
    "the first result is held under another name too": (
        _READ + "first = m\n" + _UNTIL + "\nif first:\n    drive(d, flip)",
        (1, 1, 1),
    ),
    "the first result is held in a list too": (
        _READ + "kept = [m]\n" + _UNTIL + "\nif kept[0]:\n    drive(d, flip)",
        (1, 1, 1),
    ),
    "a reset after a readout": ("first = readout(r, ro)\nsync(d, r)\n" + _RESET, (1, 1)),
    "the reset in rounds after a readout": (
        _READ + "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n" + _indented(_RESET),
        (2, 1),
    ),
}
# A condition on results kept in a name: one value at the if.
_KEEP = _READ + "c = not m\n"
SHAPES |= {
    "a condition kept in the round": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    stop = not m\n"
        "    if stop:\n        break\n    drive(d, flip)\n    sync(d, r)",
        (1, 1),
    ),
    "a condition kept before the loop": (
        _KEEP + "for _ in range(tries):\n    if c:\n        break\n    drive(d, flip)\n"
        "    sync(d, r)",
        (1, 1),
    ),
    "a condition kept before the loop, its result bound again": (
        _KEEP + "for _ in range(tries):\n    if c:\n        break\n    drive(d, flip)\n"
        "    sync(d, r)\n    m = readout(r, ro)\n    sync(d, r)",
        (1, 1),
    ),
}
# A condition of two results, kept in a name in the round, is one value at
# the if too. The in-memory builder does not hold such a condition (with or
# without a loop): read on the module the packed program builds.
MODULE_SHAPES = {
    "a condition of two results, and": (
        "for _ in range(tries):\n    m0 = readout(r, ro)\n    sync(d, r)\n"
        "    m1 = readout(r, ro)\n    sync(d, r)\n    c = m1 and m0\n    if c:\n"
        "        break\n    drive(d, flip)\n    sync(d, r)"
    ),
    "a condition of two results, or": (
        "for _ in range(tries):\n    m0 = readout(r, ro)\n    sync(d, r)\n"
        "    m1 = readout(r, ro)\n    sync(d, r)\n    c = m1 or m0\n    if not c:\n"
        "        break\n    drive(d, flip)\n    sync(d, r)"
    ),
}
_OLD_REFUSAL = "break, continue or return in only one branch is not supported"
# By shape: the body, and what its refusal says.
REFUSED_SHAPES = {
    "the loop over a list is the one left": (
        "for amp in [0.1, 0.2, 0.3]:\n    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n"
        "        break\n    drive(d, square(16, amp))\n    sync(d, r)",
        "so it must stay one loop, and it cannot: it does not run over a range",
    ),
    "a break past the loop's else block": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    if not m:\n"
        "        break\nelse:\n    drive(d, flip)\ndrive(d, flip)\nsync(d, r)",
        r"`for ... else` on a loop that is left when the program runs is not supported",
    ),
    "statements before the break, last in the round": (
        "for _ in range(rounds):\n    drive(d, flip)\n    sync(d, r)\n"
        "    for _ in range(tries):\n        m = readout(r, ro)\n        sync(d, r)\n"
        "        if not m:\n            drive(d, flip)\n            break\n        sync(d, r)",
        "that leaves the loop also runs other statements",
    ),
    "in the else arm of another if on a result": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    a = readout(r, ro)\n"
        "    sync(d, r)\n    if a:\n        drive(d, flip)\n    else:\n        if not m:\n"
        "            break\n    sync(d, r)",
        "on a condition of several values",
    ),
    # The tracer writes such a loop out round by round, left or not.
    "a kept condition bound again in the round": (
        _KEEP + "for _ in range(tries):\n    if c:\n        break\n    drive(d, flip)\n"
        "    sync(d, r)\n    m = readout(r, ro)\n    sync(d, r)\n    c = not m",
        r"binds again a name that holds a condition on results as the loop begins \(`c = not m`\)",
    ),
    "in the first arm of another if on a result": (
        "for _ in range(tries):\n    m = readout(r, ro)\n    sync(d, r)\n    a = readout(r, ro)\n"
        "    sync(d, r)\n    if a:\n        if not m:\n            break\n    sync(d, r)",
        "on a condition of several values",
    ),
}


def _shape(body: str):
    source = (
        "def k(qudit, rounds: int, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        "    flip = square(16, 0.1)\n"
        "    ro = square(64, 0.05)\n" + _indented(body)
    )
    scope = dict(vars(pulse))
    exec(compile(source, "<shape>", "exec"), scope)
    return pulse.kernel(scope["k"])


# Level 0 holds four shapes once, level 1 the rest.
_LEVEL0_SHAPES = {
    "the reset last in the round",
    "in the else arm of its if, code after the loop",
    "a loop over a list after the if",
    "a condition kept before the loop, its result bound again",
}


@pytest.mark.parametrize(
    ("shape", "rounds"),
    [
        pytest.param(shape, rounds, marks=pytest.mark.level0)
        if rounds == 100 and shape in _LEVEL0_SHAPES
        else pytest.param(shape, rounds)
        for shape in SHAPES
        for rounds in (100, 2)
    ],
)
def test_a_break_leaves_its_loop_wherever_the_interpreter_sends_it(shape, rounds):
    # The loops and ops it traces to, and the ifs after the loop, if any.
    body, (loops, ops, *ifs) = SHAPES[shape]
    kernel = _shape(body)
    names = kinds(python_ir(kernel, Q0, rounds, 16))
    assert (names.count("scf.for"), names.count("pulse.leave_if")) == (loops, ops)
    assert names.count("scf.if") == sum(ifs)
    text = module_text(kernel, Q0, rounds, 16)
    assert text.count("pulse.leave_if") == ops and text.count("scf.if") == sum(ifs)


@pytest.mark.level0
@pytest.mark.parametrize("shape", MODULE_SHAPES)
def test_a_loop_is_left_on_a_condition_of_two_results_kept_in_a_name(shape):
    text = module_text(_shape(MODULE_SHAPES[shape]), Q0, 100, 16)
    assert text.count("pulse.leave_if") == 1 and text.count("scf.for") == 1


@pytest.mark.parametrize(
    "shape",
    [
        pytest.param(shape, marks=pytest.mark.level0) if i < 2 else shape
        for i, shape in enumerate(REFUSED_SHAPES)
    ],
)
def test_a_break_that_is_not_taken_is_refused_for_what_it_is(shape):
    body, message = REFUSED_SHAPES[shape]
    with pytest.raises(CompilationError, match=message) as refused:
        python_ir(_shape(body), Q0, 100, 16)
    assert _OLD_REFUSAL not in str(refused.value)


@pulse.kernel
def break_past_an_else_that_ends_the_kernel(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            break
    else:
        drive(d, square(16, 0.1))


@pulse.kernel
def return_past_the_code_after_the_loop(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    for _ in range(tries):
        m = readout(r, square(64, 0.05))
        sync(d, r)
        if not m:
            return
    drive(d, square(16, 0.1))


@pytest.mark.level0
def test_a_break_past_an_else_and_a_return_are_the_same_instructions_told_apart_by_the_source():
    """With nothing after the else block, the break is a copy of the
    function's last return, as a ``return`` in the loop is: the line says
    which was written."""
    with pytest.raises(CompilationError, match=r"`for ... else` on a loop that is left"):
        python_ir(break_past_an_else_that_ends_the_kernel, Q0, 16)
    with pytest.raises(CompilationError, match="this return skips the rest of the kernel"):
        python_ir(return_past_the_code_after_the_loop, Q0, 16)


def test_the_round_of_a_reset_last_in_its_round_is_the_reset_s():
    """The loop around takes the reset loop's results, and its round ends
    where the reset loop ends."""
    kernel = _shape(SHAPES["the reset last in the round"][0])
    ir = python_ir(kernel, Q0, 100, 16)
    names = kinds(ir)
    outer, inner = [i for i, name in enumerate(names) if name == "scf.for"]
    ends = [i for i, name in enumerate(names) if name == "scf.for_end"]
    assert outer < inner < ends[0] < ends[1]
    leave = names.index("pulse.leave_if")
    assert inner < leave < ends[0]
    assert (ops_of(ir)[outer].attrs["ub"], ops_of(ir)[inner].attrs["ub"]) == (100, 16)
    # Nothing of the round of the loop around follows the reset but its yield.
    assert names[ends[0] + 1 : ends[1]] == ["scf.yield"]


# ── What a kernel without such a loop runs ───────────────────────────


def test_a_break_on_a_python_value_does_not_load_the_module():
    """Decoding and tracing a loop with a ``break`` on a Python value, taken
    or not, short or long, asks nothing of this feature."""
    script = """
import sys
import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square, wait

@pulse.kernel
def k(qudit, tries: int, early: bool):
    d = get_drive_line(qudit)
    for _ in range(tries):
        if early:
            break
        drive(d, square(16, 0.1))
        wait(d, 8)
        early and wait(d, 8)

q = pulse.quantum_system("transmon_surface17").qudits[0]
for tries in (2, 16):
    for early in (False, True):
        pulse.compile(k).lower(q, tries, early)
assert "cudaq_pulse.kernel._loop_exit" not in sys.modules, "loaded"
print("not loaded")
"""
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True)
    assert done.returncode == 0 and done.stdout.strip() == "not loaded", done.stderr


def _left_loop(q, n):
    for _ in range(n):
        if q:
            break
    return n


def test_the_decoded_loop_is_as_any_other():
    from cudaq_pulse.kernel import _bytecode_normalize as bc

    decoded = bc.decode(_left_loop.__code__)
    (header,) = [arg for op, arg in decoded.instrs if op == bc.FOR_ITER]
    assert header[1] is False


# ── A loop that is written out ───────────────────────────────────────


@pulse.kernel
def one_call_a_round(qudit, tries: int):
    r = get_readout_line(qudit)
    pulse_ = square(64, 0.05)
    for _ in range(tries):
        m = readout(r, pulse_)
        if not m:
            break


@pytest.mark.level0
@pytest.mark.parametrize("budget", [1, 2, 8])
def test_a_loop_under_the_unroll_threshold_is_refused_by_name(budget):
    """Its rounds are written out one after the other, and its first round
    has come to the if before anything knows the loop is left there."""
    rounds = "1 round" if budget == 1 else f"{budget} rounds"
    with pytest.raises(
        CompilationError,
        match=r"this loop is left when the program runs \(line \d+\), and it is short enough "
        rf"to be written out round by round \({rounds}, with an unroll threshold of 8\)",
    ) as refused:
        python_ir(one_call_a_round, Q0, budget)
    assert "unroll_threshold=0" in str(refused.value)
    with pytest.raises(CompilationError, match="short enough to be written out round by round"):
        module_text(one_call_a_round, Q0, budget)
    # Over the threshold, and under it with a threshold of 0, it is kept.
    assert kinds(python_ir(one_call_a_round, Q0, 9)).count("pulse.leave_if") == 1
    kept = python_ir(one_call_a_round, Q0, budget, unroll_threshold=0)
    assert kinds(kept).count("pulse.leave_if") == 1


def test_what_ran_before_a_refused_short_loop_ran_once():
    amps = iter([0.11, 0.22])
    kernel = _once("drive(d, square(40, next(AMPS)))", "break", {"AMPS": amps})
    with pytest.raises(CompilationError, match="short enough to be written out round by round"):
        python_ir(kernel, Q0, 1)
    assert next(amps) == 0.22


def test_host_code_in_the_round_that_changes_state_runs_once_and_is_refused():
    """The tracer stops its attempt at the loop as one loop before code that
    changes state, writes the loop out, and the first round comes to the if:
    the loop cannot stay one loop."""
    amps = iter([0.11, 0.22, 0.33])
    scope = dict(vars(pulse)) | {"AMPS": amps}
    exec(
        "def k(qudit, tries: int):\n"
        "    d = get_drive_line(qudit)\n"
        "    r = get_readout_line(qudit)\n"
        "    for _ in range(tries):\n"
        "        drive(d, square(40, next(AMPS)))\n"
        "        m = readout(r, square(64, 0.05))\n"
        "        sync(d, r)\n"
        "        if not m:\n"
        "            break\n",
        scope,
    )
    with pytest.raises(CompilationError, match="so it must stay one loop, and it cannot"):
        python_ir(pulse.kernel(scope["k"]), Q0, 16)
    assert next(amps) == 0.22


def test_a_helper_with_such_a_loop_is_read_as_before():
    """The helper check reads a helper's decoded code: one whose loop has a
    break still changes nothing, so the kernel's loop around it stays one."""

    def first_big(levels):
        found = 0.0
        for level in range(len(levels)):
            if levels[level] > 0.15:
                found = levels[level]
                break
        return found

    def scan(levels):
        for level in range(len(levels)):
            if levels[level] > 0.15:
                break
        return 0.2

    for helper in (first_big, scan):

        @pulse.kernel
        def train(qudit, tries: int):
            d = get_drive_line(qudit)
            for _ in range(tries):
                drive(d, square(16, helper((0.1, 0.2, 0.3))))  # noqa: B023

        names = kinds(python_ir(train, Q0, 1000))
        assert names.count("scf.for") == 1 and names.count("pulse.drive") == 1


@pulse.classical(max_latency_ns=200, link="controller")
def first_set(bits: pulse.Bits) -> bool:
    for index in range(1):
        if bits[index]:
            break
    return bool(bits[0])


@pulse.kernel
def asks_a_function_with_such_a_loop(qudit):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    m = readout(r, square(64, 0.05))
    sync(d, r)
    if first_set.submit([m]).result():
        drive(d, square(16, 0.1))


def test_a_classical_function_with_such_a_loop_is_read_as_before():
    text = module_text(asks_a_function_with_such_a_loop, Q0)
    assert text.count("classical.submit") == 1 and "pulse.leave_if" not in text


@pulse.kernel
def returns_in_both_arms_after_such_a_loop(qudit, tries: int):
    d = get_drive_line(qudit)
    r = get_readout_line(qudit)
    m = readout(r, square(64, 0.05))
    for _ in range(tries):
        again = readout(r, square(64, 0.05))
        sync(d, r)
        if not again:
            break
    if m:
        drive(d, square(16, 0.1))
        return
    wait(d, 8)
    return


def test_arms_that_meet_at_a_return_are_found_as_before():
    names = kinds(python_ir(returns_in_both_arms_after_such_a_loop, Q0, 16))
    assert names.count("pulse.leave_if") == 1 and names.count("scf.if") == 1
