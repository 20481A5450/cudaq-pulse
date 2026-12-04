# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Sites in program order (cudaq_pulse._sites): where each qudit that can be
moved sits while a kernel is traced, and the rules a move is held to.

No move statement exists yet. A test statement stands in for it: ``move``
below, which the tracer is taught here to run as the statement will run, by
calling ``_sites.moved(tracer, line, qudits, to, duration)`` and taking the
move's time as a wait on a stand-in line. ``where()`` records where the
qudits are at that point (``_sites.now``). The quantum system's sites are
given through ``_sites.system_sites``, the one place that reads them.
"""

from __future__ import annotations

import linecache
import math
import random

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import _sites
from cudaq_pulse.controller import ControllerLimitError, DriveLine
from cudaq_pulse.kernel import _emitter
from cudaq_pulse.quantum_systems import PhysicalQudit

# Eight qudits that can be moved (0..7, starting at sites 0..7), a row of 16
# sites at y = 0 and one at y = 40 um; qudit 8's drive line stands in for the
# move line, qudit 9 is a spare.
ROW = [(6.0 * i, 0.0) for i in range(16)]
POSITIONS = ROW + [(6.0 * i, 40.0) for i in range(16)]
START = {q: q for q in range(8)}
QS = pulse.quantum_system(
    name="sited",
    qudits={
        i: PhysicalQudit(i, 5.0e9 + 1.0e7 * i, 50.0, 30.0, anharmonicity_hz=-2.5e8)
        for i in range(10)
    },
    clock_ghz=1.0,
)
BOX = pulse.Controller(
    clock_ghz=1.0,
    drive_lines=[DriveLine(i) for i in range(10)],
    readout_lines=list(range(10)),
)


class StandInMoveLine:
    """A move line's rules as plain data: 1 us per um of the longest path,
    and qudits moved together keep their order along x and along y."""

    name = "aod"

    def __init__(self, ns_per_um: float = 1000.0, keeps_order: bool = True) -> None:
        self.ns_per_um = ns_per_um
        self.keeps_order = keeps_order
        self.asked: list[tuple[dict[int, int], dict[int, int]]] = []

    def shortest_ns(self, positions, at, moving):
        self.asked.append((dict(at), dict(moving)))
        if self.keeps_order:
            qs = sorted(moving)
            for i, a in enumerate(qs):
                for b in qs[i + 1 :]:
                    for axis, word in ((0, "x"), (1, "y")):
                        before = positions[at[a]][axis] - positions[at[b]][axis]
                        after = positions[moving[a]][axis] - positions[moving[b]][axis]
                        if before * after < 0 or (before != 0) != (after != 0):
                            raise ControllerLimitError(
                                [f"aod: qudits {a} and {b} would cross or merge along {word}"]
                            )
        longest = max(math.dist(positions[at[q]], positions[s]) for q, s in moving.items())
        return self.ns_per_um * longest


LINE = StandInMoveLine()
ALL = [QS.qudits[i] for i in range(8)]
MOVES: list[tuple[tuple[int, ...], float]] = []
SEEN: list[tuple[dict[int, int], ...]] = []


def move(line, *qudits, to, duration=None):
    """The test statement (see the module docstring); never runs on the host."""
    raise AssertionError("move() runs only in a kernel")


def where():
    """Records where the qudits are at this point of the trace."""
    raise AssertionError("where() runs only in a kernel")


@pytest.fixture(autouse=True)
def statements(monkeypatch):
    monkeypatch.setattr(_sites, "system_sites", lambda system: (POSITIONS, START))
    plain = _emitter.PulseIREmitter._dispatch_call

    def dispatch(self, callable_val, call_args, kwargs):
        if callable_val is move:
            line, *qudits = call_args
            given = dict(kwargs or {})
            from_sites, ns = _sites.moved(self, LINE, qudits, given["to"], given.get("duration"))
            MOVES.append((from_sites, ns))
            self._push_pulse_results("wait", [line, round(ns * self.b.clock_ghz)])
            return
        if callable_val is where:
            SEEN.append(_sites.now(self))
            self.stack.append(None)
            return
        plain(self, callable_val, call_args, kwargs)

    monkeypatch.setattr(_emitter.PulseIREmitter, "_dispatch_call", dispatch)
    LINE.__init__()
    MOVES.clear()
    SEEN.clear()


def lowered(kernel):
    q = QS.qudits
    return pulse.compile(kernel, quantum_system=QS, control_system=BOX).lower(
        q[0], q[1], q[2], q[3], q[8]
    )


def ops(low, kind):
    return low.mlir().count(kind)


def refused(kernel, error=pulse.CompilationError):
    with pytest.raises(error) as caught:
        lowered(kernel)
    notes = "".join(getattr(caught.value, "__notes__", ()))
    return str(caught.value), notes


def at(*pairs):
    found = dict(START)
    found.update(pairs)
    return found


# ── A move ─────────────────────────────────────────────────────────────────


@pulse.kernel
def there_and_back(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    move(aod, a, b, to=(16, 17))
    where()
    move(aod, a, b, to=(0, 1), duration=50_000)
    where()


@pytest.mark.level0
def test_a_move_puts_qudits_where_it_says_and_takes_the_lines_shortest_duration():
    low = lowered(there_and_back)
    assert SEEN == [(at((0, 16), (1, 17)),), (at(),)]
    # 40 um at 1 us per um, then the given 50 us.
    assert MOVES == [((0, 1), 40_000.0), ((16, 17), 50_000.0)]
    assert low.duration == 90 * pulse.us
    assert LINE.asked[0] == (at(), {0: 16, 1: 17})


@pulse.kernel
def onto_another(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    move(aod, a, to=(1,))


@pulse.kernel
def swap_in_one_move(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, b, to=(1, 0), duration=10_000)


def test_a_site_holds_one_qudit():
    message, notes = refused(onto_another)
    assert "qudit 0 to site 1, where qudit 1 sits" in message
    assert "move(aod, a, to=(1,))" in notes
    # Qudits that leave in the same move free their sites (the line's own
    # rule then refuses the crossing).
    message, _ = refused(swap_in_one_move, ControllerLimitError)
    assert "would cross or merge along x" in message


@pulse.kernel
def too_fast(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, to=(16,), duration=39_999)


@pulse.kernel
def fast_enough(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, to=(16,), duration=40_000)


@pytest.mark.level0
def test_a_move_shorter_than_its_line_allows_is_a_controller_limit():
    message, notes = refused(too_fast, ControllerLimitError)
    assert "lasts 39999 ns and the line needs at least 40000 ns" in message
    assert "duration=39_999" in notes
    assert lowered(fast_enough).duration == 40 * pulse.us


@pulse.kernel
def to_a_float(a, b, c, d, aod_q, s: float):
    move(get_drive_line(aod_q), a, to=(s,))


@pulse.kernel
def twice_in_one(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, a, to=(16, 17))


@pulse.kernel
def too_few_sites(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, b, to=(16,))


@pulse.kernel
def off_the_system(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, to=(32,))


@pulse.kernel
def no_site(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), aod_q, to=(16,))


def test_what_a_move_statement_refuses():
    q = QS.qudits
    with pytest.raises(pulse.CompilationError, match="known when the kernel is traced"):
        pulse.compile(to_a_float, quantum_system=QS, control_system=BOX).lower(
            q[0], q[1], q[2], q[3], q[8], 16.0
        )
    assert "lists qudit 0 twice" in refused(twice_in_one)[0]
    assert "takes 2 sites in to=, got 1" in refused(too_few_sites)[0]
    assert "site 32, which the quantum system does not have" in refused(off_the_system)[0]
    assert "qudit 8 has no site" in refused(no_site)[0]


# ── Kept loops ─────────────────────────────────────────────────────────────


@pulse.kernel
def kept_cycle(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    line = get_drive_line(a)
    for _ in range(1000):
        drive(line, square(100, 0.1))
        sync(line, aod)
        move(aod, a, b, to=(16, 17))
        move(aod, a, b, to=(0, 1))
        sync(aod, line)
    where()


@pulse.kernel
def one_way(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    for i in range(3):
        move(aod, a, to=(16 + i,))
    where()


@pulse.kernel
def one_way_written_out(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    move(aod, a, to=(16,))
    move(aod, a, to=(17,))
    move(aod, a, to=(18,))
    where()


@pulse.kernel
def ends_elsewhere(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    for _ in range(3):
        move(aod, a, to=(16,), duration=50_000)
        move(aod, a, to=(17,), duration=50_000)
    where()


@pulse.kernel
def ends_elsewhere_written_out(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    move(aod, a, to=(16,), duration=50_000)
    move(aod, a, to=(17,), duration=50_000)
    move(aod, a, to=(16,), duration=50_000)
    move(aod, a, to=(17,), duration=50_000)
    move(aod, a, to=(16,), duration=50_000)
    move(aod, a, to=(17,), duration=50_000)
    where()


@pytest.mark.level0
def test_a_kept_loop_stays_kept_only_when_its_rounds_end_where_they_begin():
    low = lowered(kept_cycle)
    assert ops(low, "scf.for") == 1
    assert SEEN == [(at(),)]
    assert MOVES == [((0, 1), 40_000.0), ((16, 17), 40_000.0)]
    for kept, out in ((one_way, one_way_written_out), (ends_elsewhere, ends_elsewhere_written_out)):
        MOVES.clear()
        SEEN.clear()
        rolled = lowered(kept)
        rounds = (list(MOVES), list(SEEN))
        MOVES.clear()
        SEEN.clear()
        written = lowered(out)
        assert ops(rolled, "scf.for") == 0
        assert (list(MOVES), list(SEEN)) == rounds
        rolled_text = rolled.mlir().replace(kept.__name__, "k")
        assert rolled_text == written.mlir().replace(out.__name__, "k")
        assert rolled.duration == written.duration


def moves_and_back(aod, a):
    move(aod, a, to=(16,))
    move(aod, a, to=(0,))


@pulse.kernel
def helper_in_a_loop(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    for _ in range(100):
        moves_and_back(aod, a)
        for _ in range(10):
            move(aod, b, to=(17,))
            move(aod, b, to=(1,))


def leaves(aod, a):
    move(aod, a, to=(16,))


@pulse.kernel
def helper_that_leaves(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    for _ in range(2):
        leaves(aod, a)
        move(aod, b, to=(17,))
        for _ in range(4):
            move(aod, c, to=(18,))
    where()


def test_kept_loops_and_the_kernels_they_call():
    assert ops(lowered(helper_in_a_loop), "scf.for") == 2
    low = lowered(helper_that_leaves)
    # The outer loop ends elsewhere and is written out; its inner loop ends
    # where it began from its second round on, but not its first.
    assert ops(low, "scf.for") == 0
    assert SEEN == [(at((0, 16), (1, 17), (2, 18)),)]


# ── Measured ifs: sites per path ───────────────────────────────────────────


@pulse.kernel
def refill_then_clash(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, aod)
    if m:
        move(aod, a, to=(16,))
    where()
    move(aod, b, to=(16,))


@pulse.kernel
def refill_then_elsewhere(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, aod)
    if m:
        move(aod, a, to=(16,))
    else:
        drive(get_drive_line(b), square(40, 0.1))
    where()
    move(aod, b, to=(17,))
    where()


@pytest.mark.level0
def test_after_a_measured_if_each_rule_is_checked_on_every_path():
    message, notes = refused(refill_then_clash)
    assert "qudit 1 to site 16, where qudit 0 sits on path 2 of 2" in message
    assert "move(aod, b, to=(16,))" in notes
    assert SEEN == [(at(), at((0, 16)))]
    SEEN.clear()
    lowered(refill_then_elsewhere)
    assert SEEN == [(at(), at((0, 16))), (at((1, 17)), at((0, 16), (1, 17)))]
    # The line is asked once per path; the sites a qudit leaves are one
    # site when every path agrees.
    assert MOVES[-1] == ((1,), 40_000.0)


@pulse.kernel
def from_where_it_depends(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, aod)
    if m:
        move(aod, a, to=(16,))
    else:
        move(aod, a, to=(17,))
        move(aod, b, to=(18,))
    where()
    move(aod, a, to=(20,))
    where()


@pulse.kernel
def both_arms_alike(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    m = readout(r, square(200, 0.05))
    sync(r, aod)
    if m:
        move(aod, a, to=(16,))
    else:
        move(aod, a, to=(17,))
        move(aod, a, to=(16,))
    where()


def test_paths_that_differ_and_paths_that_meet():
    lowered(from_where_it_depends)
    assert SEEN == [
        (at((0, 16)), at((0, 17), (1, 18))),
        (at((0, 20)), at((0, 20), (1, 18))),
    ]
    # From site 16 the move is 24 um, from site 17 18 um: it takes the longer.
    assert MOVES[-1] == ((_sites.ANY_SITE,), 24_000.0)
    SEEN.clear()
    lowered(both_arms_alike)
    # The arms meet at the return: CPython gives the then arm its own copy
    # of the code after the if, which runs where that arm ends.
    assert SEEN[-1] == (at((0, 16)),)


@pulse.kernel
def refill_each_round(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    for _ in range(3):
        m = readout(r, square(200, 0.05))
        sync(r, aod)
        if m:
            move(aod, a, to=(16,))
        sync(aod, r)
    where()


@pulse.kernel
def there_and_back_on_one_path(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    for _ in range(3):
        m = readout(r, square(200, 0.05))
        sync(r, aod)
        if m:
            move(aod, a, to=(16,))
            move(aod, a, to=(0,))
        sync(aod, r)
    where()


def test_a_kept_loop_around_a_measured_if():
    # A round may leave the qudit moved: the loop is written out.
    low = lowered(refill_each_round)
    assert ops(low, "scf.for") == 0
    assert SEEN == [(at(), at((0, 16)))]
    SEEN.clear()
    assert ops(lowered(there_and_back_on_one_path), "scf.for") == 1
    assert SEEN == [(at(),)]


@pulse.kernel
def many_paths(a, b, c, d, aod_q):
    aod = get_drive_line(aod_q)
    r = get_readout_line(a)
    for k in range(7):
        m = readout(r, square(200, 0.05))
        sync(r, aod)
        if m:
            move(aod, ALL[k], to=(16 + k,))
        sync(aod, r)


def test_the_count_of_path_states_is_bounded():
    message, _ = refused(many_paths)
    assert f"more than {_sites.MOST_PATHS} different sets of sites" in message


# ── The prototype's cases that are order rules ─────────────────────────────


@pulse.kernel
def cross_columns(a, b, c, d, aod_q):
    move(get_drive_line(aod_q), a, b, to=(17, 16))


def test_the_lines_rules_are_the_lines():
    message, _ = refused(cross_columns, ControllerLimitError)
    assert "qudits 0 and 1 would cross or merge along x" in message
    assert LINE.asked == [(at(), {0: 17, 1: 16})]


# ── Generated programs against a replay of every path ──────────────────────

NAMES = ("a", "b", "c", "d")
TARGETS = (0, 1, 2, 3, 4, 16, 17, 18)


def _program(rng, depth=0):
    body = []
    for _ in range(rng.randint(1, 3)):
        kind = rng.random()
        if kind < 0.55 or depth >= 2:
            body.append(("move", rng.randrange(4), rng.choice(TARGETS)))
        elif kind < 0.8:
            then = _program(rng, depth + 1)
            body.append(("if", then, _program(rng, depth + 1) if rng.random() < 0.5 else []))
        else:
            body.append(("for", rng.randint(1, 3), _program(rng, depth + 1)))
    return body


def _source(body, indent):
    pad = "    " * indent
    lines = []
    for item in body:
        if item[0] == "move":
            lines.append(f"{pad}move(aod, {NAMES[item[1]]}, to=({item[2]},))")
        elif item[0] == "if":
            lines.append(f"{pad}m = readout(r, square(200, 0.05))")
            lines.append(f"{pad}sync(r, aod)")
            lines.append(f"{pad}if m:")
            lines.extend(_source(item[1], indent + 1))
            if item[2]:
                lines.append(f"{pad}else:")
                lines.extend(_source(item[2], indent + 1))
            lines.append(f"{pad}sync(aod, r)")
        else:
            lines.append(f"{pad}for _ in range({item[1]}):")
            lines.extend(_source(item[2], indent + 1))
    return lines


class _ClashError(Exception):
    pass


def _replay(body, states):
    """Every path state after *body*, each statement run on each state."""
    for item in body:
        if item[0] == "move":
            q, s = item[1], item[2]
            after = set()
            for state in states:
                if any(state[o] == s for o in range(8) if o != q):
                    raise _ClashError
                after.add(state[:q] + (s,) + state[q + 1 :])
            states = after
        elif item[0] == "if":
            states = _replay(item[1], states) | _replay(item[2], states)
        else:
            for _ in range(item[1]):
                states = _replay(item[2], states)
    return states


@pytest.mark.parametrize(
    "seed",
    # 235 and 946: an else arm that moves after a then arm that moves nothing away.
    [*range(40), 235, 946]
    + [pytest.param(s, marks=pytest.mark.level2) for s in range(40, 1000) if s not in (235, 946)],
)
def test_generated_programs_against_a_replay_of_every_path(seed):
    rng = random.Random(seed)
    body = _program(rng)
    source = "\n".join(
        [
            "def generated(a, b, c, d, aod_q):",
            "    aod = get_drive_line(aod_q)",
            "    r = get_readout_line(a)",
            *_source(body, 1),
            "    where()",
        ]
    )
    name = f"<generated sites program {seed}>"
    linecache.cache[name] = (len(source), None, source.splitlines(True), name)
    namespace = dict(globals())
    exec(compile(source, name, "exec"), namespace)
    kernel = pulse.kernel(namespace["generated"])
    try:
        expected = _replay(body, {tuple(range(8))})
    except _ClashError:
        with pytest.raises(pulse.CompilationError, match="a site holds one qudit"):
            lowered(kernel)
        return
    lowered(kernel)
    seen = {tuple(state[q] for q in range(8)) for state in SEEN[-1]}
    assert seen == expected, source
