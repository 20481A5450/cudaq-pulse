# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A run-time wait holds back only the lines that depend on it: qubits that
wait on answers of their own keep their own timing, and lines wait for one
another only where a sync, a shared answer or a shared resource ties them."""

from __future__ import annotations

import cudaq_pulse as pulse
import pytest

from tests._handles import Q
from tests.classical._schedule_matrix import line_timelines

POLICIES = ("asap", "alap")
TAKES = ("result", "timeout", "blocking")
LONG, RO, BOUNDS = 2000, 200, (16, 4000)


def _length(mode):
    def length(bits: pulse.Bits) -> float:
        return 100.0 + 50.0 * bits[0]

    return pulse.classical(length, name=f"length_{mode}", max_latency_ns=50, latency_mode=mode)


LENGTH = {"bounded": _length("bounded"), "blocking": _length("blocking")}


def _take(future, take):
    if take == "timeout":
        _, x = future.result(timeout=100 * pulse.ns)
        return x
    return future.result()


def _round(q, take):
    """Measure, ask for a wait's length from the bit, wait that long and
    drive."""
    d = get_drive_line(q)
    r = get_readout_line(q)
    drive(d, square(40, 0.1))
    m = readout(r, square(RO, 0.05))
    fn = LENGTH["blocking" if take == "blocking" else "bounded"]
    wait(d, _take(fn.submit([m]), take), bounds=BOUNDS)
    drive(d, square(40, 0.1))


def _busy(p, length=LONG):
    e = get_drive_line(p)
    drive(e, square(length, 0.01))
    return e, e.tone


def _own(low, k=0):
    """The pulses and waits on qudit *k*'s lines, with their timing."""
    qudit = low.qudits[k]
    return [
        (e.kind, e.start_cycles, e.duration_cycles)
        for e in low.schedule
        if e.link is None and e.qudit == qudit
    ]


def _timed(low):
    """When each line plays and waits at run time, with back-to-back
    pulses (which unrolling fuses) as one."""
    spans = sorted(
        (e.line, e.kind, e.start_cycles, e.start_cycles + e.duration_cycles)
        for e in low.schedule
        if e.kind in ("drive", "readout") or (e.kind == "wait" and e.duration_cycles == BOUNDS[0])
    )
    merged: list[list] = []
    for line, kind, start, end in spans:
        last = merged[-1] if merged else None
        if last and last[:2] == [line, kind] and kind != "wait" and last[3] == start:
            last[3] = end
        else:
            merged.append([line, kind, start, end])
    return merged


def _lower(kernel, *args, **options):
    return pulse.compile(kernel, **options).lower(*args)


@pytest.mark.parametrize("take", TAKES)
@pytest.mark.parametrize("policy", POLICIES)
def test_two_qudits_with_their_own_waits_do_not_stall_each_other(policy, take):
    def pair(length):
        @pulse.kernel
        def k(q, p):
            _round(q, take)
            _busy(p, length)
            _round(p, take)

        return _lower(k, Q[0], Q[1], schedule=policy)

    low = pair(LONG)
    timelines = line_timelines(low)
    assert len(set(timelines.values())) == 2
    # q runs the same however long p is busy before its own wait; they
    # share only the link.
    assert _own(low) == _own(pair(8))
    waits = [e for e in low.schedule if e.kind == "wait" and e.link is None]
    assert min(w.start_cycles for w in waits) < LONG


@pytest.mark.parametrize("take", TAKES)
@pytest.mark.parametrize("policy", POLICIES)
def test_a_sync_after_a_run_time_wait_still_aligns(policy, take):
    @pulse.kernel
    def k(q, p):
        d = get_drive_line(q)
        r = get_readout_line(q)
        e, u = _busy(p)
        m = readout(r, square(RO, 0.05))
        wait(d, _take(LENGTH["blocking" if take == "blocking" else "bounded"].submit([m]), take))
        sync(d, e)
        drive(d, square(40, 0.1))
        drive(e, square(40, 0.1), tone=u)

    low = _lower(k, Q[0], Q[1], schedule=policy)
    (variable,) = [e for e in low.schedule if e.kind == "wait" and e.link is None and e.line == 0]
    after = [e for e in low.schedule if e.kind == "drive" and e.duration_cycles == 40]
    assert len(after) == 2
    assert after[0].start_cycles == after[1].start_cycles >= variable.end
    assert after[0].start_cycles >= LONG


@pytest.mark.parametrize("take", TAKES)
@pytest.mark.parametrize("policy", POLICIES)
def test_an_answer_used_on_two_lines_holds_back_both(policy, take):
    @pulse.kernel
    def k(q, p):
        d = get_drive_line(q)
        r = get_readout_line(q)
        e, u = _busy(p)
        m = readout(r, square(RO, 0.05))
        x = _take(LENGTH["blocking" if take == "blocking" else "bounded"].submit([m]), take)
        wait(d, x, bounds=BOUNDS)
        wait(e, x, bounds=BOUNDS)
        drive(d, square(40, 0.1))

    low = _lower(k, Q[0], Q[1], schedule=policy)
    assert len(set(line_timelines(low).values())) == 1
    waits = [e for e in low.schedule if e.kind == "wait" and e.link is None]
    on_q, on_p = (next(w for w in waits if w.line == k) for k in (0, 2))
    # The wait on p waits for p's pulse, and q's for p's wait: one barrier
    # after the other.
    assert (
        on_p.start_cycles >= LONG
        and on_q.start_cycles >= on_p.end
        or (on_q.start_cycles >= LONG and on_p.start_cycles >= on_q.end)
    )


@pytest.mark.parametrize("take", ("result", "timeout"))
@pytest.mark.parametrize("inner", POLICIES)
@pytest.mark.parametrize("policy", POLICIES)
def test_a_called_kernel_with_its_own_schedule_feeds_only_its_lines(policy, inner, take):
    @pulse.kernel(schedule=inner)
    def measure(q):
        d = get_drive_line(q)
        r = get_readout_line(q)
        drive(d, square(40, 0.1))
        return LENGTH["bounded"].submit([readout(r, square(RO, 0.05))])

    def own(q):
        d = get_drive_line(q)
        wait(d, _take(measure(q), take), bounds=BOUNDS)
        drive(d, square(40, 0.1))

    def pair(length):
        @pulse.kernel
        def k(q, p):
            own(q)
            _busy(p, length)
            own(p)

        return _lower(k, Q[0], Q[1], schedule=policy)

    low = pair(LONG)
    assert len(set(line_timelines(low).values())) == 2
    assert _own(low) == _own(pair(8))


@pytest.mark.pairwise
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("unroll", [0, 10**6])
@pytest.mark.parametrize("take", TAKES)
@pytest.mark.parametrize("policy", POLICIES)
def test_loops_of_their_own_waits_do_not_stall_each_other(policy, take, unroll, shared):
    def pair(length, unroll):
        @pulse.kernel
        def k(q, p, n: int):
            _busy(p, length)
            if shared:
                for _ in range(n):
                    _round(q, take)
                    _round(p, take)
            else:
                for _ in range(n):
                    _round(q, take)
                for _ in range(n):
                    _round(p, take)

        return _lower(k, Q[0], Q[1], 3, schedule=policy, unroll_threshold=unroll)

    low = pair(LONG, unroll)
    assert len(set(line_timelines(low).values())) == 2
    assert _own(low) == _own(pair(8, unroll))
    # Rolled or unrolled, the loop runs the same.
    other = pair(LONG, 10**6 - unroll)
    assert _timed(low) == _timed(other)


@pytest.mark.parametrize("policy", POLICIES)
def test_one_line_keeps_its_program(policy):
    @pulse.kernel
    def k(q):
        _round(q, "result")

    low = _lower(k, Q[0], schedule=policy)
    assert "classical.timeline" not in low.mlir()


def test_requests_of_two_timelines_over_one_link_stay_in_their_loop():
    # The first call of a round is on the timeline of the run-time wait,
    # the second on that of a line the wait does not hold: over one link,
    # the first repeats with the wait and the second as fast as it is sent.
    # Each has the period of its timeline, and the loop is kept.
    from cudaq_pulse.classical import Link

    system = pulse.ControlSystem(
        controllers=[pulse.Controller()],
        links={"host": Link(), "decoder": Link(slots=100_000)},
    )

    @pulse.kernel
    def two(q, p, t, rounds: int):
        d = get_drive_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        m = readout(s, square(RO, 0.05))
        other = readout(w, square(RO - 20, 0.05))
        tau = LENGTH["bounded"].submit([m]).result()
        for _ in range(rounds):
            SEEN.submit([m]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, 0.1))
            SEEN.submit([other]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, 0.1))

    def lowered(rounds, unroll):
        return _lower(
            two,
            Q[0],
            Q[1],
            Q[2],
            rounds,
            schedule="asap",
            unroll_threshold=unroll,
            control_system=system,
        )

    rolled, written = lowered(200, 0), lowered(200, 10**6)
    assert len(set(line_timelines(rolled).values())) == 2
    assert _events(rolled) == _events(written)
    assert rolled.mlir().count("scf.for") == 1
    assert len(rolled.mlir().splitlines()) == len(lowered(2000, 0).mlir().splitlines())


# A measurement a loop carries: read on one readout line before the loop, on
# another in it.

CARRIED_POLICIES = ("asap", "alap", "rcp", "alap_rcp")
# The shapes whose kept loop is scheduled as the loop written out.
APART = ("read", "handed", "handed to a later name", "read after the loop", "two calls")


def _seen(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


SEEN = pulse.classical(_seen, name="seen", max_latency_ns=40, link=1)


def _carried(shape, ro=RO, amplitude=0.1):
    """A kernel whose loop calls ``seen`` on a carried measurement while a
    wait of run-time length holds back the drive line. The measurement is
    read on *s* before the loop and then, by *shape*: read on *r* in every
    round (with a second call, on the first measurement, in "two calls");
    handed on from a second name, which starts on *w* and is read on *r*
    (the second name carried after the first, before it, or the first read
    after the loop too); exchanged with a second one, read on *w*, in
    every round."""
    if shape == "read":

        @pulse.kernel
        def read(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            m = readout(s, square(ro, 0.05))
            tau = LENGTH["bounded"].submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, amplitude))
                m = readout(r, square(ro, 0.05))

        return read
    if shape == "two calls":

        @pulse.kernel
        def two_calls(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            first = readout(s, square(ro, 0.05))
            m = readout(s, square(ro, 0.05))
            tau = LENGTH["bounded"].submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, amplitude))
                SEEN.submit([first]).result()
                m = readout(r, square(ro, 0.05))

        return two_calls
    if shape == "handed":

        @pulse.kernel
        def handed(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            w = get_readout_line(t)
            m = readout(s, square(ro, 0.05))
            n = readout(w, square(ro - 20, 0.05))
            tau = LENGTH["bounded"].submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, amplitude))
                m = n
                n = readout(r, square(ro, 0.05))

        return handed
    if shape == "handed to a later name":
        # A loop carries its names in their order: here the name handed to
        # comes after the one it takes.

        @pulse.kernel
        def handed_later(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            w = get_readout_line(t)
            m = readout(s, square(ro, 0.05))
            earlier = readout(w, square(ro - 20, 0.05))
            tau = LENGTH["bounded"].submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, amplitude))
                m = earlier
                earlier = readout(r, square(ro, 0.05))

        return handed_later
    if shape == "read after the loop":

        @pulse.kernel
        def read_after(q, p, t, rounds: int):
            d = get_drive_line(q)
            r = get_readout_line(q)
            s = get_readout_line(p)
            w = get_readout_line(t)
            m = readout(s, square(ro, 0.05))
            n = readout(w, square(ro - 20, 0.05))
            tau = LENGTH["bounded"].submit([m]).result()
            for _ in range(rounds):
                SEEN.submit([m]).result()
                wait(d, tau, bounds=BOUNDS)
                drive(d, square(40, amplitude))
                m = n
                n = readout(r, square(ro, 0.05))
            SEEN.submit([m]).result()

        return read_after

    @pulse.kernel
    def exchanged(q, p, t, rounds: int):
        d = get_drive_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        m = readout(s, square(ro, 0.05))
        n = readout(w, square(ro - 20, 0.05))
        tau = LENGTH["bounded"].submit([m]).result()
        for _ in range(rounds):
            SEEN.submit([m]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, amplitude))
            m, n = n, m

    return exchanged


def _events(low):
    return sorted((e.kind, e.line, e.start_cycles, e.duration_cycles) for e in low.schedule)


def _calls(low):
    return [
        (c.function, c.submit_cycles, c.due_cycles, c.taken_cycles, c.first_use_cycles)
        for c in low.classical_report()
    ]


def _both(kernel, trips, **options):
    """*kernel* with its loop kept and with its loop written out."""
    return (
        _lower(kernel, Q[0], Q[1], Q[2], trips, unroll_threshold=unroll, **options)
        for unroll in (0, 10**6)
    )


# The cases beside the pairs each catch a fault the pairs miss.
@pytest.mark.pairwise(keep=["asap-read-1000"])
@pytest.mark.parametrize("trips", (1, 2, 3, 5, 1000))
@pytest.mark.parametrize("shape", APART)
@pytest.mark.parametrize("policy", CARRIED_POLICIES)
def test_a_carried_measurement_keeps_the_timelines_of_its_lines(policy, shape, trips):
    rolled, written = _both(_carried(shape), trips, schedule=policy)
    # The readout lines wait for the drive line's run-time wait only where
    # the program written out makes them (with lanes, three readout lines
    # are more than the lanes there are, and every line waits).
    if policy in POLICIES:
        assert len(set(line_timelines(written).values())) > 1
    assert line_timelines(rolled) == line_timelines(written)
    assert _events(rolled) == _events(written)
    assert _calls(rolled) == _calls(written)
    assert rolled.duration == written.duration


@pytest.mark.parametrize("shape", APART)
@pytest.mark.parametrize("policy", POLICIES)
def test_a_carried_measurement_keeps_its_timelines_scheduled_once(policy, shape):
    # With no pass after the schedule, the kernel is scheduled once: the
    # timelines are those found with the first round ahead of the loop.
    rolled, written = _both(_carried(shape), 5, schedule=policy, passes=())
    assert len(set(line_timelines(rolled).values())) > 1
    assert line_timelines(rolled) == line_timelines(written)
    assert _events(rolled) == _events(written)


@pytest.mark.parametrize("shape", (*APART, "exchanged"))
def test_a_loop_that_carries_a_measurement_stays_a_loop(shape):
    kernel = _carried(shape)
    sizes = []
    for trips in (10, 1000, 100_000):
        text = _lower(kernel, Q[0], Q[1], Q[2], trips, schedule="asap", unroll_threshold=0).mlir()
        # One loop, and the rounds ahead of it are no more with more rounds.
        assert text.count("scf.for") == 1
        sizes.append(len(text.splitlines()))
    assert len(set(sizes)) == 1
    if shape != "exchanged":
        # ... and they are ahead of it: the lines are apart.
        rolled = _lower(kernel, Q[0], Q[1], Q[2], 1000, schedule="asap", unroll_threshold=0)
        assert len(set(line_timelines(rolled).values())) > 1


@pytest.mark.parametrize("policy", ("rcp", "alap_rcp"))
def test_with_more_lines_than_lanes_no_round_runs_ahead(policy):
    # Three readout lines are more than the readout lanes: every line waits
    # for every run-time wait, and a round ahead of the loop would set no
    # line apart. The schedule runs the loop's first round ahead of it, as
    # it does when nothing is carried from another line, and no more.
    rolled = _lower(_carried("handed"), Q[0], Q[1], Q[2], 1000, schedule=policy, unroll_threshold=0)
    assert set(line_timelines(rolled).values()) == {0}
    text = rolled.mlir()
    # (the request for the wait's length and that round's).
    assert text[: text.index("scf.for")].count("classical.submit %") == 2


@pytest.mark.parametrize("trips", (2, 5, 6))
@pytest.mark.parametrize("policy", POLICIES)
def test_exchanged_measurements_stay_on_one_timeline(policy, trips):
    # Each round reads the measurement the round before set aside: the call
    # is on the timeline of one readout line, then of the other, in turn,
    # which no round executed ahead of the loop separates. The lines stay
    # joined, as every line the loop's values pass through is.
    rolled, written = _both(_carried("exchanged"), trips, schedule=policy)
    assert len(set(line_timelines(written).values())) == 2
    assert len(set(line_timelines(rolled).values())) == 1
    assert rolled.duration >= written.duration


def _either(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0] ^ bits[1]]


EITHER = pulse.classical(_either, name="either", max_latency_ns=40, link=1)


@pytest.mark.parametrize("trips", (1, 2, 5))
@pytest.mark.parametrize("policy", POLICIES)
def test_a_call_on_a_carried_and_a_kept_measurement_ties_their_lines(policy, trips):
    # Every round's call also reads a measurement from before the loop, on
    # w: the line the carried one starts on and the line it is read on in
    # the loop are both on w's timeline, from the second round on.
    @pulse.kernel
    def tied(q, p, t, rounds: int):
        d = get_drive_line(q)
        r = get_readout_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        m = readout(s, square(RO, 0.05))
        kept = readout(w, square(RO - 20, 0.05))
        tau = LENGTH["bounded"].submit([m]).result()
        for _ in range(rounds):
            EITHER.submit([m, kept]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, 0.1))
            m = readout(r, square(RO, 0.05))

    rolled, written = _both(tied, trips, schedule=policy)
    assert line_timelines(rolled) == line_timelines(written)
    assert _events(rolled) == _events(written)
    assert _calls(rolled) == _calls(written)
    if trips > 1:
        r, s, w = (line_timelines(rolled)[k] for k in (1, 2, 3))
        assert r == s == w


def test_rounds_ahead_that_set_no_line_apart_are_not_kept():
    # The inner loop's one round reads m0 from s or from r, and its lines
    # would be apart from the outer loop's first round on; but the branch
    # after the loops, on the waiting line, ties every line: with rounds
    # ahead or without, there is one timeline, and the module stays as it
    # is (three requests in two loops).
    @pulse.kernel
    def nested(q, p, t, rounds: int):
        b = get_drive_line(p)
        r = get_readout_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        m0 = readout(s, square(83, 0.05))
        m1 = readout(w, square(23, 0.05))
        tau = LENGTH["bounded"].submit([m1]).result()
        for _ in range(rounds):
            EITHER.submit([m0, m1]).result()
            for _ in range(1):
                SEEN.submit([m0]).result()
                m1 = readout(s, square(52, 0.05))
            m0 = readout(r, square(90, 0.05))
        wait(b, tau, bounds=BOUNDS)
        if m1:
            drive(b, square(9, 0.1))

    rolled, written = _both(nested, 3, schedule="asap")
    assert len(set(line_timelines(rolled).values())) == 1
    assert _events(rolled) == _events(written)
    text = rolled.mlir()
    assert text.count(" = classical.submit ") == 3
    assert text.count("scf.for") == 2


def _two_slots():
    from cudaq_pulse.classical import Link

    return pulse.ControlSystem(
        controllers=[pulse.Controller(feedback_latency_cycles=9)],
        links={"host": Link(fixed_ns=3, slots=2), "decoder": Link(feedback_ns=20)},
    )


def _bit(bits: pulse.Bits) -> pulse.Bits:
    return [bits[0]]


def _tenth(bits: pulse.Bits) -> float:
    return 0.1 * bits[0]


# Calls over the first link (the one of two slots in _two_slots).
BIT_LAZY = pulse.classical(_bit, name="bit_lazy", max_latency_ns=150, submit="lazy")
BIT_SOON = pulse.classical(_bit, name="bit_soon", max_latency_ns=80, submit="lazy")
BIT_NOW = pulse.classical(_bit, name="bit_now", max_latency_ns=150)
TENTH_LAZY = pulse.classical(_tenth, name="tenth_lazy", max_latency_ns=80, submit="lazy")
TENTH_NOW = pulse.classical(_tenth, name="tenth_now", max_latency_ns=80)
TENTH_OTHER = pulse.classical(_tenth, name="tenth_other", max_latency_ns=40, link=1, submit="lazy")


def test_a_request_that_reads_nothing_of_its_rounds_keeps_its_loop():
    # The second request of a round reads a measurement from before the
    # loop: only the run-time waits of its timeline hold it to its round.
    # With the first round ahead of the loop it would be on a timeline
    # without them, and go out as fast as the link's two slots take it: in
    # bursts, which no kept loop holds. The loop stays as it is, its lines
    # joined, and is as long whatever its rounds.
    @pulse.kernel
    def free(q, p, t, rounds: int):
        a = get_drive_line(q)
        b = get_drive_line(p)
        c = get_drive_line(t)
        r = get_readout_line(q)
        s = get_readout_line(p)
        n = readout(r, square(62, 0.05))
        tau = LENGTH["bounded"].submit([n]).result()
        wait(c, tau, bounds=BOUNDS)
        first = readout(s, square(16, 0.05))
        for _ in range(rounds):
            SEEN.submit([n]).result()
            wait(a, tau, bounds=BOUNDS)
            wait(b, tau, bounds=BOUNDS)
            BIT_LAZY.submit([first]).result()
            n = readout(s, square(37, 0.05))
        wait(b, tau, bounds=BOUNDS)

    sizes = []
    for trips in (40, 400):
        low = _lower(
            free,
            Q[0],
            Q[1],
            Q[2],
            trips,
            schedule="asap",
            unroll_threshold=0,
            control_system=_two_slots(),
        )
        text = low.mlir()
        assert text.count("scf.for") == 1
        sizes.append(len(text.splitlines()))
        assert len(set(line_timelines(low).values())) == 1
    assert len(set(sizes)) == 1


@pytest.mark.parametrize("policy", POLICIES)
def test_requests_that_no_wait_holds_before_run_ahead_with_their_round(policy):
    # The inner loop's requests read a measurement the outer loop carries,
    # and no run-time wait is in the inner loop: nothing holds them to its
    # rounds with the outer loop's first round ahead of it or without. That
    # round is executed ahead, and the kept loops are scheduled as the loops
    # written out, on a link of two slots too.
    @pulse.kernel
    def nested(q, p, t, rounds: int):
        a = get_drive_line(q)
        b = get_drive_line(p)
        c = get_drive_line(t)
        r = get_readout_line(q)
        w = get_readout_line(t)
        m = readout(r, square(28, 0.05))
        tau = TENTH_LAZY.submit([m]).result()
        wait(b, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
        for _ in range(rounds):
            drive(c, square(9, 0.00001))
            for _ in range(4):
                BIT_SOON.submit([m]).result()
                TENTH_OTHER.submit([m]).result()
            m = readout(w, square(85, 0.05))
        wait(a, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
        BIT_NOW.submit([m]).result()

    rolled, written = _both(nested, 9, schedule=policy, control_system=_two_slots())
    assert len(set(line_timelines(rolled).values())) > 1
    assert line_timelines(rolled) == line_timelines(written)
    assert _calls(rolled) == _calls(written)
    assert rolled.duration == written.duration
    assert rolled.mlir().count("scf.for") >= 2


@pytest.mark.parametrize("policy", POLICIES)
def test_beside_exchanged_names_no_round_runs_ahead(policy):
    # One name is read on w before the loop and on r in it; two others are
    # exchanged each round, which keeps their lines joined where the loop
    # written out has them on two timelines in turn. With the first round
    # ahead of the loop beside that, the lines would be apart in another way
    # than written out, and over a link of two slots the rounds would end
    # later than with the lines joined. The loop stays as it is.
    @pulse.kernel
    def ring(q, p, t, u, rounds: int):
        a = get_drive_line(q)
        b = get_drive_line(p)
        r = get_readout_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        x = get_readout_line(u)
        m0 = readout(x, square(16, 0.05))
        m1 = readout(w, square(52, 0.05))
        m2 = readout(s, square(84, 0.05))
        tau = TENTH_LAZY.submit([m2]).result()
        readout(r, square(85, 0.05))
        wait(b, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))
        for _ in range(rounds):
            TENTH_NOW.submit([m1]).result()
            BIT_LAZY.submit([m2]).result()
            drive(a, square(10, tau * 0.0001))
            m0, m2 = m2, m0
            m1 = readout(r, square(47, 0.05))
        BIT_NOW.submit([m0]).result()
        BIT_NOW.submit([m1]).result()
        wait(b, (tau * 400.0 + 20.0) * pulse.ns, bounds=(8 * pulse.ns, 400 * pulse.ns))

    def lowered(unroll, **system):
        return _lower(
            ring, Q[0], Q[1], Q[2], Q[3], 9, schedule=policy, unroll_threshold=unroll, **system
        )

    for system in ({}, {"control_system": _two_slots()}):
        rolled, written = lowered(0, **system), lowered(10**6, **system)
        assert rolled.duration <= written.duration
        # The line the name starts on and the one it is read on in the loop
        # are on one timeline: the lines are in the order a, b, r, s, w, x.
        timelines = list(line_timelines(rolled).values())
        assert timelines[2] == timelines[4]
    # Over the two slots the loop's requests are all in the loop: before it
    # there is the one for the wait's length.
    text = rolled.mlir()
    assert text[: text.index("scf.for")].count(" = classical.submit ") == 1


def test_a_value_tied_to_a_kept_one_runs_no_round_ahead_beside_a_loop_that_does():
    # The first loop's measurement is read on s, then on r: its first round
    # is executed ahead. The second loop's is read on r, then on x, but
    # every round's call reads a measurement of w with it, which ties the
    # three lines in every round: no round of that loop is executed ahead,
    # whatever the first loop does.
    @pulse.kernel
    def two_loops(q, p, t, u, rounds: int):
        d = get_drive_line(q)
        r = get_readout_line(q)
        s = get_readout_line(p)
        w = get_readout_line(t)
        x = get_readout_line(u)
        m = readout(s, square(RO, 0.05))
        kept = readout(w, square(RO - 20, 0.05))
        tau = LENGTH["bounded"].submit([m]).result()
        for _ in range(rounds):
            SEEN.submit([m]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, 0.1))
            m = readout(r, square(RO, 0.05))
        for _ in range(rounds):
            EITHER.submit([m, kept]).result()
            wait(d, tau, bounds=BOUNDS)
            drive(d, square(40, 0.1))
            m = readout(x, square(RO, 0.05))

    rolled, written = (
        _lower(two_loops, Q[0], Q[1], Q[2], Q[3], 5, schedule="asap", unroll_threshold=unroll)
        for unroll in (0, 10**6)
    )
    assert len(set(line_timelines(rolled).values())) > 1
    assert line_timelines(rolled) == line_timelines(written)
    assert _events(rolled) == _events(written)
    text = rolled.mlir()
    assert text.count("scf.for") == 2
    between = text[text.index("scf.for") : text.rindex("scf.for")]
    assert between.count("@either") == 0


def _two_controllers(per_controller):
    from cudaq_pulse.classical import Link

    controllers = [
        pulse.Controller(drive_lines=[0, 1], readout_lines=[0, 1]),
        pulse.Controller(drive_lines=[2, 3], readout_lines=[2, 3]),
    ]
    return pulse.ControlSystem(
        controllers=controllers,
        links={"host": Link(fixed_ns=3, per_controller=per_controller), "decoder": Link()},
        reference_clock_ghz=1.0,
    )


@pytest.mark.parametrize("per_controller", (False, True))
def test_a_link_per_controller_keeps_the_rounds_in_their_loop(per_controller):
    # A call over a link with an instance on each controller is timed on the
    # instance of its controller, which a call in a loop is not given: with
    # such a link the first round stays in the loop, its lines joined.
    system = _two_controllers(per_controller)
    kernel = _carried("read")
    rolled, written = _both(kernel, 5, schedule="asap", control_system=system)
    split = len(set(line_timelines(rolled).values())) > 1
    assert split != per_controller
    if split:
        assert _events(rolled) == _events(written)


def _python(shape, trips):
    """The measurements ``seen`` gets, in order, when the kernel of *shape*
    is run as Python, and the bits its qudits are prepared in for that (the
    readout of r, of s, of w)."""
    seen = []
    if shape in ("read", "two calls"):
        bits = (0, 1, 0)
        m = first = bits[1]
        for _ in range(trips):
            seen.append(m)
            if shape == "two calls":
                seen.append(first)
            m = bits[0]
        return seen, bits
    bits = (0, 0, 1)
    m, n = bits[1], bits[2]
    for _ in range(trips):
        seen.append(m)
        m, n = n, bits[0]
    if shape == "read after the loop":
        seen.append(m)
    return seen, bits


def _given(shape, trips, policy, unroll):
    """The measurements each ``seen`` call of a shot gets, and those Python
    gives it, each sorted (the calls are listed by their times)."""
    import numpy as np
    from cudaq_pulse.quantum_systems import PhysicalQudit

    device = pulse.quantum_system(
        name="carried",
        qudits={
            i: PhysicalQudit(
                index=i,
                frequency_hz=5e9 + 1e8 * i,
                anharmonicity_hz=-2e8,
                t1_us=0.0,
                t2_star_us=0.0,
            )
            for i in range(3)
        },
    )
    low = pulse.compile(
        _carried(shape, ro=40, amplitude=0.00001),
        schedule=policy,
        unroll_threshold=unroll,
        quantum_system=device,
    ).lower(device.qudits[0], device.qudits[1], device.qudits[2], trips)
    expected, bits = _python(shape, trips)
    state = np.zeros(2 ** len(low.qudits))
    state[sum(bit << k for k, bit in enumerate(bits[: len(low.qudits)]))] = 1.0
    result = pulse.simulate(low, levels=2, shots_count=1, seed=1, initial_state=state)
    (branch,) = [b for b in result.branches if b.probability > 0.99]
    given = [int(c.inputs[0][0]) for c in branch.calls if c.function == "seen"]
    return sorted(given), sorted(expected)


@pytest.mark.pairwise
@pytest.mark.parametrize("trips", (1, 2, 4))
@pytest.mark.parametrize("shape", APART)
@pytest.mark.parametrize("policy", POLICIES)
def test_calls_get_a_carried_measurement_as_python_runs_it(policy, shape, trips):
    given, expected = _given(shape, trips, policy, 0)
    assert given == expected
    given, expected = _given(shape, trips, policy, 10**6)
    assert given == expected
