# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Two-level qudits with a strong static ZZ, against closed forms.

With every qudit's 0-1 transition taken out, the simulated Hamiltonian is, in
rad/ns,

    H = sum_k (W / 2) (cos(th) X_k + sin(th) Y_k) + sum_(a<b) V_ab n_a n_b,

where W is a square drive's amplitude times the qudit's amplitude scale, V_ab
is 2 pi times the rate of a ``ResidualZZ``, and th turns at the qudit's
frequency less the tone's. Seen from the tone, a tone offset D adds -D n.
When V is far above W, two excitations cost V and a drive shares one
excitation between the qudits it reaches, at a collective rate. Each test
below pins one closed form of this Hamiltonian, derived in its comments.

Populations reached by a resonant drive from a basis state do not depend on
the sign of V: Z on every qudit takes H(V) to -H(-V), and H is real, so the
two evolve the populations alike. The sign of V is pinned by the tests with
a tone offset; its size by every test.
"""

from __future__ import annotations

import math

import cudaq_pulse as pulse
import numpy as np
import pytest
from cudaq_pulse.controller import DriveLine
from cudaq_pulse.quantum_systems import Drive, PhysicalQudit, ResidualZZ, TransmonModel

_RAD_PER_NS = 2.0 * math.pi * 1.0e-9  # per Hz

# W at amplitude 1: a 2 MHz Rabi rate, so a 250 ns square pulse is a pi pulse.
_RABI_HZ = 2.0e6
_W = _RABI_HZ * _RAD_PER_NS


def _system(n, rates_hz, *, broadcast):
    """*n* two-level qudits with a ZZ of the given rate between each listed
    pair; one drive line that reaches them all, or one line each."""
    lines = [DriveLine(range(n), broadcast=True)] if broadcast else list(range(n))
    return pulse.quantum_system(
        name=f"strong-zz-{n}",
        qudits={
            q: PhysicalQudit(
                q, None, t1_us=0.0, t2_star_us=0.0, drive=Drive(amplitude_scale_rad_per_ns=_W)
            )
            for q in range(n)
        },
        residual_zz=[ResidualZZ(pair, rate_hz=rate) for pair, rate in rates_hz.items()],
        model=TransmonModel(levels=dict.fromkeys(range(n), 2)),
        control_system=pulse.ControlSystem(
            controllers=[pulse.Controller(clock_ghz=1.0, drive_lines=lines)]
        ),
    )


def _every_pair(n, rate_hz):
    return {(a, b): rate_hz for a in range(n) for b in range(a + 1, n)}


@pulse.kernel
def _on_target(control, target, offset_hz: float, duration, amplitude: float):
    get_drive_line(control)  # simulated, not driven
    line = get_drive_line(target)
    shift_frequency(line.tone, offset_hz)
    drive(line, square(duration, amplitude))


@pulse.kernel
def _together(qudits, duration, amplitude: float):
    drive(get_drive_line(*qudits), square(duration, amplitude))


@pulse.kernel
def _swept(qudits, steps: int, start_hz: float, step_hz: float, piece):
    line = get_drive_line(*qudits)
    shift_frequency(line.tone, start_hz)
    for _ in range(steps):
        drive(line, square(piece, 1.0))
        shift_frequency(line.tone, step_hz)


def _basis(*bits):
    """|bits>, qudit 0 the least significant digit."""
    state = np.zeros(2 ** len(bits), dtype=complex)
    state[sum(b << k for k, b in enumerate(bits))] = 1.0
    return state


def _by_excitations(rho, n):
    """The population with 0, 1, ..., n qudits excited."""
    out = np.zeros(n + 1)
    for index, p in enumerate(np.real(np.diag(rho))):
        out[index.bit_count()] += p
    return out


def _rabi(w, detuning, t):
    """The excited population of a two-level system driven at W, detuned by
    *detuning*, after *t*: W^2 / R^2 sin^2(R t / 2), R^2 = W^2 + detuning^2."""
    r = math.hypot(w, detuning)
    return (w / r) ** 2 * math.sin(r * t / 2.0) ** 2


def _pair_on_target(rate_hz, start, offset_hz):
    """The populations after a 250 ns square pulse at amplitude 1 on qudit 1
    of a pair, with its tone at *offset_hz*, from the basis state *start*."""
    system = _system(2, {(0, 1): rate_hz}, broadcast=False)
    result = pulse.simulate(
        _on_target, *system.qudits, offset_hz, 250 * pulse.ns, 1.0, initial_state=_basis(*start)
    )
    return np.real(np.diag(result.density_matrix))


@pytest.mark.level0
def test_a_pi_pulse_flips_a_qudit_unless_its_neighbour_is_excited():
    # Qudit 0 is not driven, so n_0 is conserved and qudit 1 is a two-level
    # system detuned by V n_0. With qudit 0 in |0> the 250 ns pulse at W is
    # a pi pulse; in |1> it is detuned by V and reaches exactly
    # _rabi(W, V, t) of |11>. V is chosen so that sqrt(W^2 + V^2) is 42 MHz
    # and the pulse ends on a maximum, W^2 / (W^2 + V^2) = 2.3e-3; a ZZ of
    # twice or half the rate gives 1.8e-6 or 5.0e-3.
    rate_hz = math.sqrt(42.0e6**2 - _RABI_HZ**2)
    v = rate_hz * _RAD_PER_NS
    free = _pair_on_target(rate_hz, (0, 0), 0.0)
    assert free[2] == pytest.approx(1.0, abs=1e-9)
    blocked = _pair_on_target(rate_hz, (1, 0), 0.0)
    assert blocked[3] == pytest.approx(_rabi(_W, v, 250.0), abs=1e-9)
    assert blocked[1] == pytest.approx(1.0 - _rabi(_W, v, 250.0), abs=1e-9)


@pytest.mark.level0
def test_a_tone_offset_by_plus_the_zz_rate_drives_the_neighbour_excited_transition():
    # Seen from a tone offset by D, qudit 1 has -D n_1 + V n_0 n_1: with
    # qudit 0 in |1> its transition is detuned by V - D. A tone at +V is
    # resonant and flips it, P(11) = 1; at -V it is detuned by 2V; and with
    # qudit 0 in |0> a tone at +V is detuned by -V.
    rate_hz = 100.0e6
    v = rate_hz * _RAD_PER_NS
    above = _pair_on_target(rate_hz, (1, 0), +rate_hz)
    assert above[3] == pytest.approx(1.0, abs=1e-6)
    below = _pair_on_target(rate_hz, (1, 0), -rate_hz)
    assert below[3] == pytest.approx(_rabi(_W, 2.0 * v, 250.0), abs=1e-6)
    alone = _pair_on_target(rate_hz, (0, 0), +rate_hz)
    assert alone[2] == pytest.approx(_rabi(_W, v, 250.0), abs=1e-6)


def test_a_blockaded_pair_shares_one_excitation_at_sqrt_2_times_the_rabi_rate():
    # A drive on both qudits couples |00> to S = (|01> + |10>) / sqrt(2) at
    # g = W sqrt(2) / 2, and S to |11>, which costs V, at g too. For V >> g,
    # P(S) = sin^2(g t), and |11> follows S adiabatically:
    # c_11 = -(g / V) c_S, P(11) = (g / V)^2 sin^2(g t) = (W^2 / 2V^2) sin^2(g t).
    # Corrections are of relative order g / V = 1.4e-3 here, and P(S) is
    # right to second order in W / V.
    rate_hz = 1.0e9
    v = rate_hz * _RAD_PER_NS
    period = 177  # ns: a collective pi pulse
    w = math.pi / (math.sqrt(2.0) * period)
    g = w / math.sqrt(2.0)
    system = _system(2, {(0, 1): rate_hz}, broadcast=True)
    for t in (period // 2, period, 3 * period // 2):
        rho = pulse.simulate(_together, system.qudits[0:2], t * pulse.ns, w / _W).density_matrix
        p = _by_excitations(rho, 2)
        expected = math.sin(g * t) ** 2
        assert p[1] == pytest.approx(expected, abs=2.0 * (w / v) ** 2)
        assert p[2] == pytest.approx((g / v) ** 2 * expected, rel=10.0 * g / v)
        # Independent qudits would have P(11) = sin^4(w t / 2), 0.08 to 0.98 here.
        assert p[2] < 1e-5


@pytest.mark.parametrize("n", [2, 3, 4, 5, 6, pytest.param(7, marks=pytest.mark.level2)])
def test_n_qudits_with_a_zz_between_every_pair_share_one_excitation_at_sqrt_n_times_the_rabi_rate(
    n,
):
    # A drive on all n couples |0...0> to the symmetric one-excitation state
    # at g = W sqrt(n) / 2: P(1) = sin^2(g t), a pi pulse at t = pi / (2 g).
    # That state couples to the symmetric two-excitation state, which costs
    # V, at g2 = W sqrt(2 (n - 1)) / 2, and as for the pair below, at the pi
    # pulse P(2) = (g2 / V)^2 (1 - 2 (g / V) sin(V t)) to third order in
    # W / V. Its pull moves the one-excitation state by -g2^2 / V, which
    # detunes the first transition and leaves P(0) = (g2^2 / V)^2 / (2 g)^2
    # = (n - 1)^2 W^2 / (4 n V^2). Solved exactly on the n + 1 symmetric
    # states, the next orders stay below 2 (n - 1) (W / V)^2 of P(2) and
    # (n - 1) W / (20 V) of P(0) for these n: the margins are 5 times those.
    rate_hz = 100.0e6
    v = rate_hz * _RAD_PER_NS
    period = round(250.0 / math.sqrt(n))
    w = math.pi / (math.sqrt(n) * period)
    g = w * math.sqrt(n) / 2.0
    system = _system(n, _every_pair(n, rate_hz), broadcast=True)
    qudits = system.qudits[0:n]

    half = pulse.simulate(_together, qudits, (period // 2) * pulse.ns, w / _W).density_matrix
    # Halfway, P(1) is first order in the collective rate; what the pair
    # states take is of order n (W / V)^2.
    assert _by_excitations(half, n)[1] == pytest.approx(
        math.sin(g * (period // 2)) ** 2, abs=2 * n * (w / v) ** 2
    )

    full = _by_excitations(
        pulse.simulate(_together, qudits, period * pulse.ns, w / _W).density_matrix, n
    )
    none = (n - 1) ** 2 * w**2 / (4 * n * v**2)
    two = (n - 1) * w**2 / (2 * v**2) * (1.0 - 2.0 * (g / v) * math.sin(v * period))
    assert full[0] == pytest.approx(none, rel=(n - 1) * w / (4 * v))
    assert full[2:].sum() == pytest.approx(two, rel=10 * (n - 1) * (w / v) ** 2)
    assert full[1] == pytest.approx(1.0 - none - two, abs=0.05 * (none + two))


@pytest.mark.parametrize("rate_hz", [40.0e6, 80.0e6, 160.0e6])
def test_the_double_excitation_of_a_pair_falls_as_the_square_of_rabi_rate_over_zz_rate(rate_hz):
    # As in the pair test, c_11 = -(g / V) c_S; one order further, for a
    # pulse switched on at t = 0, c_11 gains -i g (dc_S/dt(t) - dc_S/dt(0)
    # e^(-iVt)) / V^2. At the collective pi pulse, t = pi / (2 g),
    # dc_S/dt(t) = 0 and dc_S/dt(0) = -i g, so
    # P(11) = (g / V)^2 (1 - 2 (g / V) sin(V t)) + O((g / V)^4),
    # with g / V = 3.5e-2 to 8.8e-3 here. Solved exactly on |00>, S and |11>,
    # the rest stays below 3.4 (g / V)^2 of P(11): 10 (g / V)^2 is the margin.
    v = rate_hz * _RAD_PER_NS
    period = 177
    w = math.pi / (math.sqrt(2.0) * period)
    g = w / math.sqrt(2.0)
    system = _system(2, {(0, 1): rate_hz}, broadcast=True)
    rho = pulse.simulate(_together, system.qudits[0:2], period * pulse.ns, w / _W).density_matrix
    double = rho[3, 3].real
    leak = (g / v) ** 2
    third_order = leak * (1.0 - 2.0 * (g / v) * math.sin(v * period))
    assert double == pytest.approx(third_order, rel=10 * leak)
    # The leading term alone, (W / V)^2 / 2, within twice the next order.
    assert double == pytest.approx(w**2 / (2 * v**2), rel=4.0 * g / v)


def _stepped(rates_hz, n, offsets_hz, piece_ns):
    """The populations after square pieces at amplitude 1 with the tone at
    each offset in turn, from |0...0>. Seen from the tone, each piece's H is
    constant: -D sum n + (W / 2) sum X + sum V n n, so a piece is exactly
    exp(-i H t); the state carries over, since the tone keeps its phase."""
    dim = 2**n
    index = np.arange(dim)
    bits = (index[:, None] >> np.arange(n)) & 1
    zz = sum(rate * _RAD_PER_NS * bits[:, a] * bits[:, b] for (a, b), rate in rates_hz.items())
    flips = np.zeros((dim, dim))
    for q in range(n):
        flips[index, index ^ (1 << q)] = _W / 2.0
    state = np.zeros(dim, dtype=complex)
    state[0] = 1.0
    for offset in offsets_hz:
        energies, vectors = np.linalg.eigh(
            np.diag(zz - offset * _RAD_PER_NS * bits.sum(axis=1)) + flips
        )
        state = vectors @ (np.exp(-1j * energies * piece_ns) * (vectors.conj().T @ state))
    return np.abs(state) ** 2


def test_a_stepped_detuning_sweep_takes_a_three_qudit_chain_to_101():
    # A ZZ that falls as 1/r^6 along a chain 6.5 um apart, with
    # C6 / 2 pi = 862.69 GHz um^6 (neutral atoms in Rydberg states):
    # V1 = 11.4 MHz between neighbours and V2 = V1 / 64 between the ends.
    # Seen from the tone at offset D, the bare levels are -D (number excited)
    # + V1 (neighbours excited) + V2 (ends excited): for V2 < D < 2 V1 the
    # lowest is |101>. Sweeping D up from -6 MHz, where |000> is lowest, to
    # +6 MHz in 60 steps of 60 ns follows the lowest state to it. With the
    # drive still on, |101> is dressed by (W / 2) / (D - V2) of |100> and of
    # |001>: P(100) = P(001) = (W / 2)^2 / (D - V2)^2, 3e-2, to a next order
    # of about 3 % of it.
    n, steps, piece = 3, 60, 60
    c6_hz_um6 = 8.6269e11
    rates = {(a, b): c6_hz_um6 / (6.5 * (b - a)) ** 6 for a in range(n) for b in range(a + 1, n)}
    start, stop = -6.0e6, 6.0e6
    step = (stop - start) / (steps - 1)
    system = _system(n, rates, broadcast=True)
    result = pulse.simulate(_swept, system.qudits[0:n], steps, start, step, piece * pulse.ns)
    populations = np.real(np.diag(result.density_matrix))

    # Each piece exactly, from the Hamiltonian; the simulator steps at 0.05 ns.
    expected = _stepped(rates, n, [start + k * step for k in range(steps)], piece)
    np.testing.assert_allclose(populations, expected, atol=1e-6)

    assert populations.argmax() == 0b101
    dressing = (_W / 2.0) ** 2 / ((stop - rates[(0, 2)]) * _RAD_PER_NS) ** 2
    for one_end in (0b001, 0b100):
        assert populations[one_end] == pytest.approx(dressing, rel=0.05)
