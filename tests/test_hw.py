# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""pulse.hw: control hardware composed from parts, and the control system it derives."""

import math
import subprocess
import sys

import cudaq_pulse as pulse
import pytest
from cudaq_pulse.controller import DriveLine, ReadoutLine
from cudaq_pulse.hw import (
    ADC,
    DAC,
    Amplifier,
    Attenuator,
    Cable,
    Component,
    Discriminator,
    Input,
    Line,
    Link,
    Memory,
    Output,
    Port,
    Qudit,
    Reference,
    Sequencer,
    Stage,
    System,
    Tones,
    Wire,
    replace,
)
from cudaq_pulse.quantum_systems import PhysicalQudit

LAB_CLOCK = Reference(0.1)


class AWGCore(Component):
    sequencer = Sequencer(0.3, reference=LAB_CLOCK)
    tones = Tones(4)
    memory = Memory(64_000_000)
    i = DAC(2.4, grid_samples=16, min_samples=32)
    q = DAC(2.4, grid_samples=16, min_samples=32)
    out = Output(sequencer, (i, q), tones, memory)


class FourCoreAWG(Component):
    cores = [AWGCore(), AWGCore(), AWGCore(), AWGCore()]


class ReadoutUnit(Component):
    sequencer = Sequencer(0.5, reference=LAB_CLOCK, issue_cycles=4)
    discriminator = Discriminator(140.0)
    read = Input(sequencer, ADC(2.0, pipeline_ns=60.0), discriminator, Tones(8))


class Tile(Component):
    sequencer = Sequencer(0.6, reference=LAB_CLOCK)
    tones = Tones(4)
    memory = Memory(1 << 20)
    a = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)
    b = Output(sequencer, (DAC(2.4, grid_samples=8, min_samples=16),), tones, memory)


def _system(measured_ns=312.0):
    awg, qa, tile = FourCoreAWG(), ReadoutUnit(), Tile()
    q = [Qudit(k) for k in range(3)]
    dio = Wire(qa.read, awg.cores[0].sequencer, via=Link(100.0))
    serdes = Wire(qa.discriminator, tile.sequencer, via=Link(30.0))
    system = System(
        parts={"lab_clock": LAB_CLOCK, "awg": awg, "qa": qa, "tile": tile},
        lines=[
            Line(awg.cores[0].out, Attenuator(20), Cable(20.0, loss_db=3), q[0].drive),
            Line(tile.a, Cable(10.0), q[1].drive),
            Line(tile.b, Cable(10.0), q[2].drive),
            *[Line(q[k].readout, Cable(16.0), Amplifier(40), qa.read) for k in range(3)],
        ],
        wires=[dio, serdes],
        measured={} if measured_ns is None else {dio: measured_ns},
    )
    return system, dio, serdes


# ---- ownership, swaps, the selector, sharing -----------------------------------


def test_each_instance_owns_a_copy_and_keeps_the_sharing_inside():
    a, b = AWGCore(), AWGCore()
    assert a.tones is not b.tones and a.sequencer is not b.sequencer
    assert a.out.tones is a.tones and a.out.sequencer is a.sequencer
    assert a.out.dacs == (a.i, a.q)
    # A part only referred to stays the same object.
    assert a.sequencer.reference is b.sequencer.reference is LAB_CLOCK
    # The class's own parts are a template, never used by an instance.
    assert a.tones is not AWGCore.tones


def test_parts_made_inside_a_declared_part_are_owned_too():
    one, two = Tile(), Tile()
    assert one.a.dacs[0] is not two.a.dacs[0]
    assert one.a.tones is one.b.tones and one.a.memory is one.b.memory
    first, second = ReadoutUnit(), ReadoutUnit()
    assert first.read.adc is not second.read.adc


def test_nested_components_are_copied_whole():
    one, two = FourCoreAWG(), FourCoreAWG()
    assert one.cores[0] is not two.cores[0]
    assert one.cores[0].tones is not one.cores[1].tones
    assert one.cores[3].out.tones is one.cores[3].tones


def test_a_swap_replaces_the_part_everywhere_it_was_used():
    bank = Tones(16)
    core = AWGCore(tones=bank)
    assert core.tones is bank and core.out.tones is bank
    assert AWGCore().tones.count == 4


def test_a_swap_names_a_declared_part_of_the_same_type():
    with pytest.raises(pulse.InvalidValueError, match="AWGCore has no part 'nco'; its parts are"):
        AWGCore(nco=Tones(2))
    with pytest.raises(pulse.InvalidTypeError, match="AWGCore.tones is a Tones; a swap must"):
        AWGCore(tones=Memory(8))


def test_a_component_is_read_only():
    core = AWGCore()
    with pytest.raises(AttributeError, match="read-only"):
        core.tones = Tones(8)  # type: ignore[misc]
    with pytest.raises(AttributeError):
        core.sequencer.clock_ghz = 1.0  # type: ignore[misc]


def test_the_selector_replaces_a_deep_part_in_a_copy():
    awg = FourCoreAWG()
    bigger = replace(awg, lambda h: h.cores[2].tones, Tones(16))
    assert bigger.cores[2].tones.count == 16 and bigger.cores[2].out.tones is bigger.cores[2].tones
    assert awg.cores[2].tones.count == 4
    assert bigger.cores[0] is not awg.cores[0] and bigger.cores[0].tones.count == 4
    assert bigger.cores[0].sequencer.reference is LAB_CLOCK


def test_a_selector_that_returns_a_list_replaces_each_part():
    awg = FourCoreAWG()
    each = replace(awg, lambda h: [c.tones for c in h.cores[:2]], Tones(8))
    assert [c.tones.count for c in each.cores] == [8, 8, 4, 4]
    assert each.cores[0].tones is not each.cores[1].tones
    bank = Tones(8)
    shared = replace(awg, lambda h: [c.tones for c in h.cores[:2]], [bank, bank])
    assert shared.cores[0].tones is shared.cores[1].tones is bank
    assert shared.cores[1].out.tones is bank


def test_the_selector_must_pick_a_part_the_object_owns():
    awg = FourCoreAWG()
    with pytest.raises(pulse.InvalidValueError, match="not a part FourCoreAWG owns"):
        replace(awg, lambda h: Tones(3), Tones(8))
    with pytest.raises(pulse.InvalidValueError, match="picked 2 parts and 1 replacements"):
        replace(awg, lambda h: [h.cores[0].tones, h.cores[1].tones], [Tones(8)])


def test_sharing_and_wires_are_in_one_graph_listing():
    system, _, _ = _system()
    text = system.graph()
    assert "  tile.tones: tile.a, tile.b" in text
    assert "  tile.memory: tile.a, tile.b" in text
    assert "  qa.read -> awg.cores[0].sequencer via link 100 ns" in text
    assert "  qa.discriminator -> tile.sequencer via link 30 ns" in text
    assert "  awg.cores[0].out -> qudit 0 drive via Attenuator 0, Cable 20: 20 ns, -23 dB" in text


def test_a_wire_declared_inside_a_component_is_found():
    class Instrument(Component):
        sequencer = Sequencer(0.5)
        discriminator = Discriminator(40.0)
        read = Input(sequencer, ADC(2.0), discriminator, Tones(2))
        out = Output(sequencer, (DAC(2.0),), Tones(2), Memory(1024))
        loop = Wire(read, sequencer)

    unit = Instrument()
    assert unit.loop.source is unit.read and unit.loop.target is unit.sequencer
    system = System(
        parts={"unit": unit},
        lines=[Line(unit.out, Qudit(0).drive), Line(Qudit(0).readout, unit.read)],
    )
    assert system.wires == (unit.loop,)
    assert system.control_system.controllers[0].feedback_latency_cycles == 20


# ---- ports and lines -----------------------------------------------------------


def test_a_bank_is_indexed_by_tone_with_bounds():
    bank = Tones(4)
    assert bank[2] == Port(bank, "tone", 2)
    assert len(bank) == 4 and list(bank)[3] == bank[3]
    with pytest.raises(pulse.IndexOutOfRangeError, match=r"tones\[4\] is out of range: .* 4 tones"):
        bank[4]
    with pytest.raises(IndexError):
        bank[-1]


def test_qudit_ports_compare_by_index():
    assert Qudit(3).drive == Qudit(3).drive
    assert Qudit(3).drive != Qudit(3).readout
    assert repr(Qudit(3).readout) == "Qudit(3).readout"


def test_a_line_takes_its_kind_and_delay_from_its_ends_and_stages():
    core, qa = AWGCore(), ReadoutUnit()
    drive = Line(core.out, Attenuator(20), Cable(14.2, loss_db=3), Qudit(0).drive)
    assert (drive.kind, drive.qudit, drive.hardware) == ("drive", 0, core.out)
    assert drive.delay_ns == pytest.approx(14.2) and drive.gain_db == pytest.approx(-23)
    read = Line(
        Qudit(1).readout, Stage(delay_ns=2.0, band_hz=(4e9, 8e9)), Amplifier(30, 1.5), qa.read
    )
    assert (read.kind, read.qudit, read.delay_ns) == ("readout", 1, 3.5)


def test_a_line_must_end_on_the_right_port():
    core, qa = AWGCore(), ReadoutUnit()
    with pytest.raises(pulse.InvalidValueError, match="got an Output to Qudit"):
        Line(core.out, Qudit(0).readout)
    with pytest.raises(pulse.InvalidTypeError, match="from an Output to a qudit's port"):
        Line(qa.read, Qudit(0).drive)
    with pytest.raises(pulse.InvalidTypeError, match="stage 0 of a Line must be a Stage"):
        Line(core.out, core.tones, Qudit(0).drive)  # type: ignore[arg-type]


def test_part_values_are_checked_where_they_are_made():
    with pytest.raises(pulse.InvalidValueError, match="Sequencer.clock_ghz must be positive"):
        Sequencer(0.0)
    with pytest.raises(pulse.InvalidValueError, match="Tones.count must be at least 1"):
        Tones(0)
    with pytest.raises(pulse.InvalidTypeError, match="Output.tones must be a Tones"):
        Output(Sequencer(1.0), (DAC(1.0),), Memory(4), Memory(4))  # type: ignore[arg-type]


# ---- clock rules ---------------------------------------------------------------


def test_a_sequencer_clock_must_be_a_whole_multiple_of_its_reference():
    core = AWGCore(sequencer=Sequencer(0.35, reference=LAB_CLOCK))
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"core\.sequencer: its 0\.35 GHz clock is not a whole multiple of its 0\.1 GHz "
        r"reference lab_clock",
    ):
        System(parts={"lab_clock": LAB_CLOCK, "core": core}, lines=[Line(core.out, Qudit(0).drive)])


def test_a_sample_grid_must_be_whole_sequencer_cycles():
    core = AWGCore(i=DAC(2.4, grid_samples=12))
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"core\.i: a 12-sample grid at 8 samples per cycle of core\.sequencer is 3/2 "
        "cycles; a sample grid must be whole sequencer cycles",
    ):
        System(parts={"core": core}, lines=[Line(core.out, Qudit(0).drive)])


def test_the_lines_of_one_sequencer_sample_at_one_rate():
    core = AWGCore(q=DAC(1.2, grid_samples=8))
    with pytest.raises(
        pulse.InvalidValueError, match=r"core\.i runs at 2\.4 GHz and core\.q at 1\.2"
    ):
        System(parts={"core": core}, lines=[Line(core.out, Qudit(0).drive)])


# ---- what a system checks ------------------------------------------------------


def test_a_line_from_hardware_outside_the_parts_is_refused():
    core = AWGCore()
    with pytest.raises(
        pulse.InvalidValueError, match="the Output of the drive line of qudit 0 is not"
    ):
        System(parts={}, lines=[Line(core.out, Qudit(0).drive)])


def test_a_qudit_has_one_line_of_each_kind():
    core = AWGCore()
    with pytest.raises(pulse.InvalidValueError, match="qudit 0 has two drive lines"):
        System(
            parts={"core": core},
            lines=[Line(core.out, Qudit(0).drive), Line(core.out, Qudit(0).drive)],
        )


def test_one_output_to_several_qudits_is_one_shared_line_of_one_delay():
    core = AWGCore()
    system = System(
        parts={"core": core},
        lines=[
            Line(core.out, Cable(20.0), Qudit(0).drive),
            Line(core.out, Cable(20.0), Qudit(1).drive),
        ],
    )
    (line,) = system.control_system.controllers[0].drive_lines
    assert line == DriveLine([0, 1], delay_ns=20.0, max_concurrent_tones=2)
    with pytest.raises(
        pulse.InvalidValueError, match=r"over lines of different delays \(20 ns, 10 ns\)"
    ):
        System(
            parts={"core": core},
            lines=[
                Line(core.out, Cable(20.0), Qudit(0).drive),
                Line(core.out, Cable(10.0), Qudit(1).drive),
            ],
        )


# ---- measured values -----------------------------------------------------------


def test_a_measured_latency_below_the_derived_bound_is_an_error_naming_the_wire():
    with pytest.raises(
        pulse.InvalidValueError,
        match=r"wire qa\.read -> awg\.cores\[0\]\.sequencer via link 100 ns: measured 250 ns, "
        r"below the 300 ns its parts take \(ADC 60 \+ discriminator 140 \+ link 100\)",
    ):
        _system(measured_ns=250.0)


def test_a_measured_latency_above_the_bound_is_used_and_the_gap_reported():
    system, dio, _ = _system(measured_ns=312.0)
    assert "measured 312 ns, 12 ns above the 300 ns derived" in system.explain()
    qa = system.control_system.controllers[1]
    # 312 ns at 0.5 GHz is 156 cycles, 100 of them the feedback latency.
    assert qa.feedback_latency_cycles == 100
    assert qa.peer_latency_cycles == {0: 56, 2: 15}
    # Re-measured: the same system derived again.
    later = system.with_measured({dio: 330.0})
    assert later.control_system.controllers[1].peer_latency_cycles == {0: 65, 2: 15}
    assert system.measured == {dio: 312.0}


def test_measured_names_a_wire_of_the_system():
    system, _, _ = _system()
    stray = Wire(Discriminator(1.0), Sequencer(1.0))
    with pytest.raises(
        pulse.InvalidValueError, match="measured names a wire the system does not have"
    ):
        system.with_measured({stray: 10.0})


# ---- provenance and lowering ---------------------------------------------------


def test_every_derived_number_says_where_it_comes_from():
    system, _, _ = _system()
    text = system.explain()
    for line in (
        "awg.cores[0].sequencer -> controllers[0] at 0.3 GHz",
        "  sample rate 2.4 GHz <- awg.cores[0].i, awg.cores[0].q",
        "  timestep 2 cycles <- lcm of 16-sample grid of awg.cores[0].i at 8 samples per cycle "
        "= 2; 16-sample grid of awg.cores[0].q at 8 samples per cycle = 2; issue every 1",
        "  shortest pulse 4 cycles <- 32 samples of awg.cores[0].i at 8 samples per cycle",
        "  drive line of qudit 0: delay 20 ns <- Attenuator 0 + Cable 20",
        "  readout line of qudits 0, 1, 2: delay 16 ns <- Cable 16 + Amplifier 0",
        "  feedback 200 ns = 100 cycles <- ADC 60 (qa.read.adc) + discriminator 140 "
        "(qa.discriminator)",
        "  waveform memory shared, 1048576 samples <- tile.memory used by tile.a, tile.b",
        "reference clock 0.1 GHz <- lab_clock, shared by every sequencer",
    ):
        assert line in text.splitlines(), line
    assert "tile.tones: one bank of 4 tones shared by tile.a, tile.b" in text
    assert "comes in a later release" in text


def test_the_system_lowers_to_todays_controllers():
    system, _, _ = _system()
    cs = system.control_system
    assert isinstance(cs, pulse.ControlSystem) and cs.reference_clock_ghz == 0.1
    core, qa, tile = cs.controllers
    assert (core.model, qa.model, tile.model) == (
        "awg.cores[0].sequencer",
        "qa.sequencer",
        "tile.sequencer",
    )
    assert (core.clock_ghz, core.sample_rate_ghz, core.cycles_per_timestep) == (0.3, 2.4, 2)
    assert (core.min_pulse_cycles, core.max_frequencies_per_line) == (4, 4)
    assert (core.waveform_memory, core.waveform_memory_samples) == ("per_line", 64_000_000)
    assert tuple(core.drive_lines) == (DriveLine(0, delay_ns=20.0),)
    assert (qa.clock_ghz, qa.sample_rate_ghz, qa.cycles_per_timestep) == (0.5, 2.0, 4)
    assert tuple(qa.readout_lines) == (
        ReadoutLine([0, 1, 2], delay_ns=16.0, max_concurrent_tones=3),
    )
    assert tile.waveform_memory == "shared" and tile.max_frequencies_per_line == 4
    assert tuple(tile.drive_lines) == (DriveLine(1, delay_ns=10.0), DriveLine(2, delay_ns=10.0))
    # The other cores play no line and are not lowered.
    assert len(cs.controllers) == 3


def test_sequencers_without_one_reference_lower_without_a_reference_clock():
    core = AWGCore(sequencer=Sequencer(0.3))
    system = System(parts={"core": core}, lines=[Line(core.out, Qudit(0).drive)])
    assert system.control_system.reference_clock_ghz is None
    assert "reference clock none" in system.explain()


# ---- end to end ----------------------------------------------------------------


def _reset(system, target):
    """The schedule of a reset of qudit *target* on the readout of qudit 0."""
    qudits = {
        k: PhysicalQudit(k, 5.0e9 + 0.2e9 * k, 50.0, 30.0, anharmonicity_hz=-2.0e8)
        for k in range(3)
    }
    qs = pulse.quantum_system(
        name="composed", qudits=qudits, clock_ghz=3.0, control_system=system.control_system
    )

    @pulse.kernel
    def reset_self(q0):
        d0 = get_drive_line(q0)  # noqa: F821
        r0 = get_readout_line(q0)  # noqa: F821
        pi = gaussian(40 * pulse.ns, 0.5, 10.0)  # noqa: F821
        drive(d0, pi)  # noqa: F821
        sync(d0, r0)  # noqa: F821
        if readout(r0, square(400 * pulse.ns, 0.05)):  # noqa: F821
            drive(d0, pi)  # noqa: F821

    @pulse.kernel
    def reset_other(q0, q):
        d0 = get_drive_line(q0)  # noqa: F821
        d = get_drive_line(q)  # noqa: F821
        r0 = get_readout_line(q0)  # noqa: F821
        pi = gaussian(40 * pulse.ns, 0.5, 10.0)  # noqa: F821
        drive(d0, pi)  # noqa: F821
        sync(d0, r0)  # noqa: F821
        if readout(r0, square(400 * pulse.ns, 0.05)):  # noqa: F821
            drive(d, pi)  # noqa: F821

    if target == 0:
        events = reset_self.lower(qs.qudits[0]).schedule
    else:
        events = reset_other.lower(qs.qudits[0], qs.qudits[target]).schedule
    (measured,) = [e for e in events if e.kind == "readout"]
    return measured, [e for e in events if e.kind == "drive" and e.qudit == target][-1]


@pytest.mark.parametrize(
    ("measured_ns", "target", "latency_ns", "delay_ns", "grid"),
    [
        # The core's grid: 2 cycles at 0.3 GHz, 20 program cycles at 3 GHz.
        pytest.param(312.0, 0, 312.0, 20.0, 20, id="core-measured"),
        pytest.param(None, 0, 300.0, 20.0, 20, id="core-derived"),
        # The tile's: 2 cycles at 0.6 GHz, 10 program cycles.
        pytest.param(None, 2, 230.0, 10.0, 10, id="tile-derived"),
    ],
)
def test_a_cross_instrument_reset_waits_the_wire_latency_on_the_grid(
    measured_ns, target, latency_ns, delay_ns, grid
):
    system, _, _ = _system(measured_ns)
    ended, conditional = _reset(system, target)
    # Program cycles at 3 GHz. The drive reaches the qudit its line's delay
    # after it leaves its output, and leaves on the first step of its
    # sequencer's grid at least the wire's latency after the readout ends.
    leaves = conditional.start - round(delay_ns * 3)
    assert leaves == math.ceil((ended.end + latency_ns * 3) / grid) * grid


# ---- loading -------------------------------------------------------------------


def test_importing_cudaq_pulse_does_not_load_hw():
    code = (
        "import sys, cudaq_pulse as p\n"
        "before = 'cudaq_pulse.hw' in sys.modules\n"
        "p.hw.Tones(2)\n"
        "print(before, 'cudaq_pulse.hw' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False True"


def test_a_list_of_parts_is_swapped_for_a_list_of_the_same_kind():
    eight = FourCoreAWG(cores=[AWGCore() for _ in range(8)])
    assert len(eight.cores) == 8 and eight.cores[7].out.tones is eight.cores[7].tones
    with pytest.raises(
        pulse.InvalidTypeError, match=r"FourCoreAWG.cores is a list of AWGCore; item 1"
    ):
        FourCoreAWG(cores=[AWGCore(), Tile()])
