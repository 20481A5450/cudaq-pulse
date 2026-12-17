# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""A kernel that reads qudit handles, or a quantum system, from its globals
or closure cells takes its quantum system from them, as if the handles had
been passed."""

from __future__ import annotations

import pickle
import sys
import threading

import cudaq_pulse as pulse
import pytest

SYSTEM = pulse.systems.transmon_lattice(4)
OTHER = pulse.systems.transmon_lattice(3)


@pulse.kernel
def excite_first():
    qudit = SYSTEM.qudits[0]
    drive(get_drive_line(qudit), square(40, 0.1))


@pulse.kernel
def excite_given_and_second(q):
    drive(get_drive_line(q), square(40, 0.1))
    drive(get_drive_line(SYSTEM.qudits[1]), square(40, 0.1))


@pulse.kernel
def excite_both_systems():
    drive(get_drive_line(SYSTEM.qudits[0]), square(40, 0.1))
    drive(get_drive_line(OTHER.qudits[0]), square(40, 0.1))


@pulse.kernel
def calls_excite_first():
    excite_first()


@pytest.mark.level0
def test_a_kernel_without_arguments_runs_on_the_system_its_global_holds():
    assert excite_first() is None
    program = excite_first.lower()
    assert program.quantum_system is SYSTEM
    assert [(e.kind, e.qudit, e.duration_cycles) for e in program.schedule] == [("drive", 0, 40)]
    assert excite_first.lower() is program


@pytest.mark.level0
def test_rebinding_the_global_moves_the_next_call_to_the_new_system(monkeypatch):
    first = excite_first.lower()
    compiled = excite_first.cache_info().compiled
    monkeypatch.setattr(sys.modules[__name__], "SYSTEM", OTHER)
    moved = excite_first.lower()
    assert moved.quantum_system is OTHER
    assert excite_first.cache_info().compiled == compiled + 1
    monkeypatch.undo()
    # Back on the first system, its specialization is found again.
    assert excite_first.lower() is first
    assert excite_first.cache_info().compiled == compiled + 1


def test_a_closure_cell_holds_the_system_too():
    def make(system):
        @pulse.kernel
        def excite():
            drive(get_drive_line(system.qudits[2]), square(40, 0.1))

        return excite

    program = make(OTHER).lower()
    assert program.quantum_system is OTHER
    assert [e.qudit for e in program.schedule] == [2]


def test_a_global_list_of_handles_is_read_at_each_call():
    held = [SYSTEM.qudits[0]]

    @pulse.kernel
    def excite():
        drive(get_drive_line(held[0]), square(40, 0.1))

    assert [e.qudit for e in excite.lower().schedule] == [0]
    held[0] = SYSTEM.qudits[3]
    assert [e.qudit for e in excite.lower().schedule] == [3]
    held[0] = OTHER.qudits[1]
    program = excite.lower()
    assert program.quantum_system is OTHER
    assert [e.qudit for e in program.schedule] == [1]


def test_print_in_a_kernel_runs_while_it_is_traced(capsys):
    system = pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def shows():
        qudit = system.qudits[0]
        print(qudit)
        drive(get_drive_line(qudit), square(40, 0.1))

    shows()
    shows()
    # Traced once, so printed once: later calls reuse the compiled program.
    assert capsys.readouterr().out == f"{system.qudits[0]}\n"


@pytest.mark.level0
def test_captured_and_passed_handles_of_one_system_mix():
    program = excite_given_and_second.lower(SYSTEM.qudits[0])
    assert program.quantum_system is SYSTEM
    assert sorted(e.qudit for e in program.schedule) == [0, 1]


def test_captured_and_passed_handles_of_two_systems_are_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"excite_given_and_second\(\) compiles for quantum system 'transmon_lattice:3' "
        r"and reads \(global 'SYSTEM.qudits'\) handles of 'transmon_lattice:4'",
    ):
        excite_given_and_second(OTHER.qudits[0])


def test_handles_of_two_captured_systems_are_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"excite_both_systems\(\) reads qudits of two different quantum systems, "
        r"'transmon_lattice:4' and 'transmon_lattice:3': global 'SYSTEM.qudits' holds handles "
        r"of quantum system 'transmon_lattice:4', global 'OTHER.qudits' of quantum system "
        r"'transmon_lattice:3'",
    ):
        excite_both_systems.lower()


def test_two_separate_equal_systems_read_by_one_kernel_are_refused():
    one, two = pulse.systems.transmon_lattice(2), pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def both():
        drive(get_drive_line(one.qudits[0]), square(40, 0.1))
        drive(get_drive_line(two.qudits[1]), square(40, 0.1))

    with pytest.raises(pulse.QuantumSystemMismatchError, match="two separate quantum systems"):
        both.lower()


def test_compile_for_another_system_than_the_captured_one_is_refused():
    with pytest.raises(
        pulse.QuantumSystemMismatchError,
        match=r"excite_first\(\) compiles for quantum system 'transmon_lattice:3' and reads "
        r"\(global 'SYSTEM.qudits'\) handles of 'transmon_lattice:4'",
    ):
        pulse.compile(excite_first, quantum_system=OTHER)


def test_compile_for_the_captured_system_or_for_none():
    pinned = pulse.compile(excite_first, quantum_system=SYSTEM)
    assert [e.qudit for e in pinned.schedule] == [0]
    unpinned = pulse.compile(excite_first)
    assert unpinned() is None
    assert unpinned.lower().quantum_system is SYSTEM


@pytest.mark.level0
def test_a_kernel_called_from_another_brings_its_system():
    program = calls_excite_first.lower()
    assert program.quantum_system is SYSTEM
    assert [e.qudit for e in program.schedule] == [0]


def test_a_value_read_off_a_system_that_is_not_a_handle_gives_no_system():
    @pulse.kernel
    def named():
        print(SYSTEM.name)

    with pytest.raises(pulse.NoQuantumSystemError, match="reads none from its globals"):
        named.lower()


def test_a_kernel_reading_handles_pickles_by_name_and_runs_where_it_is_loaded():
    loaded = pickle.loads(pickle.dumps(excite_first))
    assert loaded is excite_first
    program = pickle.loads(pickle.dumps(excite_first.lower()))
    assert program.quantum_system == SYSTEM
    assert [e.qudit for e in program.schedule] == [0]


def test_cloudpickle_sends_a_kernel_with_the_system_it_reads():
    cloudpickle = pytest.importorskip("cloudpickle")
    system = pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def excite():
        drive(get_drive_line(system.qudits[1]), square(40, 0.1))

    program = cloudpickle.loads(cloudpickle.dumps(excite)).lower()
    assert program.quantum_system == system
    assert [e.qudit for e in program.schedule] == [1]


def test_threads_that_call_first_at_once_compile_once():
    system = pulse.systems.transmon_lattice(5)

    @pulse.kernel
    def excite():
        drive(get_drive_line(system.qudits[2]), square(40, 0.1))

    barrier = threading.Barrier(8)
    programs, errors = [], []

    def call():
        barrier.wait()
        try:
            programs.append(excite.lower())
        except Exception as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=call) for _ in range(8)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert len({id(p) for p in programs}) == 1
    assert excite.cache_info().compiled == 1


def test_runtime_qudits_of_another_equal_system_meet_the_captured_one():
    one, two = pulse.systems.transmon_lattice(2), pulse.systems.transmon_lattice(2)

    @pulse.kernel
    def excite(q: pulse.Qudit):
        drive(get_drive_line(q), square(20 * len(one.qudits), 0.1))

    assert [e.duration_cycles for e in excite.lower(one.qudits[0]).schedule] == [40]
    # The runtime qudit finds the same specialization; the captured handles
    # are of another quantum system all the same.
    with pytest.raises(pulse.QuantumSystemMismatchError, match="separate quantum system"):
        excite.lower(two.qudits[0])
