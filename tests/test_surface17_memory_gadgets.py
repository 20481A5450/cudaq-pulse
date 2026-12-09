# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The memory experiment of examples/transmon/transmon_surface17_memory_gadgets.py:
how many rounds it takes."""

from __future__ import annotations

import contextlib
import importlib.util
import io

import cudaq_pulse as pulse
import pytest

from tests._sources import source_file


@pytest.fixture(scope="module")
def gadgets():
    spec = importlib.util.spec_from_file_location(
        "memory_gadgets_example",
        source_file("examples/transmon/transmon_surface17_memory_gadgets.py"),
    )
    example = importlib.util.module_from_spec(spec)
    with contextlib.redirect_stdout(io.StringIO()):
        spec.loader.exec_module(example)
    return example


def _readouts(example, rounds):
    compiled = pulse.compile(example.memory, quantum_system=example.qs)
    program = compiled.lower(example.qs.qudits[:17], example.calibration(example.qs), rounds)
    return sum(event.kind == "readout" for event in program.schedule)


def test_a_memory_experiment_has_a_first_and_a_last_round_and_extractions_between(gadgets):
    # prepare_zero: 17 resets and 8 syndrome readouts; the last round: 8
    # resets, 8 syndrome readouts and the 9 data qudits; a round between:
    # 8 resets and 8 syndrome readouts.
    assert _readouts(gadgets, 2) == 25 + 25
    assert _readouts(gadgets, 3) == 25 + 16 + 25
    assert _readouts(gadgets, 5) == 25 + 3 * 16 + 25


@pytest.mark.parametrize("rounds", [1, 0, -5])
def test_fewer_than_two_rounds_is_not_a_memory_experiment(gadgets, rounds):
    said = (
        f"memory(): rounds is {rounds}; a memory experiment has two rounds or more "
        "(prepare_zero is the first, measure_z_with_syndrome the last)"
    )
    # Raised while the kernel is traced: the compiler says which call failed.
    with pytest.raises(pulse.CompilationError) as raised:
        _readouts(gadgets, rounds)
    assert said in str(raised.value)
    with pytest.raises(pulse.InvalidValueError) as refused:
        gadgets.extractions_between(rounds)
    assert str(refused.value).startswith(said)


@pytest.mark.parametrize("rounds", [True, 2.0, "3", None])
def test_the_number_of_rounds_is_a_whole_number(gadgets, rounds):
    with pytest.raises(pulse.InvalidValueError, match="a memory experiment has two rounds"):
        gadgets.extractions_between(rounds)
    assert gadgets.extractions_between(2) == 0 and gadgets.extractions_between(7) == 5
