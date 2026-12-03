# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""CUDA-Q QEC's decoders answering pulse kernels, with the real cudaq_qec.

Skipped where cudaq_qec does not import (it installs on Linux). The
decoders are ``single_error_lut`` and, for the calls cudaq-qec 0.9.0 added,
a parallel window of ``pymatching``; neither needs a GPU.
"""

from __future__ import annotations

import numpy as np
import pytest

cudaq_qec = pytest.importorskip("cudaq_qec", reason="needs CUDA-Q QEC (Linux)")

import cudaq_pulse as pulse  # noqa: E402
from cudaq_pulse.classical import _cudaqx, emulation  # noqa: E402

from tests.classical.test_simulation import _device  # noqa: E402

REPETITION = """
decoders:
  - id: 0
    type: single_error_lut
    block_size: 3
    syndrome_size: 2
    H_sparse: [0, 1, -1, 1, 2, -1]
    O_sparse: [0, -1, 1, -1, 2, -1]
    D_sparse: [0, -1, 1, -1]
"""

TABLE = {(0, 0): [0, 0, 0], (1, 0): [1, 0, 0], (1, 1): [0, 1, 0], (0, 1): [0, 0, 1]}

# A memory experiment on the distance-3 repetition code: two checks a round,
# then the three data qubits read out in a FINAL round (syndrome mapping id
# 1), which ends the shot. Its parallel windows give corrections and the
# logical measurement of data qubit 0.
MEMORY = """
decoders:
  - id: 0
    dem_chunks:
      seam: {from: next_round, to: prev_round}
      measurements_per_round: 2
      connections:
        - {from: init, to: bulk}
        - {from: bulk, to: bulk}
        - {from: bulk, to: final}
      phases:
        - name: init
          spec:
            num_faults: 5
            seam_specs:
              - {name: prev_round, spec: {H_sparse: [0, 1, 3, -1, 1, 2, 4, -1]}}
              - {name: next_round, spec: {H_sparse: [3, -1, 4, -1]}}
            D_sparse: [0, -1, 1, -1]
            O_sparse: [0, -1]
            error_rates: [0.02, 0.02, 0.02, 0.02, 0.02]
        - name: bulk
          spec:
            num_faults: 5
            seam_specs:
              - {name: prev_round, spec: {H_sparse: [0, 1, 3, -1, 1, 2, 4, -1]}}
              - {name: next_round, spec: {H_sparse: [3, -1, 4, -1]}}
            D_sparse: [0, 2, -1, 1, 3, -1]
            O_sparse: [0, -1]
            error_rates: [0.02, 0.02, 0.02, 0.02, 0.02]
        - name: final
          spec:
            num_faults: 3
            num_measurements: 3
            seam_specs:
              - {name: prev_round, spec: {H_sparse: [0, 1, -1, 1, 2, -1]}}
            D_sparse: [0, 2, 3, -1, 1, 3, 4, -1]
            m2o_sparse: [0, -1]
            O_sparse: [0, -1]
            error_rates: [0.02, 0.02, 0.02]
    task_graph:
      nodes:
        - id: pw
          type: parallel_window
          commit_rounds: 1
          buffer_rounds: 1
          gap_rounds: 3
          output: corrections_and_logical
          inner: {type: pymatching, merge_strategy: smallest_weight}
      edges:
        - {from: measurements, to: pw}
        - {from: pw, to: output}

syndrome_mapping:
  - {id: 0, type: bulk}
  - {id: 1, type: final}
"""

since_0_9 = pytest.mark.skipif(
    not hasattr(cudaq_qec.qec, "get_logical_measurements"), reason="needs cudaq-qec 0.9.0"
)


def _configured(text):
    before = _cudaqx._use_backend(None)
    assert cudaq_qec.configure_decoders_from_str(text) == 0
    try:
        yield
    finally:
        cudaq_qec.finalize_decoders()
        _cudaqx._use_backend(before)


@pytest.fixture
def decoder():
    yield from _configured(REPETITION)


@pytest.fixture
def memory():
    yield from _configured(MEMORY)


enqueue_syndromes = pulse.classical(cudaq_qec.qec.enqueue_syndromes, link="gpu")
get_corrections = pulse.classical(cudaq_qec.qec.get_corrections, link="gpu", max_latency_ns=500)
reset_decoder = pulse.classical(cudaq_qec.qec.reset_decoder, link="gpu")
LINKS = pulse.ControlSystem(links={"gpu": pulse.Link(feedback_ns=50)})


@pulse.kernel
def repetition_round(a0, a1, decoder_id: int):
    s0 = readout(get_readout_line(a0), square(100, 0.05))
    s1 = readout(get_readout_line(a1), square(100, 0.05))
    enqueue_syndromes.submit(decoder_id, [s0, s1], 0)
    get_corrections.submit(decoder_id, 3, False).result()


def _lowered(decoder_id=0):
    dev = _device(n=2)
    compiled = pulse.compile(repetition_round, quantum_system=dev, control_system=LINKS)
    return compiled.lower(*dev.qudits[:2], decoder_id)


@pytest.mark.usefixtures("decoder")
def test_the_configured_decoder_answers_each_path():
    plus = np.array([1, 1]) / np.sqrt(2)
    result = pulse.simulate(_lowered(), initial_state=np.kron(plus, plus), levels=2)
    assert {tuple(b.levels): b.calls[-1].answer for b in result.branches} == TABLE


@pytest.mark.usefixtures("decoder")
def test_the_configured_decoder_answers_each_shot():
    run = emulation.emulate(_lowered(), shots_count=20, seed=4, service_time="none")
    for outcomes, calls in zip(run.outcomes, run.calls, strict=True):
        assert calls[-1].answer == TABLE[tuple(outcomes)]


@pytest.mark.usefixtures("decoder")
def test_outside_a_kernel_the_decoder_answers_now():
    for syndrome, want in TABLE.items():
        reset_decoder(0)
        enqueue_syndromes(0, list(syndrome), 0)
        assert get_corrections(0, 3, False) == want
    # Corrections accumulate until a reset, as CUDA-Q QEC's simulation does.
    reset_decoder(0)
    enqueue_syndromes(0, [1, 0], 0)
    enqueue_syndromes(0, [0, 1], 1)
    assert get_corrections(0, 3, True) == [1, 0, 1]


@pytest.mark.usefixtures("decoder")
def test_a_decoder_that_is_not_configured_is_an_error_not_a_crash():
    with pytest.raises(pulse.ExecutionError, match="CUDA-Q QEC decoder 5"):
        pulse.simulate(_lowered(decoder_id=5), levels=2)
    reset_decoder(0)
    with pytest.raises(pulse.ExecutionError, match="CUDA-Q QEC decoder 0"):
        enqueue_syndromes(0, [1] * 9, 0)
    # The process goes on, and so does the decoder.
    reset_decoder(0)
    enqueue_syndromes(0, [1, 1], 0)
    assert get_corrections(0, 3, False) == [0, 1, 0]


@since_0_9
@pytest.mark.usefixtures("memory")
def test_a_final_round_releases_the_logical_measurement():
    mapped = pulse.classical(cudaq_qec.qec.enqueue_syndromes_mapped, link="gpu")
    logical = pulse.classical(
        cudaq_qec.qec.get_logical_measurements, link="gpu", max_latency_ns=500
    )

    @pulse.kernel
    def shot(a, b, c):
        ra, rb, rc = get_readout_line(a), get_readout_line(b), get_readout_line(c)
        m = square(100, 0.05)
        reset_decoder.submit(0)
        for r in range(3):
            enqueue_syndromes.submit(0, [readout(ra, m), readout(rb, m)], r)
        mapped.submit(0, [readout(ra, m), readout(rb, m), readout(rc, m)], 3, 1)
        get_corrections.submit(0, 1, False).result()
        logical.submit(0, 0, 1, True).result()

    dev = _device(n=3)
    low = pulse.compile(shot, quantum_system=dev, control_system=LINKS).lower(*dev.qudits[:3])
    for flipped in (0, 1):
        # Data qubit 0, read as a: flipped, each round's first check fires,
        # and the correction flips the logical readout back.
        state = np.eye(8)[flipped]
        (branch,) = pulse.simulate(low, initial_state=state, levels=2).branches
        assert [c.answer for c in branch.calls[-2:]] == [[flipped], [0]]


@since_0_9
@pytest.mark.usefixtures("decoder")
def test_a_decoder_without_mapping_rows_or_logical_measurements_says_so():
    mapped = pulse.classical(cudaq_qec.qec.enqueue_syndromes_mapped)
    logical = pulse.classical(cudaq_qec.qec.get_logical_measurements, max_latency_ns=500)
    reset_decoder(0)
    with pytest.raises(pulse.ExecutionError, match="syndrome_mapping_id 1 names no row"):
        mapped(0, [1, 0], 0, 1)
    mapped(0, [1, 0], 0, 0)
    with pytest.raises(pulse.ExecutionError, match="decoder 0 has no logical measurements"):
        logical(0, 0, 1, False)
    assert get_corrections(0, 3, False) == [1, 0, 0]
