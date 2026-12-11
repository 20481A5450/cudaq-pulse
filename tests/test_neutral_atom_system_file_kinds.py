# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The atom kinds of a system file beside the others: a fluorescence
readout under the transmon and generic models, qudits read by fluorescence
and by dispersive readout in one file, and the neutral-atom model over
qudits read dispersively. Each reads back equal, with the same
fingerprint, and a kind a reader does not know is refused by name with the
kinds it knows."""

from __future__ import annotations

import json

import cudaq_pulse as pulse
import pytest
from cudaq_pulse import QuantumSystemDefinitionError
from cudaq_pulse.quantum_systems import (
    DispersiveReadout,
    PhysicalQudit,
    SimulationModel,
    TransmonModel,
)
from cudaq_pulse.quantum_systems.neutral_atom import FluorescenceReadout, NeutralAtomModel

_FLUORESCENCE = FluorescenceReadout(error_1to0=0.02, error_0to1=0.01)
_DISPERSIVE = DispersiveReadout(frequency_hz=7.0e9)


def _system(readouts, model, *, sites=None):
    return pulse.quantum_system(
        name="mixed",
        qudits={
            k: PhysicalQudit(
                k, 5.0e9 + 1e8 * k, 50.0, 30.0, readout=r, site=None if sites is None else k
            )
            for k, r in enumerate(readouts)
        },
        sites=sites,
        model=model,
    )


def _round_trip(qs):
    data = json.loads(json.dumps(qs.as_dict()))
    read = pulse.QuantumSystem.from_dict(data)
    assert read == qs and read.fingerprint == qs.fingerprint
    return data, read


@pytest.mark.parametrize(
    ("model", "kind"),
    [(TransmonModel(), "transmon"), (SimulationModel(), "generic"), (None, None)],
)
def test_a_fluorescence_readout_round_trips_under_every_other_model(model, kind):
    data, read = _round_trip(_system([_FLUORESCENCE], model))
    assert (data["model"] or {}).get("kind") == kind
    assert data["qudits"][0]["readout"]["kind"] == "fluorescence"
    assert read.physical_qudits[0].readout == _FLUORESCENCE


def test_fluorescence_and_dispersive_readouts_share_one_file():
    data, read = _round_trip(_system([_FLUORESCENCE, _DISPERSIVE, None], TransmonModel()))
    assert [q["readout"] and q["readout"]["kind"] for q in data["qudits"]] == [
        "fluorescence",
        "dispersive",
        None,
    ]
    assert type(read.physical_qudits[1].readout) is DispersiveReadout


def test_the_neutral_atom_model_round_trips_over_dispersive_readouts():
    qs = _system(
        [_DISPERSIVE, _DISPERSIVE],
        NeutralAtomModel(c6_hz_um6=862.69e9),
        sites=[(0.0, 0.0), (5.0, 0.0)],
    )
    data, read = _round_trip(qs)
    assert data["model"] == {"kind": "neutral_atom", "c6_hz_um6": 862.69e9}
    assert read.physical_qudits[0].readout == _DISPERSIVE


@pytest.mark.parametrize(
    ("member", "path", "known"),
    [
        ("model", "model.kind", ("transmon", "generic", "neutral_atom")),
        ("readout", "qudits[0].readout.kind", ("dispersive", "fluorescence")),
    ],
)
def test_a_kind_this_reader_does_not_know_is_refused_by_name(member, path, known):
    data = json.loads(json.dumps(_system([_FLUORESCENCE], TransmonModel()).as_dict()))
    (data["model"] if member == "model" else data["qudits"][0]["readout"])["kind"] = "trapped_ion"
    with pytest.raises(QuantumSystemDefinitionError) as error:
        pulse.QuantumSystem.from_dict(data)
    assert path in {p.path for p in error.value.problems}
    assert all(kind in str(error.value) for kind in known), str(error.value)
