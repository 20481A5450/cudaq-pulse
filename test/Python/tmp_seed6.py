# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s
# CHECK: TEMPORARY-FAILS-TO-SHOW-THE-TRACE

# TEMPORARY: the rounds the alap schedule of the random kernel of seed 6 (main scheduler) of
# tests/test_unsynced_lowering.py goes through at 97 and 250 trips (stderr).

import os
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cudaq_pulse as pulse  # noqa: E402
from tests.test_unsynced_lowering import Q, _random_kernel  # noqa: E402

for trips in (97, 250):
    print(f"== trips {trips}", file=sys.stderr, flush=True)
    os.environ["CUDAQ_PULSE_TEST_TRACE_ROUNDS"] = "1"
    lowered = pulse.compile(_random_kernel(6, trips, False), schedule="alap", unroll_threshold=0)
    lowered = lowered.lower(Q[0], Q[1], Q[2])
    del os.environ["CUDAQ_PULSE_TEST_TRACE_ROUNDS"]
    text = lowered.mlir("pulse")
    if trips == 97:
        print(text, file=sys.stderr, flush=True)
    fors = re.findall(r"scf\.for .* to (%\S+)", text)
    print(f"trips {trips} size {text.count('start_cycles')} loops {fors}", file=sys.stderr, flush=True)
