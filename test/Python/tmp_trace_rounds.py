# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s
# CHECK: TEMPORARY-FAILS-TO-SHOW-THE-TRACE

# TEMPORARY: the rounds the schedule of the readout-records shot of rounds of
# gates goes through, on stderr, and the scheduled shot.

import os
import sys
from pathlib import Path

from cudaq_pulse._native import _cudaq_pulse_native as native

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_calls_kept_records import SHOTS, write  # noqa: E402

for policy in ("asap", "rcp"):
    kept, _ = write(SHOTS[0], 2)
    module = native.MLIRPipeline().parse_to_module(kept)
    os.environ["CUDAQ_PULSE_TEST_TRACE_ROUNDS"] = "1"
    print(f"// TRACE {policy}", file=sys.stderr, flush=True)
    module.schedule(policy)
    del os.environ["CUDAQ_PULSE_TEST_TRACE_ROUNDS"]
    text = module.print()
    print(f"// {policy} loops {text.count('scf.for')}")
    print(text.split("func.func @shot")[1])
