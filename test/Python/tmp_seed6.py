# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s
# CHECK: TEMPORARY-FAILS-TO-SHOW-THE-TRACE

# TEMPORARY: the first alap round of the random kernel of seed 6 of
# tests/test_unsynced_lowering.py at 97 trips (stderr, cut at its problem).

import os
import re
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
import cudaq_pulse as pulse  # noqa: E402
from tests.test_unsynced_lowering import Q, _random_kernel  # noqa: E402

log = tempfile.TemporaryFile()
saved = os.dup(2)
os.dup2(log.fileno(), 2)
os.environ["CUDAQ_PULSE_TEST_TRACE_ROUNDS"] = "1"
lowered = pulse.compile(_random_kernel(6, 97, False), schedule="alap", unroll_threshold=0)
lowered = lowered.lower(Q[0], Q[1], Q[2])
del os.environ["CUDAQ_PULSE_TEST_TRACE_ROUNDS"]
os.dup2(saved, 2)
log.seek(0)
lines = log.read().decode().splitlines()
cut = next((i for i, line in enumerate(lines) if line.startswith("B p")), len(lines))
bounds = [line for line in lines[:cut] if line.startswith("  bd")]
others = [line for line in lines[: cut + 1] if not line.startswith("  bd")]
print(f"{len(bounds)} bounds before the first problem", file=sys.stderr)
for line in bounds[:60] + ["..."] + bounds[-60:]:
    print(line, file=sys.stderr)
for line in others:
    print(line[:600], file=sys.stderr)
