# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s
# CHECK: TEMPORARY-FAILS-TO-SHOW-THE-SIZES

# TEMPORARY: the sizes of the random kernel of seed 6 of
# tests/test_unsynced_lowering.py at 97 and 250 trips, with and without the
# outcome store and the gate on peeling rounds that read no outcome.

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_unsynced_lowering import _random_kernel, _size  # noqa: E402

for store in (False, True):
    for all_read in (False, True):
        for name, on in (("CUDAQ_PULSE_SCHEDULE_OUTCOME_STORE", store), ("CUDAQ_PULSE_TEST_ALL_READ", all_read)):
            if on:
                os.environ[name] = "1"
            else:
                os.environ.pop(name, None)
        for schedule in ("alap", "asap"):
            sizes = [_size(_random_kernel(6, trips, False), schedule) for trips in (97, 250)]
            print(f"store={store} all_read={all_read} {schedule} sizes={sizes}")
