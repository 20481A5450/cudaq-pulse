# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s
# CHECK: TEMPORARY-FAILS-TO-SHOW-THE-SIZES

# TEMPORARY: the random loops of tests/test_unsynced_lowering.py whose program
# differs at 97 and 250 trips, by schedule and flags (stderr).

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests.test_unsynced_lowering import _random_kernel, _size  # noqa: E402

grows = []
for seed in [6, 949, *range(20)]:
    for branched in (False, True):
        for tested in (False, True):
            for schedule in ("asap", "alap", "rcp", "alap_rcp"):
                try:
                    a = _size(_random_kernel(seed, 97, branched, tested), schedule)
                    b = _size(_random_kernel(seed, 250, branched, tested), schedule)
                except Exception as error:  # noqa: BLE001
                    a, b = "error", type(error).__name__
                if a != b:
                    grows.append(f"{seed} {branched:d}{tested:d} {schedule} {a}->{b}")
print(f"grows {len(grows)}", file=sys.stderr)
for line in grows:
    print(line, file=sys.stderr)
