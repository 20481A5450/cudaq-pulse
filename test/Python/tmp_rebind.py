# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck %s
# CHECK: TEMPORARY-FAILS-TO-SHOW-THE-RESULTS

# TEMPORARY: the same-timing swap case of tests/test_rebind_definitions.py
# alone, then with its file (stderr).

import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
case = "tests/test_rebind_definitions.py::test_a_swap_of_the_same_timing_equals_a_fresh_load_and_schedules_nothing"
for target in (case + "[unlimited-period-alap]", case, "tests/test_rebind_definitions.py"):
    done = subprocess.run(
        [sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--level", "3", target],
        cwd=root, capture_output=True, text=True,
    )
    tail = [line for line in done.stdout.splitlines() if "passed" in line or "failed" in line or line.startswith(("FAILED", "ERROR", "E "))]
    print(f"== {target.split('::')[-1]} exit {done.returncode}", file=sys.stderr)
    for line in tail[-12:]:
        print(line[:300], file=sys.stderr)
    print(done.stderr[-600:], file=sys.stderr)
