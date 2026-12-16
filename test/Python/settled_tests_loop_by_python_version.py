# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# The two kernels of tests/kernel/test_settled_tests.py whose loop is kept
# before CPython 3.14 and written out from 3.14 on, compiled with loops
# kept: the module holds an scf.for on this Python exactly when it is older
# than 3.14, which the pytest takes as given. Each case prints first what
# this Python's module must hold ("has", a line printed after the module
# when the loop is written out) and must not hold ("has not", a line no
# module holds when the loop is kept). Replaces, from that file, the
# `"scf.for" in low.mlir()` of:
#   test_what_was_made_before_a_loop_is_what_it_was_in_every_round

import os
import sys
from pathlib import Path

from cudaq_pulse.quantum_systems._registry import ENV_VAR, register_quantum_system

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tests._handles import ladder_target  # noqa: E402

# As tests/conftest.py does, before the tests' modules are imported.
register_quantum_system("ladder", lambda arg: ladder_target(int(arg) if arg else 64))
os.environ[ENV_VAR] = "ladder:8192"
os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

from tests.kernel.test_settled_tests import _BEFORE_A_LOOP, _HEAD, _compile  # noqa: E402

KEPT = sys.version_info < (3, 14)

for name, slug in (
    ("a kept condition in one expression", "one_expression"),
    (
        "a kept condition in one expression, its result read in the body",
        "one_expression_read_in_the_body",
    ),
):
    body, kept_as_a_loop = _BEFORE_A_LOOP[name]
    assert kept_as_a_loop is None
    text = _compile(_HEAD + body, unroll_threshold=0).mlir()
    print(f"// CASE: {slug}")
    print(f"// has: {'scf.for' if KEPT else '// end of the module'}")
    print(text)
    print("// end of the module")
    print(f"// CASE: {slug}_not")
    print(f"// has not: {'// no module holds this line' if KEPT else 'scf.for'}")
    print(text)

# CHECK-LABEL: // CASE: one_expression{{$}}
# CHECK-NEXT:  {{^}}// has: [[HAS:.+]]{{$}}
# CHECK:       [[HAS]]
# CHECK-LABEL: // CASE: one_expression_not{{$}}
# CHECK-NEXT:  {{^}}// has not: [[NOT:.+]]{{$}}
# CHECK-NOT:   [[NOT]]
# CHECK-LABEL: // CASE: one_expression_read_in_the_body{{$}}
# CHECK-NEXT:  {{^}}// has: [[HAS:.+]]{{$}}
# CHECK:       [[HAS]]
# CHECK-LABEL: // CASE: one_expression_read_in_the_body_not{{$}}
# CHECK-NEXT:  {{^}}// has not: [[NOT:.+]]{{$}}
# CHECK-NOT:   [[NOT]]
