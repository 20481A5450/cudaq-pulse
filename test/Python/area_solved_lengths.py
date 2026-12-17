# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

# RUN: %python %s | FileCheck --strict-whitespace %s

# A waveform asked for by a runtime area, its length solved for each call:
# the module rounds the length up with arith ops (truncate, compare, select)
# and takes the larger of it and the shortest pulse; a call puts the area in
# and the length is a constant again.

import os

import cudaq_pulse as pulse
from cudaq_pulse.ops import drive, get_drive_line, square

os.environ.setdefault("CUDAQ_PULSE_VERIFY", "1")

SURFACE17 = pulse.quantum_system("transmon_surface17")


def case(name, text):
    print(f"// CASE: {name}")
    print(text)


@pulse.kernel
def rotation(q, area: float):
    d = get_drive_line(q)
    drive(d, square(amplitude=0.05, area=area, tone=d.tone))


call = pulse.compile(rotation, quantum_system=SURFACE17).lower(SURFACE17.qudits[0], 2.5)
case("generic", call.generic.mlir())
# CHECK-LABEL: // CASE: generic{{$}}
# CHECK:       func.func @main(%arg0: f64)
# |area|: the larger of it and its negation.
# CHECK:       %[[NEG:.+]] = arith.negf %arg0 : f64
# CHECK-NEXT:  %[[GE:.+]] = arith.cmpf oge, %arg0, %[[NEG]] : f64
# CHECK-NEXT:  %[[ABS:.+]] = arith.select %[[GE]], %arg0, %[[NEG]] : f64
# CHECK-NEXT:  %[[X:.+]] = arith.mulf %[[ABS]], %{{.+}} : f64
# Rounded up: truncated, and one more where that is below it.
# CHECK-NEXT:  %[[CUT:.+]] = arith.fptosi %[[X]] : f64 to i64
# CHECK-NEXT:  %[[BACK:.+]] = arith.sitofp %[[CUT]] : i64 to f64
# CHECK-NEXT:  %[[BELOW:.+]] = arith.cmpf olt, %[[BACK]], %[[X]] : f64
# CHECK-NEXT:  %[[UP:.+]] = arith.addf %[[BACK]], %{{.+}} : f64
# CHECK-NEXT:  %[[CEIL:.+]] = arith.select %[[BELOW]], %[[UP]], %[[BACK]] : f64
# At least one cycle.
# CHECK-NEXT:  %[[AT:.+]] = arith.cmpf oge, %[[CEIL]], %{{.+}} : f64
# CHECK-NEXT:  %[[N:.+]] = arith.select %[[AT]], %[[CEIL]], %{{.+}} : f64
# CHECK-NEXT:  %[[HALF:.+]] = arith.addf %[[N]], %{{.+}} : f64
# CHECK-NEXT:  %[[CYCLES:.+]] = arith.fptosi %[[HALF]] : f64 to i64
# CHECK:       %[[AMP:.+]] = arith.divf %{{.+}}, %[[N]] : f64
# CHECK-NEXT:  pulse.square %[[CYCLES]], %[[AMP]], %{{.+}} : i64, f64, f64 -> !pulse.waveform

# 2.5 rad at 0.05 and 1 rad/ns: 50 ns, 100 cycles.
case("bound", call.mlir())
# CHECK-LABEL: // CASE: bound{{$}}
# CHECK:       func.func @main()
# CHECK-NOT:   arith.select
# CHECK-NOT:   arith.fptosi
# CHECK:       pulse.drive {{.+}} <{duration_cycles = 100 : i64, start_cycles = 0 : i64}>

# The same kernel for another area: one module, the length rounded up.
case(
    "other",
    pulse.compile(rotation, quantum_system=SURFACE17).lower(SURFACE17.qudits[0], -2.51).mlir(),
)
# CHECK-LABEL: // CASE: other{{$}}
# CHECK:       pulse.drive {{.+}} <{duration_cycles = 101 : i64, start_cycles = 0 : i64}>
