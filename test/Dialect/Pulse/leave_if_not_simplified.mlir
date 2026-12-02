// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics --pulse-simplify-control-flow

// pulse-simplify-control-flow takes a loop apart that runs once and drops a
// value a loop carries unchanged. A loop that is left at run time is none
// of its loops yet: it refuses one, by name, and rewrites nothing.

!d = !pulse.drive_line

func.func @runs_once(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %d9 = scf.for %i = %c0 to %c1 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{a loop that is left at run time (pulse.leave_if) is not scheduled yet; pulse-simplify-control-flow cannot take it}}
    %d1 = pulse.leave_if %flag, %d : !d
    scf.yield %d1 : !d
  }
  return %d9 : !d
}
