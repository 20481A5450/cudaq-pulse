// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-fold-constants --pulse-remove-unused --pulse-merge-waits --pulse-fold-phases --pulse-fuse-pulses --pulse-hoist-loop-invariants | FileCheck %s

// The passes that rewrite an unscheduled program without rewriting its
// loops leave a pulse.leave_if where it is: it is not removed when nothing
// reads what it gives back, not moved out of its loop, and nothing is
// merged or folded across it.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// The flag is the same in every round and nothing reads what the op gives
// back; it stays in the loop.
// CHECK-LABEL: func.func @stays
// CHECK: scf.for
// CHECK-NEXT: pulse.leave_if %{{[^ ]*$}}
// CHECK-NEXT: }
func.func @stays(%flag: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    pulse.leave_if %flag
  }
  return
}

// A phase change before the op is not folded into the drive after it, and
// the two waits around it are not merged; the phase change after it is
// folded into the drive it precedes, as anywhere.
// CHECK-LABEL: func.func @nothing_crosses
// CHECK: scf.for
// CHECK-NEXT: %[[T1:.*]] = pulse.shift_phase
// CHECK-NEXT: %[[D1:.*]] = pulse.wait
// CHECK-NEXT: %[[KEPT:.*]]:2 = pulse.leave_if %{{.*}}, %[[D1]], %[[T1]] : !pulse.drive_line, !pulse.tone
// CHECK-NEXT: %[[D3:.*]] = pulse.wait %[[KEPT]]#0
// CHECK-NEXT: pulse.drive %[[D3]], %{{.*}}, %[[KEPT]]#1 {frame_phase_offset = 7.850000e-01 : f64}
// CHECK-NEXT: scf.yield
func.func @nothing_crosses(%flag: i1, %d0: !d, %t0: !t, %x: !w) -> (!d, !t) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %c20 = arith.constant 20 : i64
  %quarter = arith.constant 0.785 : f64
  %len = pulse.duration_from_int %c20 : (i64) -> !pulse.duration
  %d9, %t9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0, %t = %t0) -> (!d, !t) {
    %t1 = pulse.shift_phase %t, %quarter : !t, f64 -> !t
    %d1 = pulse.wait %d, %len : (!d, !pulse.duration) -> !d
    %d2, %t2 = pulse.leave_if %flag, %d1, %t1 : !d, !t
    %t3 = pulse.shift_phase %t2, %quarter : !t, f64 -> !t
    %d3 = pulse.wait %d2, %len : (!d, !pulse.duration) -> !d
    %d4, %t4 = pulse.drive %d3, %x, %t3 : !d, !w, !t -> !d, !t
    scf.yield %d4, %t4 : !d, !t
  }
  return %d9, %t9 : !d, !t
}
