// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s | cudaq-pulse-opt | FileCheck %s
// RUN: cudaq-pulse-opt %s --mlir-print-op-generic | cudaq-pulse-opt | FileCheck %s
// RUN: cudaq-pulse-opt %s --emit-bytecode | cudaq-pulse-opt | FileCheck %s

// pulse.leave_if: the place in a round where a loop is left at run time. It
// takes the flag and one value per value the loop carries, and gives each
// back for the rest of the round.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// A reset until the qudit reads 0, at most 16 times: the loop is left in
// the middle of the round, before the flip.
// CHECK-LABEL: func.func @reset_until_zero
// CHECK: scf.for
// CHECK: %[[ONE:.*]] = pulse.is_set
// CHECK: %[[FLAG:.*]] = arith.xori %[[ONE]]
// CHECK: %[[KEPT:.*]]:4 = pulse.leave_if %[[FLAG]], %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone
// CHECK-NEXT: pulse.drive %[[KEPT]]#0, %{{.*}}, %[[KEPT]]#1
func.func @reset_until_zero() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %u0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %c400 = arith.constant 400 : i64
  %c40 = arith.constant 40 : i64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c16 = arith.constant 16 : index
  %true = arith.constant true
  %ro = pulse.square %c400, %amp, %zero : i64, f64, f64 -> !w
  %x = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !w
  %d9, %t9, %r9, %u9 = scf.for %i = %c0 to %c16 step %c1 iter_args(%d = %d0, %t = %t0, %r = %r0, %u = %u0) -> (!d, !t, !r, !t) {
    %r1, %u1, %m = pulse.readout %r, %ro, %u, iq : !r, !w, !t -> !r, !t, !m
    %d1, %r2 = pulse.sync %d, %r1 : !d, !r -> !d, !r
    %one = pulse.is_set %m : !m -> i1
    %zero_read = arith.xori %one, %true : i1
    %d5, %t5, %r5, %u5 = pulse.leave_if %zero_read, %d1, %t, %r2, %u1 : !d, !t, !r, !t
    %d3, %t3 = pulse.drive %d5, %x, %t5 : !d, !w, !t -> !d, !t
    %d4, %r3 = pulse.sync %d3, %r5 : !d, !r -> !d, !r
    scf.yield %d4, %t3, %r3, %u5 : !d, !t, !r, !t
  }
  %d10, %t10 = pulse.drive %d9, %x, %t9 : !d, !w, !t -> !d, !t
  return
}

// The op as the last of the round, on a flag that is a function argument,
// with a measurement and a number among the carried values.
// CHECK-LABEL: func.func @at_the_end
// CHECK: %[[KEPT:.*]]:4 = pulse.leave_if %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}}, %{{.*}} : !pulse.readout_line, !pulse.tone, !pulse.measurement, f64
// CHECK-NEXT: scf.yield %[[KEPT]]#0, %[[KEPT]]#1, %[[KEPT]]#2, %[[KEPT]]#3
func.func @at_the_end(%flag: i1, %r0: !r, %u0: !t, %m0: !m, %ro: !w) -> (!r, !t, !m, f64) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %f0 = arith.constant 0.0 : f64
  %f1 = arith.constant 1.0 : f64
  %r9, %u9, %m9, %f9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%r = %r0, %u = %u0, %m = %m0, %f = %f0) -> (!r, !t, !m, f64) {
    %r1, %u1, %m1 = pulse.readout %r, %ro, %u, iq : !r, !w, !t -> !r, !t, !m
    %f2 = arith.addf %f, %f1 : f64
    %r2, %u2, %m2, %f3 = pulse.leave_if %flag, %r1, %u1, %m1, %f2 : !r, !t, !m, f64
    scf.yield %r2, %u2, %m2, %f3 : !r, !t, !m, f64
  }
  return %r9, %u9, %m9, %f9 : !r, !t, !m, f64
}

// A loop that carries nothing: the op is the flag alone.
// CHECK-LABEL: func.func @carries_nothing
// CHECK: scf.for
// CHECK-NEXT: pulse.leave_if %{{[^ ,:]*$}}
func.func @carries_nothing(%flag: i1) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  scf.for %i = %c0 to %c4 step %c1 {
    pulse.leave_if %flag
  }
  return
}

// Placed: a start, no length, a period per loop around it.
// CHECK-LABEL: func.func @placed
// CHECK: pulse.leave_if %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 0 : i64, period_cycles = array<i64: 680>, start_cycles = 600 : i64}> : !pulse.drive_line, !pulse.tone
func.func @placed(%flag: i1, %d0: !d, %t0: !t) -> (!d, !t) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9, %t9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0, %t = %t0) -> (!d, !t) {
    %d1, %t1 = pulse.leave_if %flag, %d, %t <{duration_cycles = 0 : i64, period_cycles = array<i64: 680>, start_cycles = 600 : i64}> : !d, !t
    scf.yield %d1, %t1 : !d, !t
  }
  return %d9, %t9 : !d, !t
}

// One per loop: an inner loop and the loop around it each have their own.
// CHECK-LABEL: func.func @nested
// CHECK: scf.for
// CHECK: scf.for
// CHECK: pulse.leave_if %{{.*}}, %{{.*}} : !pulse.drive_line
// CHECK: pulse.leave_if %{{.*}}, %{{.*}} : !pulse.drive_line
func.func @nested(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    %d5 = scf.for %j = %c0 to %c4 step %c1 iter_args(%e = %d) -> (!d) {
      %e1 = pulse.leave_if %flag, %e : !d
      scf.yield %e1 : !d
    }
    %d6 = pulse.leave_if %flag, %d5 : !d
    scf.yield %d6 : !d
  }
  return %d9 : !d
}
