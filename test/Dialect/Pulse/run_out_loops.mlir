// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-run-out-loops | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-run-out-loops --pulse-schedule-asap | FileCheck %s --check-prefix=PLACED
// RUN: cudaq-pulse-opt %s --pulse-run-out-loops --pulse-schedule-alap --pulse-verify | FileCheck %s --check-prefix=PLACED
// RUN: cudaq-pulse-opt %s --pulse-run-out-loops --pulse-schedule-rcp | FileCheck %s --check-prefix=PLACED

// pulse-run-out-loops: a loop that is left at run time as a loop that runs
// its whole budget. The op becomes a bit the loop carries; a round the loop
// was left before does nothing, the round it is left in stops at the op,
// and every round lasts what a whole round lasts.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// CHECK-LABEL: func.func @reset_until_zero
// CHECK: %[[NO:.*]] = arith.constant false
// CHECK: scf.for %{{.*}} = %{{.*}} to %{{.*}} step %{{.*}} iter_args(%[[D:.*]] = %{{.*}}, %[[T:.*]] = %{{.*}}, %[[R:.*]] = %{{.*}}, %[[U:.*]] = %{{.*}}, %[[LEFT:.*]] = %[[NO]]) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, i1) {
// CHECK-NEXT: scf.if %[[LEFT]] -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, i1) {
// CHECK-NEXT: %[[YES:.*]] = arith.constant true
// CHECK-NEXT: scf.yield %[[D]], %[[T]], %[[R]], %[[U]], %[[YES]]
// CHECK-NEXT: } else {
// CHECK-NEXT: %[[R1:.*]], %[[U1:.*]], %{{.*}} = pulse.readout %[[R]]
// CHECK-NEXT: %[[SYNCED:.*]]:2 = pulse.sync %[[D]], %[[R1]]
// CHECK-NEXT: pulse.is_set
// CHECK-NEXT: %[[FLAG:.*]] = arith.xori
// CHECK-NEXT: scf.if %[[FLAG]] -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, i1) {
// CHECK-NEXT: %[[NOW:.*]] = arith.constant true
// CHECK-NEXT: scf.yield %[[SYNCED]]#0, %[[T]], %[[SYNCED]]#1, %[[U1]], %[[NOW]]
// CHECK-NEXT: } else {
// CHECK-NEXT: pulse.drive %[[SYNCED]]#0
// CHECK-NEXT: pulse.sync
// CHECK-NEXT: %[[ON:.*]] = arith.constant false
// CHECK-NEXT: scf.yield %{{.*}}, %{{.*}}, %{{.*}}, %[[U1]], %[[ON]]
// CHECK: } {pulse.run_out}
// CHECK-NOT: pulse.leave_if

// The loop lasts 16 rounds of 440 cycles whatever is read: what follows it
// starts at 7040.
// PLACED-LABEL: func.func @reset_until_zero
// PLACED: pulse.readout {{.*}}<{duration_cycles = 400 : i64, period_cycles = array<i64: 440>, start_cycles = 0 : i64}>
// PLACED: pulse.drive {{.*}}<{duration_cycles = 40 : i64, period_cycles = array<i64: 440>, start_cycles = 400 : i64}>
// PLACED: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 7040 : i64}>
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
