// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-asap=readout-latency=10" "--pulse-frame-changes=readout-latency=10" --pulse-verify | FileCheck %s --check-prefixes=CHECK,ONE
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-alap=readout-latency=10" "--pulse-frame-changes=readout-latency=10" --pulse-verify | FileCheck %s --check-prefixes=CHECK,ONE
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=readout-latency=10 max-drives=1" "--pulse-frame-changes=readout-latency=10" --pulse-verify | FileCheck %s --check-prefixes=CHECK,LANES
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=readout-latency=10 max-drives=1 alap" "--pulse-frame-changes=readout-latency=10" --pulse-verify | FileCheck %s --check-prefixes=CHECK,LANES

// A phase or frequency change of a tone in an arm of a branch on a
// measurement is made once the outcome is usable: the readout's end, then
// the feedback latency (10 cycles here), where an op in the arm starts.
// Every case reads out from 40 to 104, so the outcome is usable at 114.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// CHECK-LABEL: func.func @in_the_arm(
// CHECK: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// CHECK: scf.if
// CHECK: pulse.shift_phase {{.*}}<{duration_cycles = 0 : i64, start_cycles = 114 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 114 : i64}>
func.func @in_the_arm(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %quarter = arith.constant 0.25 : f64
  %n40 = arith.constant 40 : i64
  %n64 = arith.constant 64 : i64
  %amp = arith.constant 0.25 : f64
  %ro = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
  %w64 = pulse.square %n64, %ro, %zero : i64, f64, f64 -> !w
  %a0, %a1 = pulse.drive %d0, %w40, %dt0 : !d, !w, !t -> !d, !t
  %s:2 = pulse.sync %a0, %r0 : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w64, %rt0, iq : !r, !w, !t -> !r, !t, !m
  %bit = pulse.is_set %m : !m -> i1
  %c:2 = scf.if %bit -> (!d, !t) {
    %turned = pulse.shift_phase %dt1, %quarter : !t, f64 -> !t
    %e0, %e1 = pulse.drive %d1, %w40, %turned : !d, !w, !t -> !d, !t
    scf.yield %e0, %e1 : !d, !t
  } else {
    scf.yield %d1, %dt1 : !d, !t
  }
  return
}

// -----

// A change no drive or readout plays with is made there too.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// CHECK-LABEL: func.func @nothing_plays_with_it(
// CHECK: scf.if
// CHECK: pulse.shift_frequency {{.*}}<{duration_cycles = 0 : i64, start_cycles = 114 : i64}>
func.func @nothing_plays_with_it(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %mhz = arith.constant 1.0e+06 : f64
  %n40 = arith.constant 40 : i64
  %n64 = arith.constant 64 : i64
  %amp = arith.constant 0.25 : f64
  %ro = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
  %w64 = pulse.square %n64, %ro, %zero : i64, f64, f64 -> !w
  %a0, %a1 = pulse.drive %d0, %w40, %dt0 : !d, !w, !t -> !d, !t
  %s:2 = pulse.sync %a0, %r0 : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w64, %rt0, iq : !r, !w, !t -> !r, !t, !m
  %bit = pulse.is_set %m : !m -> i1
  %c = scf.if %bit -> (!t) {
    %moved = pulse.shift_frequency %dt1, %mhz : !t, f64 -> !t
    scf.yield %moved : !t
  } else {
    scf.yield %dt1 : !t
  }
  return
}

// -----

// In a nested arm, the change waits for the inner branch's outcome: its
// readout starts at 114, once the outer one is usable, and ends at 178.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// CHECK-LABEL: func.func @a_nested_arm(
// CHECK: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 40 : i64}>
// CHECK: scf.if
// CHECK: pulse.readout {{.*}}<{duration_cycles = 64 : i64, start_cycles = 114 : i64}>
// CHECK: scf.if
// CHECK: pulse.shift_frequency {{.*}}<{duration_cycles = 0 : i64, start_cycles = 188 : i64}>
// CHECK: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 188 : i64}>
func.func @a_nested_arm(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!r, !t)
  %mhz = arith.constant 1.0e+06 : f64
  %n40 = arith.constant 40 : i64
  %n64 = arith.constant 64 : i64
  %amp = arith.constant 0.25 : f64
  %ro = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
  %w64 = pulse.square %n64, %ro, %zero : i64, f64, f64 -> !w
  %a0, %a1 = pulse.drive %d0, %w40, %dt0 : !d, !w, !t -> !d, !t
  %s:2 = pulse.sync %a0, %r0 : !d, !r -> !d, !r
  %ra, %rta, %m0 = pulse.readout %s#1, %w64, %rt0, iq : !r, !w, !t -> !r, !t, !m
  %bit0 = pulse.is_set %m0 : !m -> i1
  %o:3 = scf.if %bit0 -> (!r, !d, !t) {
    %rb, %rtb, %m1 = pulse.readout %r1, %w64, %rt1, iq : !r, !w, !t -> !r, !t, !m
    %bit1 = pulse.is_set %m1 : !m -> i1
    %i:2 = scf.if %bit1 -> (!d, !t) {
      %moved = pulse.shift_frequency %dt1, %mhz : !t, f64 -> !t
      %e0, %e1 = pulse.drive %d1, %w40, %moved : !d, !w, !t -> !d, !t
      scf.yield %e0, %e1 : !d, !t
    } else {
      scf.yield %d1, %dt1 : !d, !t
    }
    scf.yield %rb, %i#0, %i#1 : !r, !d, !t
  } else {
    scf.yield %r1, %d1, %dt1 : !r, !d, !t
  }
  return
}

// -----

// A kept loop whose round branches on its own readout, retuning a tone its
// line plays after the loop: each round's change is made where that drive
// starts, once every answer is in (the rounds' readouts are 104 apart, or
// 114 with one drive at a time), as the rounds written out make it.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

// CHECK-LABEL: func.func @a_kept_loop(
// CHECK: scf.for
// ONE: pulse.readout {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 104>, start_cycles = 40 : i64}>
// LANES: pulse.readout {{.*}}<{duration_cycles = 64 : i64, period_cycles = array<i64: 114>, start_cycles = 40 : i64}>
// CHECK: scf.if
// ONE: pulse.shift_frequency {{.*}}<{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 322 : i64}>
// LANES: pulse.shift_frequency {{.*}}<{duration_cycles = 0 : i64, period_cycles = array<i64: 0>, start_cycles = 342 : i64}>
// ONE: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 322 : i64}>
// LANES: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 342 : i64}>
func.func @a_kept_loop(%q0: !pulse.qudit, %q1: !pulse.qudit) {
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %mhz = arith.constant 1.0e+06 : f64
  %n40 = arith.constant 40 : i64
  %n64 = arith.constant 64 : i64
  %amp = arith.constant 0.25 : f64
  %ro = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %w40 = pulse.square %n40, %amp, %zero : i64, f64, f64 -> !w
  %w64 = pulse.square %n64, %ro, %zero : i64, f64, f64 -> !w
  %out:5 = scf.for %k = %c0 to %c3 step %c1 iter_args(%a = %d0, %at = %dt0, %b = %r0, %bt = %rt0, %et = %dt1) -> (!d, !t, !r, !t, !t) {
    %x0, %x1 = pulse.drive %a, %w40, %at : !d, !w, !t -> !d, !t
    %s:2 = pulse.sync %x0, %b : !d, !r -> !d, !r
    %y0, %y1, %m = pulse.readout %s#1, %w64, %bt, iq : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %c = scf.if %bit -> (!t) {
      %moved = pulse.shift_frequency %et, %mhz : !t, f64 -> !t
      scf.yield %moved : !t
    } else {
      scf.yield %et : !t
    }
    %h:2 = pulse.sync %s#0, %y0 : !d, !r -> !d, !r
    scf.yield %h#0, %x1, %h#1, %y1, %c : !d, !t, !r, !t, !t
  }
  %f0, %f1 = pulse.drive %d1, %w40, %out#4 : !d, !w, !t -> !d, !t
  return
}
