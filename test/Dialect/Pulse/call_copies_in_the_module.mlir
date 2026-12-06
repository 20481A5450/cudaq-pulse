// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2" | FileCheck %s --check-prefixes=CHECK,SECOND
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 alap" | FileCheck %s --check-prefixes=CHECK,SECOND
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=1" | FileCheck %s --check-prefixes=CHECK,REUSED
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2" --pulse-verify --pulse-expand-calls | FileCheck %s --check-prefix=WRITTEN

// A copy is keyed by the limits it was scheduled under. A module that holds
// the copy of one key gets a second copy for another key, beside the first
// in the order of their names; for the same key the copy it holds is run,
// and none is made again.

!d = !pulse.drive_line
!t = !pulse.tone

// CHECK-LABEL: func.func private @three(
func.func private @three(%a: !d, %at: !t, %b: !d, %bt: !t, %c: !d, %ct: !t) -> (!d, !t, !d, !t, !d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %b1, %bt1 = pulse.drive %b, %w, %bt <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %c1, %ct1 = pulse.drive %c, %w, %ct <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %a1, %at1, %b1, %bt1, %c1, %ct1 : !d, !t, !d, !t, !d, !t
}

// The copy one drive at once made, kept by the module.
// CHECK-LABEL: func.func private @three.limit1.2(
// CHECK-SAME: pulse.lane_limits = array<i64: 1, 2, 0, 0>, pulse.length_cycles = 120 : i64
// SECOND-LABEL: func.func private @three.limit2.2(
// SECOND-SAME: attributes {pulse.lane_limits = array<i64: 2, 2, 0, 0>, pulse.length_cycles = 80 : i64, pulse.schedule_state = #pulse.schedule_state<timed>, pulse.scheduled_from = @three}
// SECOND: pulse.drive {{.*}}start_cycles = 0 : i64
// SECOND: pulse.drive {{.*}}start_cycles = 0 : i64
// SECOND: pulse.drive {{.*}}start_cycles = 40 : i64
// REUSED-NOT: @three.limit2
func.func private @three.limit1.2(%a: !d, %at: !t, %b: !d, %bt: !t, %c: !d, %ct: !t) -> (!d, !t, !d, !t, !d, !t) attributes {pulse.lane_limits = array<i64: 1, 2, 0, 0>, pulse.length_cycles = 120 : i64, pulse.schedule_state = #pulse.schedule_state<timed>, pulse.scheduled_from = @three} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %b1, %bt1 = pulse.drive %b, %w, %bt <{duration_cycles = 40 : i64, start_cycles = 40 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %c1, %ct1 = pulse.drive %c, %w, %ct <{duration_cycles = 40 : i64, start_cycles = 80 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %a1, %at1, %b1, %bt1, %c1, %ct1 : !d, !t, !d, !t, !d, !t
}

// CHECK-LABEL: func.func @main(
// SECOND: pulse.call @three.limit2.2({{.*}}duration_cycles = 80 : i64
// REUSED: pulse.call @three.limit1.2({{.*}}<{duration_cycles = 120 : i64, start_cycles = 0 : i64}>
func.func @main(%q0: !pulse.qudit, %q1: !pulse.qudit, %q2: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %c, %ct = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %r:6 = pulse.call @three(%a, %at, %b, %bt, %c, %ct) : (!d, !t, !d, !t, !d, !t) -> (!d, !t, !d, !t, !d, !t)
  return
}

// Written out, the copy no call ran goes with its source.
// WRITTEN-NOT: func.func private
// WRITTEN-LABEL: func.func @main(
// WRITTEN-NOT: func.func private
