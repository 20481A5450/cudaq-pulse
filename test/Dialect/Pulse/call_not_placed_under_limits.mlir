// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics "--pulse-schedule-rcp=max-drives=1"
// RUN: cudaq-pulse-opt %s --verify-diagnostics "--pulse-schedule-rcp=max-drives=1 alap"
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2" | FileCheck %s
// RUN: cudaq-pulse-opt %s "--pulse-schedule-rcp=max-drives=2 alap" | FileCheck %s

// Under resource limits a call takes a lane for each pulse of the function
// it runs, all at one start. A function with more pulses at once than may
// run at once is run as its copy under the limits, named after it and the
// limits. A module that holds a function of that name which is not such a
// copy (here, one written by hand without pulse.scheduled_from) has its
// call refused, naming it.

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @both(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %a1, %at1 = pulse.drive %a, %w, %at <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %b1, %bt1 = pulse.drive %b, %w, %bt <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %a1, %at1, %b1, %bt1 : !d, !t, !d, !t
}

func.func private @both.limit1.2(%a: !d, %at: !t, %b: !d, %bt: !t) -> (!d, !t, !d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %a, %at, %b, %bt : !d, !t, !d, !t
}

// With two drives at once the call starts at 0 and both drives run.
// CHECK-LABEL: func.func @main(
// CHECK: pulse.call @both({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
func.func @main(%qa: !pulse.qudit, %qb: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
  %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
  // expected-error @+1 {{calls @both, which has more pulses at once than may run at once, and the module holds a @both.limit1.2 that is not @both scheduled again under these limits}}
  %r:4 = pulse.call @both(%a, %at, %b, %bt) : (!d, !t, !d, !t) -> (!d, !t, !d, !t)
  return
}
