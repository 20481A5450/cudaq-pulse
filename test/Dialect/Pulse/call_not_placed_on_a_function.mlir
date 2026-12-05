// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics --pass-pipeline='builtin.module(func.func(pulse-schedule-asap))'
// RUN: cudaq-pulse-opt %s --verify-diagnostics --pass-pipeline='builtin.module(func.func(pulse-schedule-alap))'
// RUN: cudaq-pulse-opt %s --verify-diagnostics --pass-pipeline='builtin.module(func.func(pulse-schedule-rcp))'
// RUN: cudaq-pulse-opt %s --pass-pipeline='builtin.module(pulse-schedule-asap)' | FileCheck %s

// A schedule pass run on the functions of a module one by one reads no
// function but the one it is on, so it places no pulse.call: it refuses a
// function that holds one. Run on the module it places the call.

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.25 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return %d1, %t1 : !d, !t
}

// CHECK-LABEL: func.func @calls(
// CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
func.func @calls(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  // expected-error @+1 {{the schedule pass was run on this function alone and places no pulse.call (@x); run it on the module, which holds the function the call runs}}
  %a1, %at1 = pulse.call @x(%a, %at) : (!d, !t) -> (!d, !t)
  return
}
