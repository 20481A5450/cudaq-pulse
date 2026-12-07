// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --verify-diagnostics "--pulse-schedule-rcp=max-drives=2"
// RUN: cudaq-pulse-opt %s --verify-diagnostics "--pulse-schedule-rcp=max-drives=2 alap"
// RUN: cudaq-pulse-opt %s --pulse-schedule-asap | FileCheck %s

// Under resource limits a pulse of one controller frees a lane for a pulse
// of another only as surely as their two starts are known; a call takes its
// lanes as one unit and does not account for that. Its calls are refused on
// controllers whose starts are not known exactly; without limits they are
// placed.

!d = !pulse.drive_line
!t = !pulse.tone

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>], controllers = [#pulse.controller<start_uncertainty_cycles = 1>, #pulse.controller<>]>} {
  func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 40 : i64
    %amp = arith.constant 0.25 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    return %d1, %t1 : !d, !t
  }
  // CHECK-LABEL: func.func @uncertain(
  // CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
  // CHECK: pulse.call @x({{.*}}<{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
  // expected-error @+1 {{the schedule passes do not place a pulse.call under resource limits on controllers whose starts are not known exactly (start_uncertainty_cycles) yet}}
  func.func @uncertain() {
    %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %qa : (!pulse.qudit) -> (!d, !t)
    %b, %bt = pulse.get_drive_line %qb : (!pulse.qudit) -> (!d, !t)
    %a1:2 = pulse.call @x(%a, %at) : (!d, !t) -> (!d, !t)
    %b1:2 = pulse.call @x(%b, %bt) : (!d, !t) -> (!d, !t)
    return
  }
}
