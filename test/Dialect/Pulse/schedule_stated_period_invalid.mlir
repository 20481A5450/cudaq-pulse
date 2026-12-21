// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-schedule-asap
// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics --pulse-schedule-alap
// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics "--pulse-schedule-rcp=max-drives=1"
// RUN: cudaq-pulse-opt %s -split-input-file --verify-diagnostics "--pulse-schedule-rcp=max-drives=1 alap"

// What a loop that states its period (pulse.period_cycles) is refused for,
// each at the loop.

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// A round that needs more than the period.
func.func @longer(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %n = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 16 cycles, and one round of it needs 40 (24 more); raise pulse.period_cycles or shorten the round}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 16 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

// A round of 2^58 cycles under a period of 2^57: periods this long are not
// searched (twelve doublings of them would overflow), and the error names
// what one round needs.
func.func @longest(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %cycles = arith.constant 288230376151711744 : i64
  %length = pulse.duration_from_int %cycles : (i64) -> !pulse.duration
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{this loop states a period of 144115188075855872 cycles, and one round of it needs 288230376151711744 (144115188075855872 more); raise pulse.period_cycles or shorten the round}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1 = pulse.wait %a0, %length : (!d, !pulse.duration) -> !d
    scf.yield %a1, %at0 : !d, !t
  } {pulse.period_cycles = 144115188075855872 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone
!w = !pulse.waveform

// A trip count known only while the program runs.
func.func @unknown_trips(%q: !pulse.qudit, %n: index) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %len = arith.constant 40 : i64
  %amp = arith.constant 0.2 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %len, %amp, %zero : i64, f64, f64 -> !w
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  // expected-error @+1 {{this loop states a period of 64 cycles, and its trip count is not a constant; a loop that states its period runs a known number of rounds}}
  %o:2 = scf.for %i = %c0 to %n step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    %a1, %at1 = pulse.drive %a0, %w, %at0 : !d, !w, !t -> !d, !t
    scf.yield %a1, %at1 : !d, !t
  } {pulse.period_cycles = 64 : i64}
  return
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

// A period that is not a positive i64.
func.func @zero(%q: !pulse.qudit) {
  %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  // expected-error @+1 {{'scf.for' op states pulse.period_cycles as 0 : i64; a loop's period is a positive i64, in cycles of the program clock}}
  %o:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%a0 = %a, %at0 = %at) -> (!d, !t) {
    scf.yield %a0, %at0 : !d, !t
  } {pulse.period_cycles = 0 : i64}
  return
}
