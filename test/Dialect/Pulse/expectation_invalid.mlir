// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics

// The verifier of pulse.expectation.

func.func @no_number() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  // expected-error @+1 {{needs pulse.expectation_number (an integer) and pulse.operator (a string)}}
  %d1 = pulse.expectation %d0 {pulse.operator = "z__0"} : !pulse.drive_line -> !pulse.drive_line
  return
}

// -----

func.func @takes_time() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  // expected-error @+1 {{lasts 4 cycles; an expectation takes no time}}
  %d1 = pulse.expectation %d0 <{duration_cycles = 4 : i64, start_cycles = 0 : i64}> {pulse.expectation_number = 0 : i64, pulse.operator = "z__0"} : !pulse.drive_line -> !pulse.drive_line
  return
}
