// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-schedule-asap
// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-schedule-alap

// On lines that start operations on a grid, a call whose definition's
// schedule does not fit them runs a copy scheduled again for them
// (schedule_calls_on_grids.mlir). The calls that cannot: each is refused
// where it is called.

// The module holds a function under the name of @two's copy for a line that
// starts operations every 4 cycles, and it is not that copy: it states no
// definition it was made of.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0]>], controllers = [#pulse.controller<grid_cycles = 4>]>} {
  func.func private @two(%d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 20 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{duration_cycles = 10 : i64, start_cycles = 10 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d2, %t2 : !pulse.drive_line, !pulse.tone
  }
  func.func private @two.grid4(%d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 22 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 10 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{duration_cycles = 10 : i64, start_cycles = 12 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d2, %t2 : !pulse.drive_line, !pulse.tone
  }
  func.func @a_function_under_the_name_is_not_the_copy() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    // expected-error @+1 {{calls @two on lines its schedule does not fit, and the module holds a @two.grid4 that is not @two scheduled again for them}}
    %b, %bt = pulse.call @two(%a, %at) : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}

// -----

// A pulse whose length the call gives: the definition cannot be scheduled
// again, its length is not known where the definition is.
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0]>], controllers = [#pulse.controller<grid_cycles = 4>]>} {
  func.func private @long(%n: i64, %d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 20 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    // expected-error @+1 {{cannot determine the duration of this pulse; specialize the waveform to a constant duration first}}
    %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 10 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d2, %t2 = pulse.drive %d1, %w, %t1 <{duration_cycles = 10 : i64, start_cycles = 10 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return %d2, %t2 : !pulse.drive_line, !pulse.tone
  }
  func.func @a_length_the_call_gives() {
    %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %a, %at = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 10 : i64
    // expected-error @+1 {{calls @long, whose schedule does not fit the grids of the lines of this call and which cannot be scheduled again for them}}
    %b, %bt = pulse.call @long(%n, %a, %at) : (i64, !pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return
  }
}
