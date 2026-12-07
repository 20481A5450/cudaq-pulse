// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-make-callees | FileCheck %s

// A callee's digest is of the callee alone: the definition @x of
// make_callees.mlir, written with other names for its values, in a module
// with other functions and attributes, makes the callee of the same digest.
// A definition that differs in one number makes another.

module attributes {pulse.qudit_count = 2 : i64} {
  func.func @kernel(%a: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %d, %t = pulse.get_drive_line %a : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    return
  }

  func.func private @x(%amplitude: f64, %qudit: !pulse.qudit {pulse.slot = 0 : i64}) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %forty = arith.constant 40 : i64
    %none = arith.constant 0.0 : f64
    %line, %tone = pulse.get_drive_line %qudit : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %shape = pulse.square %forty, %amplitude, %none : i64, f64, f64 -> !pulse.waveform
    %line1, %tone1 = pulse.drive %line, %shape, %tone <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }

  func.func private @x48(%amplitude: f64, %qudit: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 48 : i64
    %none = arith.constant 0.0 : f64
    %line, %tone = pulse.get_drive_line %qudit : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %shape = pulse.square %n, %amplitude, %none : i64, f64, f64 -> !pulse.waveform
    %line1, %tone1 = pulse.drive %line, %shape, %tone <{duration_cycles = 48 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// CHECK: func.func private @x.1d093cdc(
// CHECK-NOT: @x48.1d093cdc
// CHECK: func.func private @x48.{{[0-9a-f]+}}(
