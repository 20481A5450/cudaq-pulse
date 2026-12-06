// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-verify %s | FileCheck %s

// A coupling line that states a timestep of its own (grid_cycles, from its
// CouplingLine's cycles_per_timestep or sample rate) is scheduled on it: a
// pulse synced after a drive that ends at 9 starts at 16, not at 9.
module attributes {pulse.coupling_lines} {
// CHECK-LABEL: func.func @own_grid
// CHECK: pulse.drive %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 9 : i64, start_cycles = 0 : i64}>
// CHECK: pulse.drive_baseband %{{.*}}, %{{.*}} <{duration_cycles = 8 : i64, start_cycles = 16 : i64}>
func.func @own_grid() {
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d, %t = pulse.get_drive_line %q1 {frequency_hz = 5.0e9 : f64}
      : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c = pulse.get_coupling_line %q0 {grid_cycles = 8 : i64} : (!pulse.qudit) -> !pulse.coupling_line
  %c9 = arith.constant 9 : i64
  %c8 = arith.constant 8 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w9 = pulse.square %c9, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d2, %t2 = pulse.drive %d, %w9, %t : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %d3, %c1 = pulse.sync %d2, %c : !pulse.drive_line, !pulse.coupling_line -> !pulse.drive_line, !pulse.coupling_line
  %w8 = pulse.square %c8, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %c2 = pulse.drive_baseband %c1, %w8 : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
  return
}
}
