// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-verify --pulse-schedule-asap --pulse-verify %s | FileCheck %s --check-prefixes=CHECK,ASAP
// RUN: cudaq-pulse-opt --pulse-verify --pulse-schedule-alap --pulse-verify %s | FileCheck %s --check-prefixes=CHECK,ALAP
// RUN: cudaq-pulse-opt --pulse-verify '--pulse-schedule-rcp=alap' --pulse-verify %s | FileCheck %s --check-prefixes=CHECK,ALAPRCP

// A coupling line of two qudits played at its own tone (a pump): the regular
// pulse.drive on the line, at a pulse.tone marked pulse.coupling_tone, with any
// complex waveform. Its tone's phase and frequency change as a drive line's;
// the pulses play one after another on the line, beside the qudits' drive
// lines, and a pulse at baseband on the same line follows them.

// CHECK-LABEL: func @pumped
module attributes {pulse.coupling_lines} {
func.func @pumped() {
  %f = arith.constant 2.0e9 : f64
  %z = arith.constant 0.0 : f64
  %phi = arith.constant 0.3 : f64
  %ramp = arith.constant 1.0e6 : f64
  %long = arith.constant 40 : i64
  %a = arith.constant 0.5 : f64
  %b = arith.constant 0.1 : f64
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %p = pulse.get_coupling_line %q0, %q1 : (!pulse.qudit, !pulse.qudit) -> !pulse.coupling_line
  %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.0e9 : f64}
      : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %t = pulse.tone %f, %z {pulse.coupling_tone = array<i64: 0, 2, 1, -1>} : f64, f64 -> !pulse.tone
  %w = pulse.square %long, %a, %b : i64, f64, f64 -> !pulse.waveform
  %t2 = pulse.shift_phase %t, %phi : !pulse.tone, f64 -> !pulse.tone
  // CHECK: pulse.drive %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> {{.*}}!pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
  %p1, %t3 = pulse.drive %p, %w, %t2 : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
  // CHECK: pulse.shift_frequency
  %t4 = pulse.shift_frequency %t3, %ramp : !pulse.tone, f64 -> !pulse.tone
  // CHECK: pulse.drive %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 40 : i64, start_cycles = 40 : i64}> {{.*}}!pulse.coupling_line
  %p2, %t5 = pulse.drive %p1, %w, %t4 : !pulse.coupling_line, !pulse.waveform, !pulse.tone -> !pulse.coupling_line, !pulse.tone
  %r = pulse.square %long, %a, %z : i64, f64, f64 -> !pulse.waveform
  // CHECK: pulse.drive_baseband %{{.*}}, %{{.*}} <{duration_cycles = 40 : i64, start_cycles = 80 : i64}>
  %p3 = pulse.drive_baseband %p2, %r : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
  // The storage's drive line plays beside the pump.
  // ASAP: pulse.drive %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line
  // ALAP: pulse.drive %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 40 : i64, start_cycles = 80 : i64}> : !pulse.drive_line
  // ALAPRCP: pulse.drive %{{.*}}, %{{.*}}, %{{.*}} <{duration_cycles = 40 : i64, start_cycles = 80 : i64}> : !pulse.drive_line
  %d1, %t6 = pulse.drive %d0, %r, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}
}
