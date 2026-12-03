// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt --pulse-frame-changes --split-input-file %s | FileCheck %s

// A change written after an answer waited for as long as it takes is made
// no earlier than the segment the answer opens starts: its line is free at
// cycle 400, where the readout ends, and the answer is in at cycle 824.

// CHECK-LABEL: func.func @after_the_answer
module attributes {classical.links = {"0" = {bytes_per_ns = 0.000000e+00 : f64, feedback_ns = 8.000000e+00 : f64, fixed_ns = 4.000000e+00 : f64, slot_bytes = 1024 : i64, slots = 64 : i64}}, pulse.control_system = #pulse.control_system<clock_period_fs = 500000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09]>, pulse.qudit_count = 2 : i64} {
  classical.callable @waited {args = ["bits:1"], device = 0 : i64, dispatch_key = 2283663265 : i64, latency_max_ns = 2.000000e+02 : f64, latency_min_ns = 0.000000e+00 : f64, latency_nominal_ns = 2.000000e+02 : f64, mode = "blocking", results = ["bits:1"], submit = "eager"}
  func.func @after_the_answer() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %cst = arith.constant 5.000000e-01 : f64
    %cst_0 = arith.constant 0.000000e+00 : f64
    %cst_1 = arith.constant 5.000000e-02 : f64
    %c400_i64 = arith.constant 400 : i64
    %0 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %line_2, %tone_3 = pulse.get_readout_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %1 = pulse.square %c400_i64, %cst_1, %cst_0 : i64, f64, f64 -> !pulse.waveform
    %updated_line, %updated_tone, %result = pulse.readout %line_2, %1, %tone_3, iq <{duration_cycles = 400 : i64, start_cycles = 0 : i64}> : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %2 = classical.get_link {device = 0 : i64} : !classical.link
    %updated_link, %future = classical.submit %2, @waited(%result) <{duration_cycles = 8 : i64, start_cycles = 400 : i64}> {classical.budget_cycles = 416 : i64, classical.device = 0 : i64, classical.eager, classical.slots = 64 : i64, classical.submit_cycles = 8 : i64} : (!pulse.measurement) -> (!classical.link, !classical.future)
    %3 = classical.wait %future, @waited <{duration_cycles = 0 : i64, start_cycles = 824 : i64}> {classical.blocking, classical.device = 0 : i64} : i1
    %4:2 = pulse.sync %line, %updated_line : !pulse.drive_line, !pulse.readout_line -> !pulse.drive_line, !pulse.readout_line
    // CHECK: pulse.shift_phase
    // CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 824 : i64}> {pulse.unconsumed}
    %5 = pulse.shift_phase %tone, %cst : !pulse.tone, f64 -> !pulse.tone
    return
  }
}

// -----

// A module that declares no classical function has no such point, and is
// not looked at for one: a wait that carries the mark of a length that is an
// answer holds nothing back, and the change is where its tone is free.

// CHECK-LABEL: func.func @no_classical_function
func.func @no_classical_function() attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %cst = arith.constant 5.000000e-01 : f64
  %c40 = arith.constant 40 : i64
  %0 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %line, %tone = pulse.get_drive_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %line_2, %tone_3 = pulse.get_readout_line %0 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %duration = pulse.duration_from_int %c40 : (i64) -> !pulse.duration
  %waited = pulse.wait %line_2, %duration <{duration_cycles = 40 : i64, start_cycles = 400 : i64}> {classical.variable, pulse.max_cycles = 200 : i64, pulse.min_cycles = 40 : i64, pulse.variable_wait} : (!pulse.readout_line, !pulse.duration) -> !pulse.readout_line
  // CHECK: pulse.shift_phase
  // CHECK-SAME: <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> {pulse.unconsumed}
  %5 = pulse.shift_phase %tone, %cst : !pulse.tone, f64 -> !pulse.tone
  return
}
