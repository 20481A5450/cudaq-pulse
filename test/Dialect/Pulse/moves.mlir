// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file | cudaq-pulse-opt --split-input-file | FileCheck %s --check-prefix=PRINT
// RUN: cudaq-pulse-opt %s --split-input-file --mlir-print-op-generic | cudaq-pulse-opt --split-input-file | FileCheck %s --check-prefix=PRINT
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-asap --pulse-verify | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-alap --pulse-verify | FileCheck %s --check-prefix=ALAP

// A move line and a move on it: the move holds its line for its duration,
// as a wait does, takes no lane, and a sync with its line waits for it.

// PRINT-LABEL: func.func @carry_then_drive
// PRINT: %[[MOVER:.*]] = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
// PRINT: pulse.move %[[MOVER]], %{{.*}}, %{{.*}}, %{{.*}} {from_sites = array<i64: 0, 1>, to_sites = array<i64: 16, 17>} : (!pulse.move_line, !pulse.duration, !pulse.qudit, !pulse.qudit) -> !pulse.move_line
// PRINT: pulse.sync %{{.*}}, %{{.*}} : !pulse.move_line, !pulse.drive_line -> !pulse.move_line, !pulse.drive_line
// PRINT: pulse.move %{{.*}}, %{{.*}}, %{{.*}} {from_sites = array<i64: -1>, to_sites = array<i64: 3>}

// ASAP-LABEL: func.func @carry_then_drive
// ASAP: pulse.move {{.*}}<{duration_cycles = 1000 : i64, start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 1000 : i64}>
// ASAP: pulse.wait {{.*}}<{duration_cycles = 20 : i64, start_cycles = 1000 : i64}>
// ASAP: pulse.move {{.*}}<{duration_cycles = 30 : i64, start_cycles = 1020 : i64}>

// ALAP-LABEL: func.func @carry_then_drive
// ALAP: pulse.move {{.*}}<{duration_cycles = 1000 : i64, start_cycles = 0 : i64}>
// ALAP: pulse.drive {{.*}}<{duration_cycles = 40 : i64, start_cycles = 1010 : i64}>
module attributes {pulse.moves} {
  func.func @carry_then_drive() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c1000 = arith.constant 1000 : i64
    %long = pulse.duration_from_int %c1000 : (i64) -> !pulse.duration
    %mover1 = pulse.move %mover, %long, %q0, %q1 {from_sites = array<i64: 0, 1>, to_sites = array<i64: 16, 17>} : (!pulse.move_line, !pulse.duration, !pulse.qudit, !pulse.qudit) -> !pulse.move_line
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %mover2, %d1 = pulse.sync %mover1, %d0 : !pulse.move_line, !pulse.drive_line -> !pulse.move_line, !pulse.drive_line
    %c40 = arith.constant 40 : i64
    %amp = arith.constant 0.1 : f64
    %zero = arith.constant 0.0 : f64
    %w = pulse.square %c40, %amp, %zero : i64, f64, f64 -> !pulse.waveform
    %d2, %t1 = pulse.drive %d1, %w, %t0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %c20 = arith.constant 20 : i64
    %short = pulse.duration_from_int %c20 : (i64) -> !pulse.duration
    %mover3 = pulse.wait %mover2, %short : (!pulse.move_line, !pulse.duration) -> !pulse.move_line
    %c30 = arith.constant 30 : i64
    %brief = pulse.duration_from_int %c30 : (i64) -> !pulse.duration
    %mover4 = pulse.move %mover3, %brief, %q1 {from_sites = array<i64: -1>, to_sites = array<i64: 3>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

// A move in a loop kept as one loop: its start moves on by the loop's
// period each round, as a wait's does.

// ASAP-LABEL: func.func @kept
// ASAP: pulse.move {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 200>, start_cycles = 0 : i64}>
// ASAP: pulse.move {{.*}}<{duration_cycles = 100 : i64, period_cycles = array<i64: 200>, start_cycles = 100 : i64}>
module attributes {pulse.moves} {
  func.func @kept() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c100 = arith.constant 100 : i64
    %d = pulse.duration_from_int %c100 : (i64) -> !pulse.duration
    %lb = arith.constant 0 : index
    %ub = arith.constant 4 : index
    %step = arith.constant 1 : index
    %out = scf.for %i = %lb to %ub step %step iter_args(%m = %mover) -> (!pulse.move_line) {
      %m1 = pulse.move %m, %d, %q0 {from_sites = array<i64: 0>, to_sites = array<i64: 16>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
      %m2 = pulse.move %m1, %d, %q0 {from_sites = array<i64: 16>, to_sites = array<i64: 0>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
      scf.yield %m2 : !pulse.move_line
    }
    return
  }
}
