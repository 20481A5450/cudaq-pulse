// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-asap --pulse-verify --pulse-expand-calls | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-alap --pulse-verify --pulse-expand-calls | FileCheck %s --check-prefix=ALAP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=max-drives=2" --pulse-verify --pulse-expand-calls | FileCheck %s --check-prefix=ASAP
// RUN: cudaq-pulse-opt %s --split-input-file "--pulse-schedule-rcp=max-drives=2 alap" --pulse-verify --pulse-expand-calls | FileCheck %s --check-prefix=ALAP

// A readout gate (a call that returns its record) on controller 0, which
// learns an outcome 13 cycles after its readout ends, and a branch on the
// outcome that drives qudit 1 (controller 0) and qudit 2 (controller 1,
// every 4 cycles). Controller 1 is the slower one: 30 cycles, and 20 more
// for an outcome of its own to reach controller 0. The outcome is read on
// controller 0, so the branch waits as for the readout written in place
// (the second module): qudit 1 at 100 + 13, qudit 2 at 113 on its grid, 116;
// not 100 + 30 + 20.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!m = !pulse.measurement
!w = !pulse.waveform

// ASAP-LABEL: func.func @kernel(
// ASAP: pulse.readout {{.*}}start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}start_cycles = 113 : i64}>
// ASAP: pulse.drive {{.*}}start_cycles = 116 : i64}>
// ALAP-LABEL: func.func @kernel(
// ALAP: pulse.readout {{.*}}start_cycles = 3 : i64}>
// ALAP: pulse.drive {{.*}}start_cycles = 116 : i64}>
// ALAP: pulse.drive {{.*}}start_cycles = 116 : i64}>
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [2], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 13>, #pulse.controller<grid_cycles = 4, feedback_latency_cycles = 30, peer_latency_cycles = 20>]>} {
  func.func private @mz(%l: !r, %t: !t) -> (!r, !t, !m) attributes {pulse.length_cycles = 100 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !w
    %l1, %t1, %m = pulse.readout %l, %w, %t, iq <{duration_cycles = 100 : i64, start_cycles = 0 : i64}> : !r, !w, !t -> !r, !t, !m
    return %l1, %t1, %m : !r, !t, !m
  }
  func.func private @x(%l: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    %n = arith.constant 40 : i64
    %a = arith.constant 0.25 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !w
    %l1, %t1 = pulse.drive %l, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !w, !t -> !d, !t
    return %l1, %t1 : !d, !t
  }
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
    %read:3 = pulse.call @mz(%r0, %rt0) : (!r, !t) -> (!r, !t, !m)
    %bit = pulse.is_set %read#2 : !m -> i1
    %o:4 = scf.if %bit -> (!d, !t, !d, !t) {
      %a:2 = pulse.call @x(%d1, %t1) : (!d, !t) -> (!d, !t)
      %b:2 = pulse.call @x(%d2, %t2) : (!d, !t) -> (!d, !t)
      scf.yield %a#0, %a#1, %b#0, %b#1 : !d, !t, !d, !t
    } else {
      scf.yield %d1, %t1, %d2, %t2 : !d, !t, !d, !t
    }
    return
  }
}

// -----

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!m = !pulse.measurement
!w = !pulse.waveform

// The same program with its gates written in place.
// ASAP-LABEL: func.func @kernel(
// ASAP: pulse.readout {{.*}}start_cycles = 0 : i64}>
// ASAP: pulse.drive {{.*}}start_cycles = 113 : i64}>
// ASAP: pulse.drive {{.*}}start_cycles = 116 : i64}>
// ALAP-LABEL: func.func @kernel(
// ALAP: pulse.readout {{.*}}start_cycles = 3 : i64}>
// ALAP: pulse.drive {{.*}}start_cycles = 116 : i64}>
// ALAP: pulse.drive {{.*}}start_cycles = 116 : i64}>
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [1], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [2], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 13>, #pulse.controller<grid_cycles = 4, feedback_latency_cycles = 30, peer_latency_cycles = 20>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
    %d1, %t1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
    %d2, %t2 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
    %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
    %n100 = arith.constant 100 : i64
    %n40 = arith.constant 40 : i64
    %ar = arith.constant 0.05 : f64
    %ax = arith.constant 0.25 : f64
    %z = arith.constant 0.0 : f64
    %wr = pulse.square %n100, %ar, %z : i64, f64, f64 -> !w
    %wx = pulse.square %n40, %ax, %z : i64, f64, f64 -> !w
    %r1, %rt1, %m = pulse.readout %r0, %wr, %rt0, iq : !r, !w, !t -> !r, !t, !m
    %bit = pulse.is_set %m : !m -> i1
    %o:4 = scf.if %bit -> (!d, !t, !d, !t) {
      %a1, %at1 = pulse.drive %d1, %wx, %t1 : !d, !w, !t -> !d, !t
      %b1, %bt1 = pulse.drive %d2, %wx, %t2 : !d, !w, !t -> !d, !t
      scf.yield %a1, %at1, %b1, %bt1 : !d, !t, !d, !t
    } else {
      scf.yield %d1, %t1, %d2, %t2 : !d, !t, !d, !t
    }
    return
  }
}
