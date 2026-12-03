// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Under alap a loop in an arm of a branch on a readout, whose lines move by
// different distances each iteration, starts each controller in the arm
// where the iterations the backward pass extrapolates start it, as the ones
// it simulates do. Qudits 0 and 1 drive on controllers[0], which reads
// qudit 0 and hands its outcome to its own lines 10 cycles after the
// readout and to controllers[1], with qudit 2's drive line, 110 after.
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-verify %s > /dev/null

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone
!w = !pulse.waveform
!m = !pulse.measurement

module attributes {pulse.qudit_count = 3 : i64,
    pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1]>,
               #pulse.line<drive, qudits = [2], controller = 1>,
               #pulse.line<readout, qudits = [0]>],
      controllers = [
        #pulse.controller<feedback_latency_cycles = 10, peer_latency_cycles = 100>,
        #pulse.controller<feedback_latency_cycles = 10>]>} {

// Both lines of the loop are on the reader's controller: the arm starts 10
// after the readout, which starts at 0, and qudit 0's four 5-cycle drives
// end with qudit 1's four 8-cycle ones, at 82. Before, the iteration the
// pass skipped started the arm for no one controller, the readout was to
// end 110 before it, and the forward schedule stood: qudit 0's drives
// started at 50.
// CHECK-LABEL: func.func @on_the_reader_s_controller
// CHECK: pulse.readout {{.*}}start_cycles = 0 : i64
// CHECK: scf.for
// CHECK: pulse.drive {{.*}}duration_cycles = 5 : i64, period_cycles = array<i64: 5>, start_cycles = 62 : i64
// CHECK: pulse.drive {{.*}}duration_cycles = 8 : i64, period_cycles = array<i64: 8>, start_cycles = 50 : i64
func.func @on_the_reader_s_controller() {
  %c40 = arith.constant 40 : i64
  %c5 = arith.constant 5 : i64
  %c8 = arith.constant 8 : i64
  %a = arith.constant 5.000000e-02 : f64
  %z = arith.constant 0.000000e+00 : f64
  %ro = pulse.square %c40, %a, %z : i64, f64, f64 -> !w
  %x5 = pulse.square %c5, %a, %z : i64, f64, f64 -> !w
  %x8 = pulse.square %c8, %a, %z : i64, f64, f64 -> !w
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %a0, %at0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %b0, %bt0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %r1, %rt1, %m = pulse.readout %r0, %ro, %rt0, discriminated : !r, !w, !t -> !r, !t, !m
  %bit = pulse.is_set %m : !m -> i1
  %lb = arith.constant 0 : index
  %ub = arith.constant 4 : index
  %step = arith.constant 1 : index
  %a3, %at3, %b3, %bt3 = scf.if %bit -> (!d, !t, !d, !t) {
    %a2, %at2, %b2, %bt2 = scf.for %i = %lb to %ub step %step iter_args(%la = %a0, %ta = %at0, %lb1 = %b0, %tb = %bt0) -> (!d, !t, !d, !t) {
      %a1, %at1 = pulse.drive %la, %x5, %ta : !d, !w, !t -> !d, !t
      %b1, %bt1 = pulse.drive %lb1, %x8, %tb : !d, !w, !t -> !d, !t
      scf.yield %a1, %at1, %b1, %bt1 : !d, !t, !d, !t
    }
    scf.yield %a2, %at2, %b2, %bt2 : !d, !t, !d, !t
  } else {
    scf.yield %a0, %at0, %b0, %bt0 : !d, !t, !d, !t
  }
  return
}

// Each iteration ends in a sync of qudit 0's line with qudit 2's, on
// controllers[1], which drives nothing in the loop: the outcome reaches
// that controller by the first iteration's sync, which the pass skips.
// CHECK-LABEL: func.func @synced_with_another_controller
// CHECK: pulse.readout {{.*}}start_cycles = 0 : i64
// CHECK: scf.for
// CHECK: pulse.drive {{.*}}duration_cycles = 40 : i64, period_cycles = array<i64: 40>, start_cycles = 110 : i64
func.func @synced_with_another_controller() {
  %c40 = arith.constant 40 : i64
  %c8 = arith.constant 8 : i64
  %a = arith.constant 5.000000e-02 : f64
  %z = arith.constant 0.000000e+00 : f64
  %ro = pulse.square %c40, %a, %z : i64, f64, f64 -> !w
  %x40 = pulse.square %c40, %a, %z : i64, f64, f64 -> !w
  %x8 = pulse.square %c8, %a, %z : i64, f64, f64 -> !w
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %q2 = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!r, !t)
  %a0, %at0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!d, !t)
  %b0, %bt0 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!d, !t)
  %c0, %ct0 = pulse.get_drive_line %q2 : (!pulse.qudit) -> (!d, !t)
  %r1, %rt1, %m = pulse.readout %r0, %ro, %rt0, discriminated : !r, !w, !t -> !r, !t, !m
  %bit = pulse.is_set %m : !m -> i1
  %lb = arith.constant 0 : index
  %ub = arith.constant 6 : index
  %step = arith.constant 1 : index
  %a4, %at4, %b4, %bt4, %c4 = scf.if %bit -> (!d, !t, !d, !t, !d) {
    %a3, %at3, %b3, %bt3, %c3 = scf.for %i = %lb to %ub step %step iter_args(%la = %a0, %ta = %at0, %lb1 = %b0, %tb = %bt0, %lc = %c0) -> (!d, !t, !d, !t, !d) {
      %a1, %at1 = pulse.drive %la, %x40, %ta : !d, !w, !t -> !d, !t
      %b1, %bt1 = pulse.drive %lb1, %x8, %tb : !d, !w, !t -> !d, !t
      %a2, %c1 = pulse.sync %a1, %lc : !d, !d -> !d, !d
      scf.yield %a2, %at1, %b1, %bt1, %c1 : !d, !t, !d, !t, !d
    }
    scf.yield %a3, %at3, %b3, %bt3, %c3 : !d, !t, !d, !t, !d
  } else {
    scf.yield %a0, %at0, %b0, %bt0, %c0 : !d, !t, !d, !t, !d
  }
  return
}

}
