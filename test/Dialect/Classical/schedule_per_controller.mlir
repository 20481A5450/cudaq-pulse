// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A link with one instance per controller gives each controller its own
// slots: two calls on two controllers over a link of one slot go out at once.
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-classical-check --pulse-verify %s > /dev/null
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-classical-check --pulse-verify %s > /dev/null

module attributes {pulse.qudit_count = 2 : i64,
    pulse.control_system = #pulse.control_system<clock_period_fs = 1000000,
      lines = [#pulse.line<drive, qudits = [0]>, #pulse.line<drive, qudits = [1], controller = 1>,
               #pulse.line<readout, qudits = [0]>, #pulse.line<readout, qudits = [1], controller = 1>],
      controllers = [
        #pulse.controller<clock_ratio = 2, start_uncertainty_cycles = 1>,
        #pulse.controller<clock_ratio = 2, start_uncertainty_cycles = 1>]>,
    classical.links = {"0" = {fixed_ns = 0.0 : f64, bytes_per_ns = 0.0 : f64,
      feedback_ns = 0.0 : f64, slots = 1 : i64, slot_bytes = 1024 : i64,
      per_controller, name = "decoder"}}} {

classical.callable @decode {dispatch_key = 1, device = 0 : i64,
    args = ["bits:1"], results = ["f64"], latency_min_ns = 0.0,
    latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
    submit = "eager", dispatch_key_override}

// CHECK-LABEL: func.func @each_controller_its_own_slot
// CHECK: classical.submit {{.*}}start_cycles = 10 : i64}> {{.*}}classical.instance = 0 : i64
// CHECK: classical.wait {{.*}}classical.instance = 0 : i64
// CHECK: classical.submit {{.*}}start_cycles = 10 : i64}> {{.*}}classical.instance = 1 : i64
// CHECK: classical.wait {{.*}}classical.instance = 1 : i64
func.func @each_controller_its_own_slot() {
  %c10 = arith.constant 10 : i64
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %ro = pulse.square %c10, %a, %z : i64, f64, f64 -> !pulse.waveform
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %r0a, %rt0a, %m0 = pulse.readout %r0, %ro, %rt0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %r1a, %rt1a, %m1 = pulse.readout %r1, %ro, %rt1, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %link = classical.get_link {device = 0 : i64} : !classical.link
  %link1, %f0 = classical.submit %link, @decode(%m0) : (!pulse.measurement) -> (!classical.link, !classical.future)
  %x0 = classical.wait %f0, @decode : f64
  %w0 = pulse.square %c8, %x0, %z : i64, f64, f64 -> !pulse.waveform
  %d0a, %dt0a = pulse.drive %d0, %w0, %dt0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %link2, %f1 = classical.submit %link1, @decode(%m1) : (!pulse.measurement) -> (!classical.link, !classical.future)
  %x1 = classical.wait %f1, @decode : f64
  %w1 = pulse.square %c8, %x1, %z : i64, f64, f64 -> !pulse.waveform
  %d1a, %dt1a = pulse.drive %d1, %w1, %dt1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

classical.callable @flag {dispatch_key = 2, device = 0 : i64,
    args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
    latency_nominal_ns = 100.0, latency_max_ns = 100.0, mode = "bounded",
    submit = "eager", dispatch_key_override}

// A branch on an answer in a loop: the line the branch leaves on goes round
// the loop, and each call still runs on the instance of its controller, as
// in the loop written out.
// CHECK-LABEL: func.func @branched_on_in_a_loop
// CHECK: scf.for
// CHECK: classical.submit {{.*}}start_cycles = 10 : i64}> {{.*}}classical.instance = 0 : i64
// CHECK: classical.wait {{.*}}classical.instance = 0 : i64
// CHECK: classical.submit {{.*}}start_cycles = 10 : i64}> {{.*}}classical.instance = 1 : i64
// CHECK: classical.wait {{.*}}classical.instance = 1 : i64
func.func @branched_on_in_a_loop() {
  %c10 = arith.constant 10 : i64
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %lb = arith.constant 0 : index
  %ub = arith.constant 3 : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c10, %a, %z : i64, f64, f64 -> !pulse.waveform
  %w = pulse.square %c8, %a, %z : i64, f64, f64 -> !pulse.waveform
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %link = classical.get_link {device = 0 : i64} : !classical.link
  %r0n, %rt0n, %d0n, %dt0n, %r1n, %rt1n, %d1n, %dt1n, %ln = scf.for %i = %lb to %ub step %step iter_args(%ra = %r0, %rta = %rt0, %da = %d0, %dta = %dt0, %rb = %r1, %rtb = %rt1, %db = %d1, %dtb = %dt1, %l = %link) -> (!pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link) {
    %ra1, %rta1, %m0 = pulse.readout %ra, %ro, %rta, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %rb1, %rtb1, %m1 = pulse.readout %rb, %ro, %rtb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l1, %f0 = classical.submit %l, @flag(%m0) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %b0 = classical.wait %f0, @flag : i1
    %da1, %dta1 = scf.if %b0 -> (!pulse.drive_line, !pulse.tone) {
      %x, %xt = pulse.drive %da, %w, %dta : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %x, %xt : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %da, %dta : !pulse.drive_line, !pulse.tone
    }
    %l2, %f1 = classical.submit %l1, @flag(%m1) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %b1 = classical.wait %f1, @flag : i1
    %db1, %dtb1 = scf.if %b1 -> (!pulse.drive_line, !pulse.tone) {
      %y, %yt = pulse.drive %db, %w, %dtb : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %y, %yt : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %db, %dtb : !pulse.drive_line, !pulse.tone
    }
    scf.yield %ra1, %rta1, %da1, %dta1, %rb1, %rtb1, %db1, %dtb1, %l2 : !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link
  }
  return
}

// The two controllers' drive lines synced at the end of each round: a line
// that waited for an answer due at a known cycle starts at a known cycle,
// so the sync hands the other controller nothing of the call, and each call
// keeps the instance of the controller its answer decides a pulse on.
// CHECK-LABEL: func.func @synced_at_the_end_of_each_round
// CHECK: scf.for
// CHECK: classical.submit {{.*}}start_cycles = 10 : i64}> {{.*}}classical.instance = 0 : i64
// CHECK: classical.wait {{.*}}classical.instance = 0 : i64
// CHECK: classical.submit {{.*}}start_cycles = 10 : i64}> {{.*}}classical.instance = 1 : i64
// CHECK: classical.wait {{.*}}classical.instance = 1 : i64
func.func @synced_at_the_end_of_each_round() {
  %c10 = arith.constant 10 : i64
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %lb = arith.constant 0 : index
  %ub = arith.constant 3 : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c10, %a, %z : i64, f64, f64 -> !pulse.waveform
  %w = pulse.square %c8, %a, %z : i64, f64, f64 -> !pulse.waveform
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %r1, %rt1 = pulse.get_readout_line %q1 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %link = classical.get_link {device = 0 : i64} : !classical.link
  %r0n, %rt0n, %d0n, %dt0n, %r1n, %rt1n, %d1n, %dt1n, %ln = scf.for %i = %lb to %ub step %step iter_args(%ra = %r0, %rta = %rt0, %da = %d0, %dta = %dt0, %rb = %r1, %rtb = %rt1, %db = %d1, %dtb = %dt1, %l = %link) -> (!pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link) {
    %ra1, %rta1, %m0 = pulse.readout %ra, %ro, %rta, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %rb1, %rtb1, %m1 = pulse.readout %rb, %ro, %rtb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l1, %f0 = classical.submit %l, @flag(%m0) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %b0 = classical.wait %f0, @flag : i1
    %da1, %dta1 = scf.if %b0 -> (!pulse.drive_line, !pulse.tone) {
      %x, %xt = pulse.drive %da, %w, %dta : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %x, %xt : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %da, %dta : !pulse.drive_line, !pulse.tone
    }
    %l2, %f1 = classical.submit %l1, @flag(%m1) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %b1 = classical.wait %f1, @flag : i1
    %db1, %dtb1 = scf.if %b1 -> (!pulse.drive_line, !pulse.tone) {
      %y, %yt = pulse.drive %db, %w, %dtb : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %y, %yt : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %db, %dtb : !pulse.drive_line, !pulse.tone
    }
    %da2, %db2 = pulse.sync %da1, %db1 : !pulse.drive_line, !pulse.drive_line -> !pulse.drive_line, !pulse.drive_line
    scf.yield %ra1, %rta1, %da2, %dta1, %rb1, %rtb1, %db2, %dtb1, %l2 : !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link
  }
  return
}

// An answer of controller 0 shifts a tone that controller 1's line plays at
// in the round after: in a loop of one round no round follows, so the call
// runs on controller 0, as in the loop written out.
// CHECK-LABEL: func.func @shifted_for_a_round_the_loop_does_not_have
// CHECK: scf.for
// CHECK: classical.submit {{.*}}classical.instance = 0 : i64
// CHECK: classical.wait {{.*}}classical.instance = 0 : i64
func.func @shifted_for_a_round_the_loop_does_not_have() {
  %c10 = arith.constant 10 : i64
  %c8 = arith.constant 8 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %lb = arith.constant 0 : index
  %ub = arith.constant 1 : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c10, %a, %z : i64, f64, f64 -> !pulse.waveform
  %w = pulse.square %c8, %a, %z : i64, f64, f64 -> !pulse.waveform
  %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %r0, %rt0 = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %d0, %dt0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d1, %dt1 = pulse.get_drive_line %q1 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %link = classical.get_link {device = 0 : i64} : !classical.link
  %r0n, %rt0n, %dt0n, %d1n, %ln = scf.for %i = %lb to %ub step %step iter_args(%ra = %r0, %rta = %rt0, %dta = %dt0, %db = %d1, %l = %link) -> (!pulse.readout_line, !pulse.tone, !pulse.tone, !pulse.drive_line, !classical.link) {
    %db1, %dtx = pulse.drive %db, %w, %dta : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %ra1, %rta1, %m0 = pulse.readout %ra, %ro, %rta, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    %l1, %f0 = classical.submit %l, @decode(%m0) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %x0 = classical.wait %f0, @decode : f64
    %dta1 = pulse.shift_phase %dtx, %x0 : !pulse.tone, f64 -> !pulse.tone
    scf.yield %ra1, %rta1, %dta1, %db1, %l1 : !pulse.readout_line, !pulse.tone, !pulse.tone, !pulse.drive_line, !classical.link
  }
  return
}

}
