// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two controllers, each with its own instance of a link and its own lines,
// repeat a loop with periods of their own (119 and 135 cycles): the loop
// stays one loop, as two lines that repeat apart do, instead of being
// written out one iteration per scheduling round.
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-asap --pulse-classical-check --pulse-verify %s > /dev/null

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

// CHECK-LABEL: func.func @each_controller_its_own_period
// CHECK: scf.for
// CHECK: classical.submit {{.*}}period_cycles = array<i64: 119>, start_cycles = 10 : i64}> {{.*}}classical.instance = 0 : i64
// CHECK: pulse.drive {{.*}}period_cycles = array<i64: 119>, start_cycles = 111 : i64}>
// CHECK: classical.submit {{.*}}period_cycles = array<i64: 135>, start_cycles = 10 : i64}> {{.*}}classical.instance = 1 : i64
// CHECK: pulse.drive {{.*}}period_cycles = array<i64: 135>, start_cycles = 111 : i64}>
// CHECK-NOT: classical.submit
// CHECK: return
func.func @each_controller_its_own_period() {
  %c10 = arith.constant 10 : i64
  %c8 = arith.constant 8 : i64
  %c24 = arith.constant 24 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %lb = arith.constant 0 : index
  %ub = arith.constant 1000 : index
  %step = arith.constant 1 : index
  %ro = pulse.square %c10, %a, %z : i64, f64, f64 -> !pulse.waveform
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
    %l1, %f0 = classical.submit %l, @decode(%m0) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %x0 = classical.wait %f0, @decode : f64
    %w0 = pulse.square %c8, %x0, %z : i64, f64, f64 -> !pulse.waveform
    %da1, %dta1 = pulse.drive %da, %w0, %dta : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %l2, %f1 = classical.submit %l1, @decode(%m1) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %x1 = classical.wait %f1, @decode : f64
    %w1 = pulse.square %c24, %x1, %z : i64, f64, f64 -> !pulse.waveform
    %db1, %dtb1 = pulse.drive %db, %w1, %dtb : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %sa, %sd = pulse.sync %ra1, %da1 : !pulse.readout_line, !pulse.drive_line -> !pulse.readout_line, !pulse.drive_line
    %sb, %se = pulse.sync %rb1, %db1 : !pulse.readout_line, !pulse.drive_line -> !pulse.readout_line, !pulse.drive_line
    scf.yield %sa, %rta1, %sd, %dta1, %sb, %rtb1, %se, %dtb1, %l2 : !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.drive_line, !pulse.tone, !classical.link
  }
  return
}

}
