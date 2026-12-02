// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A measurement a loop carries is, in the first round, the one read before
// the loop, and in each later round the one the round before read. Read on
// two readout lines that nothing else ties, the two stay on their own
// timelines: the round that reads the first runs ahead of the loop, and the
// call in the loop is on the timeline of the line the loop reads.
// RUN: cudaq-pulse-opt --pulse-schedule-asap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-rcp %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-classical-check --pulse-verify %s > /dev/null

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>} {

classical.callable @tau {dispatch_key = 1 : i64, device = 0 : i64,
    args = [], results = ["i64"], latency_min_ns = 0.0,
    latency_nominal_ns = 50.0, latency_max_ns = 100.0, mode = "bounded",
    submit = "eager", dispatch_key_override}

classical.callable @see {dispatch_key = 2 : i64, device = 1 : i64,
    args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
    latency_nominal_ns = 40.0, latency_max_ns = 40.0, mode = "bounded",
    submit = "eager", dispatch_key_override}

// The variable wait holds back line d alone. The measurement starts on s
// and is read on r in every round: the call of the first round is on the
// timeline of s, ahead of the loop, and the loop's on that of r.
// CHECK-LABEL: func.func @carried_read
// CHECK: pulse.get_drive_line {{.*}}classical.timeline = 0 : i64
// CHECK: pulse.get_readout_line {{.*}}classical.timeline = 1 : i64
// CHECK: pulse.get_readout_line {{.*}}classical.timeline = 2 : i64
// CHECK: classical.submit {{.*}}@see({{.*}}classical.timeline = 2 : i64
// CHECK: scf.for
// CHECK: classical.submit {{.*}}@see({{.*}}classical.timeline = 1 : i64
// CHECK: return
func.func @carried_read() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %p = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %r0, %v0 = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %s0, %w0 = pulse.get_readout_line %p : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %c40 = arith.constant 40 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %x = pulse.square %c40, %a, %z : i64, f64, f64 -> !pulse.waveform
  %s1, %w1, %m0 = pulse.readout %s0, %x, %w0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %l = classical.get_link {device = 0 : i64} : !classical.link
  %l1, %h = classical.submit %l, @tau() : () -> (!classical.link, !classical.future)
  %n = classical.wait %h, @tau : i64
  %dur = pulse.duration_from_int %n : (i64) -> !pulse.duration
  %d1 = pulse.wait %d0, %dur {classical.variable, pulse.variable_wait, pulse.min_cycles = 16 : i64, pulse.max_cycles = 1000 : i64} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %k0 = classical.get_link {device = 1 : i64} : !classical.link
  %lb = arith.constant 0 : index
  %ub = arith.constant 1000 : index
  %step = arith.constant 1 : index
  %r2, %v2, %m, %k = scf.for %i = %lb to %ub step %step iter_args(%r = %r0, %v = %v0, %mi = %m0, %ki = %k0) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement, !classical.link) {
    %k1, %g = classical.submit %ki, @see(%mi) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %bit = classical.wait %g, @see : i1
    %r1, %v1, %m1 = pulse.readout %r, %x, %v, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
    scf.yield %r1, %v1, %m1, %k1 : !pulse.readout_line, !pulse.tone, !pulse.measurement, !classical.link
  }
  return
}

// Two measurements that the rounds exchange: the call reads the one from s
// in one round and the one from r in the next, which no round executed
// ahead of the loop separates. The two readout lines stay on one timeline
// and the loop as it is.
// CHECK-LABEL: func.func @carried_ring
// CHECK: pulse.get_drive_line {{.*}}classical.timeline = 0 : i64
// CHECK: pulse.get_readout_line {{.*}}classical.timeline = 1 : i64
// CHECK: pulse.get_readout_line {{.*}}classical.timeline = 1 : i64
// CHECK-NOT: classical.submit {{.*}}@see(
// CHECK: scf.for {{.*}} to %c1000 step %c1 iter_args
// CHECK: classical.submit {{.*}}@see({{.*}}classical.timeline = 1 : i64
// CHECK-NOT: classical.submit {{.*}}@see(
// CHECK: return
func.func @carried_ring() {
  %q = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %p = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %d0, %t0 = pulse.get_drive_line %q : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %r0, %v0 = pulse.get_readout_line %q : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %s0, %w0 = pulse.get_readout_line %p : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %c40 = arith.constant 40 : i64
  %a = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %x = pulse.square %c40, %a, %z : i64, f64, f64 -> !pulse.waveform
  %s1, %w1, %m0 = pulse.readout %s0, %x, %w0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %r1, %v1, %n0 = pulse.readout %r0, %x, %v0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %l = classical.get_link {device = 0 : i64} : !classical.link
  %l1, %h = classical.submit %l, @tau() : () -> (!classical.link, !classical.future)
  %n = classical.wait %h, @tau : i64
  %dur = pulse.duration_from_int %n : (i64) -> !pulse.duration
  %d1 = pulse.wait %d0, %dur {classical.variable, pulse.variable_wait, pulse.min_cycles = 16 : i64, pulse.max_cycles = 1000 : i64} : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
  %k0 = classical.get_link {device = 1 : i64} : !classical.link
  %lb = arith.constant 0 : index
  %ub = arith.constant 1000 : index
  %step = arith.constant 1 : index
  %m, %o, %k = scf.for %i = %lb to %ub step %step iter_args(%mi = %m0, %ni = %n0, %ki = %k0) -> (!pulse.measurement, !pulse.measurement, !classical.link) {
    %k1, %g = classical.submit %ki, @see(%mi) : (!pulse.measurement) -> (!classical.link, !classical.future)
    %bit = classical.wait %g, @see : i1
    scf.yield %ni, %mi, %k1 : !pulse.measurement, !pulse.measurement, !classical.link
  }
  return
}

}
