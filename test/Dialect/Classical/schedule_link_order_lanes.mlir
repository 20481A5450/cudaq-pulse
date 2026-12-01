// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// An eager request keeps its forward time under ALAP, and the lazy request
// after it on the link is placed from the drive its answer feeds. On two
// drive lanes, lanes handed out from the end place that drive, and the lazy
// request with it, earlier than the forward pass did: before the eager
// request, at 13, has ended. The pass sees it and the forward schedule
// stands, with the link's requests in program order.
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=alap max-drives=2' --pulse-classical-check --pulse-verify %s | FileCheck %s
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=max-drives=2' --pulse-classical-check --pulse-verify %s | FileCheck %s
// RUN: cudaq-pulse-opt --pulse-schedule-alap --pulse-classical-check --pulse-verify %s | FileCheck %s --check-prefix=TIGHT
// RUN: cudaq-pulse-opt '--pulse-schedule-rcp=alap' --pulse-classical-check --pulse-verify %s | FileCheck %s --check-prefix=TIGHT

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 500000>} {

classical.callable @flag {dispatch_key = 3186272471 : i64, device = 0 : i64,
    args = ["bits:1"], results = ["bits:1"], latency_min_ns = 0.0,
    latency_nominal_ns = 80.0, latency_max_ns = 80.0, mode = "bounded",
    submit = "eager"}

classical.callable @amplitude {dispatch_key = 376728226 : i64, device = 0 : i64,
    args = ["bits:1"], results = ["f64"], latency_min_ns = 0.0,
    latency_nominal_ns = 80.0, latency_max_ns = 80.0, mode = "bounded",
    submit = "lazy"}

// CHECK-LABEL: func.func @an_eager_then_a_lazy_request
// CHECK: classical.submit {{.*}}@flag{{.*}}start_cycles = 13 : i64}
// CHECK: classical.submit {{.*}}@amplitude{{.*}}start_cycles = 14 : i64}
// CHECK: classical.wait {{.*}}@amplitude{{.*}}start_cycles = 175 : i64}
// CHECK: pulse.drive {{.*}}duration_cycles = 157 : i64, start_cycles = 175 : i64}
func.func @an_eager_then_a_lazy_request() {
  %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %qc = pulse.qudit_alloc {qudit = 2 : i64} : !pulse.qudit
  %a0, %ta0 = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %b0, %tb0 = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %c0, %tc0 = pulse.get_drive_line %qc : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %s0, %ts0 = pulse.get_readout_line %qb : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %c13 = arith.constant 13 : i64
  %c20 = arith.constant 20 : i64
  %c131 = arith.constant 131 : i64
  %c157 = arith.constant 157 : i64
  %c163 = arith.constant 163 : i64
  %amp = arith.constant 0.1 : f64
  %low = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %ro = pulse.square %c13, %low, %z : i64, f64, f64 -> !pulse.waveform
  %w13 = pulse.square %c13, %amp, %z : i64, f64, f64 -> !pulse.waveform
  %w20 = pulse.square %c20, %amp, %z : i64, f64, f64 -> !pulse.waveform
  %w163 = pulse.square %c163, %amp, %z : i64, f64, f64 -> !pulse.waveform
  %l0 = classical.get_link {device = 0 : i64} : !classical.link
  %s1, %ts1, %m = pulse.readout %s0, %ro, %ts0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %l1, %f0 = classical.submit %l0, @flag(%m) : (!pulse.measurement) -> (!classical.link, !classical.future)
  %n = classical.wait %f0, @flag : i1
  %l2, %f1 = classical.submit %l1, @amplitude(%m) : (!pulse.measurement) -> (!classical.link, !classical.future)
  %v = classical.wait %f1, @amplitude : f64
  %w157 = pulse.square %c157, %v, %z : i64, f64, f64 -> !pulse.waveform
  %w131 = pulse.square %c131, %v, %z : i64, f64, f64 -> !pulse.waveform
  %a1, %ta1 = pulse.drive %a0, %w157, %ta0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %a2, %ta2 = pulse.drive %a1, %w20, %ta1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %b1, %tb1 = pulse.drive %b0, %w163, %tb0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %c1, %tc1 = pulse.drive %c0, %w13, %tc0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %c2, %tc2 = pulse.drive %c1, %w131, %tc1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %a3, %ta3 = pulse.drive %a2, %w20, %ta2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %b2, %tb2 = pulse.drive %b1, %w163, %tb1 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %c3, %tc3 = pulse.drive %c2, %w13, %tc2 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %c4, %tc4 = pulse.drive %c3, %w131, %tc3 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

// The drive at the lazy request's answer is the last thing played: placed
// from the end, the request starts at 14, the cycle the eager one ends. That
// is in order, so the schedule from the end stands and the other line's
// drive plays at the end (205 to 215), not at cycle 0.
// TIGHT-LABEL: func.func @a_lazy_request_right_after_an_eager_one
// TIGHT: classical.submit {{.*}}@flag{{.*}}start_cycles = 13 : i64}
// TIGHT: classical.submit {{.*}}@amplitude{{.*}}start_cycles = 14 : i64}
// TIGHT: pulse.drive {{.*}}duration_cycles = 40 : i64, start_cycles = 175 : i64}
// TIGHT: pulse.drive {{.*}}duration_cycles = 10 : i64, start_cycles = 205 : i64}
func.func @a_lazy_request_right_after_an_eager_one() {
  %qa = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
  %qb = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
  %a0, %ta0 = pulse.get_drive_line %qa : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %b0, %tb0 = pulse.get_drive_line %qb : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
  %s0, %ts0 = pulse.get_readout_line %qa : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
  %c13 = arith.constant 13 : i64
  %c40 = arith.constant 40 : i64
  %c10 = arith.constant 10 : i64
  %amp = arith.constant 0.1 : f64
  %low = arith.constant 0.05 : f64
  %z = arith.constant 0.0 : f64
  %ro = pulse.square %c13, %low, %z : i64, f64, f64 -> !pulse.waveform
  %w10 = pulse.square %c10, %amp, %z : i64, f64, f64 -> !pulse.waveform
  %l0 = classical.get_link {device = 0 : i64} : !classical.link
  %s1, %ts1, %m = pulse.readout %s0, %ro, %ts0, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
  %l1, %f0 = classical.submit %l0, @flag(%m) : (!pulse.measurement) -> (!classical.link, !classical.future)
  %n = classical.wait %f0, @flag : i1
  %l2, %f1 = classical.submit %l1, @amplitude(%m) : (!pulse.measurement) -> (!classical.link, !classical.future)
  %v = classical.wait %f1, @amplitude : f64
  %w40 = pulse.square %c40, %v, %z : i64, f64, f64 -> !pulse.waveform
  %a1, %ta1 = pulse.drive %a0, %w40, %ta0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  %b1, %tb1 = pulse.drive %b0, %w10, %tb0 : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
  return
}

}
