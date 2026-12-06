// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-asap --pulse-verify | FileCheck %s
// RUN: cudaq-pulse-opt %s --split-input-file --pulse-schedule-alap --pulse-verify | FileCheck %s

// The schedule passes state which input of a call's wrapper reads each
// measurement the call returns (pulse.call_readers) and read it back only on
// such a wrapper, with each index in range. On a block written by hand, or
// where it does not fit the block, it is not taken: the branch waits for the
// outcome as for any block's (controller 1's 60 cycles and 40 more), and
// nothing reads past the block's results or inputs. Every case is the same:
// the drive at 100 + 60 + 40 = 200.

// A reader in range on a block written by hand.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_readers = array<i64: -1, -1, 0>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// Too few entries.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_readers = array<i64: 0>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// An input out of range.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_readers = array<i64: -1, -1, 7>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// Too few entries on a block that says it wraps a call.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_proxy, pulse.call_readers = array<i64: 0>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// An input out of range on a block that says it wraps a call.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_proxy, pulse.call_readers = array<i64: -1, -1, 7>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// A negative input on a block that says it wraps a call.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_proxy, pulse.call_readers = array<i64: -1, -1, -5>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}

// -----

// An input that is a tone, on a block that says it wraps a call.
// CHECK-LABEL: func.func @kernel(
// CHECK: pulse.drive {{.*}}start_cycles = 200 : i64
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 0>, #pulse.line<readout, qudits = [0], controller = 0>, #pulse.line<drive, qudits = [1], controller = 1>, #pulse.line<readout, qudits = [1], controller = 1>], controllers = [#pulse.controller<feedback_latency_cycles = 3>, #pulse.controller<feedback_latency_cycles = 60, peer_latency_cycles = 40>]>} {
  func.func @kernel() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %r, %rt = pulse.get_readout_line %q0 : (!pulse.qudit) -> (!pulse.readout_line, !pulse.tone)
    %d, %dt = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %n = arith.constant 100 : i64
    %a = arith.constant 0.05 : f64
    %z = arith.constant 0.0 : f64
    %w = pulse.square %n, %a, %z : i64, f64, f64 -> !pulse.waveform
    %r1, %t1, %m = pulse.schedule_block asap (%r, %rt) {pulse.call_proxy, pulse.call_readers = array<i64: -1, -1, 1>} : (!pulse.readout_line, !pulse.tone) -> (!pulse.readout_line, !pulse.tone, !pulse.measurement) {
    ^bb0(%rb: !pulse.readout_line, %tb: !pulse.tone):
      %r2, %t2, %m2 = pulse.readout %rb, %w, %tb, iq : !pulse.readout_line, !pulse.waveform, !pulse.tone -> !pulse.readout_line, !pulse.tone, !pulse.measurement
      pulse.yield %r2, %t2, %m2 : !pulse.readout_line, !pulse.tone, !pulse.measurement
    }
    %bit = pulse.is_set %m : !pulse.measurement -> i1
    %o:2 = scf.if %bit -> (!pulse.drive_line, !pulse.tone) {
      %d2, %dt2 = pulse.drive %d, %w, %dt : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
      scf.yield %d2, %dt2 : !pulse.drive_line, !pulse.tone
    } else {
      scf.yield %d, %dt : !pulse.drive_line, !pulse.tone
    }
    return
  }
}
