// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A static zz term between named levels is the product of two projectors,
// |2><2| of qudit 0 (3 levels) and |1><1| of qudit 1 (2 levels), times the
// constant 2 pi rate (1 MHz: 6.283185307179586E-3 rad/ns). On two-level
// qudits, levels [1, 1] lowers to the same operator as the term without
// levels: the projector |1><1| is the number operator.
// RUN: cudaq-pulse-opt --split-input-file --pulse-to-qop %s | FileCheck %s
// RUN: cudaq-pulse-opt --split-input-file --pulse-to-qop --qop-to-cudm=operators=dense %s | FileCheck %s --check-prefix=CUDM

// CHECK-LABEL: module
// CHECK: %[[P0:.*]] = arith.constant dense<{{\[\[\[}}0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], {{\[\[}}0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], {{\[\[}}0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00]]]> : tensor<3x3x2xf64>
// CHECK: qop.matrix_leaf(%[[P0]]) {dimensions = array<i64: 3>, targets = array<i64: 0>}
// CHECK: %[[P1:.*]] = arith.constant dense<{{\[\[\[}}0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], {{\[\[}}0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00]]]> : tensor<2x2x2xf64>
// CHECK: qop.matrix_leaf(%[[P1]]) {dimensions = array<i64: 2>, targets = array<i64: 1>}
// CHECK: qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.0062831853071795866 : f64}
// CHECK-NOT: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 3>, targets = array<i64: 1>}
// CUDM-LABEL: module
// CUDM: cudm.append_elementary_product {{.*}} coeff_real = 0.0062831853071795866 : f64, duality = array<i32: 0, 0>, modes_acted_on = array<i32: 0, 1>
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09], level_counts = [3, 2], static_terms = [#pulse.static_term<zz, qudits = [0, 1], levels = [2, 1], rate_hz = 1.000000e+06>]>} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.get_drive_line %q1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c40 = arith.constant 40 : i64
    %zero = arith.constant 0.0 : f64
    %x = pulse.square %c40, %zero, %zero : i64, f64, f64 -> !pulse.waveform
    %d2, %t2 = pulse.drive %d0, %x, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d3, %t3 = pulse.drive %d1, %x, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}

// -----

// CHECK-LABEL: module
// CHECK: %[[N0:.*]] = arith.constant dense<{{\[\[\[}}0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], {{\[\[}}0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00]]]> : tensor<2x2x2xf64>
// CHECK: qop.matrix_leaf(%[[N0]]) {dimensions = array<i64: 2>, targets = array<i64: 0>}
// CHECK: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 2>, targets = array<i64: 1>}
// CHECK: qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.0062831853071795866 : f64}
// CHECK: %[[L0:.*]] = arith.constant dense<{{\[\[\[}}0.000000e+00, 0.000000e+00], [0.000000e+00, 0.000000e+00]], {{\[\[}}0.000000e+00, 0.000000e+00], [1.000000e+00, 0.000000e+00]]]> : tensor<2x2x2xf64>
// CHECK: qop.matrix_leaf(%[[L0]]) {dimensions = array<i64: 2>, targets = array<i64: 0>}
// CHECK: qop.matrix_leaf({{.*}}) {dimensions = array<i64: 2>, targets = array<i64: 1>}
// CHECK: qop.const_scalar {imag = 0.000000e+00 : f64, real = 0.0062831853071795866 : f64}
module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000>, pulse.quantum_system = #pulse.quantum_system<qudit_frequency_hz = [5.000000e+09, 5.100000e+09], level_counts = [2, 2], static_terms = [#pulse.static_term<zz, qudits = [0, 1], rate_hz = 1.000000e+06>, #pulse.static_term<zz, qudits = [0, 1], levels = [1, 1], rate_hz = 1.000000e+06>]>} {
  func.func @main() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 {frequency_hz = 5.000000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %d1, %t1 = pulse.get_drive_line %q1 {frequency_hz = 5.100000e+09 : f64} : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c40 = arith.constant 40 : i64
    %zero = arith.constant 0.0 : f64
    %x = pulse.square %c40, %zero, %zero : i64, f64, f64 -> !pulse.waveform
    %d2, %t2 = pulse.drive %d0, %x, %t0 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    %d3, %t3 = pulse.drive %d1, %x, %t1 <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !pulse.drive_line, !pulse.waveform, !pulse.tone -> !pulse.drive_line, !pulse.tone
    return
  }
}
