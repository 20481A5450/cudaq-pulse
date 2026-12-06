// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics

// What a move's verifier refuses, one case per diagnostic.

module attributes {pulse.moves} {
  func.func @sites_per_qudit() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{'pulse.move' op a move gives one from_sites and one to_sites entry per qudit: 1 qudits, 2 and 1 sites}}
    %m = pulse.move %mover, %d, %q0 {from_sites = array<i64: 0, 1>, to_sites = array<i64: 16>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

module attributes {pulse.moves} {
  func.func @one_site_for_two() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %q1 = pulse.qudit_alloc {qudit = 1 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{'pulse.move' op two qudits are carried to site 16}}
    %m = pulse.move %mover, %d, %q0, %q1 {from_sites = array<i64: 0, 1>, to_sites = array<i64: 16, 16>} : (!pulse.move_line, !pulse.duration, !pulse.qudit, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

module attributes {pulse.moves} {
  func.func @carried_twice() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{'pulse.move' op qudit 0 is carried twice}}
    %m = pulse.move %mover, %d, %q0, %q0 {from_sites = array<i64: 0, 0>, to_sites = array<i64: 16, 17>} : (!pulse.move_line, !pulse.duration, !pulse.qudit, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

module attributes {pulse.moves} {
  func.func @no_qudit() {
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{'pulse.move' op a move carries at least one qudit}}
    %m = pulse.move %mover, %d {from_sites = array<i64>, to_sites = array<i64>} : (!pulse.move_line, !pulse.duration) -> !pulse.move_line
    return
  }
}

// -----

module attributes {pulse.moves} {
  func.func @a_site_below_any() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{'pulse.move' op a from-site is a site's index, or -1 where it depends on the path; got -2}}
    %m = pulse.move %mover, %d, %q0 {from_sites = array<i64: -2>, to_sites = array<i64: 16>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

module attributes {pulse.moves} {
  func.func @a_destination_that_is_no_site() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{'pulse.move' op a to-site is a site's index; got -1}}
    %m = pulse.move %mover, %d, %q0 {from_sites = array<i64: 0>, to_sites = array<i64: -1>} : (!pulse.move_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

module attributes {pulse.moves} {
  func.func @a_move_on_a_drive_line() {
    %q0 = pulse.qudit_alloc {qudit = 0 : i64} : !pulse.qudit
    %d0, %t0 = pulse.get_drive_line %q0 : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %c = arith.constant 10 : i64
    %d = pulse.duration_from_int %c : (i64) -> !pulse.duration
    // expected-error @+1 {{operand #0 must be}}
    %m = pulse.move %d0, %d, %q0 {from_sites = array<i64: 0>, to_sites = array<i64: 16>} : (!pulse.drive_line, !pulse.duration, !pulse.qudit) -> !pulse.move_line
    return
  }
}

// -----

// A move line in a module that does not say it takes one.
func.func @unsaid() {
  // expected-error @+1 {{'pulse.get_move_line' op is in a module that does not say it takes a move line; give the module the unit attribute pulse.moves}}
  %mover = pulse.get_move_line {line = 0 : i64} : !pulse.move_line
  return
}
