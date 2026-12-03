// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics

// What the verifier of pulse.leave_if refuses: an op that is not directly in
// the body of an scf.for, values that are not the loop's carried values in
// number, order and type, a second one in its loop, a flag that is not an
// i1, and a placement that takes time.

!d = !pulse.drive_line
!t = !pulse.tone

func.func @in_a_function_body(%flag: i1, %d0: !d) -> !d {
  // expected-error @+1 {{'pulse.leave_if' op leaves the scf.for it stands directly in the body of, and it is not directly in one}}
  %d1 = pulse.leave_if %flag, %d0 : !d
  return %d1 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @in_a_branch_of_the_loop(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    %d2 = scf.if %flag -> (!d) {
      // expected-error @+1 {{'pulse.leave_if' op leaves the scf.for it stands directly in the body of, and it is not directly in one}}
      %d1 = pulse.leave_if %flag, %d : !d
      scf.yield %d1 : !d
    } else {
      scf.yield %d : !d
    }
    scf.yield %d2 : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @too_few_values(%flag: i1, %d0: !d, %t0: !t) -> (!d, !t) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9, %t9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0, %t = %t0) -> (!d, !t) {
    // expected-error @+1 {{'pulse.leave_if' op takes 1 value(s), and its loop carries 2; it takes one for each value the loop carries, in their order}}
    %d1 = pulse.leave_if %flag, %d : !d
    scf.yield %d1, %t : !d, !t
  }
  return %d9, %t9 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @no_values(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{'pulse.leave_if' op takes 0 value(s), and its loop carries 1; it takes one for each value the loop carries, in their order}}
    pulse.leave_if %flag
    scf.yield %d : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @out_of_order(%flag: i1, %d0: !d, %t0: !t) -> (!d, !t) {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9, %t9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0, %t = %t0) -> (!d, !t) {
    // expected-error @+1 {{'pulse.leave_if' op value 0 is a '!pulse.tone', and its loop carries a '!pulse.drive_line' there}}
    %t1, %d1 = pulse.leave_if %flag, %t, %d : !t, !d
    scf.yield %d1, %t1 : !d, !t
  }
  return %d9, %t9 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @result_of_another_type(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{'pulse.leave_if' op value 0 is a '!pulse.drive_line', but its result is a '!pulse.tone'}}
    %t1 = "pulse.leave_if"(%flag, %d) : (i1, !d) -> !t
    scf.yield %d : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @fewer_results(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{'pulse.leave_if' op takes 1 value(s) and gives 0; it gives back each value it takes}}
    "pulse.leave_if"(%flag, %d) : (i1, !d) -> ()
    scf.yield %d : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @two_in_one_loop(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    %d1 = pulse.leave_if %flag, %d : !d
    // expected-error @+1 {{'pulse.leave_if' op is the second of its loop; a loop is left at one place}}
    %d2 = pulse.leave_if %flag, %d1 : !d
    scf.yield %d2 : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @flag_is_a_number(%flag: i64, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{'pulse.leave_if' op operand #0 must be 1-bit signless integer, but got 'i64'}}
    %d1 = "pulse.leave_if"(%flag, %d) : (i64, !d) -> !d
    scf.yield %d1 : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @takes_time(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{'pulse.leave_if' op lasts 8 cycles; leaving a loop takes no time}}
    %d1 = pulse.leave_if %flag, %d <{duration_cycles = 8 : i64, start_cycles = 0 : i64}> : !d
    scf.yield %d1 : !d
  }
  return %d9 : !d
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func @start_without_a_length(%flag: i1, %d0: !d) -> !d {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c4 = arith.constant 4 : index
  %d9 = scf.for %i = %c0 to %c4 step %c1 iter_args(%d = %d0) -> (!d) {
    // expected-error @+1 {{'pulse.leave_if' op is placed with start_cycles and duration_cycles together, or with neither}}
    %d1 = pulse.leave_if %flag, %d <{start_cycles = 0 : i64}> : !d
    scf.yield %d1 : !d
  }
  return %d9 : !d
}
