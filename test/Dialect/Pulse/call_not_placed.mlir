// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-schedule-asap
// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-schedule-alap
// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics --pulse-schedule-rcp
// RUN: cudaq-pulse-opt %s --split-input-file --verify-diagnostics "--pulse-schedule-rcp=alap"

// The calls the schedule passes do not place (the ones they place:
// schedule_calls_placed.mlir). Each is refused where it is called.

!d = !pulse.drive_line
!t = !pulse.tone

// A function a call runs states its schedule and its length: the passes
// leave a function that a call of the module runs as it is, scheduled or
// not.
func.func private @no_schedule(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64} {
  return %d, %t : !d, !t
}

func.func @calls_a_function_with_a_length_alone(%d0: !d, %t0: !t) -> (!d, !t) {
  // expected-error @+1 {{calls @no_schedule, which is not scheduled (pulse.schedule_state): a function a call runs is scheduled before the function that calls it}}
  %a:2 = pulse.call @no_schedule(%d0, %t0) : (!d, !t) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @no_length(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %d, %t : !d, !t
}

func.func @calls_a_function_without_a_schedule(%d0: !d, %t0: !t) -> (!d, !t) {
  // expected-error @+1 {{calls @no_length, which is scheduled but does not state its length (pulse.length_cycles): a function a call runs states where its last operation ends}}
  %a:2 = pulse.call @no_length(%d0, %t0) : (!d, !t) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %d, %t : !d, !t
}

func.func @states_its_start(%d0: !d, %t0: !t) -> (!d, !t) {
  // expected-error @+1 {{this pulse.call states its start already; the schedule passes place a call that states none (@x)}}
  %a:2 = pulse.call @x(%d0, %t0) <{duration_cycles = 0 : i64, start_cycles = 8 : i64}> : (!d, !t) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

// -----

!r = !pulse.readout_line
!t = !pulse.tone

func.func private @measure(%r: !r, %t: !t) -> (!r, !t, !pulse.measurement) attributes {pulse.length_cycles = 64 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %r1, %t1, %m = pulse.readout %r, %w, %t, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
  return %r1, %t1, %m : !r, !t, !pulse.measurement
}

func.func @definition_returns_a_value(%r0: !r, %t0: !t) -> (!r, !t) {
  // expected-error @+1 {{calls @measure, which returns a '!pulse.measurement'; the schedule passes place a call whose definition returns the lines and tones it takes, and nothing else}}
  %a:3 = pulse.call @measure(%r0, %t0) : (!r, !t) -> (!r, !t, !pulse.measurement)
  return %a#0, %a#1 : !r, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @after(%d: !d, %t: !t, %m: !pulse.measurement) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %d, %t : !d, !t
}

func.func @definition_takes_a_measurement(%d0: !d, %t0: !t, %m: !pulse.measurement) -> (!d, !t) {
  // expected-error @+1 {{calls @after, which takes a '!pulse.measurement'; the schedule passes place a call of lines, tones, f64 and i64}}
  %a:2 = pulse.call @after(%d0, %t0, %m) : (!d, !t, !pulse.measurement) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @thrice(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 24 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %c0 = arith.constant 0 : index
  %c1 = arith.constant 1 : index
  %c3 = arith.constant 3 : index
  %n = arith.constant 8 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %out:2 = scf.for %i = %c0 to %c3 step %c1 iter_args(%l = %d, %lt = %t) -> (!d, !t) {
    %l1, %lt1 = pulse.drive %l, %w, %lt <{duration_cycles = 8 : i64, period_cycles = array<i64: 8>, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
    scf.yield %l1, %lt1 : !d, !t
  }
  return %out#0, %out#1 : !d, !t
}

func.func @definition_holds_a_loop(%d0: !d, %t0: !t) -> (!d, !t) {
  // expected-error @+1 {{calls @thrice, which holds a 'scf.for'; the schedule passes place a call whose definition holds drives, readouts, waits, syncs and changes of a tone's phase or frequency}}
  %a:2 = pulse.call @thrice(%d0, %t0) : (!d, !t) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

// -----

!d = !pulse.drive_line
!t = !pulse.tone

func.func private @x(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  return %d, %t : !d, !t
}

func.func private @twice(%d: !d, %t: !t) -> (!d, !t) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
  %a:2 = pulse.call @x(%d, %t) <{duration_cycles = 0 : i64, start_cycles = 0 : i64}> : (!d, !t) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

func.func @definition_holds_a_call(%d0: !d, %t0: !t) -> (!d, !t) {
  // expected-error @+1 {{calls @twice, which holds a 'pulse.call'; the schedule passes place a call whose definition holds drives, readouts, waits, syncs and changes of a tone's phase or frequency}}
  %a:2 = pulse.call @twice(%d0, %t0) : (!d, !t) -> (!d, !t)
  return %a#0, %a#1 : !d, !t
}

// -----

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], controller = 1>, #pulse.line<drive, qudits = [1], controller = 2>], controllers = [#pulse.controller<>, #pulse.controller<>, #pulse.controller<>]>} {
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    return %d, %t : !pulse.drive_line, !pulse.tone
  }

  // expected-error @+1 {{the schedule passes do not place a pulse.call on a control system of several controllers yet}}
  func.func @several_controllers(%d0: !pulse.drive_line, %t0: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) {
    %a:2 = pulse.call @x(%d0, %t0) : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return %a#0, %a#1 : !pulse.drive_line, !pulse.tone
  }
}

// -----

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, lines = [#pulse.line<drive, qudits = [0], delay_cycles = 3>], controllers = [#pulse.controller<>]>} {
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    return %d, %t : !pulse.drive_line, !pulse.tone
  }

  // expected-error @+1 {{the schedule passes do not place a pulse.call on lines with a delay yet}}
  func.func @a_line_with_a_delay(%d0: !pulse.drive_line, %t0: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) {
    %a:2 = pulse.call @x(%d0, %t0) : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return %a#0, %a#1 : !pulse.drive_line, !pulse.tone
  }
}

// -----

module attributes {pulse.control_system = #pulse.control_system<clock_period_fs = 1000000, controllers = [#pulse.controller<max_duration_cycles = 1000>]>} {
  func.func private @x(%d: !pulse.drive_line, %t: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) attributes {pulse.length_cycles = 0 : i64, pulse.schedule_state = #pulse.schedule_state<timed>} {
    return %d, %t : !pulse.drive_line, !pulse.tone
  }

  // expected-error @+1 {{the schedule passes do not place a pulse.call in a program with a longest duration yet}}
  func.func @a_longest_duration(%d0: !pulse.drive_line, %t0: !pulse.tone) -> (!pulse.drive_line, !pulse.tone) {
    %a:2 = pulse.call @x(%d0, %t0) : (!pulse.drive_line, !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
    return %a#0, %a#1 : !pulse.drive_line, !pulse.tone
  }
}
