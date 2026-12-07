// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// RUN: cudaq-pulse-opt %s --pulse-make-callees | FileCheck %s
// RUN: cudaq-pulse-opt %s --pulse-make-callees --pulse-make-callees | FileCheck %s --check-prefix=TWICE

// pulse-make-callees: the function a pulse.call runs, made from each
// definition (a private function of qudits, scheduled on its own) and named
// after it and the digest of what it is. The digests are the same in every
// process and on every platform: this file states them.

!d = !pulse.drive_line
!r = !pulse.readout_line
!t = !pulse.tone

// A gate: one drive, at an amplitude it takes. The callee takes the amplitude,
// then the qudit's drive line and tone, and returns the line and the tone.
func.func private @x(%amp: f64, %q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 40 : i64
  %zero = arith.constant 0.0 : f64
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 40 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  return
}

// A gate of two qudits: both drive lines, in the order of its qudits, and
// the last version of each returned.
func.func private @cx(%amp: f64, %c: !pulse.qudit, %u: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 96 : i64
  %zero = arith.constant 0.0 : f64
  %dc, %tc = pulse.get_drive_line %c : (!pulse.qudit) -> (!d, !t)
  %du, %tu = pulse.get_drive_line %u : (!pulse.qudit) -> (!d, !t)
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %s:2 = pulse.sync %dc, %du : !d, !d -> !d, !d
  %dc1, %tc1 = pulse.drive %s#0, %w, %tc <{duration_cycles = 96 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %du1, %tu1 = pulse.drive %s#1, %w, %tu <{duration_cycles = 96 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %e:2 = pulse.sync %dc1, %du1 : !d, !d -> !d, !d
  return
}

// A readout gate gets only its qudit's readout line, and takes the drive
// line too: the callee syncs the two before the readout, so that the readout
// follows what the drive line played before the call.
func.func private @mz(%amp: f64, %q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %zero = arith.constant 0.0 : f64
  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
  return
}

// A readout gate that returns its record: the callee returns it after the
// lines and tones.
func.func private @measure(%q: !pulse.qudit) -> !pulse.measurement attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %d1, %t1 = pulse.drive %d, %w, %t <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !d, !pulse.waveform, !t -> !d, !t
  %r1, %rt1, %m = pulse.readout %r, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 64 : i64}> : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
  return %m : !pulse.measurement
}

// A readout gate that syncs its two lines itself gets no second sync.
func.func private @mz_synced(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  %n = arith.constant 64 : i64
  %amp = arith.constant 0.1 : f64
  %zero = arith.constant 0.0 : f64
  %d, %t = pulse.get_drive_line %q : (!pulse.qudit) -> (!d, !t)
  %r, %rt = pulse.get_readout_line %q : (!pulse.qudit) -> (!r, !t)
  %w = pulse.square %n, %amp, %zero : i64, f64, f64 -> !pulse.waveform
  %s:2 = pulse.sync %d, %r : !d, !r -> !d, !r
  %r1, %rt1, %m = pulse.readout %s#1, %w, %rt, iq <{duration_cycles = 64 : i64, start_cycles = 0 : i64}> : !r, !pulse.waveform, !t -> !r, !t, !pulse.measurement
  return
}

// A public function is not a definition.
// CHECK-LABEL: func.func @kernel(
func.func @kernel(%q: !pulse.qudit) attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
  return
}

// CHECK-LABEL: func.func private @x.1d093cdc(
// CHECK-SAME: %[[AMP:.*]]: f64, %[[D:.*]]: !pulse.drive_line, %[[T:.*]]: !pulse.tone) -> (!pulse.drive_line, !pulse.tone)
// CHECK-SAME: attributes {pulse.length_cycles = 40 : i64, pulse.schedule_state = #pulse.schedule_state<timed>}
// CHECK: pulse.square %{{.*}}, %[[AMP]],
// CHECK: %[[D1:.*]], %[[T1:.*]] = pulse.drive %[[D]], %{{.*}}, %[[T]] <{duration_cycles = 40 : i64, start_cycles = 0 : i64}>
// CHECK: return %[[D1]], %[[T1]] : !pulse.drive_line, !pulse.tone

// CHECK-LABEL: func.func private @cx.2fddadb8(
// CHECK-SAME: %{{.*}}: f64, %[[DC:.*]]: !pulse.drive_line, %[[TC:.*]]: !pulse.tone, %[[DU:.*]]: !pulse.drive_line, %[[TU:.*]]: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.drive_line, !pulse.tone)
// CHECK-SAME: pulse.length_cycles = 96 : i64
// CHECK: %[[S:.*]]:2 = pulse.sync %[[DC]], %[[DU]]
// CHECK: %[[DC1:.*]], %[[TC1:.*]] = pulse.drive %[[S]]#0, %{{.*}}, %[[TC]]
// CHECK: %[[DU1:.*]], %[[TU1:.*]] = pulse.drive %[[S]]#1, %{{.*}}, %[[TU]]
// CHECK: %[[E:.*]]:2 = pulse.sync %[[DC1]], %[[DU1]]
// CHECK: return %[[E]]#0, %[[TC1]], %[[E]]#1, %[[TU1]]

// CHECK-LABEL: func.func private @mz.82e33a44(
// CHECK-SAME: %{{.*}}: f64, %[[D:.*]]: !pulse.drive_line, %[[T:.*]]: !pulse.tone, %[[R:.*]]: !pulse.readout_line, %[[RT:.*]]: !pulse.tone) -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone)
// CHECK-SAME: pulse.length_cycles = 64 : i64
// CHECK: %[[S:.*]]:2 = pulse.sync %[[D]], %[[R]] : !pulse.drive_line, !pulse.readout_line
// CHECK: %[[R1:.*]], %[[RT1:.*]], %{{.*}} = pulse.readout %[[S]]#1, %{{.*}}, %[[RT]], iq
// CHECK: return %[[S]]#0, %[[T]], %[[R1]], %[[RT1]]

// CHECK-LABEL: func.func private @measure.2c81f4f9(
// CHECK-SAME: -> (!pulse.drive_line, !pulse.tone, !pulse.readout_line, !pulse.tone, !pulse.measurement)
// CHECK-SAME: pulse.length_cycles = 128 : i64
// CHECK: %[[D1:.*]], %{{.*}} = pulse.drive
// CHECK: %[[S:.*]]:2 = pulse.sync %[[D1]], %{{.*}} : !pulse.drive_line, !pulse.readout_line
// CHECK: %{{.*}}, %{{.*}}, %[[M:.*]] = pulse.readout %[[S]]#1
// CHECK: return %[[S]]#0, {{.*}}, %[[M]] :

// CHECK-LABEL: func.func private @mz_synced.{{[0-9a-f]+}}(
// CHECK: pulse.sync
// CHECK-NOT: pulse.sync
// CHECK: return

// Made again, a definition's callee is the one in the module.
// TWICE: func.func private @x.1d093cdc(
// TWICE-NOT: func.func private @x.
// TWICE: func.func private @cx.2fddadb8(
// TWICE-NOT: func.func private @cx.
