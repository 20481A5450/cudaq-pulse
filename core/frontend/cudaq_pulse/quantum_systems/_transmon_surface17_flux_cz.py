# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""The text of ``transmon.transmon_surface17_flux_cz()``: the flux CZ of a
``transmon_surface17`` pair as one calibration definition, read only when
that function is first called."""

# Written at plateaus of 62 cycles, transition sections of 2 and buffers of
# 8: a load times it for the lengths a call passes.
DEFINITION = """module attributes {pulse.coupling_lines} {
  func.func @cz(%amplitude: f64, %transition: f64, %park: f64, %phase_aux: f64,
      %phase_data: f64, %plateau: i64, %edge: i64, %buffer: i64,
      %aux: !pulse.qudit, %data: !pulse.qudit)
          attributes {pulse.schedule_state = #pulse.schedule_state<timed>} {
    %zero = arith.constant 0.0 : f64
    %two_edges = arith.addi %edge, %edge : i64
    %half = arith.addi %plateau, %edge : i64
    %half_buffered = arith.addi %half, %buffer : i64
    %whole = arith.addi %half_buffered, %half_buffered : i64
    %buffer_time = pulse.duration_from_int %buffer : (i64) -> !pulse.duration
    %edges_time = pulse.duration_from_int %two_edges : (i64) -> !pulse.duration
    %whole_time = pulse.duration_from_int %whole : (i64) -> !pulse.duration
    %da, %ta = pulse.get_drive_line %aux
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %dd, %td = pulse.get_drive_line %data
        : (!pulse.qudit) -> (!pulse.drive_line, !pulse.tone)
    %fa = pulse.get_coupling_line %aux : (!pulse.qudit) -> !pulse.coupling_line
    %fd = pulse.get_coupling_line %data : (!pulse.qudit) -> !pulse.coupling_line
    %minus_amplitude = arith.negf %amplitude : f64
    %minus_transition = arith.negf %transition : f64
    %minus_park = arith.negf %park : f64
    %up = pulse.square %plateau, %amplitude, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_up = pulse.square %edge, %transition, %zero : i64, f64, f64 -> !pulse.waveform
    %mid_down = pulse.square %edge, %minus_transition, %zero
        : i64, f64, f64 -> !pulse.waveform
    %down = pulse.square %plateau, %minus_amplitude, %zero
        : i64, f64, f64 -> !pulse.waveform
    %park_up = pulse.square %plateau, %park, %zero : i64, f64, f64 -> !pulse.waveform
    %park_down = pulse.square %plateau, %minus_park, %zero
        : i64, f64, f64 -> !pulse.waveform
    %fd1 = pulse.wait %fd, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fd2 = pulse.drive_baseband %fd1, %up
        <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd3 = pulse.drive_baseband %fd2, %mid_up
        <{duration_cycles = 2 : i64, start_cycles = 70 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd4 = pulse.drive_baseband %fd3, %mid_down
        <{duration_cycles = 2 : i64, start_cycles = 72 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd5 = pulse.drive_baseband %fd4, %down
        <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fd6 = pulse.wait %fd5, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa1 = pulse.wait %fa, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 0 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa2 = pulse.drive_baseband %fa1, %park_up
        <{duration_cycles = 62 : i64, start_cycles = 8 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa3 = pulse.wait %fa2, %edges_time
        <{duration_cycles = 4 : i64, start_cycles = 70 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %fa4 = pulse.drive_baseband %fa3, %park_down
        <{duration_cycles = 62 : i64, start_cycles = 74 : i64}>
        : !pulse.coupling_line, !pulse.waveform -> !pulse.coupling_line
    %fa5 = pulse.wait %fa4, %buffer_time
        <{duration_cycles = 8 : i64, start_cycles = 136 : i64}>
        : (!pulse.coupling_line, !pulse.duration) -> !pulse.coupling_line
    %da1 = pulse.wait %da, %whole_time
        <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %dd1 = pulse.wait %dd, %whole_time
        <{duration_cycles = 144 : i64, start_cycles = 0 : i64}>
        : (!pulse.drive_line, !pulse.duration) -> !pulse.drive_line
    %ta1 = pulse.shift_phase %ta, %phase_aux
        <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    %td1 = pulse.shift_phase %td, %phase_data
        <{duration_cycles = 0 : i64, start_cycles = 144 : i64}>
        : !pulse.tone, f64 -> !pulse.tone
    return
  }
}"""
