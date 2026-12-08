// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// One window of a scheduled program as a program of its own
// (ProgramWindow.cpp): what a controller runs as one of several programs of
// a shot, back to back, when the whole does not fit it.

#pragma once

#include "llvm/ADT/StringRef.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/OwningOpRef.h"

#include <cstdint>
#include <string>

namespace pulse {

/// On a tone's allocation (`pulse.get_drive_line`, `pulse.get_readout_line`
/// or `pulse.tone`): the state a window starts the tone in, as
/// `array<f64: frequency_hz, phase_rad>`; NaN leaves that part as the tone
/// starts. pulse-program-window writes it as a `pulse.set_frequency` and a
/// `pulse.set_phase` at the window's start, then removes the attribute.
inline constexpr llvm::StringLiteral kWindowToneAttr = "pulse.window_tone";

/// The window [start, end) of the scheduled function `main`, in place: the
/// operations that start in it, moved `start` cycles earlier, every other
/// operation removed, its lines and tones handed on; a loop's rounds that
/// the window holds are a loop of their own, and a round the window's edge
/// falls in is written out. Each tone with kWindowToneAttr starts there.
/// Fails, saying why in `error`, where an operation runs across an edge, an
/// operation of the window reads an outcome from outside it, or the program
/// holds what a window does not take (classical calls, schedule blocks,
/// calls, moves, coupling lines, loops of unknown bounds).
mlir::LogicalResult windowFunction(mlir::Operation *main, int64_t start,
                                   int64_t end, std::string &error);

/// The window [start, end) of `module` (its scheduled `main`) as a module
/// of its own: windowFunction, with each tone the window plays starting in
/// the state the program left it in at `start`, its phase `extraNs` further
/// on (the time between programs before this one, on a controller whose
/// tones keep running). Fails where windowFunction fails, or where a tone's
/// state at `start` is not a number known when the program compiles (a tone
/// changed in a measured branch, or by a value known only at run time).
mlir::OwningOpRef<mlir::ModuleOp> programWindow(mlir::ModuleOp module,
                                                int64_t start, int64_t end,
                                                double extraNs, double clockGHz,
                                                std::string &error);

} // namespace pulse
