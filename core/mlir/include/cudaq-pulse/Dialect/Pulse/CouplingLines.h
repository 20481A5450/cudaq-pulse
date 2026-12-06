// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The ops and the type of coupling lines (pulse.get_coupling_line,
// pulse.drive_baseband, !pulse.coupling_line) are registered apart from the
// rest of the Pulse dialect: a context registers them only for a program
// that holds a coupling line, so a context for programs without one
// registers what it did before they existed. The ops and the type of move
// lines (pulse.get_move_line, pulse.move, !pulse.move_line) are registered
// with them: a program that takes a move line is made in such a context.

#pragma once

namespace mlir {
class DialectRegistry;
class MLIRContext;
} // namespace mlir

namespace pulse {

/// Whether `context` registers the ops and the type of coupling lines.
bool holdsCouplingLines(mlir::MLIRContext &context);

/// Registers them in `context`, loading the Pulse dialect if it is not:
/// before any other thread uses the context, as a context's registrations
/// are made.
void registerCouplingLines(mlir::MLIRContext &context);

/// Whether a context of the process has registered them (Analysis/Variant.h).
extern bool couplingLinesRegistered;

/// Registers them in every context `registry` loads the Pulse dialect into
/// (a tool that reads any program).
void addCouplingLinesExtension(mlir::DialectRegistry &registry);

} // namespace pulse
