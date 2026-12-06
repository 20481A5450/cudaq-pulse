// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// !pulse.coupling_line, written by hand rather than generated from
// PulseTypes.td: a context registers it with the ops of coupling lines, only
// for a program that holds one (CouplingLines.h), and the dialect's
// generated type parser and printer stay those of the other types.
// Included beside PulseTypes.h.inc wherever the dialect's types are.

#pragma once

#include "mlir/IR/Types.h"
#include "mlir/Support/TypeID.h"

namespace pulse {

/// A channel that plays a baseband waveform, with no tone, on a control of
/// the quantum system: one qudit's own tuning, or the control of the
/// coupling of several qudits. Like drive and readout lines, a coupling line
/// is a linear resource with time state.
class CouplingLineType
    : public mlir::Type::TypeBase<CouplingLineType, mlir::Type,
                                  mlir::TypeStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "pulse.coupling_line";
  static constexpr llvm::StringLiteral getMnemonic() {
    return {"coupling_line"};
  }
};

/// A line that carries qudits between sites: it belongs to no qudit, and
/// each move on it names the qudits it carries. Written by hand for the
/// same reason: a context registers it, with the ops of move lines, beside
/// the type and ops of coupling lines (CouplingLines.h).
class MoveLineType
    : public mlir::Type::TypeBase<MoveLineType, mlir::Type, mlir::TypeStorage> {
public:
  using Base::Base;
  static constexpr llvm::StringLiteral name = "pulse.move_line";
  static constexpr llvm::StringLiteral getMnemonic() { return {"move_line"}; }
};

} // namespace pulse

MLIR_DECLARE_EXPLICIT_TYPE_ID(::pulse::CouplingLineType)
MLIR_DECLARE_EXPLICIT_TYPE_ID(::pulse::MoveLineType)
