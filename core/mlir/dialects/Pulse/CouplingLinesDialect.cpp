// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The registration of the type and ops of coupling lines, which a context
// makes only for a program that holds one (registerCouplingLines). In a
// file of its own: the models of their ops share the interfaces of the
// other timed ops, and made beside those (PulseDialect.cpp), they changed
// what the compiler inlines there, for every program.

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Analysis/Variant.h"

namespace pulse {

std::atomic<bool> couplingLinesRegistered{false};

void PulseDialect::addCouplingLines() {
  couplingLinesRegistered.store(true, std::memory_order_relaxed);
  addTypes<CouplingLineType>();
  addOperations<GetCouplingLineOp, DriveBasebandOp>();
}

} // namespace pulse
