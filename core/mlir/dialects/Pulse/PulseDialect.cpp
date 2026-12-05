// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#include "llvm/ADT/TypeSwitch.h"
#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/Interfaces/ControlFlowInterfaces.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include <type_traits>

#include "cudaq-pulse/Dialect/Pulse/CouplingLines.h"
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseLeaveIfOp.h.inc"

using namespace mlir;

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.cpp.inc"

#include "cudaq-pulse/Dialect/Pulse/PulseEnums.cpp.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.cpp.inc"

namespace pulse {

namespace {
template <typename... Ts> struct List {};
} // namespace

void PulseDialect::initialize() {
  registerAttributes();
  // Every type and op but those of coupling lines, which a context registers
  // only for a program that holds one (registerCouplingLines): a context
  // for programs without one registers what it did before they existed.
  [this]<typename... Types>(List<Types...>) {
    ((std::is_same_v<Types, CouplingLineType> ? void() : addTypes<Types>()),
     ...);
  }(List<
#define GET_TYPEDEF_LIST
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.cpp.inc"
        >{});
  [this]<typename... Ops>(List<Ops...>) {
    ((std::is_same_v<Ops, GetCouplingLineOp> ||
              std::is_same_v<Ops, DriveBasebandOp>
          ? void()
          : addOperations<Ops>()),
     ...);
  }(List<
#define GET_OP_LIST
#include "cudaq-pulse/Dialect/Pulse/PulseOps.cpp.inc"
        >{});
  addOperations<CallOp>();
  addOperations<LeaveIfOp>();
}

void PulseDialect::addCouplingLines() {
  addTypes<CouplingLineType>();
  addOperations<GetCouplingLineOp, DriveBasebandOp>();
}

bool holdsCouplingLines(mlir::MLIRContext &context) {
  return context.isOperationRegistered(GetCouplingLineOp::getOperationName());
}

void registerCouplingLines(mlir::MLIRContext &context) {
  if (!holdsCouplingLines(context))
    context.getOrLoadDialect<PulseDialect>()->addCouplingLines();
}

void addCouplingLinesExtension(mlir::DialectRegistry &registry) {
  registry.addExtension(+[](mlir::MLIRContext *, PulseDialect *dialect) {
    dialect->addCouplingLines();
  });
}

} // namespace pulse
