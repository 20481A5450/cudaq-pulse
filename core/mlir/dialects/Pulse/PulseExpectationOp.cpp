// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse.expectation: generated on its own (PulseExpectationOp.*.inc), so the
// other ops' generated code is as it was before it.

#include "mlir/Bytecode/BytecodeOpInterface.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/OpImplementation.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseExpectation.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTimingFormat.h"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseExpectationOp.h.inc"

using namespace mlir;

namespace pulse {

std::atomic<bool> detail::expectationVerified{false};

LogicalResult ExpectationOp::verify() {
  detail::expectationVerified.store(true, std::memory_order_relaxed);
  Operation *op = getOperation();
  if (getLines().empty())
    return emitOpError("takes at least one line of its qudit");
  if (op->getNumResults() != op->getNumOperands())
    return emitOpError("takes ")
           << op->getNumOperands() << " line(s) and gives "
           << op->getNumResults() << "; it gives back each line it takes";
  for (unsigned index = 0, count = op->getNumOperands(); index < count; ++index)
    if (op->getOperand(index).getType() != op->getResult(index).getType())
      return emitOpError("line ")
             << index << " is a " << op->getOperand(index).getType()
             << ", but its result is a " << op->getResult(index).getType();
  if (!op->getAttrOfType<IntegerAttr>("pulse.expectation_number") ||
      !op->getAttrOfType<StringAttr>("pulse.operator"))
    return emitOpError("needs pulse.expectation_number (an integer) and "
                       "pulse.operator (a string)");
  // Placed, it takes no time.
  if (getStartCycles().has_value() != getDurationCycles().has_value())
    return emitOpError("is placed with start_cycles and duration_cycles "
                       "together, or with neither");
  if (std::optional<int64_t> duration = getDurationCycles();
      duration && *duration != 0)
    return emitOpError("lasts ")
           << *duration << " cycles; an expectation takes no time";
  return success();
}

LogicalResult refuseExpectation(Operation *scope, StringRef who) {
  WalkResult found = scope->walk([&](ExpectationOp expectation) {
    expectation.emitError("an expectation (pulse.expectation) is taken only "
                          "by a simulation; ")
        << who << " cannot take it";
    return WalkResult::interrupt();
  });
  return failure(found.wasInterrupted());
}

} // namespace pulse

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseExpectationOp.cpp.inc"
