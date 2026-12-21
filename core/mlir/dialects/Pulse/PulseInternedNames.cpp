// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The attribute names the pulse dialect interns for the passes
// (PulseDialect::InternedNames, ToneChangeMarks), each set the first time
// it is asked for.

#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/DialectImplementation.h"
#include "mlir/IR/MLIRContext.h"

#include <mutex>

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"

namespace pulse {

/// Held while names are made: passes on several functions at once may ask
/// together.
static std::mutex &namesLock() {
  static std::mutex lock;
  return lock;
}

PulseDialect::InternedNames
PulseDialect::internNames(mlir::MLIRContext *context) {
  auto name = [&](llvm::StringRef text) {
    return mlir::StringAttr::get(context, text);
  };
  return {name("pulse.hold_cycles"),    name("classical.variable"),
          name("pulse.schedule_state"), name("pulse.qudit_count"),
          name("pulse.control_system"), name("pulse.quantum_system"),
          name("frequency_hz")};
}

const PulseDialect::ToneChangeMarks *
PulseDialect::marksIn(mlir::MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<PulseDialect>();
  if (!dialect)
    return nullptr;
  std::lock_guard<std::mutex> guard(namesLock());
  ToneChangeMarks &marks = dialect->marks;
  if (!marks.unconsumed) {
    auto name = [&](llvm::StringRef text) {
      return mlir::StringAttr::get(context, text);
    };
    marks = {name("pulse.unconsumed"),   name("pulse.carried"),
             name("pulse.carried_in"),   name("pulse.exit_updates"),
             name("pulse.then_updates"), name("pulse.else_updates")};
  }
  return &marks;
}

const PulseDialect::InternedNames *
PulseDialect::namesIn(mlir::MLIRContext *context) {
  auto *dialect = context->getLoadedDialect<PulseDialect>();
  if (!dialect)
    return nullptr;
  // Made the first time a compile asks, where it interned them before: a
  // context interns its strings in the order it did.
  std::lock_guard<std::mutex> guard(namesLock());
  if (!dialect->names.holdCycles)
    dialect->names = internNames(context);
  return &dialect->names;
}

} // namespace pulse
