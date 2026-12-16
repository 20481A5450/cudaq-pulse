// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// A pulse.sync of one line holds nothing back: its line is in step with
// itself. The verifier accepts one, and the kernel front end emits none, so
// MLIR read from text has its one-line syncs erased as it enters the
// compiler, before any pass, schedule or walk sees it: a program then
// schedules the same whichever way it came.

#pragma once

#include "llvm/ADT/SmallVector.h"
#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Operation.h"

namespace pulse {

/// Erase every pulse.sync of one line under `root`, its result replaced by
/// its line. `text` is what `root` was read from: text that does not name
/// a sync is not walked.
inline void eraseOneLineSyncs(mlir::Operation *root, llvm::StringRef text) {
  if (!root || !text.contains("sync"))
    return;
  llvm::SmallVector<mlir::Operation *> found;
  root->walk([&](mlir::Operation *op) {
    if (op->getNumOperands() == 1 && op->getNumResults() == 1 &&
        op->getName().getStringRef() == "pulse.sync")
      found.push_back(op);
  });
  for (mlir::Operation *sync : found) {
    sync->getResult(0).replaceAllUsesWith(sync->getOperand(0));
    sync->erase();
  }
}

} // namespace pulse
