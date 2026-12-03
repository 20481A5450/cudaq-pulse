// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse.leave_if for the code that does not take it yet: whether a process
// has one at all, and the refusal.

#pragma once

#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Operation.h"

#include <atomic>

namespace pulse {

namespace detail {
/// Set when a pulse.leave_if is verified (PulseLeaveIfOp.cpp).
extern std::atomic<bool> leaveIfVerified;
} // namespace detail

/// Whether a pulse.leave_if has been verified in this process: until one
/// has, no module holds one that matters. Every module the passes see is
/// verified first (parsed, loaded, or built from a kernel), so code that
/// does not take the op asks this before it looks for one, and a program
/// without the op pays one load for it.
inline bool leaveIfVerified() {
  return detail::leaveIfVerified.load(std::memory_order_relaxed);
}

/// Refuses the first pulse.leave_if in `scope`, an error at the op that
/// names `who` (the pass or function that does not take it).
mlir::LogicalResult refuseLeaveIf(mlir::Operation *scope, llvm::StringRef who);

/// On an scf.for that pulse-run-out-loops made of a loop that is left at
/// run time: it runs its whole budget, and the last value it carries is the
/// bit that says it has been left.
inline constexpr llvm::StringLiteral kRunOutAttr = "pulse.run_out";

/// `leave`, a pulse.leave_if, and its loop as a loop that runs its whole
/// budget (RunOutLoops.cpp): the op is gone, and the loop that takes its
/// loop's place carries the bit.
void runOutLeaveIf(mlir::Operation *leave);

} // namespace pulse
