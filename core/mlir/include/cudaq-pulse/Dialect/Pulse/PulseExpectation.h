// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// pulse.expectation for the code that does not take it yet: whether a
// process has one at all, and the refusal.

#pragma once

#include "llvm/ADT/StringRef.h"
#include "mlir/IR/Operation.h"

#include <atomic>

namespace pulse {

namespace detail {
/// Set when a pulse.expectation is verified (PulseExpectationOp.cpp).
extern std::atomic<bool> expectationVerified;
} // namespace detail

/// Whether a pulse.expectation has been verified in this process: until one
/// has, no module holds one. Every module the passes see is verified first
/// (parsed, loaded, or built from a kernel), so code that does not take the
/// op asks this before it looks for one, and a program without the op pays
/// one load for it.
inline bool expectationVerified() {
  return detail::expectationVerified.load(std::memory_order_relaxed);
}

/// Refuses the first pulse.expectation in `scope`, an error at the op that
/// names `who` (the pass or function that does not take it).
mlir::LogicalResult refuseExpectation(mlir::Operation *scope,
                                      llvm::StringRef who);

} // namespace pulse
