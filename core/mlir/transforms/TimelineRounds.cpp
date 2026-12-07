// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// The rounds of loops that are on other timelines than the rounds after
// them (see Analysis/Timelines.h): for a function whose loop may carry a
// value from one timeline to another, the loops whose first round is apart,
// executed ahead of them where that sets lines apart. It is a translation
// unit of its own: the one of the schedule passes (ScheduleAlap.cpp) holds
// the analysis every schedule runs and calls this one for such a function
// only.

#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"

#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timelines.h"

#include "cudaq-pulse/Analysis/Controllers.h"

bool pulse::readOffLines(mlir::scf::ForOp loop, mlir::BlockArgument value) {
  llvm::SmallVector<mlir::Value, 8> todo{value};
  llvm::SmallPtrSet<const void *, 8> seen;
  while (!todo.empty()) {
    mlir::Value next = todo.pop_back_val();
    if (!seen.insert(next.getAsOpaquePointer()).second)
      continue;
    for (mlir::OpOperand &use : next.getUses()) {
      mlir::Operation *user = use.getOwner();
      if (user == loop.getBody()->getTerminator())
        continue;
      // What a loop in the body carries or yields: its next round reads
      // it, and what follows the loop.
      if (user->hasTrait<mlir::OpTrait::IsTerminator>()) {
        auto inner = mlir::dyn_cast<mlir::scf::ForOp>(user->getParentOp());
        if (!inner)
          return false;
        todo.push_back(inner.getRegionIterArgs()[use.getOperandNumber()]);
        todo.push_back(inner->getResult(use.getOperandNumber()));
        continue;
      }
      if (auto inner = mlir::dyn_cast<mlir::scf::ForOp>(user)) {
        unsigned first = inner.getNumControlOperands();
        if (use.getOperandNumber() < first)
          return false;
        todo.push_back(
            inner.getRegionIterArgs()[use.getOperandNumber() - first]);
        continue;
      }
      if (user->getNumRegions() != 0 ||
          llvm::any_of(user->getOperandTypes(), [](mlir::Type type) {
            return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType,
                             pulse::ToneType, pulse::MoveLineType>(type);
          }))
        return false;
      for (mlir::Value result : user->getResults())
        if (!mlir::isa<classical::LinkType>(result.getType()))
          todo.push_back(result);
    }
  }
  return true;
}

/// The timeline of each of `allocations` among `timelines`, each named by
/// the first of them on it; one missing from `timelines` is left out.
static llvm::SmallVector<int64_t>
byFirstLine(llvm::ArrayRef<mlir::Operation *> allocations,
            llvm::ArrayRef<std::pair<mlir::Operation *, int64_t>> timelines,
            const llvm::DenseSet<mlir::Operation *> &among) {
  llvm::DenseMap<mlir::Operation *, int64_t> of(timelines.begin(),
                                                timelines.end());
  llvm::DenseMap<int64_t, int64_t> first;
  llvm::SmallVector<int64_t> named;
  for (mlir::Operation *op : allocations)
    if (among.contains(op))
      named.push_back(
          first.try_emplace(of.lookup(op), static_cast<int64_t>(first.size()))
              .first->second);
  return named;
}

/// Whether some request in a loop of `function` is held to the loop's rounds
/// by nothing: it reads nothing of them, and no run-time wait in the loop is
/// on its timeline (`of`: the timeline of each allocation and call). Such
/// requests go out one after another until their timeline's share of the
/// link's slots is taken, and from then on in bursts of that share: no
/// schedule of one round repeats, and the loop is written out.
static bool
requestsRunFree(mlir::func::FuncOp function,
                const llvm::DenseMap<mlir::Operation *, int64_t> &of) {
  pulse::AllocationTracer trace;
  bool free = false;
  function.walk([&](classical::SubmitOp submit) {
    auto loop = submit->getParentOfType<mlir::scf::ForOp>();
    if (free || !loop)
      return;
    for (mlir::Value operand : submit->getOperands()) {
      if (mlir::isa<classical::LinkType>(operand.getType()))
        continue;
      mlir::Operation *from = mlir::isa<mlir::BlockArgument>(operand)
                                  ? mlir::cast<mlir::BlockArgument>(operand)
                                        .getOwner()
                                        ->getParentOp()
                                  : operand.getDefiningOp();
      if (loop->isAncestor(from))
        return;
    }
    int64_t timeline = of.lookup(submit);
    bool held = false;
    loop.getBody()->walk([&](mlir::Operation *op) {
      if (op->hasAttr("classical.variable"))
        held |= of.lookup(trace(op->getOperand(0))) == timeline;
      else if (mlir::isa<classical::WaitOp>(op) &&
               op->hasAttr("classical.blocking"))
        held |= of.lookup(op) == timeline;
    });
    free = !held;
  });
  return free;
}

bool pulse::splitRoundsApart(mlir::func::FuncOp function, bool lanes,
                             int64_t maxDrives, int64_t maxReadouts,
                             void (*executeAhead)(mlir::scf::ForOp)) {
  Resources resources;
  resources.enabled = lanes;
  resources.maxDrives = maxDrives;
  resources.maxReadouts = maxReadouts;
  // A call over a link with an instance on each controller is timed on the
  // instance of the controllers that send it and take its answer, which a
  // call in a loop is not given: its timelines stay as they are.
  auto module = function->getParentOfType<mlir::ModuleOp>();
  auto links = module->getAttrOfType<mlir::DictionaryAttr>("classical.links");
  if (links && pulse::Controllers(module).enabled() &&
      llvm::any_of(links, [](mlir::NamedAttribute entry) {
        auto link = mlir::dyn_cast<mlir::DictionaryAttr>(entry.getValue());
        return link && link.get("per_controller");
      }))
    return false;
  // Names that the rounds exchange (`m, n = n, m`) stay on one timeline,
  // where the loop written out has them on two in turn. Beside that, rounds
  // ahead of a loop set its lines apart in another way than written out,
  // and can end later than with the lines joined: a function with such an
  // exchange is kept as it is.
  bool ring = false;
  function.walk([&](mlir::scf::ForOp loop) {
    for (auto [arg, yielded] :
         llvm::zip(loop.getRegionIterArgs(),
                   loop.getBody()->getTerminator()->getOperands()))
      ring |= !mlir::isa<classical::LinkType>(arg.getType()) &&
              !arg.use_empty() && inRing(loop, arg, yielded);
  });
  if (ring)
    return false;
  auto apart = [&] {
    return TimelineAnalysisOf<TimelineMode::ByRound>(function, resources)
        .loopsApart();
  };
  auto timelines = [&] {
    return TimelineAnalysisOf<TimelineMode::Whole>(function, resources)
        .timelinesFound();
  };
  auto loops = apart();
  if (loops.empty())
    return false;
  auto before = timelines();
  bool freeBefore = requestsRunFree(function, before.of);
  llvm::SmallVector<mlir::Operation *> allocations;
  for (auto [op, timeline] : before.lines)
    allocations.push_back(op);
  // Each pass executes one round of a loop ahead of it and leaves the
  // loop's later rounds on one timeline, or one round nearer to it for a
  // value handed from one carried name to the next: as many passes, at
  // most, as the loops carry values.
  mlir::func::FuncOp whole = function.clone();
  int64_t passes = 0;
  function.walk([&](mlir::scf::ForOp loop) {
    passes += static_cast<int64_t>(loop.getNumRegionIterArgs());
  });
  for (; passes > 0 && !loops.empty(); --passes, loops = apart())
    for (mlir::scf::ForOp loop : loops)
      executeAhead(loop);
  // Rounds ahead of a loop that leave every line on the timeline it was on
  // gain nothing, and those that take a loop's run-time waits off the
  // timeline of a request they alone held to its rounds would have the
  // loop written out: the function is kept as it was.
  auto after = timelines();
  llvm::DenseSet<mlir::Operation *> kept;
  for (auto [op, timeline] : after.lines)
    kept.insert(op);
  if (byFirstLine(allocations, before.lines, kept) !=
          byFirstLine(allocations, after.lines, kept) &&
      (freeBefore || !requestsRunFree(function, after.of))) {
    whole.erase();
    return true;
  }
  function.getBody().takeBody(whole.getBody());
  whole.erase();
  return true;
}
