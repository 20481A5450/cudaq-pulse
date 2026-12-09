//===- DriveTones.cpp - The drives off their own line's tone --------------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//
//
// PulseModule::drive_tones (DriveTones.h): the drive nodes of
// Program.tree() whose tone (element 3) is not their line (element 2),
// read in place from the scheduled module, with no copy of it. The walk is
// that of Program.tree() (core/walk/ProgramTree.cpp), with the mapping of
// a call's operands to its function's arguments, so that a drive in a
// function a kept call runs is given in the caller's numbers.
//
//===----------------------------------------------------------------------===//

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallPtrSet.h"
#include "llvm/ADT/SmallVector.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Location.h"
#include "mlir/IR/SymbolTable.h"

#include "DriveTones.h"

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"

#include "cudaq-pulse/Dialect/Classical/ClassicalDialect.h.inc"
#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalTypes.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Classical/ClassicalOps.h.inc"

#include "cudaq-pulse/Analysis/LineTrace.h"
#include "cudaq-pulse/Analysis/Timing.h"
// clang-format on

#include <cstdint>
#include <optional>

namespace nb = nanobind;

namespace {

bool isLine(mlir::Type type) {
  return mlir::isa<pulse::DriveLineType, pulse::ReadoutLineType>(type);
}
bool isTone(mlir::Type type) { return mlir::isa<pulse::ToneType>(type); }

nb::object number(std::optional<int64_t> value) {
  return value ? nb::cast(*value) : nb::none();
}

class Reader {
public:
  explicit Reader(mlir::ModuleOp module)
      : module(module), variable(mlir::StringAttr::get(module->getContext(),
                                                       "classical.variable")) {}

  nb::tuple read(bool calls) {
    if (calls) {
      module.walk([&](pulse::CallOp call) {
        if (auto target =
                module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
          called.insert(target.getOperation());
      });
      for (mlir::Operation &top : *module.getBody())
        if (auto from = top.getAttrOfType<mlir::FlatSymbolRefAttr>(
                pulse::kScheduledFromAttr)) {
          called.insert(&top);
          if (auto source = module.lookupSymbol<mlir::func::FuncOp>(from))
            called.insert(source.getOperation());
        }
    }
    // The lines as Program.tree() gives them: (role, qudit), in
    // allocation order.
    nb::list lines;
    for (mlir::Operation &top : *module.getBody())
      if (!called.contains(&top))
        top.walk([&](mlir::Operation *op) {
          if (!mlir::isa<pulse::GetDriveLineOp, pulse::GetReadoutLineOp>(op))
            return;
          lineIndex.try_emplace(op, static_cast<int64_t>(lineIndex.size()));
          lines.append(nb::make_tuple(
              mlir::isa<pulse::GetDriveLineOp>(op) ? "drive" : "readout",
              pulse::quditOf(op)));
        });
    Frame top;
    for (mlir::Operation &op : *module.getBody())
      if (!called.contains(&op))
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &block : region)
            build(block, top);
    return nb::make_tuple(lines, found);
  }

private:
  /// Where the ops being read lie: in the program, or in a function a call
  /// runs, with what that call gives it.
  struct Frame {
    mlir::Operation *function = nullptr;
    llvm::SmallVector<int64_t, 4> lines, tones;
    /// The start of the call that runs the function; None where unknown.
    std::optional<int64_t> base = 0;
    llvm::SmallVector<std::optional<int64_t>, 2> outerShifts;
  };

  int64_t indexOf(mlir::Value value, const Frame &frame) {
    if (!frame.function) {
      mlir::Operation *allocation = trace(value);
      if (!allocation)
        return -1;
      auto known = lineIndex.find(allocation);
      return known == lineIndex.end() ? -1 : known->second;
    }
    // In a called function: the argument the value is a version of, and
    // what the call gave for it.
    while (mlir::Value before = pulse::linearPredecessor(value))
      value = before;
    auto function = mlir::cast<mlir::func::FuncOp>(frame.function);
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    if (!argument || argument.getOwner() != &function.getBody().front())
      return -1;
    bool line = isLine(argument.getType());
    if (!line && !isTone(argument.getType()))
      return -1;
    size_t place = 0;
    for (mlir::BlockArgument earlier :
         function.getArguments().take_front(argument.getArgNumber()))
      place += line ? isLine(earlier.getType()) : isTone(earlier.getType());
    const auto &given = line ? frame.lines : frame.tones;
    return place < given.size() ? given[place] : -1;
  }

  void build(mlir::Block &block, Frame &frame) {
    for (mlir::Operation &op : block) {
      if (mlir::isa<pulse::DriveOp>(op)) {
        int64_t line = indexOf(op.getOperand(0), frame);
        int64_t tone = indexOf(op.getOperand(2), frame);
        if (tone == line && line >= 0) [[likely]]
          continue;
        add(op, line, tone, frame);
      } else if (auto loop = mlir::dyn_cast<mlir::scf::ForOp>(op)) {
        std::optional<int64_t> rounds = pulse::constantTripCount(loop);
        trips.push_back(number(rounds));
        iteration.push_back(0);
        build(*loop.getBody(), frame);
        iteration.pop_back();
        trips.pop_back();
      } else if (auto branch = mlir::dyn_cast<mlir::scf::IfOp>(op)) {
        arms.push_back(true);
        build(branch.getThenRegion().front(), frame);
        arms.back() = false;
        if (!branch.getElseRegion().empty())
          build(branch.getElseRegion().front(), frame);
        arms.pop_back();
      } else if (auto call = mlir::dyn_cast<pulse::CallOp>(op)) {
        auto target =
            module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
        if (!target || target.isExternal())
          continue;
        Frame inner;
        inner.function = target.getOperation();
        for (mlir::Value argument : call.getArgs()) {
          if (isLine(argument.getType()))
            inner.lines.push_back(indexOf(argument, frame));
          else if (isTone(argument.getType()))
            inner.tones.push_back(indexOf(argument, frame));
        }
        std::optional<int64_t> at = call.getStartCycles();
        if (frame.base && at)
          inner.base = *frame.base + static_cast<int64_t>(*at);
        else
          inner.base = std::nullopt;
        inner.outerShifts = frame.outerShifts;
        llvm::ArrayRef<int64_t> periods = call.getPeriodCycles();
        for (size_t k = 0; k < iteration.size(); ++k)
          inner.outerShifts.push_back(k < periods.size()
                                          ? std::optional<int64_t>(periods[k])
                                          : std::nullopt);
        // The function's own loops count from round 0 again.
        llvm::SmallVector<int64_t, 2> saved;
        saved.swap(iteration);
        for (mlir::Block &body : target.getBody())
          build(body, inner);
        iteration.swap(saved);
      } else {
        for (mlir::Region &region : op.getRegions())
          for (mlir::Block &nested : region)
            build(nested, frame);
      }
    }
  }

  /// The drive's node as Program.tree() gives it, with the caller's
  /// numbers, and where it lies.
  void add(mlir::Operation &op, int64_t line, int64_t tone,
           const Frame &frame) {
    std::optional<int64_t> start = pulse::scheduledStart(&op, iteration);
    if (!frame.base)
      start = std::nullopt;
    // As the tree's: no shifts for a drive of no known start.
    nb::list shifts;
    if (start) {
      for (const std::optional<int64_t> &outer : frame.outerShifts)
        shifts.append(number(outer));
      for (int64_t &k : iteration) {
        k = 1;
        std::optional<int64_t> next = pulse::scheduledStart(&op, iteration);
        k = 0;
        shifts.append(next ? nb::cast(*next - *start) : nb::none());
      }
    }
    auto loc = mlir::dyn_cast<mlir::FileLineColLoc>(op.getLoc());
    nb::object site = nb::none();
    if (loc && loc.getFilename().getValue() == "pulse.site")
      site = nb::cast(loc.getColumn() ? -int64_t(loc.getLine()) - 1
                                      : int64_t(loc.getLine()));
    nb::tuple node = nb::make_tuple(
        "drive", site, line, tone,
        number(start ? std::optional<int64_t>(*frame.base + *start)
                     : std::nullopt),
        number(pulse::scheduledDuration(&op)), shifts,
        static_cast<bool>(op.getDiscardableAttr(variable)));
    nb::list round, branch;
    for (const nb::object &t : trips)
      round.append(t);
    for (bool arm : arms)
      branch.append(arm);
    found.append(nb::make_tuple(node, nb::tuple(round), nb::tuple(branch)));
  }

  mlir::ModuleOp module;
  mlir::StringAttr variable;
  llvm::SmallPtrSet<mlir::Operation *, 8> called;
  llvm::DenseMap<mlir::Operation *, int64_t> lineIndex;
  pulse::AllocationTracer trace;
  llvm::SmallVector<int64_t, 2> iteration;
  llvm::SmallVector<nb::object, 2> trips;
  llvm::SmallVector<bool, 2> arms;
  nb::list found;
};

} // namespace

namespace cudaq_pulse {
nb::tuple driveTones(mlir::ModuleOp module, bool calls) {
  return Reader(module).read(calls);
}
} // namespace cudaq_pulse
