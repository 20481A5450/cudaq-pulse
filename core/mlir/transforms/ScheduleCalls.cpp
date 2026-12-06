// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// How the schedule passes place a pulse.call and keep it.
//
// A function a call runs (a definition) is scheduled once, on its own. Its
// footprint is the shape a pulse.schedule_block with its operations has:
// its length, per line and tone it takes the local time that is first
// needed, and per result the local time it is available. A call is placed
// as that block is: for the rounds of a schedule it is wrapped in a block
// that states the footprint and holds the call alone; afterwards the wrapper
// is taken away and the call keeps the block's start. The definition's
// operations are never copied to where it is called, so the work per call
// does not grow with what the definition holds.
//
// A call is placed per line, not as one box: a line the definition first
// uses at its cycle 40 is free for the caller until then, so two calls may
// overlap in time where their lines do not.
//
// The frame changes of a function that calls are placed on a copy of the
// module in which each placed call is stood in for by a drive where its
// definition drives, and by a readout where it reads out a measurement it
// returns (standInForCalls).
//
// A measurement a call returns is usable where its readout's would be with
// the operations in place: the readout's end, plus the feedback latency.
//
// Reached by the schedule pass on a module that holds pulse.call ops
// (ScheduleAlap.cpp, scheduleWithCalls) and by the pass that places phase
// and frequency changes (FrameChanges.cpp) on such a module: both run on
// the module, so nothing else changes a definition while it is read.

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/IRMapping.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/SymbolTable.h"

#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/STLFunctionalExtras.h"
#include "llvm/ADT/SetVector.h"

#include <tuple>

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

namespace pulse {

/// The attribute of a block that wraps a call for the rounds of a schedule,
/// and the one that lists the drives and readouts of the call's definition
/// for the lanes of resource limits: (0 for a drive or 1 for a readout,
/// local start, cycles) each, in the definition's order.
extern const char kCallProxyAttr[] = "pulse.call_proxy";
extern const char kCallPulsesAttr[] = "pulse.call_pulses";

/// The functions the pulse.call ops of `module` run.
llvm::SmallPtrSet<mlir::Operation *, 8> calledFunctions(mlir::ModuleOp module) {
  mlir::SymbolTable symbols(module);
  llvm::SmallPtrSet<mlir::Operation *, 8> called;
  module.walk([&](CallOp call) {
    if (mlir::Operation *target = symbols.lookup(call.getCallee()))
      called.insert(target);
  });
  return called;
}

namespace {

bool isLine(mlir::Type type) {
  return mlir::isa<DriveLineType, ReadoutLineType, MoveLineType>(type);
}

bool isLineOrTone(mlir::Type type) {
  return isLine(type) || mlir::isa<ToneType>(type);
}

bool isFrameChange(mlir::Operation *op) {
  return mlir::isa<ShiftPhaseOp, SetPhaseOp, ShiftFrequencyOp, SetFrequencyOp>(
      op);
}

/// Fails, with an error at `call`, unless the schedule passes place a call
/// of `callee`: it takes lines, tones and numbers, returns lines, tones and
/// the measurements its readouts make, is scheduled on its own, and holds
/// drives, readouts, waits of a fixed length, syncs, changes of a tone's
/// phase or frequency and the values they read, in one block.
mlir::LogicalResult checkPlaceable(CallOp call, mlir::func::FuncOp callee) {
  auto refuse = [&]() {
    return call.emitError("calls @") << call.getCallee() << ", which ";
  };
  for (mlir::Type type : callee.getArgumentTypes())
    if (!isLineOrTone(type) && !type.isF64() && !type.isInteger(64))
      return refuse() << "takes a " << type
                      << "; the schedule passes place a call of lines, "
                         "tones, f64 and i64";
  for (mlir::Type type : callee.getResultTypes())
    if (!isLineOrTone(type) && !mlir::isa<MeasurementType>(type))
      return refuse() << "returns a " << type
                      << "; the schedule passes place a call whose "
                         "definition returns the lines and tones it takes "
                         "and the measurements its readouts make, and "
                         "nothing else";
  if (scheduleStateOf(callee) == ScheduleState::Unscheduled)
    return refuse() << "is not scheduled (pulse.schedule_state): a function "
                       "a call runs is scheduled before the function that "
                       "calls it";
  if (!callee->hasAttr(kLengthCyclesAttr))
    return refuse() << "is scheduled but does not state its length ("
                    << kLengthCyclesAttr
                    << "): a function a call runs states where its last "
                       "operation ends";
  if (!callee.getBody().hasOneBlock())
    return refuse() << "branches between several blocks";
  for (mlir::Operation &op : callee.getBody().front()) {
    bool timed = mlir::isa<DriveOp, ReadoutOp, WaitOp>(op);
    if (op.getNumRegions() || mlir::isa<CallOp, mlir::func::CallOp>(op) ||
        mlir::isa<GetDriveLineOp, GetReadoutLineOp>(op) ||
        op.getName().getDialectNamespace() == "classical" ||
        op.hasAttr("pulse.variable_wait"))
      return refuse() << "holds a '" << op.getName().getStringRef()
                      << "'; the schedule passes place a call whose "
                         "definition holds drives, readouts, waits, syncs "
                         "and changes of a tone's phase or frequency";
    if ((timed || isFrameChange(&op)) && !startCycles(&op))
      return refuse() << "holds a '" << op.getName().getStringRef()
                      << "' that is not placed: a definition is scheduled "
                         "before the function that calls it";
  }
  for (mlir::Value handed :
       callee.getBody().front().getTerminator()->getOperands())
    if (mlir::isa<MeasurementType>(handed.getType()) &&
        !handed.getDefiningOp<ReadoutOp>())
      return refuse() << "returns a measurement that none of its readouts "
                         "makes; a function a call runs returns the "
                         "measurements its own readouts make";
  return mlir::success();
}

bool returnsRecord(mlir::func::FuncOp callee) {
  return llvm::any_of(callee.getResultTypes(), [](mlir::Type type) {
    return mlir::isa<MeasurementType>(type);
  });
}

/// What a wrapper states of its call's definition.
struct Footprint {
  mlir::Attribute length, in, out, source, pulses;
};

/// The footprint a block states once `writeShape` has measured it; `inner`
/// is its body, a copy of a definition's operations with their schedule.
Footprint read(ScheduleBlockOp block, mlir::Block *inner,
               llvm::function_ref<void(ScheduleBlockOp)> writeShape) {
  writeShape(block);
  llvm::SmallVector<int64_t> in;
  if (auto stated =
          block->getAttrOfType<mlir::DenseI64ArrayAttr>("in_offset_cycles"))
    in.assign(stated.asArrayRef().begin(), stated.asArrayRef().end());
  auto own = [&](mlir::Value value) {
    auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
    return argument && argument.getOwner() == inner;
  };
  llvm::SmallVector<int64_t> pulses;
  for (mlir::Operation &op : *inner) {
    std::optional<int64_t> start = startCycles(&op);
    if (!start)
      continue;
    // A frame change the definition places needs its tone by then: the
    // tone is free where the pulse before it on that tone ends.
    if (isFrameChange(&op)) {
      // Back to the block's own argument, no further: an argument of a
      // block continues the value the block is given.
      mlir::Value tone = op.getOperand(0);
      while (!own(tone)) {
        mlir::Value before = linearPredecessor(tone);
        if (!before)
          break;
        tone = before;
      }
      auto argument = mlir::dyn_cast<mlir::BlockArgument>(tone);
      if (!argument || argument.getOwner() != inner ||
          argument.getArgNumber() >= in.size())
        continue;
      int64_t &needed = in[argument.getArgNumber()];
      if (needed < 0 || *start < needed)
        needed = *start;
      continue;
    }
    bool readout = mlir::isa<ReadoutOp>(op);
    if (!readout && !mlir::isa<DriveOp>(op))
      continue;
    if (std::optional<int64_t> cycles = durationCycles(&op))
      pulses.append({readout ? 1 : 0, *start, *cycles});
  }
  // A tone the definition changes is handed on where its last change is
  // placed, not where the definition takes it: what follows the call on
  // that tone follows the change, and backward the call is no later than
  // what follows needs the tone.
  auto array = [&](llvm::StringRef name) {
    llvm::SmallVector<int64_t> values;
    if (auto stated = block->getAttrOfType<mlir::DenseI64ArrayAttr>(name))
      values.assign(stated.asArrayRef().begin(), stated.asArrayRef().end());
    return values;
  };
  llvm::SmallVector<int64_t> out = array("out_offset_cycles");
  llvm::SmallVector<int64_t> source = array("out_source");
  int64_t length = 0;
  if (auto stated = block->getAttrOfType<mlir::IntegerAttr>("length_cycles"))
    length = stated.getInt();
  for (auto [index, handed] :
       llvm::enumerate(inner->getTerminator()->getOperands())) {
    if (!mlir::isa<ToneType>(handed.getType()) || index >= out.size())
      continue;
    int64_t changed = -1;
    for (mlir::Value value = handed; value && !own(value);
         value = linearPredecessor(value))
      if (mlir::Operation *made = value.getDefiningOp();
          made && isFrameChange(made))
        if (std::optional<int64_t> start = startCycles(made))
          changed = std::max(changed, *start);
    if (changed < 0)
      continue;
    out[index] = std::max(out[index], changed);
    source[index] = -1;
    length = std::max(length, changed);
  }
  mlir::MLIRContext *context = block.getContext();
  return Footprint{
      mlir::IntegerAttr::get(mlir::IntegerType::get(context, 64), length),
      mlir::DenseI64ArrayAttr::get(context, in),
      mlir::DenseI64ArrayAttr::get(context, out),
      mlir::DenseI64ArrayAttr::get(context, source),
      mlir::DenseI64ArrayAttr::get(context, pulses)};
}

/// The footprint of `callee`, measured on a block before `call` that holds a
/// copy of the definition's operations with the schedule they have; the
/// block is taken away again.
Footprint footprintOf(CallOp call, mlir::func::FuncOp callee,
                      llvm::function_ref<void(ScheduleBlockOp)> writeShape) {
  mlir::Location loc = call.getLoc();
  mlir::OpBuilder builder(call);
  llvm::SmallVector<mlir::Value> inputs;
  for (mlir::Value argument : call.getArgs())
    if (isLineOrTone(argument.getType()))
      inputs.push_back(argument);
  mlir::Block &body = callee.getBody().front();
  auto block = ScheduleBlockOp::create(
      builder, loc, callee.getResultTypes(), SchedulePolicy::ASAP, inputs,
      mlir::StringAttr(), /*start_cycles=*/{}, /*duration_cycles=*/{},
      /*period_cycles=*/{});
  auto *inner = new mlir::Block;
  block.getBody().push_back(inner);
  mlir::IRMapping mapping;
  for (auto [parameter, argument] :
       llvm::zip(body.getArguments(), call.getArgs()))
    mapping.map(parameter,
                isLineOrTone(argument.getType())
                    ? mlir::Value(inner->addArgument(argument.getType(), loc))
                    : argument);
  mlir::OpBuilder inside = mlir::OpBuilder::atBlockEnd(inner);
  for (mlir::Operation &op : body.without_terminator())
    inside.clone(op, mapping);
  llvm::SmallVector<mlir::Value> results;
  for (mlir::Value value : body.getTerminator()->getOperands())
    results.push_back(mapping.lookupOrDefault(value));
  YieldOp::create(inside, loc, results);
  Footprint found = read(block, inner, writeShape);
  block->erase();
  return found;
}

} // namespace

/// Wraps every pulse.call of `function` in a pulse.schedule_block that
/// states its definition's footprint (measured once per definition with
/// `writeShape`, the schedule passes' own) and holds the call alone. Fails,
/// with an error, at a call the passes do not place. With `readoutDelays`
/// (a readout line's record is ready later than its readout ends, by
/// qudit), the footprint of a definition that returns a measurement is
/// measured at each call, on the call's own lines.
mlir::LogicalResult
wrapCalls(mlir::func::FuncOp function,
          llvm::function_ref<void(ScheduleBlockOp)> writeShape,
          bool readoutDelays) {
  llvm::SmallVector<CallOp> calls;
  function.walk([&](CallOp call) { calls.push_back(call); });
  if (calls.empty())
    return mlir::success();
  auto module = function->getParentOfType<mlir::ModuleOp>();
  llvm::DenseMap<mlir::Operation *, Footprint> footprints;
  mlir::UnitAttr unit = mlir::UnitAttr::get(function.getContext());
  for (CallOp call : calls) {
    if (call.getStartCycles())
      return call.emitError(
                 "this pulse.call states its start already; the schedule "
                 "passes place a call that states none (@")
             << call.getCallee() << ")";
    auto callee =
        module ? module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr())
               : mlir::func::FuncOp();
    if (!callee || callee.isExternal())
      return call.emitError("calls @")
             << call.getCallee() << ", which has no body in this module";
    auto [found, fresh] = footprints.try_emplace(callee.getOperation());
    if (fresh) {
      if (mlir::failed(checkPlaceable(call, callee)))
        return mlir::failure();
      found->second = footprintOf(call, callee, writeShape);
    } else if (readoutDelays && returnsRecord(callee)) [[unlikely]] {
      found->second = footprintOf(call, callee, writeShape);
    }
    const Footprint &footprint = found->second;

    mlir::Location loc = call.getLoc();
    mlir::OpBuilder builder(call);
    llvm::SmallVector<mlir::Value> inputs;
    llvm::SmallVector<unsigned> places;
    for (auto [index, argument] : llvm::enumerate(call.getArgs()))
      if (isLineOrTone(argument.getType())) {
        inputs.push_back(argument);
        places.push_back(static_cast<unsigned>(index));
      }
    auto block = ScheduleBlockOp::create(
        builder, loc, call.getResultTypes(), SchedulePolicy::ASAP, inputs,
        mlir::StringAttr(), /*start_cycles=*/{}, /*duration_cycles=*/{},
        /*period_cycles=*/{});
    auto *inner = new mlir::Block;
    block.getBody().push_back(inner);
    call->replaceAllUsesWith(block->getResults());
    call->moveBefore(inner, inner->end());
    for (unsigned place : places)
      call->setOperand(
          place, inner->addArgument(call->getOperand(place).getType(), loc));
    mlir::OpBuilder inside = mlir::OpBuilder::atBlockEnd(inner);
    YieldOp::create(inside, loc, call->getResults());
    block->setAttr("length_cycles", footprint.length);
    block->setAttr("in_offset_cycles", footprint.in);
    block->setAttr("out_offset_cycles", footprint.out);
    block->setAttr("out_source", footprint.source);
    block->setAttr(kCallPulsesAttr, footprint.pulses);
    block->setAttr(kCallProxyAttr, unit);
  }
  return mlir::success();
}

/// Takes the wrapper `block` away: its call stays where the block was
/// placed, for as long as its definition lasts.
void unwrapCall(ScheduleBlockOp block) {
  mlir::Block &body = block.getBody().front();
  auto call = mlir::cast<CallOp>(body.front());
  if (std::optional<int64_t> start = startCycles(block)) {
    call.setStartCycles(*start);
    call.setDurationCycles(
        block->getAttrOfType<mlir::IntegerAttr>("length_cycles").getInt());
    call.setPeriodCycles(periodCycles(block));
  }
  mlir::Operation *yield = body.getTerminator();
  llvm::SmallVector<mlir::Value> results(yield->getOperands());
  yield->erase();
  mlir::IRRewriter rewriter(block.getContext());
  rewriter.inlineBlockBefore(&body, block, block.getInputs());
  rewriter.replaceOp(block, results);
}

namespace {

/// Per line argument of a function a call runs, where the first operation
/// on it starts and where the last ends, in the function's own time (the
/// loops around an operation at their first and last rounds).
using Spans = llvm::DenseMap<unsigned, std::pair<int64_t, int64_t>>;
using SpanCache = llvm::DenseMap<mlir::Operation *, Spans>;

/// The argument of `callee` that `value` continues, or -1.
int rootArgument(mlir::func::FuncOp callee, mlir::Value value) {
  while (mlir::Value before = linearPredecessor(value))
    value = before;
  auto argument = mlir::dyn_cast<mlir::BlockArgument>(value);
  return argument && argument.getOwner() == &callee.getBody().front()
             ? static_cast<int>(argument.getArgNumber())
             : -1;
}

const Spans &spansOf(mlir::func::FuncOp callee, mlir::ModuleOp module,
                     SpanCache &known) {
  if (auto found = known.find(callee); found != known.end())
    return found->second;
  // Entered before its calls are followed: a function that runs back into
  // itself (pulse-verify refuses it) finds itself here, with no span.
  known.try_emplace(callee);
  Spans spans;
  auto note = [&](mlir::Value line, int64_t first, int64_t last) {
    int arg = rootArgument(callee, line);
    if (arg < 0)
      return;
    auto [it, fresh] =
        spans.try_emplace(static_cast<unsigned>(arg), first, last);
    if (!fresh) {
      it->second.first = std::min(it->second.first, first);
      it->second.second = std::max(it->second.second, last);
    }
  };
  callee.walk([&](mlir::Operation *op) {
    auto call = mlir::dyn_cast<CallOp>(op);
    if (!call && !mlir::isa<DriveOp, ReadoutOp, WaitOp>(op))
      return;
    std::optional<int64_t> start =
        call ? call.getStartCycles() : startCycles(op);
    std::optional<int64_t> duration =
        call ? call.getDurationCycles() : durationCycles(op);
    llvm::ArrayRef<int64_t> periods =
        call ? call.getPeriodCycles() : periodCycles(op);
    if (!start || !duration)
      return;
    int64_t later = 0;
    for (auto [loop, period] : llvm::zip(enclosingLoops(op, callee), periods)) {
      int64_t trips = constantTripCount(loop).value_or(1);
      if (trips <= 0)
        return;
      later += (trips - 1) * period;
    }
    if (!call)
      return note(op->getOperand(0), *start, *start + *duration + later);
    auto target = module.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (!target || target.isExternal())
      return;
    // A copy: following a call inside may grow the cache.
    Spans below = spansOf(target, module, known);
    for (auto [index, argument] : llvm::enumerate(call.getArgs()))
      if (auto span = below.find(static_cast<unsigned>(index));
          span != below.end())
        note(argument, *start + span->second.first,
             *start + span->second.second + later);
  });
  // A sync holds each of its lines until the latest of them is free, so a
  // line the function only syncs is held from the first sync it is in to
  // the last: the caller's operations on it wait as they would for the
  // sync written where the call is.
  llvm::DenseMap<mlir::Value, int64_t> free;
  for (mlir::Operation &op : callee.getBody().front()) {
    if (mlir::isa<DriveOp, ReadoutOp, WaitOp>(op)) {
      std::optional<int64_t> start = startCycles(&op);
      std::optional<int64_t> duration = durationCycles(&op);
      if (start && duration)
        free[op.getResult(0)] = *start + *duration;
    } else if (mlir::isa<SyncOp>(op)) {
      int64_t at = 0;
      for (mlir::Value line : op.getOperands())
        at = std::max(at, free.lookup(line));
      for (mlir::Value line : op.getOperands())
        note(line, at, at);
      for (mlir::Value line : op.getResults())
        free[line] = at;
    }
  }
  return known[callee] = std::move(spans);
}

/// A drive line and tone a function a call runs drives on (the places of
/// its two arguments), and where its first drive on them starts and its
/// last ends.
struct Driven {
  unsigned line, tone;
  int64_t first, last;
};

llvm::SmallVector<Driven, 2> drivenBy(mlir::func::FuncOp callee) {
  llvm::SmallVector<Driven, 2> driven;
  callee.walk([&](DriveOp drive) {
    std::optional<int64_t> start = startCycles(drive);
    std::optional<int64_t> duration = durationCycles(drive);
    int line = rootArgument(callee, drive->getOperand(0));
    int tone = rootArgument(callee, drive->getOperand(2));
    if (!start || !duration || line < 0 || tone < 0)
      return;
    for (Driven &known : driven)
      if (known.line == static_cast<unsigned>(line)) {
        known.first = std::min(known.first, *start);
        known.last = std::max(known.last, *start + *duration);
        return;
      }
    driven.push_back({static_cast<unsigned>(line), static_cast<unsigned>(tone),
                      *start, *start + *duration});
  });
  return driven;
}

/// A readout whose measurement a function a call runs returns: the
/// readout, the places of its line and tone arguments, where it starts and
/// ends, and the places of the results it is returned as (one readout may be
/// returned more than once).
struct Read {
  ReadoutOp op;
  unsigned line, tone;
  llvm::SmallVector<unsigned, 1> results;
  int64_t start, end;
};

/// The readouts whose measurements `callee` returns, by line and start.
llvm::SmallVector<Read, 1> readsOf(mlir::func::FuncOp callee) {
  llvm::SmallVector<Read, 1> reads;
  if (!returnsRecord(callee))
    return reads;
  for (auto [index, handed] : llvm::enumerate(
           callee.getBody().front().getTerminator()->getOperands())) {
    auto readout = handed.getDefiningOp<ReadoutOp>();
    if (!readout || handed != readout.getResult())
      continue;
    // A readout returned again is stood in for once, for every place.
    if (Read *known = llvm::find_if(
            reads, [&](const Read &read) { return read.op == readout; });
        known != reads.end()) {
      known->results.push_back(static_cast<unsigned>(index));
      continue;
    }
    std::optional<int64_t> start = startCycles(readout);
    std::optional<int64_t> duration = durationCycles(readout);
    int line = rootArgument(callee, readout.getLine());
    int tone = rootArgument(callee, readout.getTone());
    if (!start || !duration || line < 0 || tone < 0)
      continue;
    reads.push_back({readout,
                     static_cast<unsigned>(line),
                     static_cast<unsigned>(tone),
                     {static_cast<unsigned>(index)},
                     *start,
                     *start + *duration});
  }
  llvm::sort(reads, [](const Read &a, const Read &b) {
    return std::tie(a.line, a.start) < std::tie(b.line, b.start);
  });
  return reads;
}

/// Replaces `call` by what the pass that places frame changes sees of it: on
/// a line its definition drives on, one drive from its first drive's start
/// to its last one's end at the tone it drives with, and waits where the
/// definition holds the line before and after; on a line it reads out on and
/// returns the measurement of, those readouts at their places, with waits
/// where the definition holds the line between them; a wait on any other
/// line it has operations on; a tone it neither drives with nor reads out
/// at for a returned measurement passes through. A call that states no
/// start passes everything through. Fails, silently, for a call whose
/// results are not the lines and tones it takes and the measurements of
/// its readouts (standInForCalls reports it for a call that returns a
/// measurement).
mlir::LogicalResult standIn(CallOp call, const Spans &spans,
                            llvm::ArrayRef<Driven> driven,
                            llvm::ArrayRef<Read> reads) {
  std::optional<int64_t> start = call.getStartCycles();
  mlir::OpBuilder builder(call);
  mlir::Location loc = call.getLoc();
  mlir::MLIRContext *context = call.getContext();
  auto timed = [&](mlir::Operation *op, int64_t from, int64_t to) {
    setTiming(op, *start + from, to - from, call.getPeriodCycles());
  };
  auto wait = [&](mlir::Value line, int64_t from, int64_t to) {
    mlir::Value count =
        mlir::arith::ConstantIntOp::create(builder, loc, to - from, 64);
    mlir::Value length = DurationFromIntOp::create(
        builder, loc, DurationType::get(context), count);
    auto made = WaitOp::create(builder, loc, line.getType(), line, length);
    timed(made, from, to);
    return made->getResult(0);
  };
  llvm::DenseMap<unsigned, mlir::Value> standing;
  if (start)
    for (const Driven &drive : driven) {
      if (drive.last <= drive.first || drive.line >= call.getArgs().size() ||
          drive.tone >= call.getArgs().size())
        continue;
      mlir::Value line = call.getArgs()[drive.line];
      mlir::Value tone = call.getArgs()[drive.tone];
      auto span = spans.find(drive.line);
      if (span != spans.end() && span->second.first < drive.first)
        line = wait(line, span->second.first, drive.first);
      mlir::Value cycles = mlir::arith::ConstantIntOp::create(
          builder, loc, drive.last - drive.first, 64);
      mlir::Value zero = mlir::arith::ConstantFloatOp::create(
          builder, loc, mlir::Float64Type::get(context), llvm::APFloat(0.0));
      mlir::OperationState shape(loc, "pulse.square");
      shape.addOperands({cycles, zero, zero});
      shape.addTypes({WaveformType::get(context)});
      mlir::Value waveform = builder.create(shape)->getResult(0);
      mlir::OperationState state(loc, "pulse.drive");
      state.addOperands({line, waveform, tone});
      state.addTypes({line.getType(), tone.getType()});
      mlir::Operation *made = builder.create(state);
      timed(made, drive.first, drive.last);
      line = made->getResult(0);
      standing[drive.tone] = made->getResult(1);
      if (span != spans.end() && span->second.second > drive.last)
        line = wait(line, drive.last, span->second.second);
      standing[drive.line] = line;
    }
  llvm::DenseMap<unsigned, mlir::Value> records;
  if (!reads.empty()) [[unlikely]] {
    if (!start)
      return mlir::failure();
    for (size_t first = 0; first < reads.size();) {
      unsigned place = reads[first].line;
      if (place >= call.getArgs().size())
        return mlir::failure();
      mlir::Value line = call.getArgs()[place];
      auto span = spans.find(place);
      int64_t at =
          span != spans.end() ? span->second.first : reads[first].start;
      for (; first < reads.size() && reads[first].line == place; ++first) {
        const Read &read = reads[first];
        if (read.tone >= call.getArgs().size() || read.start < at)
          return mlir::failure();
        if (read.start > at)
          line = wait(line, at, read.start);
        mlir::Value tone = standing.lookup(read.tone);
        if (!tone)
          tone = call.getArgs()[read.tone];
        mlir::Value cycles = mlir::arith::ConstantIntOp::create(
            builder, loc, read.end - read.start, 64);
        mlir::Value zero = mlir::arith::ConstantFloatOp::create(
            builder, loc, mlir::Float64Type::get(context), llvm::APFloat(0.0));
        mlir::OperationState shape(loc, "pulse.square");
        shape.addOperands({cycles, zero, zero});
        shape.addTypes({WaveformType::get(context)});
        ReadoutOp readout = read.op;
        mlir::IRMapping mapping;
        mapping.map(readout.getLine(), line);
        mapping.map(readout.getPulse(), builder.create(shape)->getResult(0));
        mapping.map(readout.getTone(), tone);
        auto made = mlir::cast<ReadoutOp>(builder.clone(*readout, mapping));
        timed(made, read.start, read.end);
        line = made.getUpdatedLine();
        standing[read.tone] = made.getUpdatedTone();
        for (unsigned result : read.results)
          records[result] = made.getResult();
        at = read.end;
      }
      if (span != spans.end() && span->second.second > at)
        line = wait(line, at, span->second.second);
      standing[place] = line;
    }
  }
  // A call's k-th result of a type continues its k-th operand of that type.
  llvm::DenseMap<mlir::Type, llvm::SmallVector<unsigned, 2>> operandsOf;
  for (auto [index, arg] : llvm::enumerate(call.getArgs()))
    operandsOf[arg.getType()].push_back(static_cast<unsigned>(index));
  llvm::DenseMap<mlir::Type, size_t> rankOf;
  llvm::SmallVector<mlir::Value> results;
  for (mlir::OpResult result : call->getResults()) {
    if (mlir::isa<MeasurementType>(result.getType())) [[unlikely]] {
      mlir::Value record = records.lookup(result.getResultNumber());
      if (!record)
        return mlir::failure();
      results.push_back(record);
      continue;
    }
    auto &operands = operandsOf[result.getType()];
    size_t rank = rankOf[result.getType()]++;
    if (!isLineOrTone(result.getType()) || rank >= operands.size())
      return mlir::failure();
    unsigned arg = operands[rank];
    mlir::Value value = call.getArgs()[arg];
    if (auto made = standing.find(arg); made != standing.end()) {
      results.push_back(made->second);
      continue;
    }
    auto span = spans.find(arg);
    if (start && isLine(value.getType()) && span != spans.end() &&
        span->second.second > span->second.first)
      value = wait(value, span->second.first, span->second.second);
    results.push_back(value);
  }
  call->replaceAllUsesWith(results);
  call->erase();
  return mlir::success();
}

} // namespace

/// In `standing`, a copy of a module with calls: each call of a function
/// that is not itself called is replaced by what stands for it on its lines
/// and tones (standIn), and the functions calls run are taken out. For the
/// pass that places frame changes, which then sees where each tone is free
/// without the definitions' operations. False where a call cannot be stood
/// in for; a failure, with an error, where that call returns a measurement:
/// without its readout, a phase or frequency change that a branch on the
/// measurement makes would be placed before the measurement exists.
mlir::FailureOr<bool> standInForCalls(mlir::ModuleOp standing) {
  SpanCache spans;
  llvm::SmallVector<CallOp> calls;
  llvm::SetVector<mlir::Operation *> callees;
  standing.walk([&](CallOp call) {
    calls.push_back(call);
    if (auto target =
            standing.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr()))
      callees.insert(target);
  });
  struct Pulses {
    llvm::SmallVector<Driven, 2> driven;
    llvm::SmallVector<Read, 1> reads;
  };
  llvm::DenseMap<mlir::Operation *, Pulses> pulses;
  for (CallOp call : calls) {
    auto target =
        standing.lookupSymbol<mlir::func::FuncOp>(call.getCalleeAttr());
    if (!target || target.isExternal())
      return false;
    if (callees.contains(call->getParentOfType<mlir::func::FuncOp>()))
      continue;
    auto [found, fresh] = pulses.try_emplace(target.getOperation());
    if (fresh)
      found->second = {drivenBy(target), readsOf(target)};
    if (mlir::failed(standIn(call, spansOf(target, standing, spans),
                             found->second.driven, found->second.reads))) {
      // A call that is not placed is refused by pulse-verify.
      if (!returnsRecord(target) || !call.getStartCycles())
        return false;
      return call.emitError("the phase and frequency changes around this "
                            "pulse.call of @")
             << call.getCallee()
             << " cannot be placed: it returns a measurement, and its "
                "readouts cannot be stood in for where it is placed";
    }
  }
  for (mlir::Operation *callee : callees)
    callee->erase();
  return true;
}

} // namespace pulse
