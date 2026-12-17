// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

// Two variants of the analyses and of the passes that use them.
//
// A module that holds a coupling line says so with the unit attribute
// `pulse.coupling_lines`. A pass asks that of the module once
// (`saysCouplingLines`) and hands a module that says so to the variant of
// itself that knows the ops of a coupling line. That variant is the same
// source compiled a second time with PULSE_COUPLED defined to 1. What only
// the second variant has is under `#if PULSE_COUPLED`, so the first variant
// holds, past the test that hands such a module over, almost none of the code
// for a coupling line: a few predicates both variants share name its type
// (isLinearPulseType counts it as a line). Inside such a block a test for a
// coupling line may also be written `kCoupled && ...`, which is true there.
//
// The analysis headers put their contents between PULSE_VARIANT_OPEN and
// PULSE_VARIANT_CLOSE, which are empty in the first variant and the
// namespace `coupled` in the second: the two variants of an inline function
// are two functions. With PULSE_COUPLED 1 the namespace is inline, for a
// source compiled whole as the second variant. With PULSE_COUPLED 2 it is
// not, for a source that holds both and names the second `coupled::`; such
// a source includes a header once for each (the headers that allow it have
// a guard per variant).

// Include after the Pulse dialect type headers.

#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/Support/StorageUniquer.h"

#ifndef PULSE_COUPLED
#define PULSE_COUPLED 0
#endif

#undef PULSE_VARIANT_OPEN
#undef PULSE_VARIANT_CLOSE
#if PULSE_COUPLED == 1
#define PULSE_VARIANT_OPEN inline namespace coupled {
#define PULSE_VARIANT_CLOSE }
#elif PULSE_COUPLED == 2
#define PULSE_VARIANT_OPEN namespace coupled {
#define PULSE_VARIANT_CLOSE }
#else
#define PULSE_VARIANT_OPEN
#define PULSE_VARIANT_CLOSE
#endif

#ifndef CUDAQ_PULSE_ANALYSIS_VARIANT_H
#define CUDAQ_PULSE_ANALYSIS_VARIANT_H

namespace pulse {

/// Why a module that holds a coupling line has no operator program (its
/// qop, cudm and llvm forms, an emulation): the operator dialect has no
/// term for a pulse on one. pulse.simulate maps such pulses with the
/// quantum system (runtime/_coupled.py), on this refusal.
inline constexpr char kNoOperatorProgram[] =
    "this program holds a coupling line, which its operator program (the "
    "qop, cudm and llvm forms) and an emulation do not hold yet; "
    "pulse.simulate simulates it";

/// The module attribute of a module that holds a coupling line.
inline constexpr llvm::StringLiteral kCouplingLinesAttr =
    "pulse.coupling_lines";

/// The attribute of the `pulse.tone` of a coupling line of two qudits whose
/// coupling's operator turns (a pump): `array<i64: a, scale a, b, scale b>`,
/// the line's qudits and the level change the operator makes of each, signed
/// so that a phase change x of a qudit's drive tone turns the pump tone by
/// scale * x from the change's place on the timeline (the lowering to the
/// simulator counts them, PulseToQOp.cpp).
inline constexpr llvm::StringLiteral kCouplingToneAttr = "pulse.coupling_tone";

/// The unit attribute of a phase or frequency change of a drive tone that a
/// coupling line's tone follows, which the decoder sets: the change counts
/// for the pump from where the program places it, so pulse-fold-phases
/// leaves it in place and the tone changes pass places it where its line is.
inline constexpr llvm::StringLiteral kFollowedAttr = "pulse.followed";

/// On such a change in a kept loop that the tone changes pass cannot place
/// where the loop's rounds written out place it, at one time in each round:
/// why, which simulating a pump that follows it gives in its refusal.
inline constexpr llvm::StringLiteral kUnplacedAttr = "pulse.unplaced";

/// Whether a context of the process has registered the type and ops of
/// coupling lines (PulseDialect::addCouplingLines, CouplingLinesDialect.cpp).
/// Until one has, no module holds one, and saysCouplingLines asks nothing of
/// the module or its context. Read and written with relaxed atomic
/// builtins: a load of the byte, inlined wherever it is asked.
extern bool couplingLinesRegistered;

/// Whether the module `module` says that it holds a coupling line. Only a
/// context that registers their type can hold one (CouplingLines.h), which a
/// look-up by type id answers without searching the module's attributes
/// by name.
inline bool saysCouplingLines(mlir::ModuleOp module) {
  if (!__atomic_load_n(&couplingLinesRegistered, __ATOMIC_RELAXED)) [[likely]]
    return false;
  if (!module->getContext()->getTypeUniquer().isSingletonStorageInitialized(
          mlir::TypeID::get<CouplingLineType>())) [[likely]]
    return false;
  return module->hasAttr(kCouplingLinesAttr);
}

/// Whether the module `op` is in says that it holds a coupling line.
inline bool saysCouplingLines(mlir::Operation *op) {
  if (!__atomic_load_n(&couplingLinesRegistered, __ATOMIC_RELAXED)) [[likely]]
    return false;
  auto module = mlir::dyn_cast<mlir::ModuleOp>(op);
  if (!module)
    module = op->getParentOfType<mlir::ModuleOp>();
  return module && saysCouplingLines(module);
}

/// Whether the module `module` says that it takes a move line (its unit
/// attribute pulse.moves). Only a context that registers coupling lines
/// registers move lines (CouplingLines.h), so until one has, nothing is
/// asked of the module.
inline bool saysMoveLines(mlir::ModuleOp module) {
  if (!__atomic_load_n(&couplingLinesRegistered, __ATOMIC_RELAXED)) [[likely]]
    return false;
  return module->hasAttr("pulse.moves");
}

/// Whether `module` holds a coupling line. The attribute says that one was
/// made; a walk, made only for a module with the attribute, says whether it
/// is still there (a line fetched and never used is dropped as unused): an
/// op that gives one.
inline bool holdsCouplingLine(mlir::ModuleOp module) {
  if (!saysCouplingLines(module)) [[likely]]
    return false;
  return module
      ->walk([](mlir::Operation *op) {
        for (mlir::Type type : op->getResultTypes())
          if (mlir::isa<CouplingLineType>(type))
            return mlir::WalkResult::interrupt();
        return mlir::WalkResult::advance();
      })
      .wasInterrupted();
}

/// What a pass refused of the kernel, for the caller that reports the
/// pass's failure: a code, so that it need not read the diagnostics' text.
/// The pass sets it where it emits the error; the caller takes it and sets
/// it back when it reports a failure.
enum class Refusal { None, ComplexWaveform, NotSimulated };
inline thread_local Refusal lastRefusal = Refusal::None;

} // namespace pulse

#endif // CUDAQ_PULSE_ANALYSIS_VARIANT_H

// Whether this variant knows the ops of a coupling line.
#if PULSE_COUPLED == 0
#ifndef CUDAQ_PULSE_ANALYSIS_VARIANT_PLAIN
#define CUDAQ_PULSE_ANALYSIS_VARIANT_PLAIN
namespace pulse {
inline constexpr bool kCoupled = false;
} // namespace pulse
#endif
#else
#ifndef CUDAQ_PULSE_ANALYSIS_VARIANT_COUPLED
#define CUDAQ_PULSE_ANALYSIS_VARIANT_COUPLED
namespace pulse {
PULSE_VARIANT_OPEN
inline constexpr bool kCoupled = true;
PULSE_VARIANT_CLOSE
} // namespace pulse
#endif
#endif
