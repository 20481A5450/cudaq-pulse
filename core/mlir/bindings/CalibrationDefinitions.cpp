//===- CalibrationDefinitions.cpp - A system file's definitions -----------===//
//
// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
//===----------------------------------------------------------------------===//

#include "CalibrationDefinitions.h"
#include "ContextDialects.h"

#include <nanobind/stl/map.h>
#include <nanobind/stl/string.h>

#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/Diagnostics.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/SymbolTable.h"
#include "mlir/IR/Verifier.h"
#include "mlir/Parser/Parser.h"

#include "llvm/Support/raw_ostream.h"

#include <cstdio>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// clang-format off
#include "cudaq-pulse/Dialect/Pulse/PulseDialect.h.inc"
#include "cudaq-pulse/Dialect/Pulse/PulseEnums.h.inc"

#define GET_TYPEDEF_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseTypes.h.inc"
#include "cudaq-pulse/Dialect/Pulse/CouplingLineType.h"

#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseAttrs.h"
#include "cudaq-pulse/Dialect/Pulse/PulseOps.h.inc"
#define GET_OP_CLASSES
#include "cudaq-pulse/Dialect/Pulse/PulseCallOp.h.inc"
// clang-format on

#include "cudaq-pulse/Transforms/Definitions.h"

namespace nb = nanobind;

namespace cudaq_pulse {
namespace {

using Definitions = std::map<std::string, std::string>;

/// A context of the calling thread's own, with the dialects a module of a
/// compiled kernel has, and the errors emitted in it.
struct Scratch {
  Scratch()
      : context(sharedContextDialects(),
                mlir::MLIRContext::Threading::DISABLED),
        handler(&context, [this](mlir::Diagnostic &diagnostic) {
          if (diagnostic.getSeverity() == mlir::DiagnosticSeverity::Error)
            errors += "\n  " + diagnostic.str();
          return mlir::success();
        }) {
    context.loadAllAvailableDialects();
  }
  /// The errors emitted since the last call, and none kept.
  std::string taken() { return std::exchange(errors, std::string()); }

  mlir::MLIRContext context;
  std::string errors;
  mlir::ScopedDiagnosticHandler handler;
};

std::string shown(double value) {
  char text[32];
  std::snprintf(text, sizeof text, "%.15g", value);
  return text;
}

std::string printed(mlir::TypeRange types) {
  std::string text;
  llvm::raw_string_ostream os(text);
  os << "(";
  llvm::interleaveComma(types, os);
  os << ")";
  return text;
}

/// The function of the module of a definition's text, or the reason there
/// is none.
mlir::func::FuncOp definitionOf(mlir::ModuleOp module, std::string &why) {
  mlir::func::FuncOp found;
  for (mlir::Operation &op : *module.getBody()) {
    auto function = mlir::dyn_cast<mlir::func::FuncOp>(op);
    if (!function) {
      why = "holds a '" + op.getName().getStringRef().str() +
            "'; the module of a definition holds its one function";
      return {};
    }
    if (found) {
      why = "holds two functions; the module of a definition holds its one "
            "function";
      return {};
    }
    found = function;
  }
  if (!found)
    why = "holds no function; the module of a definition holds its one "
          "function";
  return found;
}

/// Per definition, by name, why it is not a definition the callee step
/// takes, or "" for one it takes: its text parses and verifies as a module
/// that holds one function, which states no other clock than `clockGHz`
/// and which makeCallee takes with both lines of each of its qudits.
std::map<std::string, std::string> checkDefinitions(const Definitions &given,
                                                    double clockGHz) {
  Scratch scratch;
  std::map<std::string, std::string> found;
  for (const auto &[name, text] : given) {
    std::string &why = found[name];
    auto module =
        mlir::parseSourceString<mlir::ModuleOp>(text, &scratch.context);
    if (!module) {
      why = "is not a module of the Pulse dialect:" + scratch.taken();
      continue;
    }
    mlir::func::FuncOp definition = definitionOf(*module, why);
    if (!definition)
      continue;
    if (auto system = pulse::controlSystemOf(*module);
        system && system.clockGHz() != clockGHz) {
      why = "is scheduled on a clock of " + shown(system.clockGHz()) +
            " GHz, and the quantum system's program clock is " +
            shown(clockGHz) + " GHz";
      continue;
    }
    mlir::OwningOpRef<mlir::ModuleOp> into =
        mlir::ModuleOp::create(mlir::UnknownLoc::get(&scratch.context));
    if (mlir::failed(pulse::makeCallee(definition, name, {}, *into))) {
      why = "is not a definition:" + scratch.taken();
      continue;
    }
    if (mlir::failed(mlir::verify(*into)))
      why = "makes a callee that does not verify:" + scratch.taken();
  }
  return found;
}

/// `text`, a module whose pulse.call ops may name definitions of `given`
/// that it does not hold, with the callee of each such definition in it and
/// those calls running it; "" for a module that has no such call.
std::string resolveDefinitions(const std::string &text,
                               const Definitions &given) {
  Scratch scratch;
  mlir::ParserConfig config(&scratch.context, /*verifyAfterParse=*/false);
  auto module = mlir::parseSourceString<mlir::ModuleOp>(text, config);
  if (!module)
    throw std::invalid_argument("load: cannot read the module" +
                                scratch.taken());
  std::map<std::string, std::vector<pulse::CallOp>> calls;
  {
    mlir::SymbolTable symbols(*module);
    module->walk([&](pulse::CallOp call) {
      auto held = symbols.lookup<mlir::func::FuncOp>(call.getCallee());
      if (!held || held.isExternal())
        calls[call.getCallee().str()].push_back(call);
    });
  }
  if (calls.empty())
    return {};
  std::vector<mlir::OwningOpRef<mlir::ModuleOp>> read;
  for (auto &[name, sites] : calls) {
    std::string caller =
        sites.front()->getParentOfType<mlir::func::FuncOp>().getSymName().str();
    auto found = given.find(name);
    if (found == given.end()) {
      std::string names;
      for (const auto &entry : given)
        names += (names.empty() ? "" : ", ") + entry.first;
      throw std::invalid_argument(
          "load: " + caller + " calls @" + name +
          ", which is neither a function of the module nor a definition of "
          "the quantum system (its definitions: " +
          names + ")");
    }
    read.push_back(mlir::parseSourceString<mlir::ModuleOp>(found->second,
                                                           &scratch.context));
    std::string why;
    mlir::func::FuncOp definition =
        read.back() ? definitionOf(*read.back(), why) : mlir::func::FuncOp();
    mlir::FailureOr<mlir::func::FuncOp> callee = mlir::failure();
    if (definition)
      callee = pulse::makeCallee(definition, name, {}, *module);
    if (mlir::failed(callee))
      throw std::invalid_argument("load: the definition " + name + " " +
                                  (why.empty() ? "is not one:" : why) +
                                  scratch.taken());
    mlir::FunctionType type = callee->getFunctionType();
    for (pulse::CallOp call : sites) {
      if (mlir::TypeRange(type.getInputs()) != call.getArgs().getTypes() ||
          mlir::TypeRange(type.getResults()) != call->getResultTypes())
        throw std::invalid_argument(
            "load: " + caller + " calls @" + name + " with " +
            printed(call.getArgs().getTypes()) + " and takes " +
            printed(call->getResultTypes()) +
            " from it; its definition runs as @" + callee->getSymName().str() +
            ", which takes " + printed(type.getInputs()) + " and returns " +
            printed(type.getResults()));
      call.setCalleeAttr(
          mlir::FlatSymbolRefAttr::get(&scratch.context, callee->getSymName()));
    }
    if (auto declared = module->lookupSymbol<mlir::func::FuncOp>(name);
        declared && declared.isExternal() &&
        declared.symbolKnownUseEmpty(*module))
      declared.erase();
  }
  if (mlir::failed(mlir::verify(*module)))
    throw std::invalid_argument(
        "load: the module with the definitions it calls does not verify:" +
        scratch.taken());
  std::string out;
  llvm::raw_string_ostream os(out);
  module->print(os, mlir::OpPrintingFlags().assumeVerified());
  return out;
}

} // namespace

void registerCalibrationDefinitions(nb::module_ &m) {
  m.def(
      "check_definitions",
      [](const Definitions &given, double clockGHz) {
        nb::gil_scoped_release release;
        return checkDefinitions(given, clockGHz);
      },
      nb::arg("definitions"), nb::arg("clock_ghz"),
      "Per definition of a system file's calibrations, by name, why the "
      "callee step does not take it, or an empty string");
  m.def(
      "resolve_definitions",
      [](nb::bytes module, const Definitions &given) {
        std::string text(module.c_str(), module.size());
        std::string out;
        {
          nb::gil_scoped_release release;
          out = resolveDefinitions(text, given);
        }
        return nb::bytes(out.data(), out.size());
      },
      nb::arg("module"), nb::arg("definitions"),
      "The module with the callee of each definition it calls by name and "
      "does not hold; empty for a module that calls none");
}

} // namespace cudaq_pulse
