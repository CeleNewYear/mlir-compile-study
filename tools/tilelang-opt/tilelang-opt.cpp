//===- tilelang-opt.cpp - TileLang optimizer driver ------------*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Main entry point for the TileLang optimizer.  Parses MLIR input, applies
// the requested passes, and prints the result.
//
// When you add a new TileLang dialect or pass:
//   1. Register it in main() below (one line for the dialect, one for passes).
//   2. That's it — the library is auto-linked via CMake's TILELANG_LIBS
//      global property. No CMakeLists changes needed in the tools directory.
//
//===----------------------------------------------------------------------===//

#include "TileLang/Dialect/Copy/CopyOps.h"
#include "TileLang/Passes/Passes.h"

#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/Dialect/Linalg/IR/Linalg.h"
#include "mlir/Dialect/Math/IR/Math.h"
#include "mlir/Dialect/MemRef/IR/MemRef.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir/IR/DialectRegistry.h"
#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/OwningOpRef.h"
#include "mlir/Parser/Parser.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Support/FileUtilities.h"
#include "mlir/Tools/ParseUtilities.h"
#include "mlir/Transforms/Passes.h"
#include "llvm/Support/CommandLine.h"
#include "llvm/Support/InitLLVM.h"
#include "llvm/Support/SourceMgr.h"
#include "llvm/Support/ToolOutputFile.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;

// ---------------------------------------------------------------------------
// CLI options
// ---------------------------------------------------------------------------
static llvm::cl::opt<std::string>
    InputFilename(llvm::cl::Positional,
                  llvm::cl::desc("<input .mlir file>"),
                  llvm::cl::Required);

static llvm::cl::opt<std::string>
    OutputFilename("o",
                   llvm::cl::desc("Output filename"),
                   llvm::cl::value_desc("filename"),
                   llvm::cl::init("-"));

static llvm::cl::opt<bool>
    VerifyPasses("verify-passes",
                 llvm::cl::desc("Run verifier after each pass"),
                 llvm::cl::init(true));

// ---------------------------------------------------------------------------
// Dialect registration
// ---------------------------------------------------------------------------
/// Register all dialects that tilelang-opt should know about.
/// Add new dialects here as the project grows.
static void registerAllDialects(DialectRegistry &registry) {
  // ---- Standard MLIR dialects for full operator pipeline ----
  registry.insert<mlir::arith::ArithDialect>();       // scalar integer/float ops
  registry.insert<mlir::func::FuncDialect>();         // function abstraction
  registry.insert<mlir::linalg::LinalgDialect>();     // structured compute ops
  registry.insert<mlir::math::MathDialect>();         // math intrinsics
  registry.insert<mlir::memref::MemRefDialect>();     // memory buffers
  registry.insert<mlir::scf::SCFDialect>();           // control flow (for/while)

  // ---- TileLang dialects ----
  registry.insert<mlir::tilelang::TilelangDialect>(); // copy, (future) matmul...
}

/// Register all passes.
/// Add new TileLang passes here.
static void registerAllPasses() {
  // Built-in MLIR passes.
  mlir::registerTransformsPasses();

  // TileLang passes.
  mlir::tilelang::registerAllPasses();

  // Add more pass registrations here, e.g.:
  // mlir::tilelang::registerCopyLoweringPass();
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
  llvm::InitLLVM y(argc, argv);

  // Set up the registry and context.
  DialectRegistry registry;
  registerAllDialects(registry);

  MLIRContext ctx(registry);
  ctx.allowUnregisteredDialects(true);

  // Register passes.
  registerAllPasses();

  // Register CLI options from MLIR infrastructure.
  registerMLIRContextCLOptions();
  PassPipelineCLParser passPipeline("", "compiler passes to run", "p");

  llvm::cl::ParseCommandLineOptions(argc, argv, "TileLang optimizer\n");

  // Parse input file.
  ParserConfig config(&ctx);
  auto module = parseSourceFile<ModuleOp>(InputFilename, config);
  if (!module) {
    llvm::errs() << "Error: failed to parse input file\n";
    return 1;
  }

  // Set up the pass manager and run passes.
  PassManager pm(&ctx);
  if (VerifyPasses)
    pm.enableVerifier(true);

  if (passPipeline.hasAnyOccurrences()) {
    auto errorHandler = [&](const Twine &msg) {
      llvm::errs() << msg << "\n";
      return failure();
    };
    if (failed(passPipeline.addToPipeline(pm, errorHandler))) {
      llvm::errs() << "Error: failed to add passes from -p flag\n";
      return 1;
    }
  }

  if (failed(pm.run(*module))) {
    llvm::errs() << "Error: pass pipeline failed\n";
    return 1;
  }

  // Write output.
  std::string error;
  auto output = openOutputFile(OutputFilename, &error);
  if (!output) {
    llvm::errs() << error << "\n";
    return 1;
  }

  module->print(output->os());
  output->keep();

  return 0;
}
