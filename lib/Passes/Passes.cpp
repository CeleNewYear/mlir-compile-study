//===- Passes.cpp - TileLang pass registration ------------------*- C++ -*-===//

#include "TileLang/Passes/Passes.h"

using namespace mlir;
using namespace mlir::tilelang;

void mlir::tilelang::registerAllPasses() {
  // Stub — register individual passes here as they are created.
  // Example:
  //   mlir::registerPass([]() -> std::unique_ptr<mlir::Pass> {
  //     return std::make_unique<CopyLoweringPass>();
  //   });
}
