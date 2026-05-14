//===- TileLang Passes ---------------------------------------------------===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TILELANG_PASSES_H
#define TILELANG_PASSES_H

#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassRegistry.h"

namespace mlir {
namespace tilelang {

/// Register all TileLang passes.
void registerAllPasses();

} // namespace tilelang
} // namespace mlir

#endif // TILELANG_PASSES_H
