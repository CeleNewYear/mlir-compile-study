//===- Analysis.h - TileLang IR analysis -------------------------*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Analysis utilities for TileLang IR.
//
//===----------------------------------------------------------------------===//

#ifndef TILELANG_ALGORITHM_ANALYSIS_H
#define TILELANG_ALGORITHM_ANALYSIS_H

#include "mlir/IR/Operation.h"
#include <cstdint>

namespace mlir {
namespace tilelang {

/// Count the number of TileLang operations in a region.
int64_t countTileLangOps(Operation *op);

/// Check if an operation belongs to the TileLang dialect.
bool isTileLangOp(Operation *op);

} // namespace tilelang
} // namespace mlir

#endif // TILELANG_ALGORITHM_ANALYSIS_H
