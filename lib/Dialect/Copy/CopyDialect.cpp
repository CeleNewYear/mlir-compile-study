//===- CopyDialect.cpp - Copy dialect implementation ------------*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TileLang/Dialect/Copy/CopyOps.h"
#include "mlir/IR/DialectImplementation.h"

using namespace mlir;
using namespace mlir::tilelang;

#include "TileLang/Dialect/Copy/CopyOpsDialect.cpp.inc"

//===----------------------------------------------------------------------===//
// TileLang dialect initialization
//===----------------------------------------------------------------------===//

void TilelangDialect::initialize() {
  addOperations<
#define GET_OP_LIST
#include "TileLang/Dialect/Copy/CopyOps.cpp.inc"
      >();
}
