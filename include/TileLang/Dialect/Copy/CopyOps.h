//===- CopyOps.h - Copy dialect ops ----------------------------*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TILELANG_DIALECT_COPY_OPS_H
#define TILELANG_DIALECT_COPY_OPS_H

#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/Dialect.h"
#include "mlir/IR/OpDefinition.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

//===----------------------------------------------------------------------===//
// TileLang dialect
//===----------------------------------------------------------------------===//

#include "TileLang/Dialect/Copy/CopyOpsDialect.h.inc"

//===----------------------------------------------------------------------===//
// Copy operations
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "TileLang/Dialect/Copy/CopyOps.h.inc"

#endif // TILELANG_DIALECT_COPY_OPS_H
