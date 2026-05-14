//===- TileLangBase.td - Shared definitions for TileLang dialect -*- tablegen -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file defines the shared TileLang dialect, type constraints, and
// common utilities used across all TileLang operations (copy, matmul, etc.).
//
//===----------------------------------------------------------------------===//

#ifndef TILELANG_BASE
#define TILELANG_BASE

include "mlir/IR/OpBase.td"

//===----------------------------------------------------------------------===//
// TileLang Dialect
//===----------------------------------------------------------------------===//

def Tilelang_Dialect : Dialect {
  let name = "tilelang";
  let cppNamespace = "::mlir::tilelang";
  let description = [{
    The TileLang dialect provides a collection of operations for tile-based
    computation, including `copy` (data movement with type conversion and
    reshaping), and future operations like matmul, convolution, etc.

    Supported container types: memref and vector (not tensor).
    Supported element types: all floating point and integer types.

    Operations:
    - tilelang.copy: copy data between containers with optional type conversion
                     and reshaping.
    - (future) tilelang.matmul: matrix multiplication on tiles.
    - (future) tilelang.conv: convolution on tiles.
  }];

}

//===----------------------------------------------------------------------===//
// Type Constraints
//===----------------------------------------------------------------------===//

// Accepts any memref type (any rank, any element type).
def AnyMemRefType : Type<Or<[
    MemRefOf<[AnyType]>.predicate,
  ]>, "memref">;

// Accepts any vector type (any rank, any element type).
def AnyVectorType : Type<Or<[
    VectorOfAnyRankOf<[AnyType]>.predicate,
  ]>, "vector">;

// Accepts memref or vector types.
def AnyMemRefOrVector : Type<Or<[
    AnyMemRefType.predicate,
    AnyVectorType.predicate,
  ]>, "memref or vector">;

// Element type constraint: all floating-point and integer types.
def AnyNumberElementType : AnyTypeOf<[
    AnyFloat,
    AnySignlessInteger,
    AnySignedInteger,
    AnyUnsignedInteger,
  ]>;

// Shaped type with numeric elements.
def AnyNumberShaped : ShapedContainerType<
    [AnyNumberElementType], And<[
      Or<[AnyMemRefType.predicate,
          AnyVectorType.predicate]>]>, "container with numeric elements">;

#endif // TILELANG_BASE
