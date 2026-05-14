//===- CopyOps.td - Copy dialect operation definitions -----*- tablegen -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#ifndef TILELANG_COPY_OPS
#define TILELANG_COPY_OPS

include "TileLang/Dialect/TileLangBase.td"
include "mlir/Interfaces/SideEffectInterfaces.td"

//===----------------------------------------------------------------------===//
// CopyOp
//===----------------------------------------------------------------------===//

def CopyOp : Op<Tilelang_Dialect, "copy", [Pure]> {
  let summary = "copy data from source to destination";
  let description = [{
    The `copy` operation copies data from a source container to a destination
    container. The source and destination can have different types (including
    different floating-point formats like fp8, fp16, bf16, fp32, fp64, and
    integers) and different ranks, as long as the total number of elements
    is the same.

    Both source and destination must be either `memref` or `vector` types.
    Tensor types are not supported.

    Two forms are supported:

    **1. SSA form with result (creates a new value):**
    ```mlir
    %d = tilelang.copy src = %s : memref<2x3xf32>, dst = memref<6xf32>
    // %d is the result of the copy (a new SSA value)
    ```

    **2. In-place form (writes into an existing buffer):**
    ```mlir
    %buf = memref.alloc() : memref<6xf32>
    tilelang.copy src = %s : memref<2x3xf32>, dst = %buf : memref<6xf32>
    // Writes source data into the existing %buf, no return value
    ```
  }];

  let arguments = (ins AnyMemRefOrVector:$src,
                       Optional<AnyMemRefOrVector>:$dst_operand);
  let results = (outs Optional<AnyMemRefOrVector>:$dst_result);

  let builders = [
    /// Build a CopyOp with a result (SSA form).
    OpBuilder<(ins "Type":$dstType, "Value":$src), [{
      build($_builder, $_state, /*dst_result=*/dstType, /*src=*/src,
            /*dst_operand=*/Value());
    }]>,

    /// Build a CopyOp with an existing dst operand (in-place form).
    OpBuilder<(ins "Value":$src, "Value":$dst), [{
      build($_builder, $_state, /*dst_result=*/Type(), /*src=*/src,
            /*dst_operand=*/dst);
    }]>
  ];

  let hasCustomAssemblyFormat = 1;
  let hasVerifier = 1;
}

#endif // TILELANG_COPY_OPS
