//===- copy-gen.cpp - Generate example MLIR with copy ops ------*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This tool generates example MLIR modules using the Copy dialect and prints
// them to stdout. It is useful for testing and demonstrating the copy op.
//
//===----------------------------------------------------------------------===//

#include "TileLang/Dialect/Copy/CopyOps.h"
#include "mlir/Dialect/Func/IR/FuncOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinOps.h"
#include "mlir/IR/MLIRContext.h"
#include "llvm/Support/raw_ostream.h"

using namespace mlir;
using namespace mlir::tilelang;

/// Create a function with a source operand and a copy op (SSA form) inside.
static void emitSSAExample(OpBuilder &builder, const char *funcName,
                           Type srcType, Type dstType) {
  auto loc = UnknownLoc::get(builder.getContext());
  auto module = ModuleOp::create(loc);

  builder.setInsertionPointToStart(module.getBody());

  // Function taking source as argument, returns dst
  auto funcType = builder.getFunctionType({srcType}, {dstType});
  auto func = builder.create<mlir::func::FuncOp>(loc, funcName, funcType);
  auto *block = func.addEntryBlock();
  builder.setInsertionPointToStart(block);

  // The source is the block argument
  Value src = block->getArgument(0);

  // SSA form: create copy with result
  auto copy = builder.create<CopyOp>(loc, dstType, src);
  builder.create<mlir::func::ReturnOp>(loc, ValueRange{copy.getDstResult()});

  module->print(llvm::outs());
  llvm::outs() << "\n// -----\n\n";
}

/// Create a function demonstrating in-place copy (dst is an existing buffer).
/// Function takes both src and dst as arguments, returns void.
static void emitInPlaceExample(OpBuilder &builder, const char *funcName,
                               Type srcType, Type dstType) {
  auto loc = UnknownLoc::get(builder.getContext());
  auto module = ModuleOp::create(loc);

  builder.setInsertionPointToStart(module.getBody());

  // Function takes both src and dst, returns nothing
  auto funcType = builder.getFunctionType({srcType, dstType}, {});
  auto func = builder.create<mlir::func::FuncOp>(loc, funcName, funcType);
  auto *block = func.addEntryBlock();
  builder.setInsertionPointToStart(block);

  Value src = block->getArgument(0);
  Value dstBuf = block->getArgument(1);

  // In-place form: copy into existing buffer (no return value)
  builder.create<CopyOp>(loc, src, dstBuf);
  builder.create<mlir::func::ReturnOp>(loc, ValueRange{});

  module->print(llvm::outs());
  llvm::outs() << "\n// -----\n\n";
}

/// Emit an SSA-style function with memref.
static void emitMemrefSSA(OpBuilder &builder, const char *funcName,
                          ArrayRef<int64_t> srcShape, Type srcElemType,
                          ArrayRef<int64_t> dstShape, Type dstElemType) {
  auto srcType = MemRefType::get(srcShape, srcElemType);
  auto dstType = MemRefType::get(dstShape, dstElemType);
  emitSSAExample(builder, funcName, srcType, dstType);
}

/// Emit an SSA-style function with vector.
static void emitVectorSSA(OpBuilder &builder, const char *funcName,
                          ArrayRef<int64_t> srcShape, Type srcElemType,
                          ArrayRef<int64_t> dstShape, Type dstElemType) {
  auto srcType = VectorType::get(srcShape, srcElemType);
  auto dstType = VectorType::get(dstShape, dstElemType);
  emitSSAExample(builder, funcName, srcType, dstType);
}

/// Emit an in-place function with memref.
static void emitMemrefInPlace(OpBuilder &builder, const char *funcName,
                              ArrayRef<int64_t> srcShape, Type srcElemType,
                              ArrayRef<int64_t> dstShape, Type dstElemType) {
  auto srcType = MemRefType::get(srcShape, srcElemType);
  auto dstType = MemRefType::get(dstShape, dstElemType);
  emitInPlaceExample(builder, funcName, srcType, dstType);
}

/// Emit an in-place function with vector.
static void emitVectorInPlace(OpBuilder &builder, const char *funcName,
                              ArrayRef<int64_t> srcShape, Type srcElemType,
                              ArrayRef<int64_t> dstShape, Type dstElemType) {
  auto srcType = VectorType::get(srcShape, srcElemType);
  auto dstType = VectorType::get(dstShape, dstElemType);
  emitInPlaceExample(builder, funcName, srcType, dstType);
}

int main() {
  MLIRContext ctx;
  ctx.getOrLoadDialect<TilelangDialect>();
  ctx.getOrLoadDialect<mlir::func::FuncDialect>();

  OpBuilder builder(&ctx);

  //===----------------------------------------------------------------===//
  // SSA Form Examples (copy returns a new value)
  //===----------------------------------------------------------------===//

  // Example 1: Same type, same rank (vector f32)
  emitVectorSSA(builder, "ssa_same_type_same_rank",
                /*srcShape=*/{4, 8}, builder.getF32Type(),
                /*dstShape=*/{4, 8}, builder.getF32Type());

  // Example 2: Different rank (memref 2D to 1D, same f32)
  emitMemrefSSA(builder, "ssa_2d_to_1d_memref",
                /*srcShape=*/{2, 3}, builder.getF32Type(),
                /*dstShape=*/{6}, builder.getF32Type());

  // Example 3: Type conversion fp32 to fp16 (memref, same rank)
  emitMemrefSSA(builder, "ssa_fp32_to_fp16",
                /*srcShape=*/{4, 8}, builder.getF32Type(),
                /*dstShape=*/{4, 8}, builder.getF16Type());

  // Example 4: fp64 to fp32 (vector)
  emitVectorSSA(builder, "ssa_fp64_to_fp32",
                /*srcShape=*/{8}, builder.getF64Type(),
                /*dstShape=*/{8}, builder.getF32Type());

  // Example 5: bf16 to fp32 (vector)
  emitVectorSSA(builder, "ssa_bf16_to_fp32",
                /*srcShape=*/{4}, builder.getBF16Type(),
                /*dstShape=*/{4}, builder.getF32Type());

  //===----------------------------------------------------------------===//
  // In-place Form Examples (copy writes into existing buffer)
  //===----------------------------------------------------------------===//

  // Example 6: In-place memref copy with rank change
  emitMemrefInPlace(builder, "inplace_2d_to_1d_memref",
                    /*srcShape=*/{2, 3}, builder.getF32Type(),
                    /*dstShape=*/{6}, builder.getF32Type());

  // Example 7: In-place type conversion fp32 to fp16 (memref)
  emitMemrefInPlace(builder, "inplace_fp32_to_fp16",
                    /*srcShape=*/{4, 8}, builder.getF32Type(),
                    /*dstShape=*/{4, 8}, builder.getF16Type());

  // Example 8: In-place i32 to f32 with reshape (memref 2D to 1D)
  emitMemrefInPlace(builder, "inplace_i32_to_f32_reshape",
                    /*srcShape=*/{3, 4}, builder.getIntegerType(32),
                    /*dstShape=*/{12}, builder.getF32Type());

  // Example 9: In-place 3D memref to 1D memref (rank change)
  emitMemrefInPlace(builder, "inplace_3d_to_1d_memref",
                    /*srcShape=*/{2, 3, 4}, builder.getF32Type(),
                    /*dstShape=*/{24}, builder.getF32Type());

  // Example 10: In-place vector to memref (f32 -> f16)
  emitInPlaceExample(
      builder, "inplace_vector_to_memref_f32_to_f16",
      VectorType::get({16}, builder.getF32Type()),
      MemRefType::get({4, 4}, builder.getF16Type()));

  return 0;
}
