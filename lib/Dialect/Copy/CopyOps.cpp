//===- CopyOps.cpp - Copy dialect operations implementation -----*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//

#include "TileLang/Dialect/Copy/CopyOps.h"
#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"

using namespace mlir;
using namespace mlir::tilelang;

//===----------------------------------------------------------------------===//
// CopyOp custom parser and printer
//===----------------------------------------------------------------------===//

/// Parse a CopyOp. Two forms are supported:
///
///   SSA form:     %d = tilelang.copy src = %s : src_type, dst = dst_type
///   In-place:     tilelang.copy src = %s : src_type, dst = %d : dst_type
///
ParseResult CopyOp::parse(OpAsmParser &parser, OperationState &result) {
  OpAsmParser::UnresolvedOperand srcOperand, dstOperand;
  Type srcType, dstType;

  // Parse "src" keyword
  if (parser.parseKeyword("src"))
    return failure();

  // Parse "="
  if (parser.parseEqual())
    return failure();

  // Parse the source operand
  if (parser.parseOperand(srcOperand))
    return failure();

  // Parse ":" and src type
  if (parser.parseColonType(srcType))
    return failure();

  // Parse "," separator
  if (parser.parseComma())
    return failure();

  // Parse "dst" keyword
  if (parser.parseKeyword("dst"))
    return failure();

  // Parse "="
  if (parser.parseEqual())
    return failure();

  // Look ahead: if the next token is an operand (starts with '%'), parse
  // the in-place form (dst is an existing SSA value). Otherwise parse the
  // SSA form (dst is a type, which creates a new result).
  bool isInPlace = parser.parseOptionalOperand(dstOperand).has_value();

  if (isInPlace) {
    // In-place form: parse ":" and dst type
    if (parser.parseColonType(dstType))
      return failure();
  } else {
    // SSA form: parse the type directly (no colon)
    if (parser.parseType(dstType))
      return failure();
  }

  // Resolve the source operand
  if (parser.resolveOperand(srcOperand, srcType, result.operands))
    return failure();

  if (isInPlace) {
    // In-place form: dst is an existing operand, no result
    if (parser.resolveOperand(dstOperand, dstType, result.operands))
      return failure();
  } else {
    // SSA form: dst is a result type
    result.addTypes(dstType);
  }

  return success();
}

/// Print a CopyOp. Two forms:
///
///   SSA form:     src = %s : src_type, dst = dst_type
///   In-place:     src = %s : src_type, dst = %d : dst_type
///
void CopyOp::print(OpAsmPrinter &p) {
  p << " " << "src = " << getSrc() << " : " << getSrc().getType() << ", dst = ";

  if (Value dstOp = getDstOperand()) {
    // In-place form: print the dst operand and its type
    p << dstOp << " : " << dstOp.getType();
  } else {
    // SSA form: print the result type
    p << getDstResult().getType();
  }
}

//===----------------------------------------------------------------------===//
// CopyOp verification
//===----------------------------------------------------------------------===//

/// Get the effective destination type (from result or operand).
static Type getEffectiveDstType(CopyOp op) {
  if (Value dstOp = op.getDstOperand())
    return dstOp.getType();
  return op.getDstResult().getType();
}

/// Verify that the copy operation is valid:
/// - Exactly one of dst_result or dst_operand must be set.
/// - Both src and dst are either memref or vector (not tensor).
/// - The total number of elements in src and dst must match.
/// - Dynamic dimensions are allowed; verification is a best-effort check
///   (if any dimension is dynamic, we skip the element count check).
LogicalResult CopyOp::verify() {
  bool hasResult = (bool)getDstResult();
  bool hasOperand = (bool)getDstOperand();

  if (hasResult == hasOperand) {
    return emitOpError(
        "must have exactly one of: dst result (SSA form) or dst operand "
        "(in-place form), but got ")
           << (hasResult ? "both" : "neither");
  }

  Type srcType = getSrc().getType();
  Type dstType = getEffectiveDstType(*this);

  // Check that src is memref or vector.
  if (!isa<MemRefType, VectorType>(srcType)) {
    return emitOpError("source must be a memref or vector, got ") << srcType;
  }

  // Check that dst is memref or vector.
  if (!isa<MemRefType, VectorType>(dstType)) {
    return emitOpError("destination must be a memref or vector, got ")
           << dstType;
  }

  // Get static element count for a shaped type.
  auto getStaticElementCount = [](Type type) -> std::optional<int64_t> {
    if (auto memrefType = dyn_cast<MemRefType>(type)) {
      if (!memrefType.hasStaticShape())
        return std::nullopt;
      return memrefType.getNumElements();
    }
    if (auto vectorType = dyn_cast<VectorType>(type)) {
      if (!vectorType.hasStaticShape())
        return std::nullopt;
      return vectorType.getNumElements();
    }
    return std::nullopt;
  };

  std::optional<int64_t> srcCount = getStaticElementCount(srcType);
  std::optional<int64_t> dstCount = getStaticElementCount(dstType);

  if (!srcCount || !dstCount)
    return success();

  if (*srcCount != *dstCount) {
    return emitOpError("element count mismatch: source has ")
           << *srcCount << " elements, destination has " << *dstCount
           << " elements";
  }

  return success();
}

//===----------------------------------------------------------------------===//
// TableGen'd op method definitions
//===----------------------------------------------------------------------===//

#define GET_OP_CLASSES
#include "TileLang/Dialect/Copy/CopyOps.cpp.inc"
