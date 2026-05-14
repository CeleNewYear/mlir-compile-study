//===- Analysis.cpp - TileLang IR analysis -----------------------*- C++ -*-===//

#include "TileLang/Algorithm/Analysis/Analysis.h"
#include "TileLang/Dialect/Copy/CopyOps.h"

using namespace mlir;
using namespace mlir::tilelang;

int64_t tilelang::countTileLangOps(Operation *op) {
  int64_t count = 0;
  op->walk([&](Operation *nested) {
    if (nested->getDialect() &&
        nested->getDialect()->getNamespace() == "tilelang")
      count++;
  });
  return count;
}

bool tilelang::isTileLangOp(Operation *op) {
  return op->getDialect() &&
         op->getDialect()->getNamespace() == "tilelang";
}
