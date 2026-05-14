//===- GraphBuilder.h - TileLang graph construction --------------*- C++ -*-===//
//
// Part of the TileLang Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// Builds computation graphs from TileLang operations.
//
//===----------------------------------------------------------------------===//

#ifndef TILELANG_ALGORITHM_GRAPH_BUILDER_H
#define TILELANG_ALGORITHM_GRAPH_BUILDER_H

#include "mlir/IR/Operation.h"
#include "mlir/IR/Value.h"
#include "llvm/ADT/DenseMap.h"
#include <vector>

namespace mlir {
namespace tilelang {

/// A node in the computation graph.
struct GraphNode {
  Operation *op;
  std::vector<GraphNode *> predecessors;
  std::vector<GraphNode *> successors;
};

/// Build a DAG from a sequence of TileLang operations within a function.
class GraphBuilder {
public:
  /// Build the graph from the given operation (typically a func::FuncOp).
  /// Returns the list of root nodes (operations with no producers in the graph).
  std::vector<GraphNode *> build(Operation *rootOp);

  /// Release all allocated graph nodes.
  void clear();

private:
  std::vector<std::unique_ptr<GraphNode>> nodeStorage;
};

} // namespace tilelang
} // namespace mlir

#endif // TILELANG_ALGORITHM_GRAPH_BUILDER_H
