//===- GraphBuilder.cpp - TileLang graph construction ------------*- C++ -*-===//

#include "TileLang/Algorithm/Graph/GraphBuilder.h"
#include "mlir/IR/Visitors.h"

using namespace mlir;
using namespace mlir::tilelang;

std::vector<GraphNode *> GraphBuilder::build(Operation *rootOp) {
  clear();

  // Walk all operations in the region and create graph nodes.
  llvm::DenseMap<Operation *, GraphNode *> opToNode;

  rootOp->walk([&](Operation *op) {
    auto node = std::make_unique<GraphNode>();
    node->op = op;
    opToNode[op] = node.get();
    nodeStorage.push_back(std::move(node));
  });

  // Wire up edges by scanning operand uses.
  for (auto &node : nodeStorage) {
    for (Value operand : node->op->getOperands()) {
      if (auto *defOp = operand.getDefiningOp()) {
        auto it = opToNode.find(defOp);
        if (it != opToNode.end()) {
          it->second->successors.push_back(node.get());
          node->predecessors.push_back(it->second);
        }
      }
    }
  }

  // Collect root nodes (no predecessors in the graph).
  std::vector<GraphNode *> roots;
  for (auto &node : nodeStorage) {
    if (node->predecessors.empty())
      roots.push_back(node.get());
  }

  return roots;
}

void GraphBuilder::clear() { nodeStorage.clear(); }
