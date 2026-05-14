# CMake for TileLang/Copy TableGen includes
set(LLVM_TARGET_DEFINITIONS CopyOps.td)
mlir_tablegen(CopyOps.h.inc -gen-op-decls)
mlir_tablegen(CopyOps.cpp.inc -gen-op-defs)
add_mlir_dialect(CopyOps tilelang)
