add_mlir_dialect_library(MLIRCopyOps
  CopyOps.cpp
  CopyDialect.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include

  DEPENDS
  MLIRCopyOpsIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRSideEffectInterfaces
  )

# Register in the global property so tools can auto-discover this library.
set_property(GLOBAL APPEND PROPERTY TILELANG_LIBS MLIRCopyOps)
