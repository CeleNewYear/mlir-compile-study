add_mlir_library(TileLangPasses
  Passes.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRPass
  MLIRCopyOps
  )

# Register in the global property so tools can auto-discover this library.
set_property(GLOBAL APPEND PROPERTY TILELANG_LIBS TileLangPasses)
