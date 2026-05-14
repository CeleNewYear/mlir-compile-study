add_mlir_library(TileLangAlgoAnalysis
  Analysis.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRCopyOps
  )

set_property(GLOBAL APPEND PROPERTY TILELANG_LIBS TileLangAlgoAnalysis)
