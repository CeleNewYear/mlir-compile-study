add_mlir_library(TileLangAlgoGraph
  GraphBuilder.cpp

  ADDITIONAL_HEADER_DIRS
  ${PROJECT_SOURCE_DIR}/include

  LINK_LIBS PUBLIC
  MLIRIR
  )

set_property(GLOBAL APPEND PROPERTY TILELANG_LIBS TileLangAlgoGraph)
