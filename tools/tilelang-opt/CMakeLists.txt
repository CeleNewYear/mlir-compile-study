# Auto-discover all TileLang libraries via global property.
# When you add a new dialect/pass/algorithm library, just register it
# with set_property(GLOBAL APPEND PROPERTY TILELANG_LIBS ...) and it
# will be automatically linked into both copy-gen and tilelang-opt.
get_property(TILELANG_ALL_LIBS GLOBAL PROPERTY TILELANG_LIBS)

set(LIBS
  ${TILELANG_ALL_LIBS}
  MLIRIR
  MLIRArithDialect
  MLIRFuncDialect
  MLIRLinalgDialect
  MLIRMathDialect
  MLIRMemRefDialect
  MLIRSCFDialect
  MLIRParser
  MLIRPass
  MLIRSupport
  MLIRTransforms
)

add_mlir_tool(tilelang-opt
  tilelang-opt.cpp
)

mlir_target_link_libraries(tilelang-opt PRIVATE ${LIBS})
