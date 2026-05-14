# Auto-discover all TileLang libraries via global property.
get_property(TILELANG_ALL_LIBS GLOBAL PROPERTY TILELANG_LIBS)

set(LIBS
  ${TILELANG_ALL_LIBS}
  MLIRIR
  MLIRFuncDialect
)

add_mlir_tool(copy-gen
  copy-gen.cpp
)

mlir_target_link_libraries(copy-gen PRIVATE ${LIBS})
