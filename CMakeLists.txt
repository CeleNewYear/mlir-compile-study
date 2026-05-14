cmake_minimum_required(VERSION 3.20.0)

project(tilelang-compile-test LANGUAGES CXX C)

# Find MLIR (the user must provide MLIR_DIR pointing to the LLVM/MLIR build directory).
find_package(MLIR REQUIRED CONFIG)

message(STATUS "Using MLIR installation at: ${MLIR_DIR}")

# Set up LLVM/MLIR build infrastructure
list(APPEND CMAKE_MODULE_PATH "${MLIR_CMAKE_DIR}")
list(APPEND CMAKE_MODULE_PATH "${LLVM_CMAKE_DIR}")
include(TableGen)
include(AddLLVM)
include(AddMLIR)
include(HandleLLVMOptions)

set(LLVM_RUNTIME_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/bin)
set(LLVM_LIBRARY_OUTPUT_INTDIR ${CMAKE_BINARY_DIR}/lib)
set(MLIR_BINARY_DIR ${CMAKE_BINARY_DIR})

# -------------------------------------------------------------------
# Include directories
# -------------------------------------------------------------------
# Our own headers live under include/ (e.g. TileLang/Dialect/Copy/CopyOps.h)
include_directories(${CMAKE_SOURCE_DIR}/include)
include_directories(${CMAKE_BINARY_DIR}/include)

# MLIR and LLVM headers
include_directories(${MLIR_INCLUDE_DIRS})
include_directories(${LLVM_INCLUDE_DIRS})

# -------------------------------------------------------------------
# TableGen include paths
# -------------------------------------------------------------------
# Make TileLangBase.td (and other .td files under include/) available to
# tablegen runners via relative includes like:
#   include "TileLang/Dialect/TileLangBase.td"
#
# MLIR_INCLUDE_DIRS and LLVM_INCLUDE_DIRS contain semicolon-separated
# paths (source tree + build tree). We extract the first entry (source)
# so tablegen can find .td files like mlir/IR/OpBase.td.
# This adapts automatically to wherever LLVM/MLIR was built — no
# hardcoded "3rdparty/" assumptions.

string(REPLACE ";" ";" _mlir_list "${MLIR_INCLUDE_DIRS}")
list(GET _mlir_list 0 _mlir_src_include)
if(NOT IS_DIRECTORY "${_mlir_src_include}")
  message(FATAL_ERROR "MLIR source include directory not found: ${_mlir_src_include}")
endif()
list(APPEND LLVM_TABLEGEN_FLAGS "-I${_mlir_src_include}")
list(APPEND LLVM_TABLEGEN_FLAGS "-I${CMAKE_SOURCE_DIR}/include")

string(REPLACE ";" ";" _llvm_list "${LLVM_INCLUDE_DIRS}")
list(GET _llvm_list 0 _llvm_src_include)
if(IS_DIRECTORY "${_llvm_src_include}")
  list(APPEND LLVM_TABLEGEN_FLAGS "-I${_llvm_src_include}")
endif()

# -------------------------------------------------------------------
# Global property for auto-discovery
# -------------------------------------------------------------------
# Libraries register themselves here so tools can auto-discover them
# without hardcoding library names.
define_property(GLOBAL PROPERTY TILELANG_LIBS
  BRIEF_DOCS "All TileLang library targets"
  FULL_DOCS "Aggregated list of TileLang library targets for linking")

# -------------------------------------------------------------------
# Subdirectories
# -------------------------------------------------------------------
add_subdirectory(include)   # TableGen + public headers
add_subdirectory(lib)       # Dialect, Passes, Algorithm libraries
add_subdirectory(tools)     # copy-gen, tilelang-opt
add_subdirectory(test)      # LIT test suite
add_subdirectory(python)    # Python bindings (pure-Python, no C extension)
