#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${SCRIPT_DIR}/build"
LLVM_PROJECT_DIR="${SCRIPT_DIR}/3rdparty/llvm-project"
LLVM_BUILD_DIR="${LLVM_PROJECT_DIR}/build"

# Number of parallel jobs
JOBS="${JOBS:-$(nproc)}"

usage() {
  cat <<EOF
Usage: $0 [OPTIONS]

  --skip-llvm     Skip building LLVM/MLIR (use existing build under
                  3rdparty/llvm-project/build).
  --clean         Remove the build/ directory before configuring (only affects
                  the TileLang build, not LLVM).
  --debug         Build with CMAKE_BUILD_TYPE=Debug (default: Release).
  -j N            Set number of parallel jobs (default: \$(nproc)).

Examples:
  $0                      # Build LLVM/MLIR + TileLang (Release)
  $0 --skip-llvm          # Only build TileLang (LLVM already built)
  $0 --clean --debug      # Clean rebuild with debug symbols
EOF
}

# Format file size in human-readable form.
format_size() {
  local size="$1"
  if command -v numfmt &>/dev/null; then
    numfmt --to=iec --suffix=B "$size"
  else
    echo "${size} bytes"
  fi
}

SKIP_LLVM=false
CLEAN=false
BUILD_TYPE=Release

while [[ $# -gt 0 ]]; do
  case "$1" in
    --skip-llvm)  SKIP_LLVM=true ;;
    --clean)      CLEAN=true ;;
    --debug)      BUILD_TYPE=Debug ;;
    -j)
      shift
      JOBS="$1"
      ;;
    -h|--help)    usage; exit 0 ;;
    *)            echo "Unknown option: $1"; usage; exit 1 ;;
  esac
  shift
done

echo "============================================"
echo " TileLang Build Configuration"
echo "============================================"
echo "  Build Type:  ${BUILD_TYPE}"
echo "  Parallel:    ${JOBS} jobs"
echo "  Skip LLVM:   ${SKIP_LLVM}"
echo "  Clean:       ${CLEAN}"
echo "  Script Dir:  ${SCRIPT_DIR}"
echo "  LLVM Dir:    ${LLVM_PROJECT_DIR}"
echo "============================================"
echo ""

# ------------------ Step 1: Build LLVM/MLIR ------------------
if [ "${SKIP_LLVM}" = false ]; then
  echo "[1/3] Building LLVM/MLIR..."

  if [ ! -f "${LLVM_BUILD_DIR}/build.ninja" ] && [ ! -f "${LLVM_BUILD_DIR}/Makefile" ]; then
    echo "  Configuring LLVM (first time)..."
    cmake -G Ninja \
      -S "${LLVM_PROJECT_DIR}/llvm" \
      -B "${LLVM_BUILD_DIR}" \
      -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
      -DLLVM_ENABLE_PROJECTS=mlir \
      -DLLVM_TARGETS_TO_BUILD="host" \
      -DLLVM_INCLUDE_TESTS=OFF \
      -DLLVM_INCLUDE_EXAMPLES=OFF
  else
    echo "  LLVM already configured, skipping cmake."
  fi

  echo "  Building LLVM/MLIR (this may take a while)..."
  cmake --build "${LLVM_BUILD_DIR}" -j "${JOBS}" \
    --target mlir-tblgen \
    MLIRArithDialect \
    MLIRDialectUtils \
    MLIRFuncDialect \
    MLIRLinalgDialect \
    MLIRMathDialect \
    MLIRMemRefDialect \
    MLIRSCFDialect
  echo "  LLVM/MLIR build done."
else
  if [ ! -f "${LLVM_BUILD_DIR}/lib/cmake/mlir/MLIRConfig.cmake" ]; then
    echo "ERROR: --skip-llvm was given but MLIRConfig.cmake not found at"
    echo "       ${LLVM_BUILD_DIR}/lib/cmake/mlir/MLIRConfig.cmake"
    echo ""
    echo "Please build LLVM/MLIR first (run without --skip-llvm), or point"
    echo "MLIR_DIR to a valid MLIR build directory."
    exit 1
  fi
  echo "[1/3] Skipping LLVM/MLIR build (--skip-llvm)."

  if [ ! -f "${LLVM_BUILD_DIR}/lib/libMLIRFuncDialect.a" ]; then
    echo "  Building missing MLIRFuncDialect..."
    cmake --build "${LLVM_BUILD_DIR}" -j "${JOBS}" --target MLIRFuncDialect
    echo "  MLIRFuncDialect build done."
  fi
fi

MLIR_DIR="${LLVM_BUILD_DIR}/lib/cmake/mlir"
echo "  MLIR_DIR = ${MLIR_DIR}"
echo ""

# ------------------ Step 2: Configure TileLang ------------------
echo "[2/3] Configuring TileLang..."

if [ "${CLEAN}" = true ] && [ -d "${BUILD_DIR}" ]; then
  echo "  Removing existing build/ directory..."
  rm -rf "${BUILD_DIR}"
fi

cmake -G Ninja \
  -S "${SCRIPT_DIR}" \
  -B "${BUILD_DIR}" \
  -DCMAKE_BUILD_TYPE="${BUILD_TYPE}" \
  -DMLIR_DIR="${MLIR_DIR}"

echo "  Configuration done."
echo ""

# ------------------ Step 3: Build all TileLang targets ------------------
echo "[3/3] Building all TileLang targets..."
# Use ninja directly so that all executables get built (cmake --build
# may exclude tool targets depending on the CMake configuration).
ninja -C "${BUILD_DIR}" -j "${JOBS}"
echo "  Build done."
echo ""

# ------------------ Dynamic output: scan built artifacts ------------------
echo "============================================"
echo " Build successful!"
echo ""

# Discover built libraries.
LIB_DIR="${BUILD_DIR}/lib"
if [ -d "${LIB_DIR}" ]; then
  echo " Libraries:"
  # Find all .a files, sort by name.
  while IFS= read -r -d '' libfile; do
    libname="$(basename "$libfile")"
    libsize="$(stat -c%s "$libfile" 2>/dev/null || stat -f%z "$libfile" 2>/dev/null || echo "?")"
    echo "   ${BUILD_DIR}/lib/${libname}  ($(format_size "$libsize"))"
  done < <(find "${LIB_DIR}" -maxdepth 1 -name '*.a' -print0 | sort -z)
fi

# Discover built tools.
BIN_DIR="${BUILD_DIR}/bin"
if [ -d "${BIN_DIR}" ]; then
  echo ""
  echo " Tools:"
  while IFS= read -r -d '' toolfile; do
    toolname="$(basename "$toolfile")"
    echo "   ${BUILD_DIR}/bin/${toolname}"
  done < <(find "${BIN_DIR}" -maxdepth 1 -type f -executable -print0 | sort -z)
fi

echo ""
echo " Python:"
echo "   PYTHONPATH=${SCRIPT_DIR}/python python3 -c 'import tilelang; print(tilelang.__doc__)'"
echo "============================================"
