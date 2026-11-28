#!/usr/bin/env bash
# Reproducible build of patched hrx-system v0.3.0 (loom-serve, loom-compile,
# loom-run, loom-test) with RDNA GPU + XDNA NPU + C++ importer enabled.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PIN_FILE="${REPO_ROOT}/hrx/PIN"
PATCH_DIR="${REPO_ROOT}/hrx/patches"

SRC_DIR="${HRX_SRC_DIR:-/home/q/Development/Scratch/loom-0.3/hrx-system}"
BUILD_DIR="${HRX_BUILD_DIR:-/home/q/Development/Scratch/loom-0.3/build}"
CC_BIN="${CC:-/usr/lib/llvm/23/bin/clang}"
CXX_BIN="${CXX:-/usr/lib/llvm/23/bin/clang++}"

if [[ ! -d "${SRC_DIR}/.git" ]]; then
  echo "error: HRX source tree not found at ${SRC_DIR}" >&2
  exit 1
fi

PIN_TAG="$(grep -E '^hrx_system_tag=' "${PIN_FILE}" | cut -d= -f2 || echo v0.3.0)"
echo "hrx: checking ${SRC_DIR} against ${PIN_TAG}"

if [[ "${HRX_APPLY_PATCHES:-0}" == "1" ]]; then
  git -C "${SRC_DIR}" checkout -- .
  git -C "${SRC_DIR}" checkout "${PIN_TAG}"
  for p in "${PATCH_DIR}"/*.patch; do
    [[ -f "${p}" ]] || continue
    echo "hrx: applying $(basename "${p}")"
    git -C "${SRC_DIR}" apply --check "${p}"
    git -C "${SRC_DIR}" apply "${p}"
  done
fi

if [[ ! -f "${BUILD_DIR}/build.ninja" ]]; then
  cmake -S "${SRC_DIR}" -B "${BUILD_DIR}" -GNinja \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_C_COMPILER="${CC_BIN}" \
    -DCMAKE_CXX_COMPILER="${CXX_BIN}" \
    -DIREE_HAL_DRIVER_AMD_GPU=ON \
    -DIREE_HAL_DRIVER_AMD_XDNA=ON \
    -DIREE_HAL_DRIVER_VULKAN=OFF \
    -DIREE_BUILD_TESTS=OFF \
    -DLIBHRX_BUILD=ON \
    -DLIBHRX_BUILD_CTS=OFF \
    -DLIBHRX_BUILD_HIP_BINDING=OFF \
    -DLOOM_BUILD=ON \
    -DLOOM_IMPORT_CXX=ON \
    -DIREE_ENABLE_WERROR_FLAG=OFF \
    -DIREE_DEPENDENCY_MODE=auto
fi

ninja -C "${BUILD_DIR}" \
  loom/src/loom/tools/loom-serve/loom-serve \
  loom/src/loom/tools/loom-compile/loom-compile \
  loom/src/loom/tools/loom-run/loom-run \
  loom/src/loom/tools/loom-test/loom-test

echo "hrx: built tools in ${BUILD_DIR}/loom/src/loom/tools/"
