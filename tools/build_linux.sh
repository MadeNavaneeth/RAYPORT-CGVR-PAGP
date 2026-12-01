#!/usr/bin/env bash
#
# RayPort — Linux build (Colab, Kaggle, WSL2, any Linux box).
#
# ⚠️  STATUS: AUTHORED BUT NEVER EXECUTED ON LINUX.
#     This machine has no usable Linux environment (WSL2 returns
#     Wsl/E_ACCESS_DENIED and there is no g++/nvcc on PATH), so the author could not
#     run this script. The C++ and CUDA sources *should* be portable — they use only
#     <cstdio>, <cmath>, <vector>, <string>, <chrono>, <algorithm> and the CUDA
#     runtime — and bench.py was just fixed to stop hardcoding ".exe". But "should be
#     portable" is not "was compiled".
#
#     Therefore: the FIRST thing to run on Colab is this script, and the first thing
#     to check is that it says BUILD OK. If it does not, fix it here rather than
#     working around it — every number on that machine depends on this.
#
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build

CXX="${CXX:-g++}"
CXXFLAGS="${CXXFLAGS:--std=c++17 -O3 -Wall -Wextra}"

echo "[1/2] CPU reference (${CXX})"
# shellcheck disable=SC2086
$CXX $CXXFLAGS -Ikernels/common kernels/cpu/raycast_cpu.cpp -o build/raycast_cpu

echo "[2/2] CUDA backend"
if ! command -v nvcc >/dev/null 2>&1; then
  echo "  nvcc not found — skipping the CUDA backend (CPU-only build)."
  echo "    On Colab: Runtime > Change runtime type > Hardware accelerator > GPU."
  echo "BUILD OK (CPU only)"
  exit 0
fi

nvcc --version | tail -n 1

# Compile for the local GPU when the toolkit supports -arch=native (CUDA >= 11.5).
# This is the whole point of the script: T4 is sm_75, P100 is sm_60, the laptop is
# sm_86, and none of them should need a source edit.
if nvcc -std=c++17 -O3 -arch=native -Ikernels/common \
        kernels/cuda/raycast_cuda.cu -o build/raycast_cuda 2>/dev/null; then
  echo "  compiled for the local architecture (-arch=native)"
else
  echo "  -arch=native unavailable; falling back to sm_75 (T4)."
  echo "  If you are on a P100, override: RAYPORT_ARCH=sm_60 bash tools/build_linux.sh"
  nvcc -std=c++17 -O3 -arch="${RAYPORT_ARCH:-sm_75}" -Ikernels/common \
       kernels/cuda/raycast_cuda.cu -o build/raycast_cuda
fi

# Smoke test: the binary must report the device it is actually running on, and the
# architecture must match the GPU. A mismatch here silently invalidates every number.
echo
echo "Device self-report:"
./build/raycast_cuda --volume data/vol/s128_f015.vol --out /tmp/rayport_smoke.ppm \
  --ess dense --width 64 --height 64 --samples 64 --reps 1 --warmup 0 \
  | sed 's/,"ms_all":\[[^]]*\]//' | cut -c1-400

echo
echo "BUILD OK"
