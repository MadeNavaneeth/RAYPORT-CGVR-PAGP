#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
# Ubuntu GCC enables host protections by default, which its nvptx offload
# compiler cannot translate. These flags are needed by the tested GCC 13 build.
"${CXX:-g++-13}" -std=c++17 -O2 -fcf-protection=none -fno-stack-protector \
  -ffp-contract=off -fopenacc -foffload=nvptx-none \
  kernels/openacc/raycast_openacc.cpp -o build/raycast_openacc
echo "Built build/raycast_openacc; request ACC_DEVICE_TYPE=nvidia and verify device_kind."
