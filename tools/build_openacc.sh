#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build
if ! command -v nvc++ >/dev/null 2>&1; then
    echo "NVIDIA HPC SDK nvc++ is required for this GPU build" >&2
    exit 1
fi
nvc++ -std=c++17 -O2 -acc -Minfo=accel kernels/openacc/raycast_openacc.cpp -o build/raycast_openacc
echo "Built build/raycast_openacc; verify device_kind and image equality before benchmarking."
