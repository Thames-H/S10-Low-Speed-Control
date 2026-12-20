#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
src="${1:-sources/sdk-ort}"
headers="${EIGEN_INCLUDE_DIR:-/usr/include/eigen3}"
test -s "$headers/Eigen/Dense"
./build_sdk.sh "$src"
g++ -std=c++17 -fPIC -shared -O3 -Wall -Wextra -Werror -isystem "$headers" \
    -isystem "$src/include" -isystem sources -isystem sources/sdk-runner -Itests/fixture \
    tests/sdk_runner.cc sources/sdk-runner/s10_control_parameters.cpp \
    -L"$src/lib" -Wl,-rpath,'$ORIGIN' -l:libonnxruntime.so.1.22.0 -o build/replay-new.so
mv build/replay-new.so build/replay.so
