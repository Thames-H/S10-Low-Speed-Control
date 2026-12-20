#!/bin/bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
src="${1:-sources/sdk-ort}"
test -s "$src/lib/libonnxruntime.so.1.22.0"
mkdir -p build
ln -sfn "$(realpath --relative-to=build "$src/lib/libonnxruntime.so.1.22.0")" build/libonnxruntime.so.1
g++ -std=c++17 -O3 -fPIC -shared -Wall -Wextra -Werror -isystem "$src/include" \
    s10/sdk_ort.cc -L"$src/lib" -Wl,-rpath,'$ORIGIN' -l:libonnxruntime.so.1.22.0 -o build/sdk_ort-new.so
mv build/sdk_ort-new.so build/sdk_ort.so
