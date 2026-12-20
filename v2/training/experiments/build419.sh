#!/bin/bash
set -eu
cd -- "$(dirname -- "$0")/.."
dir="${MUJOCO_DIR:-$(python3 -c 'import pathlib,mujoco;print(pathlib.Path(mujoco.__file__).parent)')}"
mkdir -p build
g++ -O3 -std=c++17 -Werror -Wall -Wextra -fPIC -shared -I"$dir/include" experiments/wheel419.cc -L"$dir" -Wl,-rpath,"$dir" -l:libmujoco.so.3.3.7 -o build/wheel419.tmp.so
mv build/wheel419.tmp.so build/wheel419.so
