#!/bin/bash
set -euo pipefail
umask 077
cd -- "$(dirname -- "$0")"
mkdir -p build
if [[ -d extra/mujoco/include ]]; then
    mj_dir=extra/mujoco
    rpath='$ORIGIN/../extra/mujoco'
else
    mj_dir=$("${PYTHON:-python3}" -c 'import pathlib,mujoco as m; assert m.__version__=="3.3.7"; print(pathlib.Path(m.__file__).parent)')
    rpath="$mj_dir"
fi
g++ -std=c++17 -fPIC -shared -O3 -fopenmp -Wall -Wextra -Werror \
        -I"$mj_dir/include" s10/physics.cc -L"$mj_dir" \
        -Wl,-rpath,"$rpath" -l:libmujoco.so.3.3.7 -o build/physics-new.so
mv build/physics-new.so build/physics.so
