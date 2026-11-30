#!/usr/bin/env bash
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../.." && pwd)
out=${BUILD_DIR:-"$here/build"}
compiler=${CXX:-g++}
arch=${AISAQ_MARCH:-armv8.2-a}
mkdir -p -- "$out"

if ! pkg-config --exists liburing; then
    echo "liburing development files are required" >&2
    exit 1
fi
read -r -a uring_cflags <<< "$(pkg-config --cflags liburing)"
read -r -a uring_libs <<< "$(pkg-config --libs liburing)"
common=(-std=c++17 -O3 "-march=$arch" -Wall -Wextra)
"$compiler" "${common[@]}" "$here/src/pack.cpp" -o "$out/bigann_pack"
"$compiler" "${common[@]}" -fopenmp -DAISAQ_HAVE_URING "${uring_cflags[@]}" \
    -I"$repo/experimental/aisaq-bge/src" -I"$repo/thirdparty/DiskANN/include" \
    "$here/src/search.cpp" -laio "${uring_libs[@]}" -o "$out/bigann_search"
