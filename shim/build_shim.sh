#!/bin/bash
# Build libttrs_shim.so against an existing tt-metal build tree, reusing the exact compile flags of
# the in-tree ttnn example (ninja -t commands), because the installed TT-NN CMake package does not
# configure from outside the tree at this commit.
set -euo pipefail
TT=${TT_METAL_HOME:-$HOME/tt-metal}
B=$TT/build_Release
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${1:-$HERE/build}
mkdir -p "$OUT"
cmd=$(cd "$B" && ninja -t commands ttnn/examples/example_add | grep -F "add/add.cpp.o -c" | head -1)
flags=$(echo "$cmd" | sed -E 's#^[^ ]+ ##; s# -MD -MT [^ ]+ -MF [^ ]+##; s# -o [^ ]+ -c [^ ]+$##')
clang++-20 $flags -fPIC -fvisibility=default -c "$HERE/tt_shim.cpp" -o "$OUT/tt_shim.o"
clang++-20 -shared -fuse-ld=mold -o "$OUT/libttrs_shim.so" "$OUT/tt_shim.o" \
  -Wl,-rpath,$B/ttnn:$B/tt_metal:$B/tt_metal/third_party/umd/lib:$B/tt_stl:$B/lib \
  $B/ttnn/_ttnncpp.so $B/tt_metal/libtt_metal.so $B/tt_stl/libtt_stl.so $B/lib/libtracy.so.0.14.1 \
  $B/tt_metal/third_party/umd/lib/libtt-umd.so.0.9.17 $B/_deps/spdlog-build/libspdlog.a -lpthread -ldl
echo "built $OUT/libttrs_shim.so"
