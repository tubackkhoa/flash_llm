#!/bin/sh
# Builds the engine for the host:
#   Apple silicon: libdora.dylib + dora_web_native (Xcode command line tools)
#   Ubuntu x86_64: libdora.so + dora_web_native (g++, make, libutf8proc-dev)
# Usage: engine/build.sh [lib|web] (default: both)
set -e
cd "$(dirname "$0")"
case "$(uname -s)" in
Darwin)
    F="-std=c++17 -O3 -mcpu=apple-m1 -Wall"
    # written under a temporary name first: a running program keeps its old file
    [ "$1" = web ] || { c++ $F -shared -fPIC -o .lib.tmp dora.cpp && mv .lib.tmp libdora.dylib; }
    [ "$1" = lib ] || {
        c++ $F -o .web.tmp dora.cpp web.cpp -framework CoreFoundation -licucore
        mv .web.tmp dora_web_native
    }
    ;;
Linux)
    CXX=${CXX:-c++}
    F="-std=gnu++17 -O3 -DNDEBUG -mavx2 -mfma -mf16c -Wall -Wextra -Wno-unused-parameter"
    [ "$1" = web ] || {
        $CXX $F -shared -fPIC -o .lib.tmp dora.cpp
        mv .lib.tmp libdora.so
    }
    [ "$1" = lib ] || {
        $CXX $F -o .web.tmp dora.cpp web.cpp -lutf8proc -pthread
        mv .web.tmp dora_web_native
    }
    ;;
*)
    echo "unsupported platform: $(uname -s) $(uname -m)" >&2
    exit 1
    ;;
esac
