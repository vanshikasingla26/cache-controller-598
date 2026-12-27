#!/bin/bash
# Builds libCacheSim (pinned commit) and the native controller. Needs cmake, gcc, glib2.0 and zstd dev packages.
#   bash native/build.sh            -> native/controller        (libCacheSim v0.3.5, as the Python bindings)
#   bash native/build.sh master     -> native/controller_master (libCacheSim 7f5efb5, with later W-TinyLFU and
#                                                                S3-FIFO fixes; for the library-version check)
set -e
cd "$(dirname "$0")"
COMMIT=b155f6cbea7f9393673dd8ce36c6dc611a9cde94   # tag v0.3.5, the version of the Python bindings used everywhere else
if [ ! -d libCacheSim-src ]; then
  git clone -q https://github.com/1a1a11a/libCacheSim libCacheSim-src
fi
OUT=controller; DEF=""
CM=""; EXTRA=""
if [ "$1" = master ]; then COMMIT=7f5efb5930ddb339cb72cc51ec31687b5ad172b2; OUT=controller_master; DEF=-DLCS_MASTER; fi
# learned baselines (GL-Cache, LRB, 3L-Cache): needs libxgboost-dev, lib_lightgbm.so and the LightGBM headers
if [ "$1" = ml ]; then COMMIT=7f5efb5930ddb339cb72cc51ec31687b5ad172b2; OUT=controller_ml; DEF="-DLCS_MASTER -DLCS_ML -DENABLE_GLCACHE=1 -DENABLE_LRB=1 -DENABLE_3L_CACHE=1"
  CM="-DENABLE_GLCACHE=ON -DENABLE_LRB=ON -DENABLE_3L_CACHE=ON"; EXTRA="-lxgboost -l_lightgbm"; fi
[ -n "$(git -C libCacheSim-src rev-parse --is-shallow-repository | grep true)" ] && git -C libCacheSim-src fetch -q --unshallow --tags
git -C libCacheSim-src checkout -q $COMMIT
B=libCacheSim-src/_build_$OUT
mkdir -p $B
(cd $B && cmake -DCMAKE_BUILD_TYPE=Release $CM .. > /dev/null && make -j2 libCacheSim > /dev/null)
LIB=$(find $B -name 'liblibCacheSim.a' | head -1)
INC=$B/libCacheSim/include
gcc -O3 -march=native $DEF -o $OUT.tmp controller.c \
  -IlibCacheSim-src/libCacheSim/include -I$INC \
  $(pkg-config --cflags glib-2.0) "$LIB" $(pkg-config --libs glib-2.0) $EXTRA -lzstd -lm -lpthread -ldl -lstdc++
mv -f $OUT.tmp $OUT   # atomic replace: runs in progress keep working
echo built native/$OUT
# in-place adaptive S3-FIFO (adaptive_s3fifo.c), on the fixed library's trace reader
if [ "$1" = master ]; then
  gcc -O3 -march=native -DLCS_MASTER -o adaptive_s3fifo.tmp adaptive_s3fifo.c -IlibCacheSim-src/libCacheSim/include -I$INC \
    $(pkg-config --cflags glib-2.0) "$LIB" $(pkg-config --libs glib-2.0) -lzstd -lm -lpthread -ldl -lstdc++
  mv -f adaptive_s3fifo.tmp adaptive_s3fifo
  echo built native/adaptive_s3fifo
  # real object sizes, the live block cache (single- and multi-threaded), workload features, W-TinyLFU
  for P in s3fifo_bytes lcs_bytes blockcache blockcache_mt trace_features adaptive_wtinylfu adaptive_2q multifamily admit_s3fifo dump_ids; do
    gcc -O3 -march=native -DLCS_MASTER -o $P.tmp $P.c -IlibCacheSim-src/libCacheSim/include -I$INC \
      $(pkg-config --cflags glib-2.0) "$LIB" $(pkg-config --libs glib-2.0) -lzstd -lm -lpthread -ldl -lstdc++
    mv -f $P.tmp $P; echo built native/$P
  done
fi
