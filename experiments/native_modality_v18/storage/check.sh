#!/usr/bin/env bash
set -euo pipefail
out=${1:?output directory}
here=experiments/native_modality_v18/storage
flags=(-std=c11 -O2 -Wall -Wextra -Werror -fsanitize=undefined -fno-sanitize-recover=all)
sed -n '/^static int ata_wait(/,/^}/p' experiments/native_modality_v16/storage/disk.inc > "$out/legacy_wait.h"
cc "${flags[@]}" -I"$out" "$here/wait_test.c" -o "$out/wait-test"
"$out/wait-test"
for version in RELEASE17 CURRENT18; do
  echo "$version"
  cc "${flags[@]}" -D"$version" "$here/compare.c" -o "$out/$version"
  "$out/$version"
done
# Preserve the original test source. Extend its modeled disk and strengthen the
# prior-generation assertion for every surviving prefix of the failed sector.
sed -e 's/BLOCKS=259/BLOCKS=388/' \
    -e 's/else assert(store16_generation()==2\&\&!memcmp(b,out,N));/else { assert(store16_generation()==2\&\&!memcmp(b,out,N)); assert(!store16_load(out,N,1)\&\&!memcmp(a,out,N)); }/' \
    experiments/native_modality_v16/storage/store_test.c > "$out/torn.c"
grep -q 'else { assert(store16_generation' "$out/torn.c"
cc "${flags[@]}" -I"$here" "$out/torn.c" -o "$out/torn"
"$out/torn"
cc "${flags[@]}" "$here/retention_test.c" -o "$out/retention-test"
"$out/retention-test"
