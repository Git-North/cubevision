#!/bin/bash
# What: makes crates/cube-teach/data/algorithms.txt from @moishy/algsets (MIT licence, jsr.io).
#   scripts/update-algorithms.sh            from the version recorded in data/algsets.lock, each file as recorded there
#   scripts/update-algorithms.sh 1.2.0      from another version ("latest": the newest), which is then recorded
# Why recorded here: the checksums the package tells come from the same server as its files, so they only show a broken
# download. Those in the repository show any change since the version was looked at. Why its own import: the files are read
# as text and never run, and each algorithm is played on the cube before it is kept (crates/cube-teach/examples/import.rs).
# Look at the difference before a commit; `cargo test -p cube-teach` proves the sets whole. Needs curl and python3.
# [Claude Opus 5.6, 2026-12-23]
set -euo pipefail
cd "$(dirname "$0")/.."
from=https://jsr.io/@moishy/algsets
data=crates/cube-teach/data
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
recorded=$(awk '$1 == "version" { print $2 }' "$data/algsets.lock")
version=${1:-$recorded}
if [[ "$version" = latest ]]; then
  version=$(curl -sSf --max-time 60 "$from/meta.json" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["latest"])')
fi
case $version in "" | *[!0-9A-Za-z.-]*) echo "not a version: $version" >&2; exit 1 ;; esac
for set in pll oll f2l coll-epll wv sv zbls zbll eoll; do
  mkdir -p "$work/src/$set"
  curl -sSf --max-time 60 -o "$work/src/$set/index.ts" "$from/$version/src/$set/index.ts"
done
python3 -I - "$work" "$version" > "$work/lock" <<'PY'
import hashlib, pathlib, sys
work = pathlib.Path(sys.argv[1])
print("# What algorithms.txt was made from: the version of @moishy/algsets on jsr.io, and the SHA-256 of each file of it")
print("version", sys.argv[2])
for file in sorted(work.glob("src/*/index.ts")):
    print(hashlib.sha256(file.read_bytes()).hexdigest(), file.relative_to(work))
PY
if [[ "$version" = "$recorded" ]] && ! diff "$data/algsets.lock" "$work/lock" >&2; then
  echo "the files of $version are not those recorded in $data/algsets.lock: nothing was changed" >&2
  exit 1
fi
cargo run --quiet -p cube-teach --example import -- "$work" > "$work/algorithms.txt"
mv "$work/algorithms.txt" "$data/algorithms.txt"
mv "$work/lock" "$data/algsets.lock"
echo "algorithms of $version: see git diff, then run: cargo test -p cube-teach"
