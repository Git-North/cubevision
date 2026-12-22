#!/bin/bash
# What: brings crates/cube-teach/data/algorithms.txt up to date from the newest @moishy/algsets (MIT licence) on jsr.io.
# Why its own import: each file is checked against the package's checksums, read as text and never run, and each algorithm
# is played on the cube before it is kept (crates/cube-teach/examples/import.rs). Look at the difference before a commit;
# `cargo test -p cube-teach` proves the sets whole. Needs curl and python3. [Claude Opus 5.6, 2026-12-23]
set -euo pipefail
cd "$(dirname "$0")/.."
from=https://jsr.io/@moishy/algsets
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
version=${1:-$(curl -sSf --max-time 60 "$from/meta.json" | python3 -I -c 'import json,sys; print(json.load(sys.stdin)["latest"])')}
case $version in *[!0-9A-Za-z.-]*) echo "not a version: $version" >&2; exit 1 ;; esac
curl -sSf --max-time 60 -o "$work/meta.json" "$from/${version}_meta.json"
for set in pll oll f2l coll-epll wv sv zbls zbll eoll; do
  mkdir -p "$work/src/$set"
  curl -sSf --max-time 60 -o "$work/src/$set/index.ts" "$from/$version/src/$set/index.ts"
done
python3 -I - "$work" <<'PY'
import hashlib, json, pathlib, sys
work = pathlib.Path(sys.argv[1])
told = json.loads((work / "meta.json").read_text())["manifest"]
for file in work.glob("src/*/index.ts"):
    name = "/" + str(file.relative_to(work))
    if told[name]["checksum"] != "sha256-" + hashlib.sha256(file.read_bytes()).hexdigest():
        sys.exit(f"{name} is not the file its package tells")
PY
cargo run --quiet -p cube-teach --example import -- "$work" > "$work/algorithms.txt"
mv "$work/algorithms.txt" crates/cube-teach/data/algorithms.txt
echo "algorithms of $version: see git diff, then run: cargo test -p cube-teach"
