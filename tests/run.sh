#!/usr/bin/env bash
# End-to-end check on synthetic data: the planted effect must be recovered.
set -euo pipefail
cd "$(dirname "$0")/.."
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
python3 tests/make_fixture.py "$tmp/data"
mkdir -p "$tmp/out"
cat src/data.py src/stats.py src/stability.py src/figs.py > "$tmp/run.py"
MPLBACKEND=Agg BDB="$tmp/data" BDB_OUT="$tmp/out" PERM=500 python3 "$tmp/run.py" > /dev/null
python3 - "$tmp/out" <<'PY'
import json, pathlib, sys
out = pathlib.Path(sys.argv[1])
r = json.loads((out / "results.json").read_text())
assert r["rho_after_oe"]["hi"] < 0, "planted penalty after contact not recovered"
b = r["slopes"]["Before contact"]
assert b["lo"] < 0 < b["hi"], "effect found before contact, where none was planted"
assert r["stability"]["rel_after"]["p"] < 0.05, "planted trait not found to be stable"
assert len(list(out.glob("fig*.png"))) == 6, "a figure is missing"
print("ok: penalty recovered after contact, none before, six figures drawn")
PY
