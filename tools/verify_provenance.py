"""Recompute SHA-256 of every repository file and compare with PROVENANCE.json (exit 0 = all match)."""
import hashlib, json, sys
from pathlib import Path
root = Path(__file__).resolve().parents[1]
p = json.loads((root / "PROVENANCE.json").read_text(encoding="utf-8"))
bad = [f for f, r in p["files"].items()
       if not (root / f).exists() or hashlib.sha256((root / f).read_bytes()).hexdigest() != r["repo_sha256"]]
print(f"{len(p['files']) - len(bad)}/{len(p['files'])} files match PROVENANCE.json; counts: {p['counts']}")
for f in bad[:20]: print("MISMATCH", f)
sys.exit(1 if bad else 0)
