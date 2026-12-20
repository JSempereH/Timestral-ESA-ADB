"""Detect silent corruption: sha256 manifest of the data that must never change.

    python scripts/integrity.py write   # record hashes (run when the files are known good)
    python scripts/integrity.py check   # re-hash and report added / missing / changed files

Covers data/processed (not _corrupt/), model weights (models/hf blobs) and every .npz / .parquet under results/ except
files still being produced (209M-5min forecasts, temporary files, smoke tests). Manifest: .integrity/manifest.json
"""
import hashlib, json, sys, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAN = ROOT / ".integrity" / "manifest.json"
EXCL = ("_corrupt", "209M-5min", ".tmp", "smoke", "baselines_smoke", "123M-5min-smoke")


def files():
    out = []
    for base, pats in ((ROOT / "data/processed", ["*.parquet"]), (ROOT / "models/hf/hub", ["*"]), (ROOT / "results", ["*.npz", "*.parquet"])):
        for pat in pats:
            for p in base.rglob(pat):
                if p.is_file() and not any(x in str(p) for x in EXCL) and (p.is_symlink() is False or "models" not in str(p)):
                    out.append(p)
    return sorted(set(out))


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main() -> None:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "check"
    cur, t0 = {}, time.time()
    for p in files():
        if p.is_symlink():
            continue
        cur[str(p.relative_to(ROOT))] = [p.stat().st_size, sha(p)]
    if cmd == "write":
        MAN.parent.mkdir(exist_ok=True)
        MAN.write_text(json.dumps({"written": time.strftime("%F %T"), "files": cur}, indent=0))
        print(f"wrote {len(cur)} hashes in {time.time() - t0:.0f} s")
        return
    old = json.loads(MAN.read_text())["files"]
    changed = [k for k in old if k in cur and old[k] != cur[k]]
    missing = [k for k in old if k not in cur]
    added = [k for k in cur if k not in old]
    print(f"{len(old)} recorded, {len(cur)} now: {len(changed)} CHANGED, {len(missing)} missing, {len(added)} new")
    for k in changed[:20]:
        print("  CHANGED", k)


main()
