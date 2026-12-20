"""Re-ingest selected channels of a mission (e.g. parquet files that failed with zstd corruption).

Only the named channels are touched: the corrupt file is moved to <processed>/_corrupt/, the channel is rebuilt from
the raw zip (zipfile verifies the member CRC32) and written to a temporary file; the file is evicted from the page cache,
read back and compared with the in-memory frame, and only then renamed into place. The sampling statistics of the
rebuilt channel are compared with the row the original ingest stored in sampling.parquet (a check on the content).

    python scripts/reingest_channels.py channel_51 channel_55 ... [--mission 2]
"""
import argparse
import os
import sys
import zipfile
from pathlib import Path

import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from tsbench import ROOT  # noqa: E402
from tsbench.data import _attach_labels, _read_pickle_bytes, build_events_table, sampling_stats  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("channels", nargs="+")
ap.add_argument("--mission", type=int, default=2)
a = ap.parse_args()
raw = ROOT / f"data/raw/ESA-Mission{a.mission}"
out_dir = ROOT / f"data/processed/Mission{a.mission}"
events = build_events_table(raw)
old_stats = {r["channel"]: r for r in pl.read_parquet(out_dir / "sampling.parquet").iter_rows(named=True)}


def evict(p: Path) -> None:
    fd = os.open(p, os.O_RDONLY)
    os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
    os.close(fd)


ok_all = True
for name in a.channels:
    src = raw / "channels" / f"{name}.zip"
    with zipfile.ZipFile(src) as zf:  # raises BadZipFile on a CRC mismatch
        members = [m for m in zf.namelist() if not m.endswith("/")]
        blob = zf.read(members[0])
    df = _attach_labels(_read_pickle_bytes(blob), events, name)
    del blob
    new = sampling_stats(df, name)
    old = old_stats.get(name)
    same = old is not None and all(
        (new[k] == old[k]) or (isinstance(new[k], float) and abs(new[k] - old[k]) <= 1e-9 * max(1.0, abs(old[k])))
        for k in new if k in old)
    out = out_dir / "channels" / f"{name}.parquet"
    tmp = out.with_name(name + ".tmp.parquet")
    df.write_parquet(tmp)
    evict(tmp)
    back = pl.read_parquet(tmp)
    if not back.equals(df):
        print(f"{name}: READ-BACK MISMATCH, not replacing")
        tmp.unlink()
        ok_all = False
        continue
    if out.exists():
        (out_dir / "_corrupt").mkdir(exist_ok=True)
        out.rename(out_dir / "_corrupt" / f"{name}.parquet")
    tmp.rename(out)
    print(f"{name}: rebuilt {df.height:,} rows, read-back identical, sampling stats {'match' if same else 'DIFFER from'} the original ingest")
    ok_all &= same
print("all verified" if ok_all else "CHECK ABOVE")
