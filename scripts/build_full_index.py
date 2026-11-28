"""Build the BM25 index over every jawiki shard (one memory-mapped segment
per parquet file; see webbot.retrieval.sharded).

    python scripts/build_full_index.py --raw data/raw/jawiki --out data/index_full

A shard is cut into segments of at most --segment-size paragraphs, which
bounds the memory a build needs. Shards already built are kept, so an
interrupted build continues.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from webbot.data.jawiki import iter_paragraphs, shard_paths  # noqa: E402
from webbot.retrieval.sharded import build_segment, finish_index  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--raw", default="data/raw/jawiki")
    ap.add_argument("--out", default="data/index_full")
    ap.add_argument("--segment-size", type=int, default=400_000,
                    help="paragraphs per segment (bounds the memory a build needs)")
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    names = []
    for path in shard_paths(args.raw):
        done = out / f"{path.stem}.segments.json"
        if done.exists():
            names += json.loads(done.read_text(encoding="utf-8"))
            print(f"{path.stem}: already built", flush=True)
            continue
        t = time.perf_counter()
        paragraphs = iter_paragraphs([path])
        shard_names, total = [], 0
        while True:
            name = f"{path.stem}-{len(shard_names)}"
            n = build_segment(itertools.islice(paragraphs, args.segment_size), out / name)
            if n == 0:
                shutil.rmtree(out / name)
                break
            shard_names.append(name)
            total += n
            if n < args.segment_size:
                break
        done.write_text(json.dumps(shard_names), encoding="utf-8")  # written last: the shard is complete
        names += shard_names
        print(f"{path.stem}: {total:,} paragraphs in {len(shard_names)} segment(s), "
              f"{time.perf_counter() - t:.0f}s", flush=True)
    finish_index(out, names)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"{len(names)} segments, {size / 2**30:.2f} GB in {out}", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
