"""Generate the train / validation / test grids.

Seeds are disjoint by construction (train 1e6 * size + i, validation 2e8 + ..., test 3e8 + ...), and any grid
whose canonical form (all 8 symmetries) appears in an earlier split is dropped, so no test grid is a rotated
or mirrored copy of a training grid.

    python scripts/make_data.py            # full set (about 25 min on 12 threads)
    python scripts/make_data.py --small    # quick set for checking the pipeline
"""
import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.generator import generate  # noqa: E402
from zipnet.puzzle import ROOT, save  # noqa: E402

DATA = ROOT / "data"


def _job(a):
    n, seed = a
    return generate(n, seed)


def build(split, sizes, count, base, pool, seen):
    for n in sizes:
        t = time.time()
        jobs = [(n, base + 1000 * 1000 * n + i) for i in range(int(count * 1.15) + 20)]
        out = []
        for p in pool.imap(_job, jobs, chunksize=8):
            key = p.canonical_key()
            if key in seen:
                continue
            seen.add(key)
            out.append(p)
            if len(out) == count:
                break
        save(out, DATA / f"{split}_{n}.jsonl")
        print(f"{split} {n}x{n}: {len(out)} grids in {time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    f = 0.02 if a.small else 1.0
    seen: set[str] = set()
    with Pool(11) as pool:
        # Test first, so validation and train drop anything that collides with it.
        build("test", range(4, 11), int(1000 * f) or 10, 300_000_000, pool, seen)
        build("val", range(5, 11), int(500 * f) or 10, 200_000_000, pool, seen)
        build("train", range(5, 8), int(20000 * f), 0, pool, seen)
