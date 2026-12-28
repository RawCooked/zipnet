"""Main benchmark: the compiled DFS with pruning under three move orders, on the test grids.

For every grid: nodes expanded, backtracks, and total time. For the network order the total includes the
ONNX forward pass on the CPU (one thread). The DFS runs single-threaded too; grids run in parallel on
`--workers` processes, one grid per process at a time. A grid that uses up the node budget is a DNF.

    python scripts/benchmark.py                 # all test grids (1000 per size)
    python scripts/benchmark.py --per-size 100  # quicker
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.checker import check_puzzle  # noqa: E402
from zipnet.core import SOLVED, move_scores, solve  # noqa: E402
from zipnet.puzzle import ROOT, load  # noqa: E402

ORDERS = ("fixed", "warnsdorff", "network")
NODE_LIMIT = 20_000_000


def one(p):
    from zipnet.infer import edge_prob
    out = {}
    solve(p, "fixed", True, node_limit=10)                 # numba already compiled in this process
    for order in ORDERS:
        t0 = time.perf_counter()
        score = None
        if order == "network":
            pr = edge_prob(p)
            score = move_scores(pr, p.rows, p.cols)
        t1 = time.perf_counter()
        r = solve(p, order, True, score, node_limit=NODE_LIMIT)
        t2 = time.perf_counter()
        ok = r.status == SOLVED and check_puzzle(p, r.path)[0] and r.path == p.solution
        out[order] = {"nodes": r.nodes, "backtracks": r.backtracks, "solved": bool(ok),
                      "dnf": r.status != SOLVED, "infer_s": t1 - t0, "search_s": t2 - t1, "total_s": t2 - t0}
    return out


def summarise(rows):
    s = {}
    for order in ORDERS:
        x = [r[order] for r in rows]
        nodes = np.array([v["nodes"] for v in x])
        tot = np.array([v["total_s"] for v in x]) * 1000
        s[order] = {"grids": len(x), "solved": float(np.mean([v["solved"] for v in x])),
                    "dnf": int(sum(v["dnf"] for v in x)),
                    "nodes_median": float(np.median(nodes)), "nodes_p95": float(np.percentile(nodes, 95)),
                    "nodes_mean": float(nodes.mean()),
                    "no_backtrack": float(np.mean([v["backtracks"] == 0 for v in x])),
                    "ms_median": float(np.median(tot)), "ms_p95": float(np.percentile(tot, 95)),
                    "ms_mean": float(tot.mean()),
                    "infer_ms_median": float(np.median([v["infer_s"] for v in x]) * 1000)}
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-size", type=int, default=1000)
    ap.add_argument("--sizes", default="5,6,7,8,9,10")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="docs/results_benchmark.json")
    a = ap.parse_args()
    res = {"node_limit": NODE_LIMIT, "workers": a.workers, "sizes": {}}
    with Pool(a.workers) as pool:
        for n in map(int, a.sizes.split(",")):
            ps = load(ROOT / "data" / f"test_{n}.jsonl")[:a.per_size]
            t = time.time()
            rows = pool.map(one, ps, chunksize=4)
            res["sizes"][n] = summarise(rows)
            res["sizes"][n]["per_grid"] = {o: {"nodes": [r[o]["nodes"] for r in rows],
                                               "ms": [round(r[o]["total_s"] * 1000, 4) for r in rows]} for o in ORDERS}
            line = "  ".join(f"{o}: med {res['sizes'][n][o]['nodes_median']:.0f} nodes "
                             f"{res['sizes'][n][o]['ms_median']:.2f} ms, p95 {res['sizes'][n][o]['ms_p95']:.1f} ms, "
                             f"no-bt {res['sizes'][n][o]['no_backtrack']:.0%}, solved {res['sizes'][n][o]['solved']:.1%}"
                             for o in ORDERS)
            print(f"{n}x{n} ({len(ps)} grids, {time.time() - t:.0f}s): {line}", flush=True)
    (ROOT / a.out).write_text(json.dumps(res))


if __name__ == "__main__":
    main()
