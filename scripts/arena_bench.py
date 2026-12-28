"""Arena benchmark: every algorithm on the same test grids, from 4x4 upwards, until it gives up.

Each (algorithm, grid) runs in a freshly forked process, so its peak memory can be read from the OS
(peak resident set size minus the size at fork). Limits: --time seconds and --cap stored states per grid;
hitting either is a DNF and counts as a failure. An algorithm stops at the first size where it solves
nothing.

    python scripts/arena_bench.py --per-size 30
"""
import argparse
import json
import resource
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.arena import ALGOS, run  # noqa: E402
from zipnet.checker import check_puzzle  # noqa: E402
from zipnet.puzzle import ROOT, load  # noqa: E402


def task(args):
    key, p, tl, cap = args
    base = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    r = run(key, p, time_limit=tl, state_cap=cap)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    same = r.path == p.solution if r.status == "solved" else None
    return {"status": r.status, "reason": r.reason, "states": r.states, "peak_states": r.peak_states,
            "seconds": r.seconds, "rss_mb": max(0, peak - base) / 1024, "same_solution": same,
            "valid": check_puzzle(p, r.path)[0] if r.path else None, "extra": r.extra}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-size", type=int, default=30)
    ap.add_argument("--time", type=float, default=10.0)
    ap.add_argument("--cap", type=int, default=2_000_000)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--max-size", type=int, default=10)
    ap.add_argument("--out", default="docs/results_arena.json")
    a = ap.parse_args()
    alive = list(ALGOS)
    res = {"time_limit": a.time, "state_cap": a.cap, "per_size": a.per_size, "sizes": {}}
    ctx = get_context("fork")
    # Load the ONNX session and the compiled code once, before forking, so the network entry pays only its
    # steady-state inference time like in a running bot (not the one-off library load).
    from zipnet.generator import generate
    run("dfs_network", generate(5, 0))
    for n in range(4, a.max_size + 1):
        if not alive:
            break
        ps = load(ROOT / "data" / f"test_{n}.jsonl")[:a.per_size]
        res["sizes"][n] = {}
        for key in list(alive):
            t = time.time()
            with ctx.Pool(a.workers, maxtasksperchild=1) as pool:
                rows = pool.map(task, [(key, p, a.time, a.cap) for p in ps], chunksize=1)
            solved = [r for r in rows if r["status"] == "solved"]
            st = np.array([r["states"] for r in rows])
            sec = np.array([r["seconds"] for r in rows]) * 1000
            summary = {"grids": len(rows), "solved": len(solved) / len(rows),
                       "dnf_time": sum(r["reason"] == "time" for r in rows),
                       "dnf_memory": sum(r["reason"] == "memory" for r in rows),
                       "states_median": float(np.median(st)), "states_p95": float(np.percentile(st, 95)),
                       "ms_median": float(np.median(sec)), "ms_p95": float(np.percentile(sec, 95)),
                       "peak_states_max": int(max(r["peak_states"] for r in rows)),
                       "rss_mb_max": float(max(r["rss_mb"] for r in rows)),
                       "all_same_solution": all(r["same_solution"] for r in solved),
                       "all_valid": all(r["valid"] for r in solved)}
            if key == "bellman_ford" and solved:
                summary["passes_median"] = float(np.median([r["extra"]["passes"] for r in solved]))
            res["sizes"][n][key] = summary
            print(f"{n}x{n} {ALGOS[key][0]:<36} solved {summary['solved']:>6.1%}  states med {summary['states_median']:>10.0f}"
                  f"  ms med {summary['ms_median']:>9.1f}  peak {summary['peak_states_max']:>9}  rss {summary['rss_mb_max']:>7.1f} MB"
                  f"  ({time.time() - t:.0f}s)", flush=True)
            if not solved:
                alive.remove(key)
        (ROOT / a.out).write_text(json.dumps(res, indent=1))
    (ROOT / a.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
