"""Algorithm arena: every algorithm takes a Game (zipnet/arena/common.py) and returns a Result.

    from zipnet.arena import run
    r = run("bfs", puzzle, time_limit=10, state_cap=2_000_000)
"""
import time

from . import astar, bellman_ford, bfs, dfs, dijkstra
from .common import Game, Result

ALGOS = {
    "bfs": ("BFS", bfs.solve, {}),
    "dijkstra": ("Dijkstra", dijkstra.solve, {}),
    "bellman_ford": ("Bellman-Ford", bellman_ford.solve, {}),
    "astar_fifo": ("A*, ties oldest first", astar.solve, {"tie": "fifo"}),
    "astar_lifo": ("A*, ties newest first", astar.solve, {"tie": "lifo"}),
    "astar_random": ("A*, ties random", astar.solve, {"tie": "random"}),
    "astar_deadend_fifo": ("A* + dead-end h, ties oldest", astar.solve, {"tie": "fifo", "deadend": True}),
    "astar_deadend_lifo": ("A* + dead-end h, ties newest", astar.solve, {"tie": "lifo", "deadend": True}),
    "dfs": ("DFS + backtracking", dfs.solve, {}),
    "dfs_prune": ("DFS + pruning", dfs.solve, {"prune": True}),
    "dfs_warnsdorff": ("DFS + pruning + Warnsdorff", dfs.solve, {"prune": True, "order": "warnsdorff"}),
    "dfs_network": ("DFS + pruning + network (ZipNet)", dfs.solve, {"prune": True, "order": "network"}),
}


def run(key: str, p, time_limit: float = 10.0, state_cap: int = 2_000_000, trace_cap: int = 0) -> Result:
    name, fn, kw = ALGOS[key]
    t0 = time.perf_counter()
    kw = dict(kw)
    infer = 0.0
    if key == "dfs_network":
        from ..infer import edge_scores
        kw["scores"] = edge_scores(p).tolist()
        infer = time.perf_counter() - t0
    g = Game(p, time_limit=time_limit - infer, state_cap=state_cap, trace_cap=trace_cap)
    r = fn(g, **kw)
    r.seconds = time.perf_counter() - t0          # inference included
    r.extra["inference_s"] = infer
    return r
