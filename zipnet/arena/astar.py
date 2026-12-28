"""A* on the state graph with h = cells still free. Every state then has f = g + h = N - 1, so A* is
steered entirely by how it breaks ties: oldest first behaves like BFS, newest first like DFS. The dead-end
variant sets h = infinity when the flood-fill cuts prove the state cannot be completed, which removes it."""
import heapq
import random
from itertools import count

from .common import Game, Limit, rebuild

NAME = "A*"
TIES = ("fifo", "lifo", "random")


def solve(g: Game, tie: str = "lifo", deadend: bool = False, seed: int = 0):
    rng = random.Random(seed)
    s0 = g.start_state()
    parent = {s0: None}
    closed = set()
    ctr = count()

    def key(s):
        f = (s[1].bit_count() - 1) + (g.N - s[1].bit_count())      # g + h, always N - 1
        n = next(ctr)
        return (f, n if tie == "fifo" else -n if tie == "lifo" else rng.random())

    heap = [(key(s0), s0, -1)]
    try:
        while heap:
            _, s, tp = heapq.heappop(heap)
            if s in closed:
                continue
            closed.add(s)
            g.tick(len(parent) + len(heap))
            t = g.record(s[0], tp)
            if g.is_goal(s):
                return g.result("solved", rebuild(parent, s), len(parent) + len(heap))
            for c in g.successors(s):
                if c in parent:
                    continue
                if deadend and not g.alive(c):              # h = infinity
                    continue
                parent[c] = s
                heapq.heappush(heap, (key(c), c, t))
    except Limit as e:
        return g.result("DNF", None, len(parent) + len(heap), str(e))
    return g.result("none", None, len(parent))
