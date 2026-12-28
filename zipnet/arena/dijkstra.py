"""Dijkstra on the state graph. Every move costs 1, so the priority queue pops states in the same layer
order as BFS; the heap only adds overhead."""
import heapq
from itertools import count

from .common import Game, Limit, rebuild

NAME = "Dijkstra"


def solve(g: Game):
    s0 = g.start_state()
    dist = {s0: 0}
    parent = {s0: None}
    tie = count()
    heap = [(0, next(tie), s0, -1)]
    done = set()
    try:
        while heap:
            d, _, s, tp = heapq.heappop(heap)
            if s in done:
                continue
            done.add(s)
            g.tick(len(dist) + len(heap))
            t = g.record(s[0], tp)
            if g.is_goal(s):
                return g.result("solved", rebuild(parent, s), len(dist) + len(heap))
            for c in g.successors(s):
                if d + 1 < dist.get(c, 1 << 30):
                    dist[c] = d + 1
                    parent[c] = s
                    heapq.heappush(heap, (d + 1, next(tie), c, t))
    except Limit as e:
        return g.result("DNF", None, len(dist) + len(heap), str(e))
    return g.result("none", None, len(dist))
