"""Breadth-first search on the state graph: explores layer by layer, so it holds every partial path of the
current length at once. The goal sits at depth N - 1, the deepest layer."""
from collections import deque

from .common import Game, Limit, rebuild

NAME = "BFS"


def solve(g: Game):
    s0 = g.start_state()
    parent = {s0: None}
    queue = deque([(s0, -1)])
    try:
        while queue:
            s, tp = queue.popleft()
            g.tick(len(parent))
            t = g.record(s[0], tp)
            if g.is_goal(s):
                return g.result("solved", rebuild(parent, s), len(parent))
            for c in g.successors(s):
                if c not in parent:
                    parent[c] = s
                    queue.append((c, t))
    except Limit as e:
        return g.result("DNF", None, len(parent), str(e))
    return g.result("none", None, len(parent))
