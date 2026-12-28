"""Bellman-Ford on the state graph. It needs the whole edge list, so it first enumerates every reachable
state, then relaxes all edges pass after pass until nothing changes. No weight is negative here, so its one
advantage over Dijkstra is unused. Small grids only."""
from .common import Game, Limit, rebuild

NAME = "Bellman-Ford"


def solve(g: Game):
    s0 = g.start_state()
    index = {s0: 0}
    states = [s0]
    edges = []
    tparent = [-1]
    try:
        i = 0
        while i < len(states):                      # enumerate the state graph
            s = states[i]
            g.tick(len(states) + len(edges))
            tparent[i] = g.record(s[0], tparent[i]) if i else g.record(s[0], -1)
            for c in g.successors(s):
                if c not in index:
                    index[c] = len(states)
                    states.append(c)
                    tparent.append(tparent[i])
                edges.append((i, index[c]))
            i += 1
        INF = 1 << 30
        dist = [INF] * len(states)
        par = [-1] * len(states)
        dist[0] = 0
        passes, relax = 0, 0
        for _ in range(len(states) - 1):            # relax until stable
            passes += 1
            changed = False
            for a, b in edges:
                relax += 1
                if dist[a] + 1 < dist[b]:
                    dist[b] = dist[a] + 1
                    par[b] = a
                    changed = True
            if not changed:
                break
    except Limit as e:
        return g.result("DNF", None, len(states) + len(edges), str(e))
    goal = next((j for j, s in enumerate(states) if g.is_goal(s)), None)
    if goal is None:
        return g.result("none", None, len(states) + len(edges), passes=passes, relaxations=relax)
    path = []
    while goal != -1:
        path.append(states[goal][0])
        goal = par[goal]
    return g.result("solved", path[::-1], len(states) + len(edges), passes=passes, relaxations=relax)
