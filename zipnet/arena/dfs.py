"""Depth-first search with backtracking, in three strengths sharing one loop:
plain (rules only, fixed order), + pruning (flood-fill cuts), + Warnsdorff (fewest onward exits first),
and + network (highest edge probability first, from one forward pass per grid)."""
from .common import Game, Limit

NAME = "DFS"


def solve(g: Game, prune: bool = False, order: str = "fixed", scores=None):
    """scores[cell][direction] (right, down, left, up) for order='network'."""
    s0 = g.start_state()
    path = [s0[0]]
    stack = [(s0, -1)]
    backtracks = 0

    def ordered(s, moves):
        h, vis = s
        if order == "warnsdorff":
            return sorted(moves, key=lambda v: g.onward(v, vis))
        if order == "network":
            d = {1: 0, g.C: 1, -1: 2, -g.C: 3}
            return sorted(moves, key=lambda v: -scores[h][d[v - h]])
        return moves

    def rec(s, tp):
        nonlocal backtracks
        g.tick(len(path))
        t = g.record(s[0], tp)
        if g.is_goal(s):
            return True
        for v in ordered(s, g.moves(s)):
            c = (v, s[1] | (1 << v))
            if prune and not g.alive(c):
                continue
            path.append(v)
            if rec(c, t):
                return True
            path.pop()
            backtracks += 1
        return False

    try:
        ok = rec(s0, -1)
    except Limit as e:
        return g.result("DNF", None, len(path), str(e), backtracks=backtracks)
    return g.result("solved" if ok else "none", list(path) if ok else None, len(path), backtracks=backtracks)
