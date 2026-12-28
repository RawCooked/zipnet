"""Compiled solver core (numba): depth-first search with backtracking.

* Pruning by flood fill after each move: the free cells must stay connected to the head, the next number
  must be reachable without stepping on a later number, no free cell may become a dead end (except the
  last number), and the black/white cell count must still allow a path (the grid is bipartite).
* Three move orders: FIXED (right, down, left, up), WARNSDORFF (fewest onward exits first) and NETWORK
  (highest edge probability from one forward pass of the network, computed once per grid).
* Counts expanded nodes and backtracks, can collect several solutions (to prove uniqueness) and can record
  a trace of advances and retreats for the visualisation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

FIXED, WARNSDORFF, NETWORK = 0, 1, 2
ORDERS = {"fixed": FIXED, "warnsdorff": WARNSDORFF, "network": NETWORK}
# Direction d: 0 right, 1 down, 2 left, 3 up.
DR = (0, 1, 0, -1)
DC = (1, 0, -1, 0)

SOLVED, EXHAUSTED, LIMIT = 1, 0, -1


def adjacency(p) -> np.ndarray:
    """nbr[i, d] = neighbour of cell i in direction d, or -1 for the border or a wall."""
    R, C = p.rows, p.cols
    nbr = -np.ones((R * C, 4), np.int32)
    for i in range(R * C):
        r, c = divmod(i, C)
        if c < C - 1 and i not in p.wall_right:
            nbr[i, 0] = i + 1
        if r < R - 1 and i not in p.wall_down:
            nbr[i, 1] = i + C
        if c > 0 and (i - 1) not in p.wall_right:
            nbr[i, 2] = i - 1
        if r > 0 and (i - C) not in p.wall_down:
            nbr[i, 3] = i - C
    return nbr


@njit(cache=True)
def _alive(nbr, dots, visited, head, nfree, nxt, K, end, target, colour, mark, stamp, queue):
    """Can the partial path that ends at `head` still be completed? Uses stamps 2*stamp and 2*stamp+1."""
    if nfree == 0:
        return True
    N = dots.shape[0]
    # 1. Free cells connected to the head; count colours and dead ends on the way.
    s = 2 * stamp
    qh, qt = 0, 0
    for d in range(4):
        w = nbr[head, d]
        if w >= 0 and not visited[w] and mark[w] != s:
            mark[w] = s
            queue[qt] = w
            qt += 1
    if qt == 0:
        return False
    black = 0
    while qh < qt:
        u = queue[qh]
        qh += 1
        black += colour[u]
        deg = 0
        for d in range(4):
            w = nbr[u, d]
            if w < 0:
                continue
            if w == head:
                deg += 1
            elif not visited[w]:
                deg += 1
                if mark[w] != s:
                    mark[w] = s
                    queue[qt] = w
                    qt += 1
        if deg < 2 and u != end:
            return False
    if qt != nfree:
        return False
    # 2. Parity: the rest of the path alternates colours from the head to the last number.
    tot = nfree + 1
    black += colour[head]
    white = tot - black
    hb = colour[head] == 1
    eb = colour[end] == 1
    if black == white:
        if hb == eb:
            return False
    elif black == white + 1:
        if not (hb and eb):
            return False
    elif white == black + 1:
        if hb or eb:
            return False
    else:
        return False
    # 3. The next number is reachable through free cells without numbers.
    s = 2 * stamp + 1
    qh, qt = 0, 0
    for d in range(4):
        w = nbr[head, d]
        if w >= 0 and not visited[w] and mark[w] != s and (dots[w] == 0 or w == target):
            if w == target:
                return True
            mark[w] = s
            queue[qt] = w
            qt += 1
    while qh < qt:
        u = queue[qh]
        qh += 1
        for d in range(4):
            w = nbr[u, d]
            if w >= 0 and not visited[w] and mark[w] != s and (dots[w] == 0 or w == target):
                if w == target:
                    return True
                mark[w] = s
                queue[qt] = w
                qt += 1
    return False


@njit(cache=True)
def _candidates(nbr, dots, visited, h, nxt, K, depth, N, mode, score, cand, key, row):
    """Legal moves from h, sorted for the chosen order. Returns how many."""
    m = 0
    for d in range(4):
        w = nbr[h, d]
        if w < 0 or visited[w]:
            continue
        v = dots[w]
        if v > 0 and (v != nxt or (v == K and depth + 2 != N)):
            continue
        if mode == 1:
            k = 0.0
            for e in range(4):
                x = nbr[w, e]
                if x >= 0 and not visited[x]:
                    k += 1.0
        elif mode == 2:
            k = -score[h, d]
        else:
            k = 0.0
        # stable insertion sort on k
        j = m
        while j > 0 and key[row, j - 1] > k:
            cand[row, j] = cand[row, j - 1]
            key[row, j] = key[row, j - 1]
            j -= 1
        cand[row, j] = w
        key[row, j] = k
        m += 1
    return m


@njit(cache=True)
def _search(nbr, dots, colour, mode, score, prune, limit, node_limit, trace, sols):
    N = dots.shape[0]
    K = 0
    start, end = 0, 0
    for i in range(N):
        if dots[i] > K:
            K = dots[i]
        if dots[i] == 1:
            start = i
    for i in range(N):
        if dots[i] == K:
            end = i
    num_cell = np.zeros(K + 2, np.int32)
    for i in range(N):
        if dots[i] > 0:
            num_cell[dots[i]] = i
    visited = np.zeros(N, np.bool_)
    path = np.zeros(N, np.int32)
    cand = np.zeros((N, 4), np.int32)
    key = np.zeros((N, 4), np.float64)
    ncand = np.zeros(N, np.int32)
    ci = np.zeros(N, np.int32)
    nxt_at = np.zeros(N, np.int32)
    mark = np.zeros(N, np.int64)
    queue = np.zeros(N, np.int32)
    stamp = 0
    tcap = trace.shape[0]
    tlen = 0
    nodes = 1
    backtracks = 0
    nsol = 0
    visited[start] = True
    path[0] = start
    depth = 0
    nxt = 2
    nxt_at[0] = nxt
    if N == 1:
        return SOLVED, 1, 0, 0, 0
    ncand[0] = _candidates(nbr, dots, visited, start, nxt, K, 0, N, mode, score, cand, key, 0)
    ci[0] = 0
    if tlen < tcap:
        trace[tlen] = start
        tlen += 1
    while True:
        if ci[depth] < ncand[depth]:
            v = cand[depth, ci[depth]]
            ci[depth] += 1
            nd = depth + 1
            nn = nxt + 1 if dots[v] == nxt else nxt
            visited[v] = True
            nfree = N - 1 - nd
            if prune:
                stamp += 1
                tgt = num_cell[nn] if nn <= K else end
                if not _alive(nbr, dots, visited, v, nfree, nn, K, end, tgt, colour, mark, stamp, queue):
                    visited[v] = False
                    continue
            nodes += 1
            path[nd] = v
            if tlen < tcap:
                trace[tlen] = v
                tlen += 1
            if nfree == 0:
                for i in range(N):
                    sols[nsol, i] = path[i]
                nsol += 1
                if nsol >= limit:
                    return SOLVED, nodes, backtracks, nsol, tlen
                visited[v] = False
                if tlen < tcap:
                    trace[tlen] = -1
                    tlen += 1
                continue
            if node_limit > 0 and nodes >= node_limit:
                return LIMIT, nodes, backtracks, nsol, tlen
            depth = nd
            nxt = nn
            nxt_at[depth] = nxt
            ncand[depth] = _candidates(nbr, dots, visited, v, nxt, K, depth, N, mode, score, cand, key, depth)
            ci[depth] = 0
        else:
            if depth == 0:
                break
            visited[path[depth]] = False
            depth -= 1
            nxt = nxt_at[depth]
            backtracks += 1
            if tlen < tcap:
                trace[tlen] = -1
                tlen += 1
    return (SOLVED if nsol > 0 else EXHAUSTED), nodes, backtracks, nsol, tlen


@dataclass
class SolveResult:
    path: list[int] | None
    status: int              # SOLVED, EXHAUSTED (proved no solution) or LIMIT (node budget used up)
    nodes: int
    backtracks: int
    solutions: list[list[int]]
    trace: list[int] | None  # cell = advance to that cell, -1 = step back


def move_scores(edge_prob: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """From the network's (2, rows, cols) edge probabilities (right, down) to score[cell, direction]."""
    pr = edge_prob[0].reshape(-1)
    pd = edge_prob[1].reshape(-1)
    N = rows * cols
    s = np.zeros((N, 4))
    for i in range(N):
        r, c = divmod(i, cols)
        if c < cols - 1: s[i, 0] = pr[i]
        if r < rows - 1: s[i, 1] = pd[i]
        if c > 0: s[i, 2] = pr[i - 1]
        if r > 0: s[i, 3] = pd[i - cols]
    return s


def solve(p, order: str = "warnsdorff", prune: bool = True, score: np.ndarray | None = None, limit: int = 1,
          node_limit: int = 0, trace_cap: int = 0) -> SolveResult:
    """Solve puzzle p. `score` (cells x 4) is needed for order='network'. node_limit=0 means no limit."""
    nbr = adjacency(p)
    dots = np.asarray(p.dots, np.int32)
    colour = np.array([(i // p.cols + i % p.cols) & 1 for i in range(p.n)], np.int8)
    mode = ORDERS[order]
    if score is None:
        score = np.zeros((p.n, 4))
    trace = np.zeros(max(trace_cap, 1), np.int32)
    sols = np.zeros((limit, p.n), np.int32)
    st, nodes, bt, ns, tl = _search(nbr, dots, colour, mode, np.asarray(score, np.float64), prune, limit,
                                    node_limit, trace, sols)
    solutions = [sols[i].tolist() for i in range(ns)]
    return SolveResult(solutions[0] if solutions else None, int(st), int(nodes), int(bt), solutions,
                       trace[:tl].tolist() if trace_cap else None)


def count_solutions(p, limit: int = 2, node_limit: int = 2_000_000):
    """(solutions found, list of them, proved): proved is False if the node budget ran out first."""
    r = solve(p, "warnsdorff", True, limit=limit, node_limit=node_limit)
    return len(r.solutions), r.solutions, r.status != LIMIT or len(r.solutions) >= limit
