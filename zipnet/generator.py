"""Random puzzles with a unique solution, reproducible by seed.

1. A random Hamiltonian path: a serpentine shuffled by backbite moves.
2. Optional walls, drawn as short straight segments on edges the path does not use.
3. A few numbers on the path (always the first and the last cell).
4. While the solver finds a second solution, add a wall or a number that the rival path violates.
5. Remove the numbers the puzzle does not need, so grids are close to minimal and not over-clued.

Uniqueness is proved by exhaustive DFS; if its node budget runs out, CP-SAT tries to prove it. A clue is
added when neither can, so no grid is ever kept without a proof.
"""
from __future__ import annotations

import numpy as np

from .core import count_solutions
from .puzzle import Puzzle


def neighbours(n, i):
    r, c = divmod(i, n)
    if c < n - 1: yield i + 1
    if r < n - 1: yield i + n
    if c > 0: yield i - 1
    if r > 0: yield i - n


def random_path(n: int, rng: np.random.Generator, moves: int | None = None) -> list[int]:
    path = [r * n + (c if r % 2 == 0 else n - 1 - c) for r in range(n) for c in range(n)]
    for _ in range(moves if moves is not None else 15 * n ** 3):
        if rng.random() < 0.5:
            path.reverse()
        end = path[-1]
        nb = list(neighbours(n, end))
        x = nb[rng.integers(len(nb))]
        j = path.index(x)
        if j == len(path) - 2:
            continue
        path[j + 1:] = path[j + 1:][::-1]
    if rng.random() < 0.5:
        path.reverse()
    return path


def _edge_id(n, a, b):
    a, b = min(a, b), max(a, b)
    return ("R", a) if b == a + 1 else ("D", a)


def _cp_unique(p: Puzzle, time_limit: float):
    try:
        from .cpsat import rival_solution
    except ImportError:
        return False, None
    return rival_solution(p, p.solution, time_limit=time_limit)


def is_unique(p: Puzzle, node_limit: int, cp_time: float):
    """(proved unique, a rival solution or None)."""
    cnt, sols, proved = count_solutions(p, 2, node_limit)
    if proved:
        rival = next((s for s in sols if s != p.solution), None)
        return cnt == 1, rival
    ok, rival = _cp_unique(p, cp_time)
    return ok and rival is None, rival


def generate(n: int, seed: int, walls: bool | None = None, node_limit: int = 300_000, cp_time: float = 10.0,
             minimise: bool = True) -> Puzzle:
    rng = np.random.default_rng(seed)
    if walls is None:
        walls = bool(rng.random() < 0.5)
    path = random_path(n, rng)
    used = {_edge_id(n, a, b) for a, b in zip(path, path[1:])}
    wr, wd = set(), set()
    if walls:
        segments = int(rng.integers(max(1, n // 3), n))
        for _ in range(segments):
            i = int(rng.integers(n * n))
            kind = "R" if rng.random() < 0.5 else "D"
            length = int(rng.integers(1, 4))
            # an R-wall (between i and i+1) extends downwards, a D-wall (between i and i+n) to the right
            r0, c0 = divmod(i, n)
            for s in range(length):
                r, c = (r0 + s, c0) if kind == "R" else (r0, c0 + s)
                if r >= n or c >= n or (kind == "R" and c == n - 1) or (kind == "D" and r == n - 1):
                    break
                j = r * n + c
                if (kind, j) in used:
                    break
                (wr if kind == "R" else wd).add(j)
    m = int(rng.integers(max(1, n // 2 - 1), n))
    pos = {0, n * n - 1} | {int(x) for x in rng.choice(np.arange(1, n * n - 1), size=m, replace=False)}

    def make(pos_):
        dots = [0] * (n * n)
        for k, i in enumerate(sorted(pos_)):
            dots[path[i]] = k + 1
        return Puzzle(n, n, dots, frozenset(wr), frozenset(wd), list(path), seed)

    for _ in range(200):
        ok, rival = is_unique(make(pos), node_limit, cp_time)
        if ok:
            break
        if rival is not None and walls and rng.random() < 0.5:
            cand = [_edge_id(n, a, b) for a, b in zip(rival, rival[1:]) if _edge_id(n, a, b) not in used]
            kind, j = cand[rng.integers(len(cand))]
            (wr if kind == "R" else wd).add(j)
            continue
        if rival is not None:
            diff = [i for i in range(1, n * n - 1) if rival[i] != path[i] and i not in pos]
        else:
            diff = [i for i in range(1, n * n - 1) if i not in pos]
        pos.add(int(diff[rng.integers(len(diff))]))
    else:
        raise RuntimeError(f"could not make a unique puzzle (n={n}, seed={seed})")
    if minimise:
        for i in rng.permutation(sorted(pos - {0, n * n - 1})):
            trial = pos - {int(i)}
            if is_unique(make(trial), node_limit, cp_time)[0]:
                pos = trial
    return make(pos)
