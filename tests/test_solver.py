import json
import os
from pathlib import Path

import pytest

from zipnet.arena import ALGOS, run
from zipnet.checker import check, check_puzzle
from zipnet.core import count_solutions, solve
from zipnet.generator import generate
from zipnet.puzzle import Puzzle

HERE = Path(__file__).parent
# The reference grid is kept out of the public repo; point ZIPNET_REF at it to run this test.
REF = Path(os.environ.get("ZIPNET_REF", HERE / "fixtures" / "puzzle-651.json"))


def test_reference_puzzle_651():
    if not REF.exists():
        pytest.skip("reference puzzle not available")
    p = Puzzle.from_json(json.loads(REF.read_text()))
    for order in ("fixed", "warnsdorff"):
        r = solve(p, order, True)
        assert r.path == p.solution
    n, _, proved = count_solutions(p, 2)
    assert proved and n == 1


def test_checker_rejects():
    p = generate(5, 1)
    assert check_puzzle(p, p.solution)[0]
    s = list(p.solution)
    assert not check_puzzle(p, s[:-1])[0]
    assert not check_puzzle(p, s[::-1])[0]                      # starts on the last number
    bad = s[:]
    bad[3], bad[4] = bad[4], bad[3]
    assert not check_puzzle(p, bad)[0]
    assert not check(2, 2, [1, 0, 0, 2], [0], [], [0, 1, 3, 2])[0]   # crosses the wall between 0 and 1
    assert check(2, 2, [1, 0, 0, 2], [], [], [0, 1, 2, 3])[0] is False  # 1 -> 2 is not a side step
    assert check(2, 2, [1, 0, 0, 2], [], [], [0, 2, 3, 1])[0] is False  # ends on 1, not on the last number
    assert check(2, 2, [1, 0, 2, 0], [], [], [0, 1, 3, 2])[0]


@pytest.mark.parametrize("n", [4, 5, 6, 7])
def test_generator_unique_and_reproducible(n):
    for seed in range(5):
        p = generate(n, seed)
        q = generate(n, seed)
        assert p.to_json() == q.to_json()
        assert check_puzzle(p, p.solution)[0]
        cnt, _, proved = count_solutions(p, 2)
        assert proved and cnt == 1


def test_symmetries_distinct_and_canonical():
    p = generate(6, 3)
    keys = {p.transformed(g).key() for g in range(8)}
    canon = {p.transformed(g).canonical_key() for g in range(8)}
    assert len(canon) == 1
    for g in range(8):
        q = p.transformed(g)
        assert check_puzzle(q, q.solution)[0]
    assert len(keys) >= 2


@pytest.mark.parametrize("order", ["fixed", "warnsdorff"])
def test_orders_find_the_unique_solution(order):
    for seed in range(10):
        p = generate(6, 100 + seed)
        for prune in (False, True):
            r = solve(p, order, prune)
            assert r.path == p.solution


def test_trace_replays_to_solution():
    p = generate(6, 7)
    r = solve(p, "fixed", True, trace_cap=100_000)
    path = []
    for t in r.trace:
        if t == -1:
            path.pop()
        else:
            path.append(t)
    assert path == r.path


def test_arena_algorithms_agree():
    keys = [k for k in ALGOS if k != "dfs_network"]
    for seed in range(4):
        p = generate(5, 500 + seed)
        for k in keys:
            r = run(k, p, time_limit=20)
            assert r.status == "solved", k
            assert r.path == p.solution, k
            assert check_puzzle(p, r.path)[0]
