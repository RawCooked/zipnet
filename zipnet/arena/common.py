"""Shared state graph for the algorithm arena (pure Python, so every algorithm pays the same costs).

A state is (head, visited) with `visited` a bitmask over the cells. An edge is one legal move. The next
number is not stored: numbers are met in order, so it is 1 + the count of numbered cells already visited.
The goal is the state where every cell is visited (the head is then on the last number).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field


class Limit(Exception):
    """Raised when an algorithm runs out of time or memory: it then counts as DNF."""


@dataclass
class Result:
    status: str                    # "solved", "DNF" or "none" (search finished, no solution)
    path: list[int] | None
    states: int                    # states expanded
    peak_states: int               # most states held in memory at once (frontier + closed + stack)
    seconds: float = 0.0
    reason: str = ""
    extra: dict = field(default_factory=dict)
    trace_heads: list[int] = field(default_factory=list)    # expanded states in order: head cell ...
    trace_parent: list[int] = field(default_factory=list)   # ... and index of the parent in this list


class Game:
    def __init__(self, p, time_limit: float = 10.0, state_cap: int = 2_000_000, trace_cap: int = 0):
        self.p = p
        R, C = self.R, self.C = p.rows, p.cols
        self.N = R * C
        self.full = (1 << self.N) - 1
        can = [0, 0, 0, 0]              # cells that may step right, down, left, up
        for i in range(self.N):
            r, c = divmod(i, C)
            if c < C - 1 and i not in p.wall_right: can[0] |= 1 << i
            if r < R - 1 and i not in p.wall_down: can[1] |= 1 << i
            if c > 0 and (i - 1) not in p.wall_right: can[2] |= 1 << i
            if r > 0 and (i - C) not in p.wall_down: can[3] |= 1 << i
        self.can = can
        self.step = (1, C, -1, -C)
        self.dots = list(p.dots)
        self.K = max(self.dots)
        self.order = p.number_cells()
        self.start, self.end = self.order[0], self.order[-1]
        self.endbit = 1 << self.end
        self.clue_mask = sum(1 << i for i, v in enumerate(self.dots) if v)
        self.black = sum(1 << i for i in range(self.N) if (i // C + i % C) % 2)
        self.time_limit, self.state_cap, self.trace_cap = time_limit, state_cap, trace_cap
        self.t0 = time.perf_counter()
        self.expanded = 0
        self.peak = 0
        self.trace_heads: list[int] = []
        self.trace_parent: list[int] = []

    # -- bookkeeping shared by all algorithms
    def tick(self, held: int):
        """Call once per expanded state with the number of states currently held."""
        self.expanded += 1
        if held > self.peak:
            self.peak = held
        if held > self.state_cap:
            raise Limit("memory")
        if (self.expanded & 1023) == 0 and time.perf_counter() - self.t0 > self.time_limit:
            raise Limit("time")

    def record(self, head: int, parent: int) -> int:
        if len(self.trace_heads) < self.trace_cap:
            self.trace_heads.append(head)
            self.trace_parent.append(parent)
            return len(self.trace_heads) - 1
        return -1

    # -- the state graph
    def start_state(self):
        return self.start, 1 << self.start

    def is_goal(self, s) -> bool:
        return s[1] == self.full

    def next_number(self, visited: int) -> int:
        return (visited & self.clue_mask).bit_count() + 1

    def moves(self, s):
        """Legal next heads from state s, in the fixed order right, down, left, up."""
        h, vis = s
        nxt = self.next_number(vis)
        out = []
        for d in range(4):
            if self.can[d] >> h & 1:
                v = h + self.step[d]
                if vis >> v & 1:
                    continue
                k = self.dots[v]
                if k and (k != nxt or (k == self.K and vis.bit_count() != self.N - 1)):
                    continue
                out.append(v)
        return out

    def successors(self, s):
        h, vis = s
        return [(v, vis | (1 << v)) for v in self.moves(s)]

    def spread(self, s: int) -> int:
        C, can = self.C, self.can
        return ((s & can[0]) << 1) | ((s & can[1]) << C) | ((s & can[2]) >> 1) | ((s & can[3]) >> C)

    def fill(self, seed: int, inside: int) -> int:
        reach = seed & inside
        while True:
            nr = reach | (self.spread(reach) & inside)
            if nr == reach:
                return reach
            reach = nr

    def alive(self, s) -> bool:
        """The same four BFS / flood-fill cuts as the compiled core (zipnet/core.py)."""
        h, vis = s
        free = self.full & ~vis
        if not free:
            return True
        hb = 1 << h
        if self.fill(self.spread(hb), free) != free:                 # free cells connected to the head
            return False
        C, can, a = self.C, self.can, free | hb                      # dead ends
        mr = free & can[0] & (a >> 1)
        md = free & can[1] & (a >> C)
        ml = free & can[2] & (a << 1)
        mu = free & can[3] & (a << C)
        ge2 = (mu & md) | (mu & ml) | (mu & mr) | (md & ml) | (md & mr) | (ml & mr)
        if free & ~ge2 & ~self.endbit:
            return False
        b = (a & self.black).bit_count()                             # colour count
        w = a.bit_count() - b
        hbk, ebk = bool(self.black & hb), bool(self.black & self.endbit)
        if not ((b == w and hbk != ebk) or (b == w + 1 and hbk and ebk) or (w == b + 1 and not hbk and not ebk)):
            return False
        tgt = 1 << self.order[self.next_number(vis) - 1]             # next number reachable
        return bool(self.fill(self.spread(hb), (free & ~self.clue_mask) | tgt) & tgt)

    def onward(self, v: int, vis: int) -> int:
        return (self.spread(1 << v) & ~vis & ~(1 << v) & self.full).bit_count()

    def result(self, status, path, peak, reason="", **extra) -> Result:
        return Result(status, path, self.expanded, max(peak, self.peak), time.perf_counter() - self.t0, reason, extra,
                      self.trace_heads, self.trace_parent)


def rebuild(parent: dict, s) -> list[int]:
    """Path from the start to state s, following parent links {state: parent state}."""
    out = []
    while s is not None:
        out.append(s[0])
        s = parent[s]
    return out[::-1]
