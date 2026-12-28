"""Puzzle data type and file format.

Cells are numbered row * cols + col. `dots[i]` is the number on cell i (0 = none). `wall_right` holds i when
a wall separates i and i + 1; `wall_down` holds i when a wall separates i and i + cols. The JSON form uses
the keys rows, cols, dots, wallRight, wallDown, solution.
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


@dataclass
class Puzzle:
    rows: int
    cols: int
    dots: list[int]
    wall_right: frozenset = frozenset()
    wall_down: frozenset = frozenset()
    solution: list[int] | None = None
    seed: int | None = None

    @property
    def n(self) -> int:
        return self.rows * self.cols

    @property
    def k(self) -> int:
        return max(self.dots)

    def number_cells(self) -> list[int]:
        """Cell of each number; index 0 holds number 1."""
        inv = {v: i for i, v in enumerate(self.dots) if v}
        return [inv[v] for v in range(1, self.k + 1)]

    def to_json(self) -> dict:
        d = {"rows": self.rows, "cols": self.cols, "dots": list(self.dots),
             "wallRight": sorted(self.wall_right), "wallDown": sorted(self.wall_down)}
        if self.solution is not None:
            d["solution"] = list(self.solution)
        if self.seed is not None:
            d["seed"] = self.seed
        return d

    @staticmethod
    def from_json(d: dict) -> "Puzzle":
        return Puzzle(d["rows"], d["cols"], list(d["dots"]), frozenset(d.get("wallRight", [])),
                      frozenset(d.get("wallDown", [])), d.get("solution"), d.get("seed"))

    def transformed(self, g: int) -> "Puzzle":
        """One of the 8 symmetries of the square (g = 0..7): g & 3 quarter turns, then a mirror if g & 4."""
        assert self.rows == self.cols, "symmetries need a square grid"
        n = self.rows

        def f(i):
            r, c = divmod(i, n)
            for _ in range(g & 3):
                r, c = c, n - 1 - r
            if g & 4:
                c = n - 1 - c
            return r * n + c

        dots = [0] * self.n
        for i, v in enumerate(self.dots):
            dots[f(i)] = v
        wr, wd = set(), set()
        for a, b in [(i, i + 1) for i in self.wall_right] + [(i, i + n) for i in self.wall_down]:
            a, b = sorted((f(a), f(b)))
            (wr if b == a + 1 else wd).add(a)
        sol = [f(i) for i in self.solution] if self.solution is not None else None
        return Puzzle(n, n, dots, frozenset(wr), frozenset(wd), sol, self.seed)

    def key(self) -> str:
        """Identity of the grid (numbers and walls, not the solution)."""
        return json.dumps([self.rows, self.cols, self.dots, sorted(self.wall_right), sorted(self.wall_down)])

    def canonical_key(self) -> str:
        """Same key for all 8 symmetric copies, used to keep train, validation and test disjoint."""
        if self.rows != self.cols:
            return self.key()
        return min(self.transformed(g).key() for g in range(8))


def save(puzzles, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for p in puzzles:
            f.write(json.dumps(p.to_json(), separators=(",", ":")) + "\n")


def load(path: Path) -> list[Puzzle]:
    path = Path(path)
    if path.suffix == ".json":
        return [Puzzle.from_json(json.loads(path.read_text()))]
    return [Puzzle.from_json(json.loads(line)) for line in open(path) if line.strip()]
