"""Independent solution checker. It shares no code with the solvers on purpose: it reads only the raw
puzzle fields and re-implements every rule from scratch."""


def check(rows: int, cols: int, dots, wall_right, wall_down, path) -> tuple[bool, str]:
    """Return (True, "ok") if `path` solves the puzzle, else (False, reason)."""
    n = rows * cols
    if path is None:
        return False, "no path"
    path = [int(x) for x in path]
    if len(path) != n:
        return False, f"path has {len(path)} cells, grid has {n}"
    if any(not 0 <= x < n for x in path):
        return False, "cell outside the grid"
    if len(set(path)) != n:
        return False, "a cell is visited twice"
    wr, wd = set(wall_right), set(wall_down)
    for a, b in zip(path, path[1:]):
        ra, ca = divmod(a, cols)
        rb, cb = divmod(b, cols)
        if abs(ra - rb) + abs(ca - cb) != 1:
            return False, f"step {a}->{b} is not to a side neighbour"
        lo = min(a, b)
        if ra == rb and lo in wr:
            return False, f"step {a}->{b} crosses a wall"
        if ca == cb and lo in wd:
            return False, f"step {a}->{b} crosses a wall"
    numbers = [dots[x] for x in path if dots[x]]
    k = max(dots)
    if numbers != list(range(1, k + 1)):
        return False, "numbers are not met in order 1..K"
    if dots[path[0]] != 1:
        return False, "path does not start on 1"
    if dots[path[-1]] != k:
        return False, "path does not end on the last number"
    return True, "ok"


def check_puzzle(p, path) -> tuple[bool, str]:
    return check(p.rows, p.cols, p.dots, p.wall_right, p.wall_down, path)
