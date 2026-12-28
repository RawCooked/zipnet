"""CP-SAT model (OR-Tools), used only as a second uniqueness prover in the generator when the DFS node
budget runs out. Optional dependency."""
from __future__ import annotations

from ortools.sat.python import cp_model


def _model(p):
    R, C, N = p.rows, p.cols, p.n
    order = p.number_cells()
    m = cp_model.CpModel()
    lit, arcs = {}, []
    for i in range(N):
        r, c = divmod(i, C)
        nb = []
        if c < C - 1 and i not in p.wall_right: nb.append(i + 1)
        if c > 0 and (i - 1) not in p.wall_right: nb.append(i - 1)
        if r < R - 1 and i not in p.wall_down: nb.append(i + C)
        if r > 0 and (i - C) not in p.wall_down: nb.append(i - C)
        for t in nb:
            if t == order[0] or i == order[-1]:
                continue
            x = m.NewBoolVar("")
            lit[i, t] = x
            arcs.append((i + 1, t + 1, x))
    arcs.append((0, order[0] + 1, m.NewConstant(1)))
    arcs.append((order[-1] + 1, 0, m.NewConstant(1)))
    m.AddCircuit(arcs)
    pos = [m.NewIntVar(0, N - 1, "") for _ in range(N)]
    m.Add(pos[order[0]] == 0)
    for (a, b), x in lit.items():
        m.Add(pos[b] == pos[a] + 1).OnlyEnforceIf(x)
    for a, b in zip(order, order[1:]):
        m.Add(pos[a] < pos[b])
    return m, lit, order


def rival_solution(p, sol, time_limit=10.0, workers=1):
    """(proved, rival). proved=True with rival=None means sol is the only solution."""
    m, lit, order = _model(p)
    m.Add(sum(lit[a, b] for a, b in zip(sol, sol[1:]) if (a, b) in lit) <= len(sol) - 2)
    s = cp_model.CpSolver()
    s.parameters.max_time_in_seconds = float(time_limit)
    s.parameters.num_workers = workers
    st = s.Solve(m)
    if st == cp_model.INFEASIBLE:
        return True, None
    if st in (cp_model.OPTIMAL, cp_model.FEASIBLE):
        nxt = {a: b for (a, b), x in lit.items() if s.Value(x)}
        path = [order[0]]
        while path[-1] in nxt:
            path.append(nxt[path[-1]])
        return True, path
    return False, None
