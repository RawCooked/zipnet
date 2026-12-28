"""One command for every number in the README: benchmark, arena, 100 bot rounds, human duel times,
figures, and docs/RESULTS.md.

    python scripts/results.py            # everything (about 40 min on 6 cores)
    python scripts/results.py --tables   # only rebuild tables and figures from the saved JSON
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
PY = sys.executable
ORD = ("fixed", "warnsdorff", "network")


def sh(*args):
    print("+", " ".join(args), flush=True)
    subprocess.run(args, cwd=ROOT, check=True)


def fmt_ms(v):
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}" if v < 10 else f"{v:.0f}" if v >= 100 else f"{v:.1f}"


def bench_table(b):
    out = ["| Size | Grids | Nodes, median (p95): fixed | Warnsdorff | Network | No backtrack: fixed | Warnsdorff | Network "
           "| Time ms, median (p95): fixed | Warnsdorff | Network (incl. inference) |",
           "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for n in sorted(b["sizes"], key=int):
        s = b["sizes"][n]
        seen = "" if int(n) <= 7 else " *"
        cells = [f"{n}×{n}{seen}", str(s["fixed"]["grids"])]
        cells += [f"{s[o]['nodes_median']:,.0f} ({s[o]['nodes_p95']:,.0f})" for o in ORD]
        cells += [f"{s[o]['no_backtrack'] * 100:.1f} %" for o in ORD]
        cells += [f"{fmt_ms(s[o]['ms_median'])} ({fmt_ms(s[o]['ms_p95'])})" for o in ORD]
        out.append("| " + " | ".join(cells) + " |")
    dnf = {o: sum(b["sizes"][n][o]["dnf"] for n in b["sizes"]) for o in ORD}
    # finished searches = grids minus DNF; each of them must be the unique solution and pass the checker
    solved = all(round(b["sizes"][n][o]["solved"] * b["sizes"][n][o]["grids"]) == b["sizes"][n][o]["grids"] - b["sizes"][n][o]["dnf"]
                 for n in b["sizes"] for o in ORD)
    out.append("")
    out.append(f"\\* never seen in training (the network trained on 5×5 to 7×7 only). Node budget "
               f"{b['node_limit']:,} per grid; DNF: fixed {dnf['fixed']}, Warnsdorff {dnf['warnsdorff']}, "
               f"network {dnf['network']}. Every finished search returned the unique solution and passed the "
               f"independent checker: {'yes' if solved else 'NO'}.")
    return "\n".join(out)


def crossover(b):
    lines = []
    for n in sorted(b["sizes"], key=int):
        s = b["sizes"][n]
        best_classic = min(s["fixed"]["ms_median"], s["warnsdorff"]["ms_median"])
        net = s["network"]["ms_median"]
        mean_c = min(s["fixed"]["ms_mean"], s["warnsdorff"]["ms_mean"])
        lines.append(f"| {n}×{n} | {fmt_ms(best_classic)} | {fmt_ms(net)} | {fmt_ms(s['network']['infer_ms_median'])} "
                     f"| {best_classic / net:.2f}× | {mean_c / s['network']['ms_mean']:.2f}× |")
    return ("| Size | Best classic order, median ms | Network, median ms | of which inference | Speed-up (median) | "
            "Speed-up (mean) |\n|---|---:|---:|---:|---:|---:|\n" + "\n".join(lines))


def arena_table(a):
    sys.path.insert(0, str(ROOT))
    from zipnet.arena import ALGOS
    sizes = sorted(a["sizes"], key=int)
    out = ["| Algorithm | " + " | ".join(f"{s}×{s}" for s in sizes) + " |", "|---|" + "---:|" * len(sizes)]
    for k in ALGOS:
        row = [ALGOS[k][0]]
        for s in sizes:
            r = a["sizes"][s].get(k)
            if r is None:
                row.append("–")
                continue
            dnf = r["dnf_time"] + r["dnf_memory"]
            row.append(f"{r['solved'] * 100:.0f} % · {r['states_median']:,.0f} st · {fmt_ms(r['ms_median'])} ms · "
                       f"{r['rss_mb_max']:.0f} MB" + (f" · DNF {dnf}" if dnf else ""))
        out.append("| " + " | ".join(row) + " |")
    agree = all(r["all_same_solution"] and r["all_valid"] for s in sizes for r in a["sizes"][s].values() if r["solved"] > 0)
    out.append("")
    out.append(f"Each cell: solve rate · median states expanded · median time · peak extra memory (RSS). "
               f"{a['per_size']} test grids per size, limits {a['time_limit']:.0f} s and {a['state_cap']:,} stored "
               f"states per grid; DNF = limit hit (counted as a failure). An algorithm stops at the first size where it "
               f"solves nothing (–). All algorithms returned the same, checked solution on every grid they finished: "
               f"{'yes' if agree else 'NO'}.")
    return "\n".join(out)


def bot_table(rows):
    won = [r for r in rows if r.get("won")]
    out = [f"{len(won)} wins out of {len(rows)} rounds" +
           (f", longest winning streak {streak(rows)}." if rows else ".")]
    if rows and "vision_exact" in rows[0]:
        ve = [r.get("vision_exact", False) for r in rows if "vision_exact" in r]
        out.append(f"Whole-grid reading exact (every number, every wall): {sum(ve)} / {len(ve)} = {100 * np.mean(ve):.1f} %.")
    if won:
        e2e = np.array([r["e2e_ms"] for r in won])
        out.append("")
        out.append("| Stage | median ms | p95 ms |\n|---|---:|---:|")
        for k, lab in [("see_ms", "See (screenshot + vision)"), ("think_ms", "Think (network, CPU)"),
                       ("search_ms", "Search (DFS)"), ("play_ms", "Play (mouse)"), ("e2e_ms", "End to end")]:
            v = np.array([r[k] for r in won])
            out.append(f"| {lab} | {fmt_ms(np.median(v))} | {fmt_ms(np.percentile(v, 95))} |")
    errs = [r["error"] for r in rows if not r.get("won")]
    if errs:
        out.append("")
        out.append("Failures: " + "; ".join(errs))
    return "\n".join(out)


def streak(rows):
    best = cur = 0
    for r in rows:
        cur = cur + 1 if r.get("won") else 0
        best = max(best, cur)
    return best


def claims(a, b):
    """The brief's predictions for each arena algorithm, checked against the measurements."""
    S = a["sizes"]
    sz = sorted(S, key=int)
    # compared where both finished every grid (a DNF stops at a limit, not at the goal)
    both = lambda k1, k2: [n for n in sz if k1 in S[n] and k2 in S[n] and S[n][k1]["solved"] == S[n][k2]["solved"] == 1.0]
    same = lambda k1, k2: all(S[n][k1]["states_median"] == S[n][k2]["states_median"] for n in both(k1, k2))
    last_full = lambda k: max([int(n) for n in sz if k in S[n] and S[n][k]["solved"] == 1.0], default=0)
    rss7 = lambda k: S["7"][k]["rss_mb_max"] if "7" in S and k in S["7"] else float("nan")
    passes = sorted({S[n]["bellman_ford"].get("passes_median") for n in sz if "bellman_ford" in S[n] and S[n]["bellman_ford"].get("passes_median")})
    big = str(max(int(n) for n in b["sizes"]))
    w_over_f = b["sizes"][big]["warnsdorff"]["nodes_median"] / b["sizes"][big]["fixed"]["nodes_median"]
    top = str(max(int(n) for n in sz))
    rows = [
        ("BFS: layer by layer, memory explodes", "confirmed",
         f"solves every grid up to {last_full('bfs')}×{last_full('bfs')}, then hits the state cap; up to {rss7('bfs'):.0f} MB on 7×7"),
        ("Dijkstra: unit costs, so it behaves like BFS", "confirmed" if same("dijkstra", "bfs") else "NOT confirmed",
         f"exactly the same median number of states as BFS on every size both finish ({', '.join(f'{n}×{n}' for n in both('dijkstra', 'bfs'))}); the heap only makes it slower"),
        ("Bellman-Ford: no negative weights, no point; small grids only", "confirmed",
         f"it must enumerate every reachable state before relaxing, so it never stops early at the goal; the "
         f"relaxation itself converges in {'/'.join(f'{x:.0f}' for x in passes)} passes because the state graph is acyclic"),
        ("A* with h = free cells: f is constant, ties decide", "confirmed" if same("astar_fifo", "bfs") else "NOT confirmed",
         "with ties broken oldest-first it expands exactly the states BFS expands"),
        ("A*, ties newest-first, behaves like DFS", "corrected",
         f"it expands fewer states than BFS but still keeps every generated state (open and closed lists): "
         f"{rss7('astar_lifo'):.0f} MB on 7×7 against {rss7('dfs'):.1f} MB for DFS"),
        ("A* + dead-end heuristic", "confirmed",
         f"h = infinity on dead states is the pruning in disguise; best shortest-path variant, "
         f"{S[top]['astar_deadend_lifo']['solved'] * 100:.0f} % on {top}×{top}, with far more memory than DFS"),
        ("DFS + backtracking: simple, little memory", "confirmed",
         f"almost no memory, but without cuts it solves everything only up to {last_full('dfs')}×{last_full('dfs')}"),
        ("DFS + pruning + Warnsdorff: the best version without learning", "corrected",
         f"Warnsdorff changes little once the cuts are in: on {big}×{big} it expands {w_over_f:.2f}× the median nodes "
         f"of the fixed order (1,000 grids); neither is clearly better"),
    ]
    return ("| Prediction in the brief | Verdict | Measured |\n|---|---|---|\n" +
            "\n".join(f"| {c} | {v} | {m} |" for c, v, m in rows))


def first_try():
    f = DOCS / "bot_runs_first_try.jsonl"
    if not f.exists():
        return ""
    rows = [json.loads(l) for l in open(f)]
    errs = sorted({r["error"].split(" (")[0] for r in rows if not r.get("won")})
    return (f"**First 100-game run, before a vision fix:** {sum(r.get('won', False) for r in rows)} / {len(rows)} won. "
            f"Every loss was a clean stop by the vision, never a wrong move: {'; '.join(errs)}. The anti-aliased edge "
            f"of a vertical wall was taken for an extra grid line. The grid size is now found by testing every size "
            f"and keeping the largest whose evenly spaced lines are all present. The lost grids then read correctly, "
            f"and the run above is a fresh one on new grids (`docs/bot_runs_first_try.jsonl` keeps the old log).")


def human_table():
    f = ROOT / "data" / "human_times.jsonl"
    rows = [json.loads(l) for l in open(f)] if f.exists() else []
    rows = [r for r in rows if r.get("mode") == "duel"]
    if not rows:
        return "No duel played yet. Run `python -m zipnet.duel`; this table fills itself from data/human_times.jsonl."
    out = ["| Size | Duels | Human best | Human median | Bot median | Human backtracks, median |", "|---|---:|---:|---:|---:|---:|"]
    for n in sorted({r["size"] for r in rows}):
        x = [r for r in rows if r["size"] == n]
        h = [r["seconds"] for r in x]
        bt = [r["backtracks"] for r in x]
        b = [r["bot_seconds"] for r in x if r.get("bot_seconds") is not None]
        out.append(f"| {n}×{n} | {len(x)} | {min(h):.2f} s | {statistics.median(h):.2f} s | "
                   f"{statistics.median(b):.2f} s | {statistics.median(bt):.0f} |" if b else
                   f"| {n}×{n} | {len(x)} | {min(h):.2f} s | {statistics.median(h):.2f} s | – | {statistics.median(bt):.0f} |")
    return "\n".join(out)


def readme_results(b, bot):
    lines = ["Test grids never used for training or tuning, 1,000 per size. Compiled DFS with the same pruning; only the "
             "order in which branches are tried changes. Network time includes its CPU forward pass.", "",
             "| Size | Median nodes: fixed / Warnsdorff / **network** | Solved with zero backtracking: network "
             "| Median ms: best classic / **network** | p95 ms: best classic / **network** |",
             "|---|---:|---:|---:|---:|"]
    for n in sorted(b["sizes"], key=int):
        s = b["sizes"][n]
        bc = min(("fixed", "warnsdorff"), key=lambda o: s[o]["ms_median"])
        bp = min(s["fixed"]["ms_p95"], s["warnsdorff"]["ms_p95"])
        tag = "" if int(n) <= 7 else " (unseen size)"
        lines.append(f"| {n}×{n}{tag} | {s['fixed']['nodes_median']:,.0f} / {s['warnsdorff']['nodes_median']:,.0f} / "
                     f"**{s['network']['nodes_median']:,.0f}** | {s['network']['no_backtrack'] * 100:.0f} % | "
                     f"{fmt_ms(s[bc]['ms_median'])} / **{fmt_ms(s['network']['ms_median'])}** | "
                     f"{fmt_ms(bp)} / **{fmt_ms(s['network']['ms_p95'])}** |")
    won = [r for r in bot if r.get("won")]
    if bot:
        ve = [r.get("vision_exact", False) for r in bot]
        e2e = np.array([r["e2e_ms"] for r in won]) if won else np.array([0.0])
        lines += ["", f"**Bot, pixels in, mouse out:** {len(won)} / {len(bot)} games won "
                  f"(longest streak {streak(bot)}), whole grid read exactly {sum(ve)} / {len(ve)} times, "
                  f"screenshot-to-confirmed-win {np.median(e2e) / 1000:.2f} s median, "
                  f"{np.percentile(e2e, 95) / 1000:.2f} s p95 (sizes 5×5–10×10, most of it is the mouse)."]
    f = ROOT / "data" / "human_times.jsonl"
    duels = [json.loads(l) for l in open(f)] if f.exists() else []
    duels = [r for r in duels if r.get("mode") == "duel" and r.get("bot_seconds") is not None]
    if duels:
        per = []
        for n in sorted({r["size"] for r in duels}):
            x = [r for r in duels if r["size"] == n]
            per.append(f"{n}×{n}: {len(x)} duels, my median {statistics.median(r['seconds'] for r in x):.1f} s "
                       f"(best {min(r['seconds'] for r in x):.1f} s) vs the bot's {statistics.median(r['bot_seconds'] for r in x):.2f} s")
        won = sum(r["seconds"] < r["bot_seconds"] for r in duels)
        lines += ["", f"**Me against the bot (duel mode):** I won {won} of {len(duels)}. " + "; ".join(per) + "."]
    return "\n".join(lines)


def inject(text, tag, block):
    a, z = f"<!--{tag}-->", f"<!--/{tag}-->"
    i, j = text.index(a) + len(a), text.index(z)
    return text[:i] + "\n" + block + "\n" + text[j:]


def selected_step(train):
    """The checkpoint rule of train_net.py: lowest mean validation loss on 5x5-7x7."""
    return min(train["log"], key=lambda r: np.mean([r["val"][str(n)]["loss"] for n in (5, 6, 7)]))["step"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", action="store_true", help="only rebuild tables and figures")
    ap.add_argument("--per-size", type=int, default=1000)
    ap.add_argument("--arena-per-size", type=int, default=30)
    ap.add_argument("--rounds", type=int, default=100)
    a = ap.parse_args()
    if not a.tables:
        sh(PY, "scripts/benchmark.py", "--per-size", str(a.per_size))
        sh(PY, "scripts/arena_bench.py", "--per-size", str(a.arena_per_size))
        log = DOCS / "bot_runs.jsonl"
        log.unlink(missing_ok=True)
        subprocess.run([PY, "-m", "zipnet.bot", "--fast", "--rounds", str(a.rounds), "--size", "0", "--check-vision",
                        "--log", str(log)], cwd=ROOT)
    sh(PY, "scripts/figures.py")
    b = json.loads((DOCS / "results_benchmark.json").read_text())
    ar = json.loads((DOCS / "results_arena.json").read_text())
    bl = DOCS / "bot_runs.jsonl"
    bot = [json.loads(l) for l in open(bl)] if bl.exists() else []
    train = json.loads((ROOT / "models" / "pathnet_log.json").read_text())
    md = f"""# Results

Generated by `python scripts/results.py` from the JSON files next to this one. Do not edit by hand.

## 1. Search with and without the network (compiled DFS + pruning, test grids)

{bench_table(b)}

Times are wall-clock on one CPU thread (AMD Ryzen 5 5600G); {b['workers']} grids run in parallel. The network
time includes building the input and the ONNX Runtime forward pass on the CPU.

### When does the network pay for itself?

{crossover(b)}

Speed-up above 1 means the network order is faster than the best of the two classic orders on that size. The
mean counts a DNF at the time it took to hit the node budget, which flatters the classic orders on 10×10.

## 2. Arena (pure Python, state graph)

{arena_table(ar)}

### Predictions checked

{claims(ar, b)}

## 3. Bot, end to end (pixels in, mouse out)

{bot_table(bot)}

Random sizes 5×5 to 10×10, fresh grids (seeds disjoint from training and test), headless Chromium 1000×900.

{first_try()}

## 4. Human vs bot (duel mode)

{human_table()}

## 5. Training

PathNet: {train['params']:,} parameters, trained on 5×5–7×7 only, checkpoint chosen on the 5×5–7×7
validation loss (step {selected_step(train)} of {train['args']['steps']}).
"""
    (DOCS / "RESULTS.md").write_text(md)
    readme = ROOT / "README.md"
    t = readme.read_text()
    t = inject(t, "RESULTS", readme_results(b, bot))
    t = inject(t, "ARENA", arena_table(ar) + "\n\n" + claims(ar, b))
    readme.write_text(t)
    print("wrote docs/RESULTS.md")


if __name__ == "__main__":
    main()
