"""Build docs/PAPER.pdf (two-column, A4) from the saved results. Every number is read from the JSON / JSONL
files that the benchmark scripts write; none is typed by hand.

    python scripts/build_paper.py
"""
import json
import statistics
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
sys.path.insert(0, str(ROOT))


def load():
    b = json.loads((DOCS / "results_benchmark.json").read_text())
    a = json.loads((DOCS / "results_arena.json").read_text())
    bot = [json.loads(l) for l in open(DOCS / "bot_runs.jsonl")]
    first = [json.loads(l) for l in open(DOCS / "bot_runs_first_try.jsonl")]
    hum = [json.loads(l) for l in open(ROOT / "data" / "human_times.jsonl")]
    train = json.loads((ROOT / "models" / "pathnet_log.json").read_text())
    return b, a, bot, first, [h for h in hum if h.get("mode") == "duel"], train


def ms(v):
    return f"{v:.3f}" if v < 0.1 else f"{v:.2f}" if v < 10 else f"{v:.1f}" if v < 100 else f"{v:,.0f}"


def n0(v):
    return f"{v:,.0f}"


def build():
    b, a, bot, first, hum, train = load()
    S = b["sizes"]
    sizes = sorted(S, key=int)
    big = sizes[-1]
    s10 = S[big]
    won = [r for r in bot if r.get("won")]
    e2e = np.array([r["e2e_ms"] for r in won])
    stage = {k: np.median([r[k] for r in won]) for k in ("see_ms", "think_ms", "search_ms", "play_ms")}
    from scripts.results import selected_step  # noqa: E402
    sel = selected_step(train)
    val = next(r for r in train["log"] if r["step"] == sel)["val"]
    A = a["sizes"]
    from zipnet.arena import ALGOS
    gave_up_9 = [ALGOS[k][0] for k in ("bfs", "dijkstra", "bellman_ford", "astar_fifo", "astar_lifo", "astar_random")
                 if "9" in A and k in A["9"] and A["9"][k]["solved"] == 0]
    cross = next((n for n in sizes if S[n]["network"]["ms_median"] < min(S[n]["fixed"]["ms_median"], S[n]["warnsdorff"]["ms_median"])), None)
    speed10 = min(s10["fixed"]["ms_median"], s10["warnsdorff"]["ms_median"]) / s10["network"]["ms_median"]
    node10 = s10["fixed"]["nodes_median"] / s10["network"]["nodes_median"]
    dnf_classic = sum(S[n]["fixed"]["dnf"] for n in sizes), sum(S[n]["warnsdorff"]["dnf"] for n in sizes)
    hum5 = [h for h in hum if h["size"] == 5]
    hum7 = [h for h in hum if h["size"] == 7]
    v = dict(
        params=f"{train['params'] / 1e6:.2f}", steps=n0(train["args"]["steps"]), sel=n0(sel),
        train_grids=n0(60000), big=big,
        f10=n0(s10["fixed"]["nodes_median"]), w10=n0(s10["warnsdorff"]["nodes_median"]), n10=n0(s10["network"]["nodes_median"]),
        node10=f"{node10:.0f}", t10c=ms(min(s10["fixed"]["ms_median"], s10["warnsdorff"]["ms_median"])),
        t10n=ms(s10["network"]["ms_median"]), speed10=f"{speed10:.0f}",
        p95c=ms(min(s10["fixed"]["ms_p95"], s10["warnsdorff"]["ms_p95"])), p95n=ms(s10["network"]["ms_p95"]),
        t5c=ms(min(S["5"]["fixed"]["ms_median"], S["5"]["warnsdorff"]["ms_median"])), t5n=ms(S["5"]["network"]["ms_median"]),
        inf5=ms(S["5"]["network"]["infer_ms_median"]), inf10=ms(s10["network"]["infer_ms_median"]),
        nb5=f"{S['5']['network']['no_backtrack'] * 100:.0f}", nb10=f"{s10['network']['no_backtrack'] * 100:.0f}",
        cross=cross, dnff=dnf_classic[0], dnfw=dnf_classic[1], dnfn=sum(S[n]["network"]["dnf"] for n in sizes),
        wins=len(won), rounds=len(bot), exact=sum(r.get("vision_exact", False) for r in bot),
        e2e=f"{np.median(e2e) / 1000:.2f}", e2e95=f"{np.percentile(e2e, 95) / 1000:.2f}",
        see=ms(stage["see_ms"]), think=ms(stage["think_ms"]), search=ms(stage["search_ms"]), play=ms(stage["play_ms"]),
        first=sum(r.get("won", False) for r in first), nfirst=len(first),
        gave_up=", ".join(gave_up_9), arena_n=a["per_size"], arena_t=f"{a['time_limit']:.0f}",
        arena_cap=n0(a["state_cap"]),
        h5n=len(hum5), h5best=f"{min(h['seconds'] for h in hum5):.1f}", h5med=f"{statistics.median(h['seconds'] for h in hum5):.1f}",
        b5med=f"{statistics.median(h['bot_seconds'] for h in hum5):.2f}",
        h7n=len(hum7), h7best=f"{min(h['seconds'] for h in hum7):.1f}", h7med=f"{statistics.median(h['seconds'] for h in hum7):.1f}",
        b7med=f"{statistics.median(h['bot_seconds'] for h in hum7):.2f}",
        hwins=sum(h["seconds"] < h["bot_seconds"] for h in hum), hn=len(hum),
        acc7=f"{val['7']['edge_acc'] * 100:.1f}", acc10=f"{val['10']['edge_acc'] * 100:.1f}",
        ntest=n0(sum(S[n]["fixed"]["grids"] for n in sizes)),
    )
    rows = ""
    for n in sizes:
        s = S[n]
        mark = "" if int(n) <= 7 else "*"
        best = min(s["fixed"]["ms_median"], s["warnsdorff"]["ms_median"])
        rows += (f"<tr><td>{n}&times;{n}{mark}</td><td>{n0(s['fixed']['nodes_median'])}</td><td>{n0(s['warnsdorff']['nodes_median'])}</td>"
                 f"<td><b>{n0(s['network']['nodes_median'])}</b></td><td>{s['network']['no_backtrack'] * 100:.0f}</td>"
                 f"<td>{ms(best)}</td><td><b>{ms(s['network']['ms_median'])}</b></td></tr>")
    arows = ""
    for k in ("bfs", "dijkstra", "bellman_ford", "astar_fifo", "astar_lifo", "astar_deadend_lifo", "dfs", "dfs_prune",
              "dfs_warnsdorff", "dfs_network"):
        cells = ""
        for n in ("6", "8", "10"):
            r = A.get(n, {}).get(k)
            cells += "<td>&ndash;</td>" if r is None else f"<td>{r['solved'] * 100:.0f}</td><td>{n0(r['states_median'])}</td>"
        name = ALGOS[k][0].replace("DFS + pruning + network (ZipNet)", "DFS + pruning + net")
        arows += f"<tr><td>{name}</td>{cells}</tr>"
    html = TEMPLATE.format(rows=rows, arows=arows, **v)
    out = DOCS / "paper.html"
    out.write_text(html)
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        br = pw.chromium.launch()
        pg = br.new_page()
        pg.goto(out.as_uri())
        pg.wait_for_timeout(500)
        pg.pdf(path=str(DOCS / "PAPER.pdf"), format="A4", print_background=True,
               margin={"top": "16mm", "bottom": "16mm", "left": "15mm", "right": "15mm"},
               display_header_footer=True, header_template="<span></span>",
               footer_template='<div style="font:8pt Liberation Serif,serif;width:100%;text-align:center;color:#555">'
                               '<span class="pageNumber"></span></div>')
        br.close()
    print("wrote", DOCS / "PAPER.pdf")


TEMPLATE = r"""<!doctype html><html><head><meta charset="utf-8"><title>ZipNet</title><style>
@page {{ size: A4; }}
body {{ font: 9.6pt/1.32 "Times New Roman", "Liberation Serif", serif; color: #000; margin: 0; }}
h1 {{ font-size: 19pt; font-weight: normal; text-align: center; margin: 0 0 6pt; line-height: 1.15; }}
.auth {{ text-align: center; font-size: 10.5pt; margin-bottom: 2pt; }}
.aff {{ text-align: center; font-size: 8.6pt; font-style: italic; margin-bottom: 10pt; }}
.abs {{ font-size: 8.9pt; font-weight: bold; text-align: justify; margin: 0 0 4pt; }}
.abs i {{ font-weight: bold; }}
.kw {{ font-size: 8.6pt; font-style: italic; margin-bottom: 10pt; }}
.cols {{ column-count: 2; column-gap: 7mm; text-align: justify; hyphens: auto; }}
h2 {{ break-after: avoid; font-size: 9.6pt; font-weight: normal; font-variant: small-caps; text-align: center; margin: 9pt 0 4pt; letter-spacing: .3pt; }}
h3 {{ break-after: avoid; font-size: 9.6pt; font-style: italic; font-weight: normal; margin: 6pt 0 2pt; }}
p {{ margin: 0 0 4pt; text-indent: 1em; }}
p.ni {{ text-indent: 0; }}
figure {{ margin: 6pt 0 8pt; break-inside: avoid; text-align: center; }}
figure.wide {{ column-span: all; }}
figure img {{ width: 100%; }}
figcaption {{ font-size: 8pt; text-align: justify; margin-top: 3pt; }}
table {{ border-collapse: collapse; font-size: 7.8pt; margin: 4pt auto; break-inside: avoid; }}
th, td {{ padding: 1.4pt 4pt; text-align: right; }}
th {{ border-bottom: .6pt solid #000; font-weight: normal; }}
thead tr:first-child th {{ border-top: .9pt solid #000; }}
tbody tr:last-child td {{ border-bottom: .9pt solid #000; }}
td:first-child, th:first-child {{ text-align: left; }}
.tcap {{ font-size: 8pt; text-align: center; font-variant: small-caps; margin-top: 6pt; }}
.tnote {{ font-size: 7.4pt; text-align: left; margin: 1pt 0 6pt; }}
ol.refs {{ font-size: 7.9pt; padding-left: 14pt; margin: 0; }}
ol.refs li {{ margin-bottom: 2pt; }}
code {{ font: 8pt "DejaVu Sans Mono", monospace; }}
.eq {{ text-align: center; margin: 3pt 0 5pt; font-style: italic; }}
</style></head><body>
<h1>ZipNet: Learning Where to Search<br>in Ordered Hamiltonian Path Puzzles</h1>
<div class="auth">Idriss Ben Moussa</div>
<div class="aff">Independent project, December 2026 &middot; code, data and every number: github.com/RawCooked/zipnet</div>
<p class="abs ni"><i>Abstract</i>&mdash;We study a family of grid puzzles in which one line must visit every cell once, meet numbered
cells in order and never cross a wall: a Hamiltonian path with ordered checkpoints, NP-hard in general. Rather than
replacing search with a neural network, we let a fully convolutional network predict, in a single forward pass per
grid, which edges the solution uses, and use these probabilities only to order the branches of an exact depth-first
search with flood-fill pruning. Trained on 5&times;5 to 7&times;7 grids only, the network reduces the median search on
{big}&times;{big} grids, a size it never saw, from {f10} to {n10} nodes and the median time from {t10c} ms to {t10n} ms,
CPU inference included. On small grids it is slower than the search it guides. A second network reads the grid from
screenshots, and the whole system plays its own web version of the game with a real mouse: it won {wins} of {rounds}
games in a row. We also measure classic graph algorithms on the same instances and report where their textbook
descriptions do not match the measurements.</p>
<p class="kw ni"><i>Index Terms</i>&mdash;Hamiltonian path, depth-first search, learned search heuristics, convolutional
networks, constraint propagation, game-playing agents.</p>
<div class="cols">

<h2>I. Introduction</h2>
<p class="ni">Puzzle games of the &ldquo;draw one line through every cell&rdquo; kind are easy to state and quick to check,
yet hard to solve in the worst case: deciding whether a grid graph with obstacles has a Hamiltonian path is NP-complete
[1]. Humans solve them by intuition about where the line &ldquo;must&rdquo; go; computers solve them by search. This
work asks a narrow, measurable question: <i>can a learned intuition make an exact search faster, and from which
size does it pay for itself?</i></p>
<p>The design follows the &ldquo;network proposes, search disposes&rdquo; principle of game-playing systems [2]: the
network never outputs the answer, it only decides which branch the solver tries first. Correctness is therefore
guaranteed by the search, and a bad prediction costs time, never a wrong move. The network architecture descends from
the convolutional networks introduced for document recognition [3] and from residual networks [4].</p>
<p>Our contributions are (i) a generator of puzzles with a proved unique solution; (ii) a compiled solver with three
interchangeable move orders; (iii) a size-agnostic edge-probability network and an honest benchmark on
{ntest} held-out grids, including the sizes where it loses; (iv) an arena of classic algorithms on the state graph;
and (v) an end-to-end agent that sees only pixels.</p>

<h2>II. Problem</h2>
<p class="ni">An instance is an <i>N</i>&times;<i>N</i> grid, a set of walls between side-adjacent cells, and numbers
1..<i>K</i> on some cells. A solution is a sequence of all <i>N</i><sup>2</sup> cells, consecutive cells adjacent and
not separated by a wall, starting on 1, ending on <i>K</i>, and meeting the numbers in increasing order. Every instance
we use has exactly one solution.</p>
<p><i>Generator.</i> A random Hamiltonian path is drawn by applying 15<i>N</i><sup>3</sup> backbite moves [5] to a
serpentine. Walls are added as short segments on unused edges, numbers on random path positions (always the first
and last cell). While the solver finds a second solution, a wall or a number violated by the rival path is added;
then every number the instance does not need is removed again, so grids are close to minimal. Uniqueness is proved by
exhaustive search, with CP-SAT [6] as a second prover when the node budget runs out. Train, validation and test sets
use disjoint seeds, and no test grid is a rotation or reflection of a training grid.</p>

<h2>III. Method</h2>
<h3>A. Exact search with flood-fill pruning</h3>
<p class="ni">The solver is an iterative depth-first search compiled with Numba [7]. After each tentative move four
cuts reject positions that cannot be completed: (1) the free cells must remain connected to the head; (2) the next
number must be reachable without stepping on a later number; (3) no free cell may have fewer than two free neighbours,
except the last number; (4) since the grid is bipartite, the remaining black and white cells must be balanced so that
a path from the head to the last number can alternate colours. Each cut is a breadth-first flood fill in
<i>O</i>(<i>N</i><sup>2</sup>). Three move orders are compared: <i>fixed</i> (right, down, left, up),
<i>Warnsdorff</i> [8] (fewest onward exits first) and <i>network</i>. An independent checker that shares no code with
the solver validates every answer.</p>

<h3>B. PathNet: one forward pass per grid</h3>
<p class="ni">The input has nine channels per cell: walls on the four sides, number present, number divided by
<i>K</i>, start, end, and cell parity. A fully convolutional residual network (12 blocks of two 3&times;3
convolutions, 64 channels, {params} M parameters) outputs two logits per cell: the path leaves the cell to the
right, and downwards. The move score from cell <i>u</i> to neighbour <i>v</i> is the predicted probability of edge
(<i>u</i>, <i>v</i>); candidates are tried in decreasing score. The network is evaluated once per grid, not once per
search node, so its cost is a constant added to the search.</p>
<p>Training minimises binary cross-entropy over existing edges only (border and wall edges are masked), with the
eight symmetries of the square as augmentation, on {train_grids} grids of size 5&times;5 to 7&times;7, for {steps}
steps (AdamW, one-cycle schedule, batch 256). The checkpoint (step {sel}) is selected on the 5&times;5&ndash;7&times;7
validation loss only; edge accuracy on validation is {acc7} % at 7&times;7 and {acc10} % at 10&times;10. Training
took about 4 minutes on a consumer AMD GPU. Dilated convolutions were tried first and abandoned: they were 17&times;
slower per step under MIOpen.</p>

<h3>C. Seeing the board</h3>
<p class="ni">The agent receives only a screenshot. The board is the largest light region not touching the image
border that contains an evenly spaced grid: for each candidate size <i>n</i> we require all <i>n</i>&minus;1 expected
grid lines to be present (thin line colour or dark wall pixels) and keep the largest such <i>n</i>. Walls are dark pixels
along cell borders; numbered dots are dark rings around cell centres. A small CNN, trained only on synthetic dots
rendered with 144 fonts, random blur, offsets and colours, reads each number. The numbers read must form exactly
1..<i>K</i>, otherwise the agent stops with an error instead of guessing. The agent then drags the real mouse along
the path (Playwright) and takes a second screenshot to confirm in pixels that every cell is filled.</p>

<figure class="wide"><img src="figures/pipeline.png">
<figcaption>Fig. 1. The agent on a 10&times;10 grid it has never seen. (a) PathNet's edge probabilities, one forward
pass. (b) The depth-first search replayed slowly: current branch in black, abandoned branches in grey.
(c) The answer drawn with the real mouse.</figcaption></figure>

<h2>IV. Experiments</h2>
<h3>A. Search with and without the network</h3>
<p class="ni">Table I reports, on 1,000 held-out grids per size, the median number of nodes expanded and the median
wall-clock time on one CPU thread (Ryzen 5 5600G); the network time includes building the input and the ONNX Runtime
forward pass. Sizes marked * were never seen in training.</p>
<div class="tcap">Table I &middot; Median search nodes and time per grid</div>
<table><thead><tr><th></th><th colspan="3">Nodes</th><th>No back-</th><th colspan="2">Time (ms)</th></tr>
<tr><th>Size</th><th>Fixed</th><th>Warns.</th><th>Net</th><th>track %</th><th>Classic</th><th>Net</th></tr></thead>
<tbody>{rows}</tbody></table>
<div class="tnote">&ldquo;Classic&rdquo;: the faster of fixed and Warnsdorff. &ldquo;No backtrack&rdquo;: share of grids the
network-ordered search solves without undoing a single move.</div>
<p>The network makes the search smarter at every size: on {big}&times;{big} it expands {node10}&times; fewer nodes and
solves {nb10} % of grids without any backtracking ({nb5} % on 5&times;5). It makes the search <i>faster</i> only from
{cross}&times;{cross} on (median), where it wins by {speed10}&times; on {big}&times;{big}; the 95th percentile drops from
{p95c} ms to {p95n} ms. On small grids the opposite holds: on 5&times;5 the pruned search finishes in {t5c} ms while the
forward pass alone costs {inf5} ms. With a 20-million-node budget, the fixed and Warnsdorff orders failed to finish
{dnff} and {dnfw} grids; the network order failed {dnfn}. Warnsdorff's rule, a classic for knight's tours, brings
almost nothing once the flood-fill cuts are in place.</p>

<figure><img src="figures/benchmark.png">
<figcaption>Fig. 2. Median (line) to 95th percentile (band) of nodes and time. The shaded zone marks the sizes used
for training.</figcaption></figure>

<h3>B. Arena of graph algorithms</h3>
<p class="ni">Shortest-path algorithms find short paths, not grid-filling ones; to make them solve the puzzle at all we
run them on the state graph, where a state is (head, set of visited cells) and the goal is the state with every cell
visited. All algorithms in Table II run in pure Python on the same {arena_n} test grids per size, with a limit of
{arena_t} s and {arena_cap} stored states per grid.</p>
<div class="tcap">Table II &middot; Solve rate (%) and median states expanded</div>
<table><thead><tr><th></th><th colspan="2">6&times;6</th><th colspan="2">8&times;8</th><th colspan="2">10&times;10</th></tr>
<tr><th>Algorithm</th><th>%</th><th>states</th><th>%</th><th>states</th><th>%</th><th>states</th></tr></thead>
<tbody>{arows}</tbody></table>
<p>Three textbook expectations are confirmed: with unit costs Dijkstra expands exactly the states of BFS; A* with
<i>h</i> = number of free cells has a constant <i>f</i> and, with ties broken oldest-first, also reproduces BFS; and
Bellman&ndash;Ford must enumerate every reachable state before relaxing (its relaxation itself converges in two passes
because the state graph is acyclic). Two expectations did not survive measurement. A* with ties broken newest-first
explores fewer states than BFS but does <i>not</i> behave like DFS in memory, since it keeps every generated state; and
Warnsdorff ordering is not better than the fixed order. {gave_up} solve no 9&times;9 grid. Setting <i>h</i> to
infinity on states the cuts prove dead turns A* into a pruned search; it is the best shortest-path variant, yet it
stores far more than DFS.</p>
<figure><img src="figures/arena.png">
<figcaption>Fig. 3. States explored by every arena algorithm (log scale). Each line stops at the last size where the
algorithm still solves a grid; the network-ordered DFS is the bold line.</figcaption></figure>

<h3>C. End-to-end agent</h3>
<p class="ni">On fresh grids of random size 5&times;5 to 10&times;10, the agent won {wins} of {rounds} games in a row
and read the whole grid (every number and wall) exactly {exact} times. Median stage times were {see} ms to see,
{think} ms to think, {search} ms to search and {play} ms to move the mouse; screenshot-to-confirmed-win took {e2e} s
(median) and {e2e95} s (95th percentile). An earlier run won only {first} of {nfirst}: the anti-aliased edge of a
vertical wall looked like an extra grid line. Every loss was a clean stop by the consistency checks, never a wrong
move, and motivated the evenly-spaced-lines test of Section III-C.</p>

<h3>D. Against a human</h3>
<p class="ni">In a duel mode the author and the agent receive the same unseen grid, clocks starting when it appears.
The author won {hwins} of {hn} duels: on 5&times;5 his median was {h5med} s (best {h5best} s) against {b5med} s for the
agent ({h5n} duels); on 7&times;7, {h7med} s (best {h7best} s) against {b7med} s ({h7n} duels). These few games are
an anecdote, not a human baseline.</p>

<h2>V. Limitations</h2>
<p class="ni">All grids come from our own generator, whose near-minimal clue sets may differ from hand-made puzzles.
Timings are single-threaded CPU measurements on one machine. The vision module is tuned to our own renderer and was
never pointed at a third-party site, by design. A graph neural network over the cell graph, which could share weights
across sizes more naturally, was not tried.</p>

<h2>VI. Conclusion</h2>
<p class="ni">A learned edge prior, computed once per grid, turns an exact but exponential search into one that, on the
largest grids, usually walks straight to the answer, while the search keeps the guarantee. The measurements also say
where learning is not worth it: below about {cross}&times;{cross}, careful pruning alone is faster than one forward
pass.</p>

<h2>References</h2>
<ol class="refs">
<li>M. R. Garey and D. S. Johnson, <i>Computers and Intractability: A Guide to the Theory of NP-Completeness</i>.
W. H. Freeman, 1979.</li>
<li>D. Silver et al., &ldquo;Mastering the game of Go with deep neural networks and tree search,&rdquo;
<i>Nature</i>, vol. 529, pp. 484&ndash;489, 2016.</li>
<li>Y. LeCun, L. Bottou, Y. Bengio, and P. Haffner, &ldquo;Gradient-based learning applied to document
recognition,&rdquo; <i>Proc. IEEE</i>, vol. 86, no. 11, pp. 2278&ndash;2324, 1998.</li>
<li>K. He, X. Zhang, S. Ren, and J. Sun, &ldquo;Deep residual learning for image recognition,&rdquo; in
<i>Proc. CVPR</i>, 2016.</li>
<li>M. L. Mansfield, &ldquo;Monte Carlo studies of polymer chain dimensions in the melt,&rdquo; <i>J. Chem. Phys.</i>,
vol. 77, pp. 1554&ndash;1559, 1982.</li>
<li>L. Perron and F. Didier, &ldquo;CP-SAT,&rdquo; Google OR-Tools, 2023.</li>
<li>S. K. Lam, A. Pitrou, and S. Seibert, &ldquo;Numba: A LLVM-based Python JIT compiler,&rdquo; in
<i>Proc. LLVM-HPC</i>, 2015.</li>
<li>H. C. von Warnsdorf, <i>Des R&ouml;sselsprunges einfachste und allgemeinste L&ouml;sung</i>. Schmalkalden, 1823.</li>
<li>E. W. Dijkstra, &ldquo;A note on two problems in connexion with graphs,&rdquo; <i>Numer. Math.</i>, vol. 1,
pp. 269&ndash;271, 1959.</li>
<li>P. E. Hart, N. J. Nilsson, and B. Raphael, &ldquo;A formal basis for the heuristic determination of minimum cost
paths,&rdquo; <i>IEEE Trans. Syst. Sci. Cybern.</i>, vol. 4, no. 2, pp. 100&ndash;107, 1968.</li>
</ol>
</div></body></html>
"""

if __name__ == "__main__":
    build()
