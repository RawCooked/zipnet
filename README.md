# ZipNet

*I was tired of everybody beating me at Zip, so I built a neural network that plays it.*

![ZipNet solving a 10×10 grid: it reads the screen, the network lights up the likely path, the search explores and backtracks, then the mouse draws the answer](docs/figures/demo.gif)

**Try it in your browser, nothing to install:** [play](https://rawcooked.github.io/zipnet/) ·
[race the algorithms](https://rawcooked.github.io/zipnet/arena.html) (BFS, Dijkstra, A\*, DFS, ZipNet, live in the page).

ZipNet plays a "draw one line through every cell, numbers in order" puzzle on **its own local copy of the
game**. It takes a screenshot, reads the grid from pixels, asks a neural network where the path probably
goes, lets a depth-first search prove the answer, and draws it with the real mouse. The network only
decides which branch to try first; the search guarantees the result, so a wrong guess costs time, never a
wrong answer.

```bash
pip install -r requirements.txt && python -m playwright install chromium
python -m zipnet.bot --demo          # watch it play (opens a browser window)
python -m zipnet.server              # or play yourself: http://127.0.0.1:8765/
```

No GPU needed: both networks run on the CPU with ONNX Runtime, and their weights are in `models/`.
**Paper (3 pages): [`docs/PAPER.pdf`](docs/PAPER.pdf).** A short video is in [`docs/demo.mp4`](docs/demo.mp4). The browser version (GitHub Pages) runs the network with ONNX
Runtime Web and a JavaScript port of the solver and of the arena; there the bot reads the grid from memory, while the
Playwright bot reads pixels.

## Results

<!--RESULTS-->
Test grids never used for training or tuning, 1,000 per size. Compiled DFS with the same pruning; only the order in which branches are tried changes. Network time includes its CPU forward pass.

| Size | Median nodes: fixed / Warnsdorff / **network** | Solved with zero backtracking: network | Median ms: best classic / **network** | p95 ms: best classic / **network** |
|---|---:|---:|---:|---:|
| 5×5 | 41 / 39 / **25** | 99 % | 0.034 / **0.72** | 0.069 / **0.94** |
| 6×6 | 99 / 90 / **36** | 93 % | 0.067 / **0.94** | 0.24 / **1.13** |
| 7×7 | 336 / 316 / **49** | 85 % | 0.21 / **1.14** | 1.79 / **1.40** |
| 8×8 (unseen size) | 1,350 / 1,247 / **64** | 66 % | 0.87 / **1.39** | 12.3 / **2.27** |
| 9×9 (unseen size) | 8,258 / 7,086 / **90** | 38 % | 6.42 / **1.88** | 176 / **21.5** |
| 10×10 (unseen size) | 43,686 / 42,538 / **491** | 18 % | 47.6 / **2.83** | 2641 / **218** |

**Bot, pixels in, mouse out:** 100 / 100 games won (longest streak 100), whole grid read exactly 100 / 100 times, screenshot-to-confirmed-win 1.34 s median, 1.99 s p95 (sizes 5×5–10×10, most of it is the mouse).

**Me against the bot (duel mode):** I won 0 of 5. 5×5: 3 duels, my median 27.5 s (best 5.1 s) vs the bot's 0.56 s; 7×7: 2 duels, my median 36.0 s (best 24.4 s) vs the bot's 1.01 s.
<!--/RESULTS-->

Short paper (3 pages, PDF): [`docs/PAPER.pdf`](docs/PAPER.pdf). Full tables, the arena and the training log:
[`docs/RESULTS.md`](docs/RESULTS.md). Every number above is
written by `python scripts/results.py`, which reruns everything.

![search nodes and time by grid size](docs/figures/benchmark.png)

## How it works

```mermaid
flowchart LR
    A["Screenshot<br/>PNG pixels"] --> B["See<br/>classic image processing:<br/>board, grid lines, walls, dots"]
    B --> C["Digit CNN<br/>reads each dot<br/>checks 1..K"]
    C --> D["Think<br/>PathNet, one pass:<br/>P(right), P(down) per cell"]
    D --> E["Search<br/>compiled DFS + flood-fill cuts,<br/>branches tried by probability"]
    E --> F["Independent checker"]
    F --> G["Play<br/>page.mouse drags the path"]
    G --> H["Screenshot again:<br/>every cell filled?"]
```

**The puzzle.** On an N×N grid, draw one path through side-adjacent cells that starts on 1, meets the
numbers in order, ends on the last one, visits every cell exactly once and never crosses a wall. That is a
Hamiltonian path with ordered checkpoints, NP-hard in general. Shortest-path algorithms (BFS, Dijkstra,
A\*, Bellman-Ford) find short paths, not grid-filling ones, so they only take part in the [arena](#arena).

**Generator** (`zipnet/generator.py`). A random Hamiltonian path (a serpentine shuffled by backbite moves),
optional walls as short segments on edges the path does not use, then numbers. While the solver finds a
second solution, a wall or a number that the rival path violates is added. Then every number the grid does
not need is removed again, so grids are close to minimal. Uniqueness is proved by exhaustive DFS, with
CP-SAT as a second prover when the DFS budget runs out. Reproducible by seed.

**Solver** (`zipnet/core.py`, numba). Iterative DFS with backtracking. After each move four BFS /
flood-fill cuts reject dead positions: the free cells must stay connected to the head, the next number must
be reachable without stepping on a later one, no free cell may become a dead end (except the last number),
and the black/white cell count must still allow a path (the grid is a checkerboard). Three move orders:
*fixed* (right, down, left, up), *Warnsdorff* (fewest onward exits first), and *network*. It counts nodes
and backtracks and can record a trace for the animation. `zipnet/checker.py` re-checks every answer and
shares no code with the solver.

**Network no. 1, PathNet** (`zipnet/model.py`). A fully convolutional ResNet (12 residual blocks, 64
channels, 0.9 M parameters), so the same weights run on any size. Input: walls on the 4 sides, number
present, number / K, start, end, cell parity. Output: for every cell, the probability that the path goes
right and that it goes down. One forward pass per grid, not one per search node. Masked binary
cross-entropy (border and wall edges ignored), all 8 symmetries as augmentation. **Trained on 5×5 to 7×7
only** (60,000 grids) and tested on 5×5 to 10×10, so 8×8 to 10×10 measure generalisation to sizes it never
saw. Train, validation and test come from disjoint seeds, and no test grid is a rotated or mirrored copy of
a training grid. The checkpoint is chosen on the 5×5–7×7 validation loss.

**Network no. 2, the eyes** (`zipnet/vision.py`, `zipnet/digits.py`). The board, grid size and walls are
found with plain image processing (largest light region, grid-line colour profiles, dark pixels along cell
borders). A small CNN reads each numbered dot; it was trained only on synthetic dots (144 fonts, random
sizes, offsets, blur, colours, noise). The numbers read must be exactly 1..K; otherwise the bot stops with a
clear error instead of guessing.

**Game** (`web/`). Your own design: playable with the mouse, a finger or the arrow keys, drag back to undo a
step, undo button, timer, size 4×4 to 10×10, new grid. The side panel shows the bot's four stages with
their time in ms: See → Think → Search → Play. Overlays: the network's heatmap on the edges, then the search
(abandoned branches fade out in red), then the final path. The search is usually far too fast to see, so it
is replayed slowed down, with the real time written next to it.

**Bot** (`zipnet/bot.py`). Playwright, `--demo` (slow, everything visible), `--fast`, `--rounds N`,
`--size N`, `--record` (video). It starts its own server, refuses any address that is not `localhost` or
`127.0.0.1` and blocks every request that would leave the machine. It never reads the grid from the DOM or
the API; the page only receives what to draw (heatmap, search trace).

**Duel** (`python -m zipnet.duel`). You and the bot get the same fresh grid, side by side, both clocks to
the hundredth starting when the grid appears. Your times are kept on your computer
(`data/human_times.jsonl`) with best, median and a curve against the bot.

## Arena

`web/arena.html` runs 2 to 4 algorithms on the same grid side by side at the same pace, with their state
counts. For the shortest-path algorithms to solve the game at all, they run on the **state graph**: a
state is (head cell, set of visited cells), an edge is a legal move, and the goal is the state where every
cell is visited. `scripts/arena_bench.py` measures them all from 4×4 upwards until each gives up.

![arena](docs/figures/arena.png)

<!--ARENA-->
| Algorithm | 4×4 | 5×5 | 6×6 | 7×7 | 8×8 | 9×9 | 10×10 |
|---|---:|---:|---:|---:|---:|---:|---:|
| BFS | 100 % · 213 st · 0.46 ms · 0 MB | 100 % · 1,396 st · 1.87 ms · 1 MB | 100 % · 38,774 st · 119 ms · 39 MB | 87 % · 597,074 st · 999 ms · 292 MB · DNF 4 | 17 % · 1,348,044 st · 2738 ms · 346 MB · DNF 25 | 0 % · 1,273,632 st · 2767 ms · 353 MB · DNF 30 | – |
| Dijkstra | 100 % · 213 st · 0.57 ms · 0 MB | 100 % · 1,396 st · 2.81 ms · 2 MB | 100 % · 38,774 st · 155 ms · 63 MB | 87 % · 597,074 st · 2076 ms · 442 MB · DNF 4 | 17 % · 1,019,762 st · 4552 ms · 449 MB · DNF 25 | 0 % · 917,525 st · 4406 ms · 455 MB · DNF 30 | – |
| Bellman-Ford | 100 % · 213 st · 0.55 ms · 0 MB | 100 % · 1,396 st · 2.87 ms · 2 MB | 100 % · 38,774 st · 131 ms · 77 MB | 67 % · 597,074 st · 1297 ms · 282 MB · DNF 10 | 7 % · 662,264 st · 1639 ms · 296 MB · DNF 28 | 0 % · 629,846 st · 1711 ms · 297 MB · DNF 30 | – |
| A*, ties oldest first | 100 % · 213 st · 0.60 ms · 0 MB | 100 % · 1,396 st · 3.07 ms · 1 MB | 100 % · 38,774 st · 169 ms · 43 MB | 83 % · 597,074 st · 2711 ms · 381 MB · DNF 5 | 17 % · 1,019,762 st · 5906 ms · 385 MB · DNF 25 | 0 % · 917,525 st · 5712 ms · 392 MB · DNF 30 | – |
| A*, ties newest first | 100 % · 102 st · 0.38 ms · 0 MB | 100 % · 526 st · 1.23 ms · 1 MB | 100 % · 19,700 st · 38.3 ms · 40 MB | 90 % · 241,796 st · 622 ms · 333 MB · DNF 3 | 20 % · 1,999,961 st · 4977 ms · 364 MB · DNF 24 | 0 % · 1,999,950 st · 5263 ms · 364 MB · DNF 30 | – |
| A*, ties random | 100 % · 140 st · 0.46 ms · 0 MB | 100 % · 957 st · 2.42 ms · 1 MB | 100 % · 25,116 st · 125 ms · 40 MB | 90 % · 285,822 st · 935 ms · 339 MB · DNF 3 | 20 % · 1,523,007 st · 6154 ms · 392 MB · DNF 24 | 0 % · 1,378,951 st · 6089 ms · 408 MB · DNF 30 | – |
| A* + dead-end h, ties oldest | 100 % · 22 st · 0.35 ms · 0 MB | 100 % · 64 st · 0.78 ms · 0 MB | 100 % · 134 st · 1.91 ms · 0 MB | 100 % · 680 st · 9.68 ms · 1 MB | 100 % · 2,978 st · 65.4 ms · 13 MB | 93 % · 24,398 st · 614 ms · 94 MB · DNF 2 | 87 % · 92,372 st · 2385 ms · 104 MB · DNF 4 |
| A* + dead-end h, ties newest | 100 % · 18 st · 0.33 ms · 0 MB | 100 % · 38 st · 0.57 ms · 0 MB | 100 % · 69 st · 1.27 ms · 0 MB | 100 % · 389 st · 5.59 ms · 1 MB | 100 % · 1,955 st · 34.0 ms · 6 MB | 97 % · 19,900 st · 485 ms · 90 MB · DNF 1 | 87 % · 42,993 st · 1057 ms · 89 MB · DNF 4 |
| DFS + backtracking | 100 % · 88 st · 0.25 ms · 0 MB | 100 % · 922 st · 1.02 ms · 0 MB | 100 % · 13,582 st · 14.4 ms · 0 MB | 100 % · 194,046 st · 205 ms · 0 MB | 23 % · 9,128,448 st · 10001 ms · 0 MB · DNF 23 | 3 % · 8,629,760 st · 10001 ms · 0 MB · DNF 29 | 0 % · 4,936,192 st · 10001 ms · 0 MB · DNF 30 |
| DFS + pruning | 100 % · 17 st · 0.25 ms · 0 MB | 100 % · 48 st · 0.52 ms · 0 MB | 100 % · 72 st · 0.89 ms · 0 MB | 100 % · 290 st · 4.28 ms · 0 MB | 100 % · 898 st · 19.3 ms · 0 MB | 97 % · 6,107 st · 101 ms · 0 MB · DNF 1 | 93 % · 25,588 st · 554 ms · 0 MB · DNF 2 |
| DFS + pruning + Warnsdorff | 100 % · 17 st · 0.30 ms · 0 MB | 100 % · 44 st · 0.57 ms · 0 MB | 100 % · 62 st · 0.84 ms · 0 MB | 100 % · 222 st · 3.85 ms · 0 MB | 100 % · 1,118 st · 21.6 ms · 0 MB | 97 % · 5,482 st · 105 ms · 0 MB · DNF 1 | 93 % · 35,546 st · 821 ms · 0 MB · DNF 2 |
| DFS + pruning + network (ZipNet) | 100 % · 16 st · 1.50 ms · 8 MB | 100 % · 25 st · 1.80 ms · 9 MB | 100 % · 36 st · 2.19 ms · 9 MB | 100 % · 49 st · 2.56 ms · 9 MB | 100 % · 64 st · 3.54 ms · 9 MB | 97 % · 344 st · 9.48 ms · 9 MB · DNF 1 | 100 % · 174 st · 7.14 ms · 9 MB |

Each cell: solve rate · median states expanded · median time · peak extra memory (RSS). 30 test grids per size, limits 10 s and 2,000,000 stored states per grid; DNF = limit hit (counted as a failure). An algorithm stops at the first size where it solves nothing (–). All algorithms returned the same, checked solution on every grid they finished: yes.

| Prediction in the brief | Verdict | Measured |
|---|---|---|
| BFS: layer by layer, memory explodes | confirmed | solves every grid up to 6×6, then hits the state cap; up to 292 MB on 7×7 |
| Dijkstra: unit costs, so it behaves like BFS | confirmed | exactly the same median number of states as BFS on every size both finish (4×4, 5×5, 6×6); the heap only makes it slower |
| Bellman-Ford: no negative weights, no point; small grids only | confirmed | it must enumerate every reachable state before relaxing, so it never stops early at the goal; the relaxation itself converges in 2 passes because the state graph is acyclic |
| A* with h = free cells: f is constant, ties decide | confirmed | with ties broken oldest-first it expands exactly the states BFS expands |
| A*, ties newest-first, behaves like DFS | corrected | it expands fewer states than BFS but still keeps every generated state (open and closed lists): 333 MB on 7×7 against 0.3 MB for DFS |
| A* + dead-end heuristic | confirmed | h = infinity on dead states is the pruning in disguise; best shortest-path variant, 87 % on 10×10, with far more memory than DFS |
| DFS + backtracking: simple, little memory | confirmed | almost no memory, but without cuts it solves everything only up to 7×7 |
| DFS + pruning + Warnsdorff: the best version without learning | corrected | Warnsdorff changes little once the cuts are in: on 10×10 it expands 0.97× the median nodes of the fixed order (1,000 grids); neither is clearly better |
<!--/ARENA-->

## What didn't work

- **Warnsdorff's rule barely helps.** The classic "fewest exits first" heuristic for knight's tours saves
  only a few percent of nodes here; once the flood-fill cuts are in, it is close to the fixed order.
- **Small grids do not need a network.** Below about 8×8 a well-pruned DFS finishes in well under a
  millisecond, and one ONNX forward pass on the CPU costs about 0.7–1 ms on its own. The network makes the
  search *smarter* everywhere (fewer nodes) but only makes it *faster* from the size shown in the results.
- **Dilated convolutions** (to see far with few layers) were 17× slower per training step on our AMD GPU
  under MIOpen. Plain 3×3 convolutions, more of them, train in 4 minutes.
- **Proving uniqueness with the Python DFS** took minutes per 10×10 grid. The compiled core, plus CP-SAT as a
  fallback prover, brought it to seconds.
- **The first 100-game bot run did not win them all.** The anti-aliased edge of a vertical wall looked like
  one more grid line, so the bot saw a wrong grid size and stopped (it never played a wrong move). The grid
  size is now found by testing every size and keeping the largest whose evenly spaced lines are all present.
  The fixed version was then measured on new grids; both runs are in `docs/RESULTS.md`.
- **Other bugs the measurements caught:** the 640-pixel-high bot window cut off the bottom row of large boards
  (the vision now refuses a board that touches the screenshot edge); a symbol font in the digit training
  set drew boxes instead of numbers; the game server forked worker processes next to Playwright's threads
  and could hang on exit (now `spawn`); the first arena run charged the network for loading ONNX Runtime in
  every fresh process.
- **Not done:** the optional GNN comparison. The human baseline is only a handful of my own duels so far;
  the table in `docs/RESULTS.md` grows by itself with every duel played.

## Run everything

```bash
python scripts/make_data.py                       # train / validation / test grids (about 30 min, 12 threads)
python scripts/train_net.py                       # PathNet, about 5 min on a GPU
python scripts/train_digits.py                    # digit reader, about 10 min
python scripts/results.py                         # every table and figure in this README
python scripts/build_paper.py                     # docs/PAPER.pdf, numbers read from the same results
python -m pytest -q tests                         # tests (also run by CI on CPU)
python scripts/build_pages.py                     # static version (site/), deployed by .github/workflows/pages.yml
```

Training needs `requirements-train.txt` (PyTorch, ONNX). On an AMD GPU:
`pip install torch --index-url https://download.pytorch.org/whl/rocm6.4` and `HSA_OVERRIDE_GFX_VERSION=10.3.0`.

## Rules this project keeps

- The bot only ever plays its own local game. It refuses every other address (tested in
  `tests/test_bot.py`), and it is never pointed at a third-party site.
- The game's look, name and code are original.
- Every figure in this README comes from a script in this repository.

MIT licence.
