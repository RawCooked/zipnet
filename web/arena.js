// Browser port of the algorithm arena (zipnet/arena/*.py) for the static version: the same state graph
// (head cell, visited cells as a BigInt bitmask), the same rules, cuts and limits, run live in the page.
"use strict";

class ArenaGame {
  constructor(p, timeLimit = 4000, stateCap = 600000, traceCap = 6000) {
    const R = p.rows, C = p.cols, N = R * C;
    this.p = p; this.N = N; this.Cn = BigInt(C); this.C = C;
    this.full = (1n << BigInt(N)) - 1n;
    const wr = new Set(p.wallRight), wd = new Set(p.wallDown);
    this.can = [0n, 0n, 0n, 0n];
    for (let i = 0; i < N; i++) {
      const r = Math.floor(i / C), c = i % C, b = 1n << BigInt(i);
      if (c < C - 1 && !wr.has(i)) this.can[0] |= b;
      if (r < R - 1 && !wd.has(i)) this.can[1] |= b;
      if (c > 0 && !wr.has(i - 1)) this.can[2] |= b;
      if (r > 0 && !wd.has(i - C)) this.can[3] |= b;
    }
    this.step = [1, C, -1, -C];
    this.dots = p.dots;
    this.K = Math.max(...p.dots);
    this.order = [];
    p.dots.forEach((v, i) => { if (v) this.order[v - 1] = i; });
    this.start = this.order[0]; this.end = this.order[this.K - 1];
    this.endbit = 1n << BigInt(this.end);
    this.clue = 0n; this.black = 0n;
    for (let i = 0; i < N; i++) {
      if (p.dots[i]) this.clue |= 1n << BigInt(i);
      if ((Math.floor(i / C) + i % C) % 2) this.black |= 1n << BigInt(i);
    }
    this.timeLimit = timeLimit; this.stateCap = stateCap; this.traceCap = traceCap;
    this.t0 = performance.now(); this.expanded = 0; this.peak = 0;
    this.heads = []; this.parents = [];
  }
  tick(held) {
    this.expanded++;
    if (held > this.peak) this.peak = held;
    if (held > this.stateCap) throw new Error("memory");
    if ((this.expanded & 1023) === 0 && performance.now() - this.t0 > this.timeLimit) throw new Error("time");
  }
  record(head, parent) {
    if (this.heads.length < this.traceCap) { this.heads.push(head); this.parents.push(parent); return this.heads.length - 1; }
    return -1;
  }
  key(h, vis) { return (vis << 7n) | BigInt(h); }
  bit(i) { return 1n << BigInt(i); }
  has(vis, i) { return (vis >> BigInt(i)) & 1n; }
  nextNumber(vis) { return pop(vis & this.clue) + 1; }
  moves(h, vis) {
    const nxt = this.nextNumber(vis), nv = pop(vis), out = [];
    for (let d = 0; d < 4; d++) {
      if (!((this.can[d] >> BigInt(h)) & 1n)) continue;
      const v = h + this.step[d];
      if (this.has(vis, v)) continue;
      const k = this.dots[v];
      if (k && (k !== nxt || (k === this.K && nv !== this.N - 1))) continue;
      out.push(v);
    }
    return out;
  }
  spread(s) {
    const c = this.can, C = this.Cn;
    return ((s & c[0]) << 1n) | ((s & c[1]) << C) | ((s & c[2]) >> 1n) | ((s & c[3]) >> C);
  }
  fill(seed, inside) {
    let reach = seed & inside;
    for (;;) { const nr = reach | (this.spread(reach) & inside); if (nr === reach) return reach; reach = nr; }
  }
  alive(h, vis) {                                  // the same four cuts as zipnet/core.py
    const free = this.full & ~vis;
    if (!free) return true;
    const hb = this.bit(h);
    if (this.fill(this.spread(hb), free) !== free) return false;
    const c = this.can, C = this.Cn, a = free | hb;
    const mr = free & c[0] & (a >> 1n), md = free & c[1] & (a >> C), ml = free & c[2] & (a << 1n), mu = free & c[3] & (a << C);
    const ge2 = (mu & md) | (mu & ml) | (mu & mr) | (md & ml) | (md & mr) | (ml & mr);
    if (free & ~ge2 & ~this.endbit) return false;
    const b = pop(a & this.black), w = pop(a) - b, hk = !!(this.black & hb), ek = !!(this.black & this.endbit);
    if (!((b === w && hk !== ek) || (b === w + 1 && hk && ek) || (w === b + 1 && !hk && !ek))) return false;
    const tgt = this.bit(this.order[this.nextNumber(vis) - 1]);
    return !!(this.fill(this.spread(hb), (free & ~this.clue) | tgt) & tgt);
  }
  onward(v, vis) { return pop(this.spread(this.bit(v)) & ~vis & ~this.bit(v) & this.full); }
  result(status, path, reason = "") {
    return { status, path, states: this.expanded, peak: this.peak, ms: performance.now() - this.t0, reason,
             heads: this.heads, parents: this.parents };
  }
}

function pop(b) {
  let n = 0;
  while (b) { let x = Number(b & 0xffffffffn); x -= (x >>> 1) & 0x55555555; x = (x & 0x33333333) + ((x >>> 2) & 0x33333333);
    n += (((x + (x >>> 4)) & 0x0f0f0f0f) * 0x01010101) >>> 24; b >>= 32n; }
  return n;
}

class Heap {                                       // min-heap on [key1, key2, value...]
  constructor() { this.a = []; }
  get size() { return this.a.length; }
  less(x, y) { return x[0] < y[0] || (x[0] === y[0] && x[1] < y[1]); }
  push(x) { const a = this.a; a.push(x); let i = a.length - 1;
    while (i > 0) { const p = (i - 1) >> 1; if (!this.less(a[i], a[p])) break; [a[i], a[p]] = [a[p], a[i]]; i = p; } }
  pop() { const a = this.a, top = a[0], last = a.pop();
    if (a.length) { a[0] = last; let i = 0;
      for (;;) { const l = 2 * i + 1, r = l + 1; let m = i;
        if (l < a.length && this.less(a[l], a[m])) m = l; if (r < a.length && this.less(a[r], a[m])) m = r;
        if (m === i) break; [a[i], a[m]] = [a[m], a[i]]; i = m; } }
    return top; }
}

function rebuild(parent, k, headOf) {
  const out = [];
  while (k !== null) { out.push(headOf.get(k)); k = parent.get(k); }
  return out.reverse();
}

const ALGOS_JS = {
  bfs(g) {
    const k0 = g.key(g.start, g.bit(g.start)), parent = new Map([[k0, null]]), headOf = new Map([[k0, g.start]]);
    const q = [[g.start, g.bit(g.start), k0, -1]]; let qi = 0;
    try {
      while (qi < q.length) {
        const [h, vis, k, tp] = q[qi++];
        g.tick(parent.size);
        const t = g.record(h, tp);
        if (vis === g.full) return g.result("solved", rebuild(parent, k, headOf));
        for (const v of g.moves(h, vis)) {
          const nv = vis | g.bit(v), nk = g.key(v, nv);
          if (!parent.has(nk)) { parent.set(nk, k); headOf.set(nk, v); q.push([v, nv, nk, t]); }
        }
      }
    } catch (e) { return g.result("DNF", null, e.message); }
    return g.result("none", null);
  },
  dijkstra(g) {
    const k0 = g.key(g.start, g.bit(g.start)), dist = new Map([[k0, 0]]), parent = new Map([[k0, null]]);
    const headOf = new Map([[k0, g.start]]), done = new Set(), heap = new Heap(); let tie = 0;
    heap.push([0, tie++, g.start, g.bit(g.start), k0, -1]);
    try {
      while (heap.size) {
        const [d, , h, vis, k, tp] = heap.pop();
        if (done.has(k)) continue;
        done.add(k);
        g.tick(dist.size + heap.size);
        const t = g.record(h, tp);
        if (vis === g.full) return g.result("solved", rebuild(parent, k, headOf));
        for (const v of g.moves(h, vis)) {
          const nv = vis | g.bit(v), nk = g.key(v, nv);
          if (d + 1 < (dist.has(nk) ? dist.get(nk) : Infinity)) {
            dist.set(nk, d + 1); parent.set(nk, k); headOf.set(nk, v); heap.push([d + 1, tie++, v, nv, nk, t]);
          }
        }
      }
    } catch (e) { return g.result("DNF", null, e.message); }
    return g.result("none", null);
  },
  bellman_ford(g) {
    const k0 = g.key(g.start, g.bit(g.start)), index = new Map([[k0, 0]]), states = [[g.start, g.bit(g.start)]];
    const edges = [], tpar = [-1];
    try {
      for (let i = 0; i < states.length; i++) {
        const [h, vis] = states[i];
        g.tick(states.length + edges.length);
        tpar[i] = g.record(h, tpar[i]);
        for (const v of g.moves(h, vis)) {
          const nv = vis | g.bit(v), nk = g.key(v, nv);
          if (!index.has(nk)) { index.set(nk, states.length); states.push([v, nv]); tpar.push(tpar[i]); }
          edges.push([i, index.get(nk)]);
        }
      }
    } catch (e) { return g.result("DNF", null, e.message); }
    const dist = new Float64Array(states.length).fill(Infinity), par = new Int32Array(states.length).fill(-1);
    dist[0] = 0;
    for (let pass = 0; pass < states.length - 1; pass++) {
      let changed = false;
      for (const [a, b] of edges) if (dist[a] + 1 < dist[b]) { dist[b] = dist[a] + 1; par[b] = a; changed = true; }
      if (!changed) break;
    }
    let goal = states.findIndex(s => s[1] === g.full);
    if (goal < 0) return g.result("none", null);
    const path = [];
    while (goal !== -1) { path.push(states[goal][0]); goal = par[goal]; }
    return g.result("solved", path.reverse());
  },
  astar(g, tie = "lifo", deadend = false) {
    const k0 = g.key(g.start, g.bit(g.start)), parent = new Map([[k0, null]]), headOf = new Map([[k0, g.start]]);
    const closed = new Set(), heap = new Heap(); let ctr = 0;
    const key2 = () => { const n = ctr++; return tie === "fifo" ? n : tie === "lifo" ? -n : Math.random(); };
    heap.push([g.N - 1, key2(), g.start, g.bit(g.start), k0, -1]);   // f = g + h = N - 1 for every state
    try {
      while (heap.size) {
        const [, , h, vis, k, tp] = heap.pop();
        if (closed.has(k)) continue;
        closed.add(k);
        g.tick(parent.size + heap.size);
        const t = g.record(h, tp);
        if (vis === g.full) return g.result("solved", rebuild(parent, k, headOf));
        for (const v of g.moves(h, vis)) {
          const nv = vis | g.bit(v), nk = g.key(v, nv);
          if (parent.has(nk)) continue;
          if (deadend && !g.alive(v, nv)) continue;
          parent.set(nk, k); headOf.set(nk, v); heap.push([g.N - 1, key2(), v, nv, nk, t]);
        }
      }
    } catch (e) { return g.result("DNF", null, e.message); }
    return g.result("none", null);
  },
  dfs(g, prune = false, order = "fixed", scores = null) {
    const path = [g.start];
    const dir = new Map([[1, 0], [g.C, 1], [-1, 2], [-g.C, 3]]);
    const sorted = (h, vis, ms) => order === "warnsdorff" ? ms.sort((a, b) => g.onward(a, vis) - g.onward(b, vis))
      : order === "network" ? ms.sort((a, b) => scores[h][dir.get(b - h)] - scores[h][dir.get(a - h)]) : ms;
    const rec = (h, vis, tp) => {
      g.tick(path.length);
      const t = g.record(h, tp);
      if (vis === g.full) return true;
      for (const v of sorted(h, vis, g.moves(h, vis))) {
        const nv = vis | g.bit(v);
        if (prune && !g.alive(v, nv)) continue;
        path.push(v);
        if (rec(v, nv, t)) return true;
        path.pop();
      }
      return false;
    };
    try { return rec(g.start, g.bit(g.start), -1) ? g.result("solved", path.slice()) : g.result("none", null); }
    catch (e) { return g.result("DNF", null, e.message); }
  },
};

const ARENA_ENTRIES = {
  bfs: ["BFS", g => ALGOS_JS.bfs(g)],
  dijkstra: ["Dijkstra", g => ALGOS_JS.dijkstra(g)],
  bellman_ford: ["Bellman-Ford", g => ALGOS_JS.bellman_ford(g)],
  astar_fifo: ["A*, ties oldest first", g => ALGOS_JS.astar(g, "fifo")],
  astar_lifo: ["A*, ties newest first", g => ALGOS_JS.astar(g, "lifo")],
  astar_random: ["A*, ties random", g => ALGOS_JS.astar(g, "random")],
  astar_deadend_fifo: ["A* + dead-end h, ties oldest", g => ALGOS_JS.astar(g, "fifo", true)],
  astar_deadend_lifo: ["A* + dead-end h, ties newest", g => ALGOS_JS.astar(g, "lifo", true)],
  dfs: ["DFS + backtracking", g => ALGOS_JS.dfs(g)],
  dfs_prune: ["DFS + pruning", g => ALGOS_JS.dfs(g, true)],
  dfs_warnsdorff: ["DFS + pruning + Warnsdorff", g => ALGOS_JS.dfs(g, true, "warnsdorff")],
  dfs_network: ["DFS + pruning + network (ZipNet)", (g, s) => ALGOS_JS.dfs(g, true, "network", s)],
};

// Load the network when the page opens, so the arena times only count inference (as the Python arena does).
const arenaSession = window.ort ? ort.InferenceSession.create("pathnet.onnx", { executionProviders: ["wasm"] }) : null;
async function networkScores(p) {                  // one ONNX forward pass, as in zipnet/infer.py
  const x = new ort.Tensor("float32", encode(p), [1, 9, p.rows, p.cols]);
  const o = (await (await arenaSession).run({ x })).logits.data, N = p.rows * p.cols, C = p.cols;
  const sig = v => 1 / (1 + Math.exp(-v)), pr = i => sig(o[i]), pd = i => sig(o[N + i]);
  return Array.from({ length: N }, (_, i) => {
    const r = Math.floor(i / C), c = i % C;
    return [c < C - 1 ? pr(i) : 0, r < p.rows - 1 ? pd(i) : 0, c > 0 ? pr(i - 1) : 0, r > 0 ? pd(i - C) : 0];
  });
}

// Same answer shape as the server's /api/arena, so arena.html can use either.
async function runArenaLocal(size, seed, algos) {
  const all = window.PUZZLES[size], p = all[Math.abs(seed) % all.length];
  const results = [];
  if (algos.includes("dfs_network")) await arenaSession;
  for (const k of algos.slice(0, 4)) {
    if (!ARENA_ENTRIES[k]) continue;
    const [name, fn] = ARENA_ENTRIES[k];
    const t0 = performance.now();
    const scores = k === "dfs_network" ? await networkScores(p) : null;
    const g = new ArenaGame(p);
    const r = fn(g, scores);
    r.ms = performance.now() - t0;                 // network inference included, like the Python arena
    results.push({ key: k, name, ...r });
    await new Promise(res => setTimeout(res, 0));
  }
  return { puzzle: p, results };
}
