// Browser port of the solver for the static (GitHub Pages) version: the same DFS, the same four
// flood-fill cuts and the same network move order as zipnet/core.py. Cells are row * cols + col.
"use strict";

function neighbours(p) {
  const R = p.rows, C = p.cols, N = R * C, nb = [];
  const wr = new Set(p.wallRight), wd = new Set(p.wallDown);
  for (let i = 0; i < N; i++) {
    const r = Math.floor(i / C), c = i % C;
    nb.push([                                         // right, down, left, up
      c < C - 1 && !wr.has(i) ? i + 1 : -1,
      r < R - 1 && !wd.has(i) ? i + C : -1,
      c > 0 && !wr.has(i - 1) ? i - 1 : -1,
      r > 0 && !wd.has(i - C) ? i - C : -1,
    ]);
  }
  return nb;
}

// prob: [right[], down[]] edge probabilities from the network, or null for the fixed order.
function solveDFS(p, prob, opts = {}) {
  const N = p.rows * p.cols, C = p.cols, nb = neighbours(p), dots = p.dots;
  const K = Math.max(...dots), numCell = [];
  dots.forEach((v, i) => { if (v) numCell[v] = i; });
  const start = numCell[1], end = numCell[K];
  const colour = Array.from({ length: N }, (_, i) => (Math.floor(i / C) + i % C) & 1);
  const visited = new Uint8Array(N), mark = new Int32Array(N), queue = new Int32Array(N);
  let stamp = 0, nodes = 1, backtracks = 0;
  const trace = [start], cap = opts.traceCap || 200000, limit = opts.nodeLimit || 5e6;
  const score = (h, d) => {
    if (!prob) return 0;
    if (d === 0) return prob[0][h];
    if (d === 1) return prob[1][h];
    if (d === 2) return prob[0][h - 1];
    return prob[1][h - C];
  };
  function alive(head, nfree, nxt) {
    if (nfree === 0) return true;
    const s = ++stamp;
    let qh = 0, qt = 0, black = 0;
    for (const w of nb[head]) if (w >= 0 && !visited[w] && mark[w] !== s) { mark[w] = s; queue[qt++] = w; }
    if (!qt) return false;
    while (qh < qt) {
      const u = queue[qh++];
      black += colour[u];
      let deg = 0;
      for (const w of nb[u]) {
        if (w < 0) continue;
        if (w === head) deg++;
        else if (!visited[w]) { deg++; if (mark[w] !== s) { mark[w] = s; queue[qt++] = w; } }
      }
      if (deg < 2 && u !== end) return false;
    }
    if (qt !== nfree) return false;
    black += colour[head];
    const white = nfree + 1 - black, hb = colour[head] === 1, eb = colour[end] === 1;
    if (black === white) { if (hb === eb) return false; }
    else if (black === white + 1) { if (!(hb && eb)) return false; }
    else if (white === black + 1) { if (hb || eb) return false; }
    else return false;
    const tgt = nxt <= K ? numCell[nxt] : end, s2 = ++stamp;
    qh = 0; qt = 0;
    const ok = w => w >= 0 && !visited[w] && mark[w] !== s2 && (dots[w] === 0 || w === tgt);
    for (const w of nb[head]) if (ok(w)) { if (w === tgt) return true; mark[w] = s2; queue[qt++] = w; }
    while (qh < qt) {
      const u = queue[qh++];
      for (const w of nb[u]) if (ok(w)) { if (w === tgt) return true; mark[w] = s2; queue[qt++] = w; }
    }
    return false;
  }
  const path = [start];
  visited[start] = 1;
  function rec(h, nxt) {
    if (path.length === N) return true;
    if (nodes > limit) throw new Error("node limit");
    const moves = [];
    for (let d = 0; d < 4; d++) {
      const w = nb[h][d];
      if (w < 0 || visited[w]) continue;
      const v = dots[w];
      if (v && (v !== nxt || (v === K && path.length + 1 !== N))) continue;
      moves.push([w, -score(h, d)]);
    }
    moves.sort((a, b) => a[1] - b[1]);
    for (const [w] of moves) {
      const nn = dots[w] === nxt ? nxt + 1 : nxt;
      visited[w] = 1;
      if (!alive(w, N - path.length - 1, nn)) { visited[w] = 0; continue; }
      nodes++; path.push(w); if (trace.length < cap) trace.push(w);
      if (rec(w, nn)) return true;
      path.pop(); visited[w] = 0; backtracks++; if (trace.length < cap) trace.push(-1);
    }
    return false;
  }
  const ok = rec(start, 2);
  return { path: ok ? path.slice() : null, nodes, backtracks, trace };
}

// Network input, identical to zipnet/features.py: 9 channels x rows x cols, flattened channel-first.
function encode(p) {
  const R = p.rows, C = p.cols, N = R * C, K = Math.max(...p.dots);
  const wr = new Set(p.wallRight), wd = new Set(p.wallDown), x = new Float32Array(9 * N);
  for (let i = 0; i < N; i++) {
    const r = Math.floor(i / C), c = i % C, v = p.dots[i];
    x[0 * N + i] = c === C - 1 || wr.has(i) ? 1 : 0;
    x[1 * N + i] = r === R - 1 || wd.has(i) ? 1 : 0;
    x[2 * N + i] = c === 0 || wr.has(i - 1) ? 1 : 0;
    x[3 * N + i] = r === 0 || wd.has(i - C) ? 1 : 0;
    if (v) { x[4 * N + i] = 1; x[5 * N + i] = v / K; x[6 * N + i] = v === 1 ? 1 : 0; x[7 * N + i] = v === K ? 1 : 0; }
    x[8 * N + i] = (r + c) % 2;
  }
  return x;
}
