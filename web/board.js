// Canvas renderer shared by the game, the arena and the duel pages.
// A puzzle is {rows, cols, dots, wallRight, wallDown}; cells are numbered row * cols + col.
"use strict";

const THEME = {
  cell: "#fbf7f2",
  line: "#e6ded4",
  ink: "#1f2328",
  dotText: "#ffffff",
  path: ["#ff8a4c", "#ef5a2f", "#b83a5e"],
  heat: "239, 90, 47",
  search: "#111214",
  dead: "139, 142, 148",
};

function lerpColor(stops, t) {
  t = Math.max(0, Math.min(1, t));
  const seg = (stops.length - 1) * t;
  const i = Math.min(stops.length - 2, Math.floor(seg));
  const f = seg - i;
  const a = hex(stops[i]), b = hex(stops[i + 1]);
  return `rgb(${a.map((v, k) => Math.round(v + (b[k] - v) * f)).join(",")})`;
}
function hex(h) { return [1, 3, 5].map(i => parseInt(h.slice(i, i + 2), 16)); }

class Board {
  constructor(canvas, size) {
    this.canvas = canvas;
    this.size = size;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = size * dpr; canvas.height = size * dpr;
    canvas.style.width = size + "px"; canvas.style.height = size + "px";
    this.ctx = canvas.getContext("2d");
    this.ctx.scale(dpr, dpr);
    this.puzzle = null;
    this.path = [];
    this.heat = null;          // [2][cells] probabilities right / down
    this.search = null;        // {path: [...], dead: [{path, alpha}]}
    this.pad = 6;
  }
  setPuzzle(p) { this.puzzle = p; this.path = []; this.heat = null; this.search = null; this.draw(); }
  get cs() { return (this.size - 2 * this.pad) / this.puzzle.cols; }
  center(i) {
    const c = i % this.puzzle.cols, r = Math.floor(i / this.puzzle.cols);
    return [this.pad + (c + 0.5) * this.cs, this.pad + (r + 0.5) * this.cs];
  }
  cellAt(x, y) {
    const p = this.puzzle; if (!p) return -1;
    const c = Math.floor((x - this.pad) / this.cs), r = Math.floor((y - this.pad) / this.cs);
    if (c < 0 || r < 0 || c >= p.cols || r >= p.rows) return -1;
    return r * p.cols + c;
  }
  draw() {
    const g = this.ctx, p = this.puzzle, S = this.size;
    g.clearRect(0, 0, S, S);
    if (!p) return;
    const cs = this.cs, pad = this.pad, W = p.cols * cs, H = p.rows * cs;
    g.fillStyle = THEME.cell;
    roundRect(g, pad, pad, W, H, 14); g.fill();
    g.strokeStyle = THEME.line; g.lineWidth = 1.5;
    g.beginPath();
    for (let c = 1; c < p.cols; c++) { g.moveTo(pad + c * cs, pad + 2); g.lineTo(pad + c * cs, pad + H - 2); }
    for (let r = 1; r < p.rows; r++) { g.moveTo(pad + 2, pad + r * cs); g.lineTo(pad + W - 2, pad + r * cs); }
    g.stroke();
    if (this.heat) this.drawHeat();
    this.drawPath(this.path, cs * 0.56, 1);
    if (this.search) this.drawSearch();
    // walls
    g.strokeStyle = THEME.ink; g.lineWidth = Math.max(5, cs * 0.1); g.lineCap = "round";
    g.beginPath();
    for (const i of p.wallRight) {
      const r = Math.floor(i / p.cols), c = i % p.cols;
      g.moveTo(pad + (c + 1) * cs, pad + r * cs); g.lineTo(pad + (c + 1) * cs, pad + (r + 1) * cs);
    }
    for (const i of p.wallDown) {
      const r = Math.floor(i / p.cols), c = i % p.cols;
      g.moveTo(pad + c * cs, pad + (r + 1) * cs); g.lineTo(pad + (c + 1) * cs, pad + (r + 1) * cs);
    }
    g.stroke();
    // numbered dots
    g.textAlign = "center"; g.textBaseline = "middle";
    g.font = `700 ${Math.round(cs * 0.34)}px "DejaVu Sans", Arial, sans-serif`;
    p.dots.forEach((v, i) => {
      if (!v) return;
      const [x, y] = this.center(i);
      g.fillStyle = THEME.ink;
      g.beginPath(); g.arc(x, y, cs * 0.31, 0, Math.PI * 2); g.fill();
      g.fillStyle = THEME.dotText;
      g.fillText(String(v), x, y + cs * 0.02);
    });
    // head ring
    if (this.path.length) {
      const [x, y] = this.center(this.path[this.path.length - 1]);
      g.strokeStyle = "rgba(255,255,255,0.9)"; g.lineWidth = 3;
      g.beginPath(); g.arc(x, y, cs * 0.18, 0, Math.PI * 2); g.stroke();
    }
  }
  drawPath(path, width, alpha) {
    if (!path.length) return;
    const g = this.ctx, n = this.puzzle.rows * this.puzzle.cols;
    g.lineCap = "round"; g.lineJoin = "round"; g.lineWidth = width; g.globalAlpha = alpha;
    if (path.length === 1) {
      const [x, y] = this.center(path[0]);
      g.fillStyle = lerpColor(THEME.path, 0);
      g.beginPath(); g.arc(x, y, width / 2, 0, Math.PI * 2); g.fill();
    }
    for (let k = 1; k < path.length; k++) {
      const [x0, y0] = this.center(path[k - 1]), [x1, y1] = this.center(path[k]);
      g.strokeStyle = lerpColor(THEME.path, (k - 0.5) / (n - 1));
      g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
    }
    g.globalAlpha = 1;
  }
  drawHeat() {
    const g = this.ctx, p = this.puzzle;
    g.lineCap = "round";
    for (let i = 0; i < p.rows * p.cols; i++) {
      const c = i % p.cols, r = Math.floor(i / p.cols);
      for (const [d, j, ok] of [[0, i + 1, c < p.cols - 1], [1, i + p.cols, r < p.rows - 1]]) {
        if (!ok) continue;
        const v = this.heat[d][i];
        if (v < 0.04) continue;
        const [x0, y0] = this.center(i), [x1, y1] = this.center(j);
        g.strokeStyle = `rgba(${THEME.heat}, ${0.15 + 0.85 * v})`;
        g.lineWidth = 2 + this.cs * 0.32 * v;
        g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y1); g.stroke();
      }
    }
  }
  drawSearch() {
    const g = this.ctx;
    g.lineCap = "round"; g.lineJoin = "round";
    for (const d of this.search.dead) {
      g.strokeStyle = `rgba(${THEME.dead}, ${d.alpha})`; g.lineWidth = this.cs * 0.12;
      strokePolyline(g, d.path.map(i => this.center(i)));
    }
    g.strokeStyle = THEME.search; g.lineWidth = this.cs * 0.18;
    strokePolyline(g, this.search.path.map(i => this.center(i)));
  }
}

function strokePolyline(g, pts) {
  if (pts.length < 2) return;
  g.beginPath(); g.moveTo(...pts[0]);
  for (const q of pts.slice(1)) g.lineTo(...q);
  g.stroke();
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath();
  g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}

// Rules, checked in the page (the page never receives the solution).
function canStep(p, path, j) {
  const i = path[path.length - 1];
  const r = Math.floor(i / p.cols), c = i % p.cols, rj = Math.floor(j / p.cols), cj = j % p.cols;
  if (Math.abs(r - rj) + Math.abs(c - cj) !== 1) return false;
  const lo = Math.min(i, j);
  if (r === rj && p.wallRight.includes(lo)) return false;
  if (c === cj && p.wallDown.includes(lo)) return false;
  if (path.includes(j)) return false;
  const K = Math.max(...p.dots);
  const next = 1 + path.filter(x => p.dots[x] > 0).length;
  if (p.dots[j] && p.dots[j] !== next) return false;
  if (p.dots[j] === K && path.length !== p.rows * p.cols - 1) return false;
  return true;
}
function isSolved(p, path) {
  return path.length === p.rows * p.cols && p.dots[path[path.length - 1]] === Math.max(...p.dots);
}
