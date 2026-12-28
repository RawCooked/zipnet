// Filament: the playable game, plus the display hooks the bot may call (window.zipnet).
// The page never receives the solution; the bot never reads the grid from here, it reads pixels.
"use strict";

const Q = new URLSearchParams(location.search);
const $ = id => document.getElementById(id);

function fmt(ms) {
  const s = ms / 1000, m = Math.floor(s / 60);
  return `${m}:${(s - 60 * m).toFixed(2).padStart(5, "0")}`;
}

class Game {
  constructor(canvas, size, opts = {}) {
    this.board = new Board(canvas, size);
    this.opts = opts;
    this.history = [];
    this.backtracks = 0;
    this.t0 = 0; this.t1 = 0; this.running = false;
    this.bind(canvas);
  }
  load(p) {
    this.p = p;
    this.board.setPuzzle(p);
    this.history = []; this.backtracks = 0;
    this.t0 = performance.now(); this.t1 = 0; this.running = true;
    document.body.dataset.state = "ready";
    if (this.opts.onLoad) this.opts.onLoad(this);
  }
  get path() { return this.board.path; }
  set path(v) { this.board.path = v; this.board.draw(); this.changed(); }
  elapsed() { return (this.running ? performance.now() : this.t1) - this.t0; }
  snapshot() { this.history.push(this.path.slice()); if (this.history.length > 500) this.history.shift(); }
  changed() {
    if (this.opts.onChange) this.opts.onChange(this);
    if (this.running && isSolved(this.p, this.path)) {
      this.running = false; this.t1 = performance.now();
      document.body.dataset.state = "won";
      if (this.opts.onWin) this.opts.onWin(this);
    }
  }
  // one step towards cell j: extend, or retract when j is the previous cell
  stepTo(j) {
    const path = this.path;
    if (!this.running || j < 0) return false;
    if (!path.length) {
      if (this.p.dots[j] === 1) { this.board.path = [j]; this.board.draw(); this.changed(); return true; }
      return false;
    }
    if (path.length >= 2 && path[path.length - 2] === j) {
      path.pop(); this.backtracks++; this.board.draw(); this.changed(); return true;
    }
    if (canStep(this.p, path, j)) { path.push(j); this.board.draw(); this.changed(); return true; }
    return false;
  }
  // a pointer that jumped several cells along a row or column walks through them one by one
  walkTo(j) {
    const head = this.path[this.path.length - 1];
    if (head === undefined || j === head) return this.stepTo(j);
    const C = this.p.cols;
    const [r0, c0, r1, c1] = [Math.floor(head / C), head % C, Math.floor(j / C), j % C];
    if (r0 !== r1 && c0 !== c1) return this.stepTo(j);
    const n = Math.abs(r1 - r0) + Math.abs(c1 - c0);
    const d = r0 === r1 ? Math.sign(c1 - c0) : Math.sign(r1 - r0) * C;
    for (let k = 1; k <= n; k++) if (!this.stepTo(head + d * k)) return false;
    return true;
  }
  undo() { if (this.history.length && this.running) { this.board.path = this.history.pop(); this.board.draw(); this.changed(); } }
  clear() { if (this.running) { this.snapshot(); this.path = []; } }
  bind(cv) {
    let down = false;
    const cell = e => { const b = cv.getBoundingClientRect(); return this.board.cellAt(e.clientX - b.left, e.clientY - b.top); };
    cv.addEventListener("pointerdown", e => {
      if (!this.running) return;
      const j = cell(e); if (j < 0) return;
      cv.setPointerCapture(e.pointerId); down = true; this.snapshot();
      const k = this.path.indexOf(j);
      if (k >= 0) {                                   // grab the path at any cell: cut what follows
        if (k < this.path.length - 1) { this.backtracks++; this.path = this.path.slice(0, k + 1); }
      } else if (!this.path.length || !this.walkTo(j)) {
        if (this.p.dots[j] === 1) this.path = [j];
      }
    });
    cv.addEventListener("pointermove", e => { if (down) this.walkTo(cell(e)); });
    const up = () => { down = false; };
    cv.addEventListener("pointerup", up); cv.addEventListener("pointercancel", up);
    if (!this.opts.noKeys) window.addEventListener("keydown", e => {
      if (!this.running || !this.p) return;
      const head = this.path[this.path.length - 1];
      const C = this.p.cols, R = this.p.rows;
      if ((e.ctrlKey || e.metaKey) && e.key === "z") { this.undo(); e.preventDefault(); return; }
      if (e.key === "Backspace") { this.snapshot(); this.stepTo(this.path[this.path.length - 2]); e.preventDefault(); return; }
      const mv = { ArrowRight: [0, 1], ArrowLeft: [0, -1], ArrowDown: [1, 0], ArrowUp: [-1, 0] }[e.key];
      if (!mv) return;
      e.preventDefault();
      if (head === undefined) { const s = this.p.dots.indexOf(1); this.snapshot(); this.stepTo(s); return; }
      const r = Math.floor(head / C) + mv[0], c = head % C + mv[1];
      if (r < 0 || c < 0 || r >= R || c >= C) return;
      this.snapshot(); this.stepTo(r * C + c);
    });
  }
}

async function fetchPuzzle(size, seed) {
  if (window.PUZZLES) {                       // static version: a bundle of pre-generated grids
    const all = window.PUZZLES[size];
    return all[Math.floor(Math.random() * all.length)];
  }
  const u = `/api/new?size=${size}` + (seed !== undefined && seed !== null ? `&seed=${seed}` : "");
  const r = await fetch(u);
  if (!r.ok) throw new Error(await r.text());
  return r.json();
}

// ---- solo page
if ($("board") && !window.DUEL) {
  const steps = [...document.querySelectorAll("#steps li")];
  // In a duel, this page is the bot's board: it reports its progress so the duel page can mirror it.
  const duelId = Q.get("duel");
  const report = body => duelId && fetch(`/api/duel/${duelId}/bot`, { method: "POST", body: JSON.stringify(body) });
  let lastReport = 0;
  const game = window.zipnetGame = new Game($("board"), Math.max(300, Math.min(520, (window.innerWidth || 600) - 40)), {
    onLoad: g => report({ t0: Date.now(), path: [] }),
    onChange: g => {
      $("bt").textContent = `${g.backtracks} backtrack${g.backtracks === 1 ? "" : "s"}`;
      if (duelId && performance.now() - lastReport > 40) { lastReport = performance.now(); report({ path: g.path }); }
    },
    onWin: g => {
      report({ path: g.path, seconds: g.elapsed() / 1000 });
      setTimeout(() => {
        $("winTime").textContent = fmt(g.elapsed());
        $("winMeta").textContent = `${g.p.rows}×${g.p.cols} · ${g.backtracks} backtrack${g.backtracks === 1 ? "" : "s"}`;
        $("winTitle").textContent = window.zipnet.botRunning ? "Threaded by ZipNet" : "Threaded!";
        $("win").classList.add("show");
      }, window.zipnet.winDelay);
    },
  });
  const tick = () => { if (game.p) $("timer").textContent = fmt(game.elapsed()); requestAnimationFrame(tick); };
  tick();
  async function fresh(seed) {
    $("win").classList.remove("show");
    document.body.dataset.state = "loading";
    window.zipnet.reset();
    const size = +$("size").value;
    const p = await fetchPuzzle(size, seed);
    game.load(p);
    $("info").textContent = `${p.rows}×${p.cols} · ${Math.max(...p.dots)} numbers · ${p.wallRight.length + p.wallDown.length} walls`;
  }
  $("new").onclick = () => fresh();
  $("again").onclick = () => fresh();
  $("undo").onclick = () => game.undo();
  $("reset").onclick = () => game.clear();
  $("size").onchange = () => fresh();
  if (Q.get("size")) $("size").value = Q.get("size");

  // ---- display hooks for the bot: it may only send pictures to draw, never read the grid here
  window.zipnet = {
    botRunning: false,
    winDelay: 700,
    reset() {
      steps.forEach(li => { li.className = ""; li.querySelector(".t").textContent = "–"; });
      $("note").textContent = "";
      if (game.board) { game.board.heat = null; game.board.search = null; }
    },
    stage(name, ms) {
      this.botRunning = true;
      const i = steps.findIndex(li => li.dataset.s === name);
      steps.forEach((li, k) => { li.className = k < i ? "done" : k === i ? "on" : li.className; });
      if (ms !== undefined && ms !== null) { steps[i].className = "done"; steps[i].querySelector(".t").textContent = `${ms.toFixed(1)} ms`; }
    },
    note(t) { $("note").textContent = t; },
    info(t) { $("botinfo").textContent = t; },
    heat(prob) { game.board.heat = prob; game.board.draw(); },
    clearOverlays() { game.board.heat = null; game.board.search = null; game.board.draw(); },
    // Animate a DFS trace (cell = advance, -1 = step back) over about `seconds`.
    search(trace, seconds) {
      return new Promise(done => {
        const b = game.board, frames = Math.max(1, Math.round(seconds * 60));
        const per = Math.max(1, Math.ceil(trace.length / frames));
        const cur = [], dead = [];
        b.search = { path: cur, dead };
        let k = 0;
        const frame = () => {
          for (let s = 0; s < per && k < trace.length; s++, k++) {
            const t = trace[k];
            if (t === -1) { if (cur.length > 1) dead.push({ path: cur.slice(), alpha: 0.85 }); cur.pop(); }
            else cur.push(t);
          }
          for (const d of dead) d.alpha *= 0.93;
          while (dead.length && dead[0].alpha < 0.03) dead.shift();
          if (dead.length > 40) dead.splice(0, dead.length - 40);   // a fast replay can retreat thousands of times per frame
          b.draw();
          if (k < trace.length) setTimeout(frame, 16);   // a timer, so it also runs in a background tab
          else setTimeout(() => { b.search = null; b.draw(); done(); }, 150);
        };
        frame();
      });
    },
  };
  fresh(Q.get("seed"));
}
