// Static version only: "Solve with ZipNet" runs the network in the browser (ONNX Runtime Web) and the
// JavaScript DFS, then draws the path. Here the bot reads the grid from memory, not from pixels; the
// pixel-reading bot is the Playwright one in the repository.
"use strict";
(() => {
  let session = null;
  const btn = document.getElementById("solve");
  const wait = ms => new Promise(r => setTimeout(r, ms));
  btn.onclick = async () => {
    const game = window.zipnetGame, p = game.p;
    if (!game.running) return;
    btn.disabled = true;
    zipnet.reset();
    zipnet.stage("see", 0);
    zipnet.info("Static version: the grid is read from memory (the local bot reads pixels).");
    if (!session) session = await ort.InferenceSession.create("pathnet.onnx", { executionProviders: ["wasm"] });
    let t = performance.now();
    const x = new ort.Tensor("float32", encode(p), [1, 9, p.rows, p.cols]);
    const out = (await session.run({ x })).logits.data;
    const N = p.rows * p.cols, sig = v => 1 / (1 + Math.exp(-v));
    const prob = [Array.from(out.slice(0, N), sig), Array.from(out.slice(N, 2 * N), sig)];
    zipnet.stage("think", performance.now() - t);
    zipnet.heat(prob);
    await wait(1200);
    t = performance.now();
    const r = solveDFS(p, prob);
    const ms = performance.now() - t;
    zipnet.stage("search", ms);
    zipnet.note(`Search replayed slowed down: real time ${ms.toFixed(2)} ms, ${r.nodes} nodes, ${r.backtracks} backtracks`);
    await zipnet.search(r.trace, Math.min(3.5, Math.max(1.2, r.trace.length / 60)));
    zipnet.clearOverlays();
    t = performance.now();
    game.board.path = [];
    for (const c of r.path) { game.stepTo(c); await wait(25); }
    zipnet.stage("play", performance.now() - t);
    btn.disabled = false;
  };
})();
