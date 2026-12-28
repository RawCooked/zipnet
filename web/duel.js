// Duel page: the human plays on the left; the right board mirrors the bot, which plays the same grid in
// its own page (started by `python -m zipnet.duel`) and reports its progress through the local server.
"use strict";
(() => {
  const $ = id => document.getElementById(id);
  let duel = null, botView = new Board($("bot"), 380), poll = 0, saved = false;
  const human = new Game($("human"), 380, {
    noKeys: false,
    onChange: g => { $("hbt").textContent = `${g.backtracks} backtrack${g.backtracks === 1 ? "" : "s"}`; },
    onWin: g => finish(g),
  });
  const tick = () => {
    if (human.p) $("hclock").textContent = fmt(human.elapsed());
    if (duel && duel.bot) {
      const b = duel.bot;
      if (b.seconds != null) $("bclock").textContent = fmt(b.seconds * 1000);
      else if (b.t0) $("bclock").textContent = fmt(Date.now() - b.t0);
    }
    requestAnimationFrame(tick);
  };
  tick();

  async function start() {
    saved = false;
    $("result").textContent = ""; $("status").textContent = "preparing a fresh grid…";
    const size = +$("size").value;
    duel = await (await fetch("/api/duel", { method: "POST", body: JSON.stringify({ size }) })).json();
    const p = await fetchPuzzle(size, duel.seed);
    botView.setPuzzle(p);
    human.load(p);                                          // the human clock starts now
    await fetch(`/api/duel/${duel.id}/shown`, { method: "POST", body: "{}" });
    $("status").textContent = "go!";
    clearInterval(poll);
    poll = setInterval(async () => {
      const d = await (await fetch(`/api/duel/${duel.id}`)).json();
      duel = d;
      const b = d.bot || {};
      if (b.path) { botView.path = b.path; botView.draw(); }
      $("bstate").textContent = b.seconds != null ? `done in ${fmt(b.seconds * 1000)}` : b.t0 ? "playing" : "waiting for the bot…";
      if (b.seconds != null && !human.running) clearInterval(poll);
    }, 80);
  }

  async function finish(g) {
    const secs = g.elapsed() / 1000;
    $("status").textContent = "";
    const bot = duel && duel.bot && duel.bot.seconds != null ? duel.bot.seconds : null;
    $("result").textContent = bot == null ? `You: ${fmt(secs * 1000)}`
      : secs < bot ? `You win: ${fmt(secs * 1000)} vs ${fmt(bot * 1000)}` : `ZipNet wins: ${fmt(bot * 1000)} vs your ${fmt(secs * 1000)}`;
    if (!saved) {
      saved = true;
      await fetch("/api/times", { method: "POST", body: JSON.stringify({ size: g.p.rows, seconds: secs, backtracks: g.backtracks,
        bot_seconds: bot, seed: duel.seed, mode: "duel" }) });
      stats();
    }
  }

  async function stats() {
    const rows = (await (await fetch("/api/times")).json()).filter(r => r.mode === "duel");
    const size = +$("size").value, mine = rows.filter(r => r.size === size);
    if (!mine.length) { $("stats").textContent = `No ${size}×${size} duel yet.`; drawChart([]); return; }
    const t = mine.map(r => r.seconds).sort((a, b) => a - b);
    const med = t.length % 2 ? t[(t.length - 1) / 2] : (t[t.length / 2 - 1] + t[t.length / 2]) / 2;
    const bots = mine.map(r => r.bot_seconds).filter(x => x != null).sort((a, b) => a - b);
    const bmed = bots.length ? bots[Math.floor(bots.length / 2)] : null;
    $("stats").innerHTML = `${size}×${size}: ${mine.length} duel${mine.length > 1 ? "s" : ""}<br>best ${fmt(t[0] * 1000)} · median ${fmt(med * 1000)}` +
      (bmed != null ? `<br>bot median ${fmt(bmed * 1000)}` : "");
    drawChart(mine);
  }

  function drawChart(rows) {
    const cv = $("chart"), W = 300, H = 170, dpr = devicePixelRatio || 1;
    cv.width = W * dpr; cv.height = H * dpr; cv.style.width = W + "px"; cv.style.height = H + "px";
    const g = cv.getContext("2d"); g.scale(dpr, dpr); g.clearRect(0, 0, W, H);
    if (!rows.length) return;
    const max = Math.max(...rows.map(r => Math.max(r.seconds, r.bot_seconds || 0))) * 1.1;
    const x = i => 30 + (W - 40) * (rows.length === 1 ? 0.5 : i / (rows.length - 1)), y = v => H - 20 - (H - 30) * v / max;
    g.strokeStyle = "#ece7e1"; g.beginPath(); g.moveTo(30, 10); g.lineTo(30, H - 20); g.lineTo(W - 10, H - 20); g.stroke();
    g.fillStyle = "#8b8e94"; g.font = "11px DejaVu Sans"; g.fillText(`${max.toFixed(0)} s`, 0, 14); g.fillText("attempt →", W - 70, H - 5);
    for (const [key, col] of [["seconds", "#ef5a2f"], ["bot_seconds", "#1f2328"]]) {
      g.strokeStyle = col; g.fillStyle = col; g.lineWidth = 2; g.beginPath();
      rows.forEach((r, i) => { if (r[key] == null) return; i ? g.lineTo(x(i), y(r[key])) : g.moveTo(x(i), y(r[key])); });
      g.stroke();
      rows.forEach((r, i) => { if (r[key] != null) { g.beginPath(); g.arc(x(i), y(r[key]), 3, 0, 7); g.fill(); } });
    }
    g.fillStyle = "#ef5a2f"; g.fillText("you", 40, 22); g.fillStyle = "#1f2328"; g.fillText("bot", 70, 22);
  }

  $("start").onclick = start;
  $("undo").onclick = () => human.undo();
  $("size").onchange = stats;
  stats();
})();
