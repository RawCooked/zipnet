"""ZipNet bot: screenshot -> vision -> network -> search -> real mouse -> screenshot to confirm.

    python -m zipnet.bot --demo                 # slow, everything visible, in a browser window
    python -m zipnet.bot --fast --rounds 100    # full speed, headless
    python -m zipnet.bot --size 9 --record      # saves a video in recordings/

The bot starts its own local server and refuses any address other than localhost / 127.0.0.1. It reads the
grid from pixels only; the page receives display data from it (heatmap, search trace) and nothing else.
"""
from __future__ import annotations

import argparse
import json
import secrets
import sys
import time
from pathlib import Path
from urllib.parse import urlparse

from .checker import check_puzzle
from .core import SOLVED, move_scores, solve
from .infer import edge_prob
from .puzzle import ROOT
from .vision import VisionError, filled, read

ALLOWED_HOSTS = {"localhost", "127.0.0.1"}

CURSOR_JS = """
(() => {
  const add = () => {
    if (document.getElementById('__cursor')) return;
    const c = document.createElement('div'); c.id = '__cursor';
    c.style.cssText = 'position:fixed;left:0;top:0;width:22px;height:22px;margin:-11px 0 0 -11px;border-radius:50%;' +
      'background:rgba(255,255,255,.85);box-shadow:0 0 0 3px rgba(99,102,241,.8),0 2px 8px rgba(0,0,0,.5);' +
      'pointer-events:none;z-index:99999;transition:transform .08s';
    document.body.appendChild(c);
    const mv = e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; };
    for (const t of ['mousemove', 'pointermove', 'pointerrawupdate']) document.addEventListener(t, mv, true);
    document.addEventListener('pointerdown', () => c.style.transform = 'scale(.7)', true);
    document.addEventListener('pointerup', () => c.style.transform = 'scale(1)', true);
  };
  if (document.body) add(); else addEventListener('DOMContentLoaded', add);
})();
"""


def warm_up():
    """Load the compiled solver and both ONNX sessions once, so per-round times are steady-state."""
    from .generator import generate
    from .vision import _digit_session, DIGITS
    import numpy as np
    p = generate(5, 0)
    solve(p, "network", True, move_scores(edge_prob(p), 5, 5))
    _digit_session(str(DIGITS)).run(None, {"x": np.zeros((1, 1, 32, 32), np.float32)})


def check_url(url: str) -> str:
    """Return url if it points to this machine, else raise ValueError. No exceptions, no LinkedIn."""
    u = urlparse(url)
    if u.scheme not in ("http", "https") or (u.hostname or "").lower() not in ALLOWED_HOSTS:
        raise ValueError(f"refusing {url!r}: the bot only plays on its own local game (localhost / 127.0.0.1)")
    return url


class Bot:
    def __init__(self, page, demo: bool):
        self.page = page
        self.demo = demo

    def show(self, js, *args):
        if self.demo:
            self.page.evaluate(js, *args)

    def round(self, base: str, size: int, seed: int | None, duel: str | None = None):
        page = self.page
        q = f"?size={size}" + (f"&seed={seed}" if seed is not None else "") + (f"&duel={duel}" if duel else "")
        page.goto(base + "index.html" + q)
        page.wait_for_function("document.body.dataset.state === 'ready'")
        page.evaluate("zipnet.winDelay = %d" % (900 if self.demo else 400))
        if self.demo:
            page.wait_for_timeout(700)
        out = {"size": size, "seed": seed}
        t_all = time.perf_counter()
        # 1. See
        t = time.perf_counter()
        png = page.screenshot()
        reading = read(png)
        p, g = reading.puzzle, reading.geom
        out["see_ms"] = (time.perf_counter() - t) * 1000
        out["read_confidence"] = reading.confidence
        page.evaluate("ms => zipnet.stage('see', ms)", out["see_ms"])
        self.show("t => zipnet.info(t)", f"Read a {p.rows}×{p.cols} grid, {p.k} numbers, "
                  f"{len(p.wall_right) + len(p.wall_down)} wall edges (lowest number confidence {reading.confidence:.2f}).")
        # 2. Think
        t = time.perf_counter()
        prob = edge_prob(p)
        out["think_ms"] = (time.perf_counter() - t) * 1000
        page.evaluate("ms => zipnet.stage('think', ms)", out["think_ms"])
        self.show("h => zipnet.heat(h)", [prob[0].reshape(-1).tolist(), prob[1].reshape(-1).tolist()])
        if self.demo:
            page.wait_for_timeout(1600)
        # 3. Search
        t = time.perf_counter()
        r = solve(p, "network", True, move_scores(prob, p.rows, p.cols), node_limit=50_000_000)
        out["search_ms"] = (time.perf_counter() - t) * 1000
        out["nodes"], out["backtracks"] = r.nodes, r.backtracks
        if r.status != SOLVED:
            raise RuntimeError(f"search found no solution for the grid as read ({r.nodes} nodes)")
        ok, why = check_puzzle(p, r.path)
        if not ok:
            raise RuntimeError(f"solver path rejected by the checker: {why}")
        page.evaluate("ms => zipnet.stage('search', ms)", out["search_ms"])
        if self.demo:
            tr = solve(p, "network", True, move_scores(prob, p.rows, p.cols), trace_cap=400_000).trace
            secs = min(3.5, max(1.2, len(tr) / 60))
            page.evaluate("t => zipnet.note(t)",
                          f"Search replayed slowed down: real time {out['search_ms']:.2f} ms, "
                          f"{r.nodes} nodes, {r.backtracks} backtracks")
            page.evaluate("([t, s]) => zipnet.search(t, s)", [tr, secs])
        self.show("() => zipnet.clearOverlays()")
        # 4. Play with the real mouse
        t = time.perf_counter()
        box = page.locator("canvas#board").bounding_box()      # only to check the screenshot frame matches
        cx, cy = g.center(r.path[0])
        page.mouse.move(cx, cy, steps=12 if self.demo else 1)
        page.mouse.down()
        for c in r.path[1:]:
            x, y = g.center(c)
            page.mouse.move(x, y, steps=6 if self.demo else 1)
            if self.demo:
                page.wait_for_timeout(18)
        page.mouse.up()
        out["play_ms"] = (time.perf_counter() - t) * 1000
        page.evaluate("ms => zipnet.stage('play', ms)", out["play_ms"])
        # 5. Confirm in pixels
        done, empty = filled(page.screenshot(), g, p.dots)
        out["e2e_ms"] = (time.perf_counter() - t_all) * 1000
        out["filled"] = done
        if not done:
            raise RuntimeError(f"after playing, cells look empty in the screenshot: {empty}")
        out["canvas_box"] = box
        if self.demo:
            page.wait_for_timeout(2200)
        return out, reading


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    m = ap.add_mutually_exclusive_group()
    m.add_argument("--demo", action="store_true", help="slow, everything visible (opens a window)")
    m.add_argument("--fast", action="store_true", help="full speed (headless)")
    ap.add_argument("--rounds", type=int, default=1)
    ap.add_argument("--size", type=int, default=7, help="grid size 4..10, or 0 for a random size each round")
    ap.add_argument("--record", action="store_true", help="save a video in recordings/")
    ap.add_argument("--headed", action="store_true")
    ap.add_argument("--headless", action="store_true", help="no window, even with --demo (e.g. to record)")
    ap.add_argument("--url", help="an already running local game (default: start one)")
    ap.add_argument("--check-vision", action="store_true",
                    help="choose the seeds and afterwards compare what was read with the generator's grid")
    ap.add_argument("--log", default=None, help="append one JSON line per round to this file")
    a = ap.parse_args(argv)
    httpd = None
    if a.url:
        try:
            base = check_url(a.url)
        except ValueError as e:
            print(e, file=sys.stderr)
            return 2
        base = base if base.endswith("/") else base + "/"
    else:
        from .server import serve
        httpd = serve(port=0)
        base = f"http://127.0.0.1:{httpd.server_address[1]}/"
    from playwright.sync_api import sync_playwright
    import random
    rows, wins, streak = [], 0, 0
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=a.headless or not (a.demo or a.headed))
        kw = {"viewport": {"width": 1000, "height": 900}, "device_scale_factor": 1}
        if a.record:
            (ROOT / "recordings").mkdir(exist_ok=True)
            kw["record_video_dir"] = str(ROOT / "recordings")
            kw["record_video_size"] = kw["viewport"]
        ctx = browser.new_context(**kw)

        def guard(route):
            h = (urlparse(route.request.url).hostname or "").lower()
            if h in ALLOWED_HOSTS:
                return route.continue_()
            return route.abort()

        ctx.route("**/*", guard)                    # no request ever leaves this machine
        if a.demo or a.record:
            ctx.add_init_script(CURSOR_JS)
        page = ctx.new_page()
        bot = Bot(page, demo=a.demo)
        t = time.perf_counter()
        warm_up()
        print(f"warm-up (load compiled solver and ONNX sessions, once): {(time.perf_counter() - t) * 1000:.0f} ms")
        for k in range(a.rounds):
            size = a.size or random.randint(5, 10)
            seed = (10 ** 12 + secrets.randbits(40)) if a.check_vision else None
            try:
                out, reading = bot.round(base, size, seed)
                if a.check_vision:
                    from .generator import generate
                    truth = generate(size, seed)
                    out["vision_exact"] = (reading.puzzle.dots == truth.dots and
                                           reading.puzzle.wall_right == truth.wall_right and
                                           reading.puzzle.wall_down == truth.wall_down)
                out["won"] = True
                wins += 1
                streak += 1
            except (VisionError, RuntimeError) as e:
                out = {"size": size, "seed": seed, "won": False, "error": f"{type(e).__name__}: {e}"}
                streak = 0
                page.screenshot(path=str(ROOT / "recordings" / f"fail_{k}.png")) if (ROOT / "recordings").exists() else None
            rows.append(out)
            if a.log:
                with open(a.log, "a") as f:
                    f.write(json.dumps(out) + "\n")
            msg = (f"round {k + 1}/{a.rounds} {size}x{size}: " +
                   (f"won in {out['e2e_ms']:.0f} ms (see {out['see_ms']:.0f}, think {out['think_ms']:.1f}, "
                    f"search {out['search_ms']:.2f}, play {out['play_ms']:.0f}; {out['nodes']} nodes)"
                    if out["won"] else out["error"]))
            print(msg, flush=True)
        video = page.video.path() if a.record and page.video else None
        ctx.close()
        browser.close()
    if httpd:
        from .server import stop
        stop(httpd)
    print(f"{wins}/{a.rounds} won" + (f", video: {video}" if video else ""))
    return 0 if wins == a.rounds else 1


if __name__ == "__main__":
    sys.exit(main())
