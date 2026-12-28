"""Human vs bot on the same unseen grid.

    python -m zipnet.duel            # opens the duel page in your browser; the bot plays in its own window

Press "Start duel" on the page: a fresh grid appears on your board and both clocks start. The bot gets the
same grid in its own page, reads it from pixels and plays it with the mouse; its board is mirrored next to
yours. Your times (size, time, backtracks) go to data/human_times.jsonl.
"""
from __future__ import annotations

import argparse
import time
import webbrowser
from urllib.parse import urlparse

from .bot import ALLOWED_HOSTS, Bot, warm_up
from .server import State, serve, stop


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--bot-window", action="store_true", help="show the bot's own page too")
    ap.add_argument("--slow-bot", action="store_true", help="the bot plays in demo pace (handicap)")
    ap.add_argument("--no-browser", action="store_true", help="do not open the duel page automatically")
    a = ap.parse_args(argv)
    httpd = serve(a.port)
    base = f"http://127.0.0.1:{httpd.server_address[1]}/"
    print(f"Duel page: {base}duel.html  (Ctrl+C to stop)")
    if not a.no_browser:
        webbrowser.open(base + "duel.html")
    from playwright.sync_api import sync_playwright
    with sync_playwright() as pw:
        browser = pw.chromium.launch(headless=not a.bot_window)
        ctx = browser.new_context(viewport={"width": 1000, "height": 760}, device_scale_factor=1)
        ctx.route("**/*", lambda r: r.continue_() if (urlparse(r.request.url).hostname or "") in ALLOWED_HOSTS else r.abort())
        page = ctx.new_page()
        bot = Bot(page, demo=a.slow_bot)
        warm_up()
        played = set()
        try:
            while True:
                todo = [d for d in list(State.duels.values()) if d["shown"] and d["id"] not in played]
                for d in todo:
                    played.add(d["id"])
                    out, _ = bot.round(base, d["size"], d["seed"], duel=d["id"])
                    print(f"duel {d['id']}: bot done, {out['e2e_ms']:.0f} ms from screenshot to confirmation")
                time.sleep(0.05)
        except KeyboardInterrupt:
            pass
        browser.close()
    stop(httpd)


if __name__ == "__main__":
    main()
