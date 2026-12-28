"""Local game server: serves web/ and a small JSON API, bound to 127.0.0.1 only.

    python -m zipnet.server --port 8765

GET  /api/new?size=7[&seed=S]     a fresh grid (never the solution)
GET  /api/arena?size=5&seed=S&algos=bfs,dfs_prune   arena traces for the side-by-side view
POST /api/times                    store a duel result in data/human_times.jsonl
GET  /api/times                    all stored duel results
Duel coordination: POST /api/duel (new duel), GET /api/duel/<id>, POST /api/duel/<id>/<field>
"""
from __future__ import annotations

import argparse
import json
import secrets
import threading
import time
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import functools

from .generator import generate
from .puzzle import ROOT

WEB = ROOT / "web"
TIMES = ROOT / "data" / "human_times.jsonl"
PLAY_SEED0 = 10 ** 12          # play seeds never overlap train / validation / test seeds
SIZES = range(4, 11)


def public(p) -> dict:
    d = p.to_json()
    d.pop("solution", None)
    return d


@functools.lru_cache(maxsize=256)
def cached(n, seed):
    """Grids asked for by seed (duel, arena) are cached so both sides of a duel get it at once."""
    return generate(n, seed)


class Pool:
    """Keeps a few grids of each size ready, since a 10x10 can take seconds to prove unique."""

    def __init__(self, ahead=2, workers=3):
        # spawn, not fork: the bot starts this server next to Playwright's threads, and forked children
        # of a threaded process can deadlock
        self.ex = ProcessPoolExecutor(workers, mp_context=get_context("spawn"))
        self.ahead = ahead
        self.ready = {n: [] for n in SIZES}
        self.lock = threading.Lock()

    def _fill(self, n):
        with self.lock:
            while len(self.ready[n]) < self.ahead:
                seed = PLAY_SEED0 + secrets.randbits(40)
                self.ready[n].append(self.ex.submit(generate, n, seed))

    def get(self, n, seed=None):
        if seed is not None:
            return cached(n, seed)
        self._fill(n)
        with self.lock:
            fut = self.ready[n].pop(0)
        self._fill(n)
        return fut.result()

    def close(self):
        for proc in list(getattr(self.ex, "_processes", {}).values()):
            proc.terminate()
        self.ex.shutdown(wait=False, cancel_futures=True)


class State:
    pool: Pool | None = None
    duels: dict = {}


class Handler(SimpleHTTPRequestHandler):
    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(WEB), **kw)

    def log_message(self, *a):
        pass

    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def _json(self, obj, code=200):
        b = json.dumps(obj).encode()
        try:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)
        except (BrokenPipeError, ConnectionResetError):
            pass                       # the page moved on (new grid, reload) before the answer arrived

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 1_000_000:
            raise ValueError("body too large")
        return json.loads(self.rfile.read(n) or b"{}")

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/api/new":
                n = int(q.get("size", 7))
                if n not in SIZES:
                    return self._json({"error": "size must be 4..10"}, 400)
                seed = int(q["seed"]) if "seed" in q else None
                return self._json(public(State.pool.get(n, seed)))
            if u.path == "/api/arena":
                return self._json(arena(int(q.get("size", 5)), int(q.get("seed", 1)), q.get("algos", "bfs,dfs_prune")))
            if u.path == "/api/times":
                rows = [json.loads(l) for l in open(TIMES)] if TIMES.exists() else []
                return self._json(rows)
            if u.path.startswith("/api/duel/"):
                d = State.duels.get(u.path.split("/")[3])
                return self._json(d if d else {"error": "no such duel"}, 200 if d else 404)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e)}, 500)
        if u.path.startswith("/api/"):
            return self._json({"error": "not found"}, 404)
        return super().do_GET()

    def do_POST(self):
        u = urlparse(self.path)
        try:
            body = self._body()
            if u.path == "/api/times":
                row = {k: body.get(k) for k in ("size", "seconds", "backtracks", "bot_seconds", "seed", "mode")}
                row["at"] = time.strftime("%Y-%m-%d %H:%M:%S")
                TIMES.parent.mkdir(parents=True, exist_ok=True)
                with open(TIMES, "a") as f:
                    f.write(json.dumps(row) + "\n")
                return self._json({"ok": True})
            if u.path == "/api/duel":
                n = int(body.get("size", 7))
                did = secrets.token_hex(4)
                seed = PLAY_SEED0 + secrets.randbits(40)
                State.duels[did] = {"id": did, "size": n, "seed": seed, "shown": None, "bot": {}, "human": {}}
                State.pool.get(n, seed)          # warm up so both sides get the grid at once
                return self._json(State.duels[did])
            if u.path.startswith("/api/duel/"):
                _, _, _, did, field = u.path.split("/")
                d = State.duels[did]
                if field == "shown":
                    d["shown"] = d["shown"] or time.time()
                elif field in ("bot", "human"):
                    d[field].update(body)
                return self._json(d)
        except Exception as e:  # noqa: BLE001
            return self._json({"error": str(e)}, 500)
        return self._json({"error": "not found"}, 404)


def arena(size, seed, algos):
    from .arena import ALGOS, run
    p = cached(size, seed)
    out = {"puzzle": public(p), "results": []}
    for k in algos.split(",")[:4]:
        if k not in ALGOS:
            continue
        r = run(k, p, time_limit=5.0, state_cap=1_000_000, trace_cap=6000)
        out["results"].append({"key": k, "name": ALGOS[k][0], "status": r.status, "states": r.states,
                               "peak": r.peak_states, "ms": r.seconds * 1000, "path": r.path,
                               "heads": r.trace_heads, "parents": r.trace_parent})
    return out


def serve(port=8765, host="127.0.0.1", ahead=2, workers=3):
    if host not in ("127.0.0.1", "localhost"):
        raise SystemExit("refusing to bind outside localhost")
    State.pool = Pool(ahead, workers)
    httpd = ThreadingHTTPServer((host, port), Handler)
    th = threading.Thread(target=httpd.serve_forever, daemon=True)
    th.start()
    return httpd


def stop(httpd):
    httpd.shutdown()
    if State.pool:
        State.pool.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8765)
    a = ap.parse_args()
    h = serve(a.port)
    print(f"Filament on http://127.0.0.1:{h.server_address[1]}/")
    try:
        threading.Event().wait()
    except KeyboardInterrupt:
        pass
