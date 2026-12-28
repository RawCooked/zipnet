"""Build the static version (site/) for GitHub Pages: the game, the network in the browser
(ONNX Runtime Web) and the JavaScript solver, with a bundle of pre-generated grids (seeds 5e8 + ...,
disjoint from training and test).

    python scripts/build_pages.py && python -m http.server -d site 8000
"""
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.generator import generate  # noqa: E402
from zipnet.puzzle import ROOT  # noqa: E402
from zipnet.server import public  # noqa: E402

SITE = ROOT / "site"
ORT = "https://cdn.jsdelivr.net/npm/onnxruntime-web@1.20.1/dist/ort.min.js"


def main(per_size=30):
    SITE.mkdir(exist_ok=True)
    for f in ("board.js", "game.js", "solver.js", "static.js", "style.css"):
        shutil.copy(ROOT / "web" / f, SITE / f)
    shutil.copy(ROOT / "models" / "pathnet.onnx", SITE / "pathnet.onnx")
    bundle = {n: [public(generate(n, 500_000_000 + 1000 * n + i)) for i in range(per_size)] for n in range(4, 11)}
    (SITE / "puzzles.js").write_text("window.PUZZLES = " + json.dumps(bundle, separators=(",", ":")) + ";\n")
    html = (ROOT / "web" / "index.html").read_text()
    html = html.replace("<!--SOLVE-->", '<button id="solve" class="primary">Solve with ZipNet</button>')
    html = html.replace("<!--STATIC-->", f'<script src="{ORT}"></script>\n<script src="puzzles.js"></script>\n'
                                         '<script src="solver.js"></script>')
    html = html.replace('<script src="game.js"></script>', '<script src="game.js"></script>\n<script src="static.js"></script>')
    html = html.replace('<nav><a href="index.html">Play</a><a href="arena.html">Arena</a><a href="duel.html">Duel</a></nav>',
                        '<nav><a href="https://github.com/RawCooked/zipnet">Code: arena, duel, pixel bot</a></nav>')
    (SITE / "index.html").write_text(html)
    print("site/ ready:", sorted(p.name for p in SITE.iterdir()))


if __name__ == "__main__":
    main()
