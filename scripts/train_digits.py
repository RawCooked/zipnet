"""Train network no. 2, the number reader, on synthetic dots only (zipnet/digits.py), then export ONNX.

    HSA_OVERRIDE_GFX_VERSION=10.3.0 python scripts/train_digits.py
"""
import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.digits import CROP, MAX_NUMBER, font_files, normalise, render  # noqa: E402
from zipnet.puzzle import ROOT  # noqa: E402

FONTS = font_files()


def make(args):
    seed, n = args
    rng = np.random.default_rng(seed)
    y = rng.integers(1, MAX_NUMBER + 1, n)
    x = np.stack([normalise(render(int(v), rng, FONTS)) for v in y])
    return x, y - 1


def dataset(n, seed, pool):
    parts = pool.map(make, [(seed * 1000 + i, 2000) for i in range(n // 2000)])
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


class DigitNet(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(), nn.MaxPool2d(2))
        self.f = nn.Sequential(blk(1, 32), blk(32, 64), blk(64, 96))
        self.h = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.Linear(96 * (CROP // 8) ** 2, 128), nn.ReLU(),
                               nn.Linear(128, MAX_NUMBER))

    def forward(self, x):
        return self.h(self.f(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=240_000)
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.time()
    with Pool(10) as pool:
        xtr, ytr = dataset(a.train, 1, pool)
        xva, yva = dataset(20_000, 2, pool)
    print(f"{len(FONTS)} fonts, {len(xtr)} train / {len(xva)} val crops in {time.time() - t0:.0f}s", flush=True)
    xtr, ytr = torch.tensor(xtr[:, None], device=dev), torch.tensor(ytr, device=dev)
    xva, yva = torch.tensor(xva[:, None], device=dev), torch.tensor(yva, device=dev)
    torch.manual_seed(0)
    net = DigitNet().to(dev)
    steps = a.epochs * (len(xtr) // 256)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    for ep in range(a.epochs):
        perm = torch.randperm(len(xtr), device=dev)
        net.train()
        for i in range(len(xtr) // 256):
            b = perm[i * 256:(i + 1) * 256]
            xb = xtr[b]
            if np.random.rand() < 0.5:                      # small random shifts
                xb = torch.roll(xb, shifts=(np.random.randint(-1, 2), np.random.randint(-1, 2)), dims=(2, 3))
            loss = F.cross_entropy(net(xb), ytr[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            sch.step()
        net.eval()
        with torch.no_grad():
            acc = (torch.cat([net(xva[i:i + 2048]).argmax(1) for i in range(0, len(xva), 2048)]) == yva).float().mean().item()
        print(f"epoch {ep + 1} loss {loss.item():.4f} synthetic val acc {acc:.4f}", flush=True)
    net = net.cpu().eval()
    out = ROOT / "models" / "digits.onnx"
    torch.onnx.export(net, torch.zeros(1, 1, CROP, CROP), str(out), input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "b"}, "logits": {0: "b"}}, opset_version=17, dynamo=False)
    (ROOT / "models" / "digits_log.json").write_text(json.dumps({"fonts": len(FONTS), "train": len(xtr),
                                                                "synthetic_val_acc": acc}, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()
