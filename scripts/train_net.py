"""Train network no. 1 on 5x5-7x7 grids; validation also reports 8x8-10x10, which training never sees.

The 8 symmetries of the square are applied on the fly. Targets and masks are kept as 4 direction channels
(right, down, left, up) so a rotation or mirror is just an image transform plus a channel permutation.
The checkpoint is chosen on the 5x5-7x7 validation loss only; the test grids are never read here.

    HSA_OVERRIDE_GFX_VERSION=10.3.0 python scripts/train_net.py --data data --steps 12000
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from zipnet.core import move_scores, solve  # noqa: E402
from zipnet.features import encode, target  # noqa: E402
from zipnet.model import PathNet  # noqa: E402
from zipnet.puzzle import ROOT, load  # noqa: E402

ROT = [1, 2, 3, 0]      # channel permutation for torch.rot90(k=1)
FLIP = [2, 1, 0, 3]     # channel permutation for a left-right flip


def four(y2):
    """(B, 2, H, W) right/down edge maps -> (B, 4, H, W) right/down/left/up per cell."""
    r, d = y2[:, 0], y2[:, 1]
    left = F.pad(r[:, :, :-1], (1, 0))
    up = F.pad(d[:, :-1, :], (0, 0, 1, 0))
    return torch.stack([r, d, left, up], 1)


def tensors(puzzles, device):
    x = torch.tensor(np.stack([encode(p) for p in puzzles]), device=device)
    y = torch.tensor(np.stack([target(p) for p in puzzles]), device=device)
    m = 1 - x[:, :2]
    return x, four(y), four(m)


def augment(x, y4, m4, g):
    """Apply symmetry g (g & 3 quarter turns, then a flip if g & 4) to inputs, targets and masks."""
    for _ in range(g & 3):
        x = torch.rot90(x, 1, (2, 3))
        x = torch.cat([x[:, ROT], x[:, 4:]], 1)
        y4, m4 = torch.rot90(y4, 1, (2, 3))[:, ROT], torch.rot90(m4, 1, (2, 3))[:, ROT]
    if g & 4:
        x = torch.flip(x, (3,))
        x = torch.cat([x[:, FLIP], x[:, 4:]], 1)
        y4, m4 = torch.flip(y4, (3,))[:, FLIP], torch.flip(m4, (3,))[:, FLIP]
    H, W = x.shape[2:]
    par = ((torch.arange(H, device=x.device)[:, None] + torch.arange(W, device=x.device)[None]) % 2).float()
    x = x.clone()
    x[:, 8] = par
    return x, y4, m4


def loss_fn(logits, y4, m4):
    y, m = y4[:, :2], m4[:, :2]
    l = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (l * m).sum() / m.sum()


@torch.no_grad()
def evaluate(net, sets, device, dfs_grids=60):
    net.eval()
    out = {}
    for n, (x, y4, m4, puzzles) in sets.items():
        logits = torch.cat([net(x[i:i + 512]) for i in range(0, len(x), 512)])
        loss = loss_fn(logits, y4, m4).item()
        m = m4[:, :2] > 0
        acc = ((logits > 0) == (y4[:, :2] > 0.5))[m].float().mean().item()
        prob = torch.sigmoid(logits).cpu().numpy()
        nodes, zero_bt = [], 0
        for p, pr in zip(puzzles[:dfs_grids], prob[:dfs_grids]):
            r = solve(p, "network", True, move_scores(pr, n, n), node_limit=2_000_000)
            nodes.append(r.nodes)
            zero_bt += r.backtracks == 0
        out[n] = {"loss": loss, "edge_acc": acc, "dfs_nodes_median": float(np.median(nodes)),
                  "no_backtrack": zero_bt / len(nodes)}
    net.train()
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--ch", type=int, default=64)
    ap.add_argument("--blocks", type=int, default=12)
    ap.add_argument("--out", default="models/pathnet")
    ap.add_argument("--eval-every", type=int, default=1000)
    a = ap.parse_args()
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    data = ROOT / a.data
    train = {n: tensors(load(data / f"train_{n}.jsonl"), dev) for n in (5, 6, 7)}
    val = {}
    for n in range(5, 11):
        ps = load(data / f"val_{n}.jsonl")
        val[n] = (*tensors(ps, dev), ps)
    sizes = list(train)
    weights = np.array([len(train[n][0]) for n in sizes], float)
    weights /= weights.sum()
    net = PathNet(a.ch, a.blocks).to(dev)
    params = sum(p.numel() for p in net.parameters())
    print(f"PathNet: {params:,} parameters, device {dev}, train grids {[len(train[n][0]) for n in sizes]}")
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.steps, pct_start=0.1)
    rng = np.random.default_rng(0)
    out = ROOT / a.out
    out.parent.mkdir(parents=True, exist_ok=True)
    best, log, t0 = 1e9, [], time.time()
    for step in range(1, a.steps + 1):
        n = sizes[rng.choice(len(sizes), p=weights)]
        x, y4, m4 = train[n]
        idx = torch.randint(0, len(x), (a.batch,), device=dev)
        xb, yb, mb = augment(x[idx], y4[idx], m4[idx], int(rng.integers(8)))
        loss = loss_fn(net(xb), yb, mb)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        sched.step()
        if step % a.eval_every == 0 or step == a.steps:
            ev = evaluate(net, val, dev)
            sel = float(np.mean([ev[n]["loss"] for n in (5, 6, 7)]))
            log.append({"step": step, "train_loss": loss.item(), "val": ev, "minutes": (time.time() - t0) / 60})
            line = " ".join(f"{n}:{ev[n]['loss']:.3f}/{ev[n]['edge_acc']:.3f}/{ev[n]['dfs_nodes_median']:.0f}"
                            for n in ev)
            print(f"step {step} train {loss.item():.4f} sel {sel:.4f} | size:loss/acc/nodes {line} "
                  f"| {(time.time() - t0) / 60:.1f} min", flush=True)
            if sel < best:
                best = sel
                torch.save({"state": net.state_dict(), "ch": a.ch, "blocks": a.blocks, "step": step, "dilations": [1]}, f"{out}.pt")
    Path(f"{out}_log.json").write_text(json.dumps({"params": params, "args": vars(a), "log": log}, indent=1))
    # Export the selected checkpoint to ONNX for CPU inference.
    ck = torch.load(f"{out}.pt", weights_only=True)
    net = PathNet(ck["ch"], ck["blocks"])
    net.load_state_dict(ck["state"])
    net.eval()
    torch.onnx.export(net, torch.zeros(1, 9, 7, 7), f"{out}.onnx", input_names=["x"], output_names=["logits"],
                      dynamic_axes={"x": {0: "b", 2: "h", 3: "w"}, "logits": {0: "b", 2: "h", 3: "w"}},
                      opset_version=17, dynamo=False)
    print("selected step", ck["step"], "->", f"{out}.onnx")


if __name__ == "__main__":
    main()
