"""CPU inference for network no. 1 with ONNX Runtime (no PyTorch, no GPU needed)."""
from __future__ import annotations

from functools import lru_cache

import numpy as np

from .core import move_scores
from .features import encode
from .puzzle import ROOT

MODEL = ROOT / "models" / "pathnet.onnx"


@lru_cache(maxsize=4)
def session(path: str = str(MODEL), threads: int = 1):
    import onnxruntime as ort
    o = ort.SessionOptions()
    o.intra_op_num_threads = threads
    o.inter_op_num_threads = 1
    return ort.InferenceSession(path, o, providers=["CPUExecutionProvider"])


def edge_prob(p, path: str = str(MODEL)) -> np.ndarray:
    """(2, rows, cols): probability that the path goes right / down from each cell. One forward pass."""
    x = encode(p)[None]
    logits = session(path).run(None, {"x": x})[0][0]
    return 1 / (1 + np.exp(-logits))


def edge_scores(p, path: str = str(MODEL)) -> np.ndarray:
    """score[cell, direction] for the network move order (right, down, left, up)."""
    return move_scores(edge_prob(p, path), p.rows, p.cols)
