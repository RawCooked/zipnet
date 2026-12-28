"""Network input and target tensors (numpy only, shared by training and CPU inference).

Input channels (C_IN, rows, cols):
  0-3  wall or border on the right, down, left, up side of the cell
  4    the cell holds a number
  5    that number / K (0 when none)
  6    start (number 1)
  7    end (number K)
  8    parity (row + col) % 2
Target (2, rows, cols): the solution path uses the edge to the right / downwards. The mask marks the edges
that exist (not on the border, not a wall), which are the only ones the loss looks at.
"""
import numpy as np

C_IN = 9


def encode(p) -> np.ndarray:
    R, C = p.rows, p.cols
    x = np.zeros((C_IN, R, C), np.float32)
    K = max(p.dots)
    for i in range(R * C):
        r, c = divmod(i, C)
        x[0, r, c] = c == C - 1 or i in p.wall_right
        x[1, r, c] = r == R - 1 or i in p.wall_down
        x[2, r, c] = c == 0 or (i - 1) in p.wall_right
        x[3, r, c] = r == 0 or (i - C) in p.wall_down
        v = p.dots[i]
        if v:
            x[4, r, c] = 1
            x[5, r, c] = v / K
            x[6, r, c] = v == 1
            x[7, r, c] = v == K
        x[8, r, c] = (r + c) % 2
    return x


def edge_mask(p) -> np.ndarray:
    x = encode(p)
    return np.stack([1 - x[0], 1 - x[1]]).astype(np.float32)


def target(p) -> np.ndarray:
    R, C = p.rows, p.cols
    y = np.zeros((2, R, C), np.float32)
    for a, b in zip(p.solution, p.solution[1:]):
        a, b = min(a, b), max(a, b)
        r, c = divmod(a, C)
        y[0 if b == a + 1 else 1, r, c] = 1
    return y
