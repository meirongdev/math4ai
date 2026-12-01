"""Problem 4: scaling a vector by a weight (chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)."""
import numpy as np

x = np.array([4.0, -2.0, 6.0])

# Steps 1-2
y1, y2 = 0.5 * x, -2 * x
assert y1.tolist() == [2, -1, 3] and y2.tolist() == [-8, 4, -12]

# Step 4: ||w x|| = |w| ||x||
n = np.linalg.norm(x)
assert np.isclose(n, np.sqrt(56)) and np.isclose(n, 7.483, atol=5e-4)
assert np.isclose(np.linalg.norm(y1), np.sqrt(14)) and np.isclose(np.sqrt(14), 3.742, atol=5e-4)
assert np.isclose(np.linalg.norm(y2), np.sqrt(224)) and np.isclose(np.sqrt(224), 14.967, atol=5e-4)
assert np.isclose(np.linalg.norm(y1), 0.5 * n) and np.isclose(np.linalg.norm(y2), 2 * n)

# Step 5: special weights; 0.5 then -2 equals -1
assert (0 * x == 0).all() and (-1 * x).tolist() == [-4, 2, -6]
assert np.allclose(-2 * (0.5 * x), -x)

# AI 拓展 §2: Hadamard product; multiplicative vs additive attention mask
assert (np.array([0.5, 2, 0]) * x).tolist() == [2, -4, 0]


def softmax(s):
    e = np.exp(s - s.max())
    return e / e.sum()


s = np.array([2.0, 1.0, 3.0])
assert np.allclose(softmax(s * np.array([1, 1, 0])), [0.665, 0.245, 0.090], atol=5e-4)
assert np.allclose(softmax(s + np.array([0, 0, -np.inf])), [0.731, 0.269, 0], atol=5e-4)

# AI 拓展 §3: ReLU is positively homogeneous, not for negative scales
relu = lambda t: np.maximum(0, t)
assert relu(x).tolist() == [4, 0, 6]
assert relu(0.5 * x).tolist() == [2, 0, 3] and np.allclose(relu(0.5 * x), 0.5 * relu(x))
assert relu(-2 * x).tolist() == [0, 4, 0] and (-2 * relu(x)).tolist() == [-8, 0, -12]

# ReLU layer rescaling symmetry: scale layer 1 by c > 0, divide layer 2 by c
rng = np.random.default_rng(0)
W1, b1, W2 = rng.normal(size=(4, 3)), rng.normal(size=4), rng.normal(size=(2, 4))
c = 3.0
assert np.allclose(W2 @ relu(W1 @ x + b1), (W2 / c) @ relu((c * W1) @ x + c * b1))

# AI 拓展 §4: list repetition
assert [4, -2, 6] * 2 == [4, -2, 6, 4, -2, 6]

print("p04 ok")
