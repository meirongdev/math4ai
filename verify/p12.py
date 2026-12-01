"""Problem 12: linear combination as neuron input (chapter-01-vector-foundations/12-linear-combination-neuron-input.md)."""
import math

import numpy as np

x = np.array([2.0, -1.0, 3.0])
w = np.array([0.5, 0.8, -0.3])
b = 0.4

# Step 2-4: the three weighted inputs
terms = w * x
assert np.allclose(terms, [1.0, -0.8, -0.9])

# Step 5-6: dot product, then the bias
assert np.isclose(w @ x, -0.7)
z = w @ x + b
assert np.isclose(z, -0.3)

# AI 拓展 §2: Sigmoid and ReLU at z = -0.3
assert np.isclose(1 / (1 + math.exp(-z)), 0.4256, atol=5e-5)
assert max(0.0, z) == 0.0

# AI 拓展 §2: two linear layers without activation collapse to one affine map
rng = np.random.default_rng(0)
W1, b1, W2, b2 = rng.standard_normal((4, 3)), rng.standard_normal(4), rng.standard_normal((2, 4)), rng.standard_normal(2)
assert np.allclose(W2 @ (W1 @ x + b1) + b2, (W2 @ W1) @ x + (W2 @ b1 + b2))

# AI 拓展 §3①: signed distance to the hyperplane w.x + b = 0
nw = np.linalg.norm(w)
assert np.isclose(w @ w, 0.98) and np.isclose(nw, 0.990, atol=5e-4)
assert np.isclose(z / nw, -0.303, atol=5e-4)
assert np.isclose(b / nw, 0.404, atol=5e-4)
# scaling w and b by 2 doubles z but keeps the distance
assert np.isclose((2 * w) @ x + 2 * b, 2 * z)
assert np.isclose(((2 * w) @ x + 2 * b) / np.linalg.norm(2 * w), z / nw)

# AI 拓展 §3②: a 2-neuron layer
W = np.array([[0.5, 0.8, -0.3], [1.0, 0.0, 1.0]])
bb = np.array([0.4, -1.0])
assert np.allclose(W @ x + bb, [-0.3, 4.0])

# transpose: w . x = w^T x for column vectors
assert np.isclose((w.reshape(3, 1).T @ x.reshape(3, 1)).item(), w @ x)

print("p12 ok")
