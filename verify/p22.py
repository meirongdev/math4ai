"""Problem 22: batch dot product z = Xw — row/column views, checksums, BN, batch gradient."""
import math
import numpy as np

w = np.array([0.5, -0.3, 0.8])
X = np.array([[2.0, 1.0, 3.0],
              [1.0, -1.0, 2.0],
              [0.0, 4.0, -1.0],
              [3.0, 2.0, 1.0]])

# Steps 1-5: four dot products = one matrix-vector product
z = X @ w
assert np.allclose([x @ w for x in X], z) and np.allclose(z, [3.1, 2.4, -2.0, 1.7])
terms = X * w
assert np.allclose(terms, [[1.0, -0.3, 2.4], [0.5, 0.3, 1.6], [0, -1.2, -0.8], [1.5, -0.6, 0.8]])
assert np.allclose(terms.sum(axis=0), [3.0, -1.8, 4.0]) and np.isclose(terms.sum(), 5.2)

# Step 6: column view
assert np.allclose(0.5 * X[:, 0] - 0.3 * X[:, 1] + 0.8 * X[:, 2], z)

# Step 7: column-sum check and batch mean
assert np.allclose(X.sum(axis=0), [6, 6, 5]) and np.isclose(X.sum(axis=0) @ w, z.sum())
xbar = X.mean(axis=0)
assert np.allclose(xbar, [1.5, 1.5, 1.25]) and np.isclose(xbar @ w, 1.3) and np.isclose(z.mean(), 1.3)

# Step 8: norms, projections, cosines, angles
nw = np.linalg.norm(w)
assert np.isclose(nw ** 2, 0.98) and np.isclose(nw, 0.990, atol=5e-4)
norms = np.linalg.norm(X, axis=1)
assert np.allclose(norms ** 2, [14, 6, 17, 14])
assert np.allclose(norms, [3.742, 2.449, 4.123, 3.742], atol=5e-4)
assert np.allclose(z / nw, [3.131, 2.424, -2.020, 1.717], atol=5e-4)
cos = z / (norms * nw)
assert np.allclose(cos, [0.837, 0.990, -0.490, 0.459], atol=5e-4)
assert np.allclose(np.degrees(np.arccos(cos)), [33.18, 8.21, 119.34, 62.68], atol=5e-3)
assert np.isclose(math.sqrt(14 * 0.98), 3.704, atol=5e-4)
assert list(np.argsort(-z)) == [0, 1, 3, 2] and list(np.argsort(-cos)) == [1, 0, 3, 2]

# Step 9: bias and activations
b = 0.5
assert np.allclose(z + b, [3.6, 2.9, -1.5, 2.2]) and np.allclose(np.maximum(z + b, 0), [3.6, 2.9, 0, 2.2])
sig = 1 / (1 + np.exp(-(z + b)))
assert np.allclose(sig, [0.9734, 0.9478, 0.1824, 0.9002], atol=5e-5)
assert np.isclose(math.exp(1.5), 4.4817, atol=5e-5)

# AI §1: LLaMA-7B decode estimate (6.74e9 params minus the 32000 x 4096 input embedding)
p = 6.74e9 - 32000 * 4096
assert np.isclose(p, 6.6e9, rtol=0.01) and np.isclose(2 * p / 1e9, 13, rtol=0.03)
assert np.isclose(2 * p / 2.0e12 * 1e3, 6.6, atol=0.05)         # ms to read the weights once at ~2.0 TB/s
assert np.isclose(2 * p / 312e12 * 1e3, 0.04, atol=0.005)         # ms of compute at peak

# AI §2: BatchNorm statistics depend on the rest of the batch
for idx, mean, sd, val in [([0, 1, 2, 3], 1.3, 1.969, 0.914), ([0, 1, 3], 2.4, 0.5715, 1.225),
                           ([0, 1], 2.75, 0.35, 1.0)]:
    zz = z[idx]
    assert np.isclose(zz.mean(), mean) and np.isclose(zz.std(), sd, atol=5e-4)
    assert np.isclose((z[0] - zz.mean()) / zz.std(), val, atol=5e-4)
dev = z - z.mean()
assert np.allclose(dev, [1.8, 1.1, -3.3, 0.4]) and np.isclose(dev @ dev, 15.5) and np.isclose(15.5 / 4, 3.875)

# AI §3: batch gradient (1/N) X^T e and per-sample contributions e_i x_i
t = np.array([3.0, 2.0, -2.0, 2.0])
e = z - t
assert np.allclose(e, [0.1, 0.4, 0, -0.3])
grad = X.T @ e / len(X)
assert np.allclose(X.T @ e, [-0.3, -0.9, 0.8]) and np.allclose(grad, [-0.075, -0.225, 0.2])
contrib = np.linalg.norm(e[:, None] * X, axis=1)
assert np.allclose(contrib, [0.374, 0.98, 0, 1.122], atol=5e-3)
assert np.allclose(e[3] * X[3], [-0.9, -0.6, -0.3]) and contrib.argmax() == 3   # x4, not x2

# AI §5: square-matrix transpose bug and float summation order
assert np.allclose(X[:3] @ w, [3.1, 2.4, -2.0]) and np.allclose(X[:3].T @ w, [0.7, 4.0, 0.1])
assert z.sum() != X.sum(axis=0) @ w and np.isclose(z.sum(), X.sum(axis=0) @ w)
assert (0.1 + 0.2) + 0.3 == 0.6000000000000001 and 0.1 + (0.2 + 0.3) == 0.6

print("p22 ok")
