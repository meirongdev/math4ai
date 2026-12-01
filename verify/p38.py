"""Problem 38: batch of 4 inputs times a 3x2 weight matrix (chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md)."""
import numpy as np

X = np.array([[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 1, 1]], dtype=float)
W = np.array([[1, 0], [0, 1], [1, 1]], dtype=float)
Z = X @ W

# Step 1: shapes and counts
assert Z.shape == (4, 2)
assert 4 * 3 * 2 == 24 and 4 * 2 * (3 - 1) == 16 and 24 + 16 == 40 and 4 * (3 * 2) == 24

# Step 2-6: each row is a combination of the rows of W
assert np.array_equal(1 * W[0] + 0 * W[1] + 2 * W[2], [3, 2])
assert np.array_equal(0 * W[0] + 1 * W[1] + 1 * W[2], [1, 2])
assert np.array_equal(2 * W[0] + 1 * W[1] + 0 * W[2], [2, 1])
assert np.array_equal(W.sum(axis=0), [2, 2])
assert np.array_equal(Z, [[3, 2], [1, 2], [2, 1], [2, 2]])
assert np.array_equal(np.stack([X[:, 0] + X[:, 2], X[:, 1] + X[:, 2]], axis=1), Z)  # [X_i1 + X_i3, X_i2 + X_i3]

# Step 7: column view, outer products, checksums
assert np.array_equal(X @ [1, 0, 1], [3, 1, 2, 2]) and np.array_equal(X @ [0, 1, 1], [2, 2, 1, 2])
assert np.array_equal(sum(np.outer(X[:, k], W[k]) for k in range(3)), Z)
assert np.array_equal(X.sum(axis=0), [4, 3, 4]) and np.array_equal(X.sum(axis=0) @ W, [8, 7])
assert np.array_equal(Z.sum(axis=0), [8, 7])
assert np.array_equal(W.sum(axis=1), [1, 1, 2]) and np.array_equal(X @ W.sum(axis=1), [5, 3, 3, 4])
assert np.array_equal(Z.sum(axis=1), [5, 3, 3, 4])

# Step 8: PyTorch layout and linear relation between samples
assert np.array_equal(W.T @ X.T, Z.T)
assert not np.isclose(np.linalg.det(X[:3]), 0)
c = np.array([0.2, 0.6, 0.4])
assert np.allclose(c @ X[:3], X[3]) and np.allclose(c @ Z[:3], Z[3])

# AI section 1: arithmetic intensity at d_in = d_out = 4096 against the A100 ridge point
d, ridge = 4096, 312 / 2.0
assert ridge == 156
ai = lambda n: n * d * d / (n * d + d * d + n * d)
for n, val, pct in [(1, 1.00, 0.6), (4, 3.99, 2.6), (64, 62.06, 40), (256, 227.56, 146), (1024, 682.67, 438)]:
    assert np.isclose(ai(n), val, atol=0.005)
    assert np.isclose(100 * ai(n) / ridge, pct, atol=0.5)
# LLaMA-7B rough per-token numbers
macs = 32 * (4 * 4096**2 + 3 * 4096 * 11008) + 32000 * 4096
assert np.isclose(macs, 6.6e9, rtol=0.01)
assert np.isclose(2 * macs / 1e9, 13.2, rtol=0.01)                  # FP16 weights, GB
assert np.isclose(2 * macs / 2.0e12 * 1e3, 6.6, atol=0.05)          # ms to read at 2.0 TB/s
assert np.isclose(2 * macs / 312e12 * 1e3, 0.04, atol=0.005)        # ms of compute at peak

# AI section 2: batch backward pass
T = np.array([[2, 2], [1, 1], [2, 2], [1, 2]], dtype=float)
GZ = Z - T
assert np.array_equal(GZ, [[1, 0], [0, 1], [0, -1], [1, 0]])
GW = X.T @ GZ
assert np.array_equal(GW, [[2, -2], [1, 0], [3, 1]])
assert np.array_equal(GW, sum(np.outer(X[i], GZ[i]) for i in range(4)))
assert np.array_equal(GZ.sum(axis=0), [2, 0])
assert np.array_equal(GZ @ W.T, [[1, 0, 1], [0, 1, 1], [0, -1, -1], [1, 0, 1]])

# AI section 3: gradient accumulation over two micro-batches
acc = X[:2].T @ GZ[:2] + X[2:].T @ GZ[2:]
assert np.array_equal(acc, GW)                                      # summed loss: equal
mean_full = GW / 4
mean_micro = X[:2].T @ GZ[:2] / 2 + X[2:].T @ GZ[2:] / 2           # mean loss per micro-batch
assert np.allclose(mean_micro, 2 * mean_full) and np.allclose(mean_micro / 2, mean_full)

print("p38 ok")
