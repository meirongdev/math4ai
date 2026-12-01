"""Problem 35: transpose a 2x3 weight matrix (chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md)."""
import numpy as np

W = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
WT = W.T

# Step 1-6
assert WT[2, 0] == W[0, 2] == 3 and WT[0, 1] == W[1, 0] == 4
assert np.array_equal(WT[:, 0], [1, 2, 3]) and np.array_equal(WT[:, 1], [4, 5, 6])
assert np.array_equal(WT, [[1, 4], [2, 5], [3, 6]]) and WT.shape == (3, 2)
assert np.array_equal(WT.T, W)

# Concept section 2: dL/dx1 = W11 * d1 + W21 * d2 = 1 * d1 + 4 * d2
d = np.array([0.7, -0.2])
assert np.isclose((WT @ d)[0], 1 * d[0] + 4 * d[1])

# Step 7: forward and backward pass
x = np.array([1.0, 0.0, -1.0])
assert np.array_equal(W @ x, [-2, -2])
dz = np.array([0.5, -1.0])
assert np.allclose(WT @ dz, [0.5 - 4.0, 1.0 - 5.0, 1.5 - 6.0]) and np.allclose(WT @ dz, [-3.5, -4.0, -4.5])
assert np.allclose(np.outer(dz, x), [[0.5, 0, -0.5], [-1.0, 0, 1.0]])

# AI section 1: batch convention G_X = G_Z W, G_W = G_Z^T X
X = np.array([[1.0, 0.0, -1.0], [2.0, 1.0, 0.0]])
GZ = np.array([[0.5, -1.0], [1.0, 2.0]])
assert np.allclose(GZ @ W, (WT @ GZ.T).T) and np.allclose(GZ.T @ X, sum(np.outer(g, xx) for g, xx in zip(GZ, X)))

# AI section 2: zero-copy transpose and strides
assert np.shares_memory(W, WT) and W.strides == (24, 8) and WT.strides == (8, 24)
assert np.array_equal(W.reshape(3, 2), [[1, 2], [3, 4], [5, 6]]) and not np.array_equal(W.reshape(3, 2), WT)
assert not WT.flags["C_CONTIGUOUS"]

# AI section 4: R R^T and R^T R are symmetric
R = np.array([[5, 1, 0], [4, 0, 1]])
assert np.array_equal(R @ R.T, [[26, 20], [20, 17]])
assert np.array_equal(R.T @ R, [[41, 5, 4], [5, 1, 0], [4, 0, 1]])

print("p35 ok")
