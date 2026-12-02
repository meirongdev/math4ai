"""Problem 58: batch of 3 inputs through a biased linear layer — outer-product bias, affine combination, and broadcast."""
import numpy as np

W = np.array([[0.5,  0.3],
              [0.2, -0.5]])
b = np.array([0.1, -0.1])
x1 = np.array([1.0,  0.0])
x2 = np.array([0.0,  2.0])
x3 = np.array([3.0, -1.0])

# Step 1-3: individual column-vector computations
z1 = W @ x1 + b
z2 = W @ x2 + b
z3 = W @ x3 + b
assert np.allclose(W @ x1, [0.5, 0.2]) and np.allclose(z1, [0.6, 0.1])
assert np.allclose(W @ x2, [0.6, -1.0]) and np.allclose(z2, [0.7, -1.1])
assert np.allclose(W @ x3, [1.2, 1.1]) and np.allclose(z3, [1.3, 1.0])

# Step 5: stacked matrix form Z = X W^T + 1_3 b^T
X = np.vstack([x1, x2, x3])
assert X.shape == (3, 2)
ones3 = np.ones((3, 1))
Z_exact = X @ W.T + ones3 @ b[None, :]
Z_bcast = X @ W.T + b
assert Z_exact.shape == (3, 2)
assert np.allclose(Z_exact, Z_bcast)
assert np.allclose(Z_exact, [[0.6, 0.1], [0.7, -1.1], [1.3, 1.0]])

# Step 6: batch checksum across samples 1_3^T Z = (1_3^T X) W^T + 3 b^T
row_sum_X = X.sum(axis=0)
assert np.allclose(row_sum_X, [4.0, 1.0])
assert np.allclose(row_sum_X @ W.T, [2.3, 0.3])
assert np.allclose(row_sum_X @ W.T + 3 * b, [2.6, 0.0])
assert np.allclose(Z_exact.sum(axis=0), [2.6, 0.0])

# Step 7: affine vs linear combination across the batch
assert np.allclose(x3, 3.0 * x1 - 0.5 * x2)
naive_lin = 3.0 * z1 - 0.5 * z2
assert np.allclose(naive_lin, [1.45, 0.85])
assert not np.allclose(naive_lin, z3)
assert np.allclose(naive_lin - 1.5 * b, z3)

# True affine combination (weights sum to 1) needs no bias correction
x_aff = 0.5 * x1 + 0.5 * x2
assert np.allclose(W @ x_aff + b, 0.5 * z1 + 0.5 * z2)
assert np.allclose(0.5 * z1 + 0.5 * z2, [0.65, -0.5])

# AI §1: 3D sequence tensor (B=2, T=3, d_in=2) -> (2, 3, 2)
X_seq = np.stack([X, -X], axis=0)
Z_seq = X_seq @ W.T + b
assert X_seq.shape == (2, 3, 2) and Z_seq.shape == (2, 3, 2)
assert np.allclose(Z_seq[0], Z_exact)
assert np.allclose(Z_seq.reshape(-1, 2), X_seq.reshape(-1, 2) @ W.T + b)

# AI §2: n_in + 1 = 3 affinely independent inputs uniquely recover (W, b)
X_aug = np.column_stack([X, np.ones(3)])
assert np.isclose(np.linalg.det(X_aug), -3.0)
Wb_rec = np.linalg.solve(X_aug, Z_exact)
assert np.allclose(Wb_rec[:2].T, W) and np.allclose(Wb_rec[2], b)
# Collinear 3rd sample (0.5*x1 + 0.5*x2) makes X_aug singular
X_collinear = np.vstack([x1, x2, 0.5 * x1 + 0.5 * x2])
assert np.isclose(np.linalg.det(np.column_stack([X_collinear, np.ones(3)])), 0.0)

# Pitfall: column-shaped bias (2, 1) fails on (3, 2) and silently corrupts (2, 2)
b_col = b.reshape(2, 1)
try:
    _ = (X @ W.T) + b_col
    raise AssertionError("Expected ValueError for (3,2) + (2,1)")
except ValueError:
    pass

Z2_right = X[:2] @ W.T + b
Z2_bug = X[:2] @ W.T + b_col
assert np.allclose(Z2_right, [[0.6, 0.1], [0.7, -1.1]])
assert np.allclose(Z2_bug, [[0.6, 0.3], [0.5, -1.1]])
assert not np.allclose(Z2_right, Z2_bug)

print("p58 ok")
