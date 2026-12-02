"""Problem 53: 4D to 2D dimension reduction, nullspace plane, and pseudoinverse."""
import numpy as np

x = np.array([1.0, 0.0, -1.0, 2.0])
W = np.array([[0.5, 0.3, -0.2, 0.1],
              [0.1, -0.4, 0.6, 0.2]])
b = np.array([0.1, -0.1])

assert x.shape == (4,) and W.shape == (2, 4) and b.shape == (2,)

# Step 1: parameter count
n_weights = W.size
n_biases = b.size
assert n_weights == 8 and n_biases == 2 and n_weights + n_biases == 10

# Step 2-4: z = W x + b and checksum
u = W @ x
assert np.allclose(u, [0.9, -0.1])
assert np.isclose(0.5 * 1 + 0.3 * 0 + (-0.2) * (-1) + 0.1 * 2 + 0.1, 1.0)
assert np.isclose(0.1 * 1 + (-0.4) * 0 + 0.6 * (-1) + 0.2 * 2 - 0.1, -0.2)
z = u + b
assert np.allclose(z, [1.0, -0.2])

col_sum = W.sum(axis=0)
assert np.allclose(col_sum, [0.6, -0.1, 0.4, 0.3])
assert np.isclose(col_sum @ x + b.sum(), 0.8) and np.isclose(z.sum(), 0.8)

# Step 5: 2D nullspace -> infinitely many 4D preimages map to the same z
assert np.linalg.matrix_rank(W) == 2
n1 = np.array([0.0, 1.0, 1.0, -1.0])
n2 = np.array([1.0, -0.9, 0.0, -2.3])
assert np.linalg.matrix_rank(np.vstack([n1, n2])) == 2
assert np.allclose(W @ n1, 0.0) and np.allclose(W @ n2, 0.0)

x_alt1 = x + n1                               # [1, 1, 0, 1]
x_alt2 = x + n2                               # [2, -0.9, -1, -0.3]
assert np.allclose(x_alt1, [1.0, 1.0, 0.0, 1.0])
assert np.allclose(x_alt2, [2.0, -0.9, -1.0, -0.3])
assert np.allclose(W @ x_alt1 + b, z) and np.allclose(W @ x_alt2 + b, z)

# Step 6: row-space / nullspace orthogonal decomposition via right pseudoinverse
WWT = W @ W.T
assert np.allclose(WWT, [[0.39, -0.17], [-0.17, 0.57]])
assert np.isclose(np.linalg.det(WWT), 0.1934)
alpha = np.linalg.solve(WWT, z - b)
assert np.allclose(alpha, [2.5646, 0.5895], atol=5e-5)
W_pinv = W.T @ np.linalg.inv(WWT)
assert np.allclose(W_pinv, np.linalg.pinv(W))
assert np.allclose(W @ W_pinv, np.eye(2))

x_par = W_pinv @ (z - b)
x_perp = x - x_par
assert np.allclose(x_par, [1.3413, 0.5336, -0.1593, 0.3744], atol=5e-5)
assert np.allclose(x_perp, [-0.3413, -0.5336, -0.8407, 1.6256], atol=5e-5)
assert np.isclose(np.dot(x_par, x_perp), 0.0)
assert np.allclose(W @ x_par + b, z) and np.allclose(W @ x_perp, 0.0)
assert np.isclose(np.sum(x**2), 6.0)
assert np.isclose(np.sum(x_par**2), 2.2492, atol=5e-5)
assert np.isclose(np.sum(x_perp**2), 3.7508, atol=5e-5)
assert np.isclose(np.sum(x_par**2) / np.sum(x**2) * 100, 37.49, atol=1e-2)
assert np.isclose(np.sum(x_perp**2) / np.sum(x**2) * 100, 62.51, atol=1e-2)

# Conditional recovery: inputs lying in row(W) are recovered losslessly by W_pinv
z_par = W @ x_par + b
assert np.allclose(W_pinv @ (z_par - b), x_par)

# AI §1: naive W.T @ (z - b) does not reconstruct a valid preimage
x_naive = W.T @ (z - b)
assert np.allclose(x_naive, [0.44, 0.31, -0.24, 0.07])
assert np.allclose(W @ x_naive + b, [0.468, -0.31])
assert not np.allclose(W @ x_naive + b, z)

print("p53 ok")
