"""Problem 60: manual verification of a linear layer — triple cross-check, basis probes, and bug fingerprints."""
import numpy as np

W = np.array([[0.3,  0.5],
              [0.7, -0.2]])
b = np.array([0.1, -0.3])
x = np.array([1.0, -2.0])

# Step 1-6: forward computation
assert np.isclose(0.3 * 1.0 + 0.5 * (-2.0), -0.7)
assert np.isclose(0.7 * 1.0 + (-0.2) * (-2.0), 1.1)
u = W @ x
assert np.allclose(u, [-0.7, 1.1])
z = u + b
assert np.allclose(z, [-0.6, 0.8])

# Cross-check 1: column view
assert np.allclose(1.0 * W[:, 0] + (-2.0) * W[:, 1], u)

# Cross-check 2: column-sum checksums on BOTH intermediate u and final z
col_sum = W.sum(axis=0)
assert np.allclose(col_sum, [1.0, 0.3])
assert np.isclose(col_sum @ x, 0.4) and np.isclose(u.sum(), 0.4)
assert np.isclose(col_sum @ x + b.sum(), 0.2) and np.isclose(z.sum(), 0.2)

# Cross-check 3: inverse check W^-1 (z - b) == x
det_W = np.linalg.det(W)
assert np.isclose(det_W, -0.41)
W_inv_manual = (-1.0 / 0.41) * np.array([[-0.2, -0.5], [-0.7, 0.3]])
assert np.allclose(W_inv_manual, np.linalg.inv(W))
assert np.allclose(W_inv_manual @ (z - b), x)

# AI §1: silent-bug diagnostic fingerprints on x = [1, -2]
assert np.allclose(W.T @ x + b, [-1.0, 0.6])          # transpose bug
assert np.allclose(W @ x, [-0.7, 1.1])                # missing bias
assert np.allclose(W @ x[::-1] + b, [0.0, -1.9])      # swapped input features
assert np.allclose((W * x + b[:, None]).sum(axis=1), [-0.5, 0.5])  # bias added per-input

# Reshape vs transpose bug on a 2x3 flat weight buffer
buf = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
assert np.allclose(buf.reshape(2, 3), [[1, 2, 3], [4, 5, 6]])
assert np.allclose(buf.reshape(3, 2).T, [[1, 3, 5], [2, 4, 6]])
assert not np.allclose(buf.reshape(2, 3), buf.reshape(3, 2).T)

# AI §2: zero-arithmetic basis probes for arbitrary d x d layers
f_ok = lambda v: W @ v + b
f_tr = lambda v: W.T @ v + b
e0, e1 = np.array([0.0, 0.0]), np.array([1.0, 0.0])
assert np.allclose(f_ok(e0), [0.1, -0.3])
assert np.allclose(f_ok(e1) - f_ok(e0), [0.3, 0.7])   # column 1 of W
assert np.allclose(f_tr(e1) - f_tr(e0), [0.3, 0.5])   # row 1 of W -> catches transpose immediately

print("p60 ok")
