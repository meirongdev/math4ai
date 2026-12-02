"""Problem 54: no-bias center constraint, convex-hull condition, centering, and BN vs LN."""
import numpy as np

w = np.array([1.0, -1.0])
b = 1.0

# Step 1-3: boundaries z = x1 - x2 = 0 and z = x1 - x2 + 1 = 0
for x_on_b0 in ([0.0, 0.0], [1.0, 1.0], [-1.0, -1.0]):
    assert np.isclose(w @ np.array(x_on_b0), 0.0)
for x_on_b1 in ([0.0, 1.0], [-1.0, 0.0], [-0.5, 0.5]):
    assert np.isclose(w @ np.array(x_on_b1) + b, 0.0)
x0 = -b * w / (w @ w)
assert np.allclose(x0, [-0.5, 0.5]) and np.isclose(np.linalg.norm(x0), 1.0 / np.sqrt(2.0))

# Step 4a: asymmetric around the origin, yet separable without bias
C_pos_A = np.array([[1.0, 0.0], [10.0, 1.0]])
C_neg_A = np.array([[0.0, 1.0], [1.0, 10.0]])
assert np.allclose(C_pos_A @ w, [1.0, 9.0]) and np.allclose(C_neg_A @ w, [-1.0, -9.0])

# Step 4b: separable with b = 1, impossible for ANY w without bias (0 in conv(C+ U -C-))
C_pos_B = np.array([[1.0, 1.5], [-1.0, -0.5]])
C_neg_B = np.array([[0.0, 2.0], [-2.0, 0.0]])
assert np.allclose(C_pos_B @ w + b, [0.5, 0.5])
assert np.allclose(C_neg_B @ w + b, [-1.0, -1.0])
assert np.allclose(C_pos_B[0] + C_pos_B[1], 0.5 * C_neg_B[0])
assert np.allclose(0.4 * C_pos_B[0] + 0.4 * C_pos_B[1] - 0.2 * C_neg_B[0], 0.0)

thetas = np.linspace(0, 2 * np.pi, 36000, endpoint=False)
W_scan = np.column_stack([np.cos(thetas), np.sin(thetas)])
assert not np.any(np.all(C_pos_B @ W_scan.T > 0, axis=0) & np.all(C_neg_B @ W_scan.T < 0, axis=0))

# AI §1: data centering fails when centroid mu falls inside conv(C_neg)
C_pos_C = C_pos_B
C_neg_C = np.array([[0.0, 2.0], [-2.0, 0.0], [-1.0, 4.0], [-3.0, 2.0]])
assert np.allclose(C_pos_C @ w + b, [0.5, 0.5])
assert np.allclose(C_neg_C @ w + b, [-1.0, -1.0, -4.0, -4.0])
mu = np.vstack([C_pos_C, C_neg_C]).mean(axis=0)
assert np.allclose(mu, [-1.0, 1.5])
assert np.allclose((5 / 12) * C_neg_C[0] + (5 / 12) * C_neg_C[1] + (2 / 12) * C_neg_C[2], mu)
assert not np.any(np.all((C_pos_C - mu) @ W_scan.T > 0, axis=0) & np.all((C_neg_C - mu) @ W_scan.T < 0, axis=0))

# AI §2: BatchNorm cancels per-channel bias; LayerNorm only cancels uniform mean(b)
U = np.array([[1.0, 2.0], [3.0, 0.0], [5.0, 4.0]])
b_vec = np.array([0.5, -1.5])
bn_no_b = U - U.mean(axis=0, keepdims=True)
bn_with_b = (U + b_vec) - (U + b_vec).mean(axis=0, keepdims=True)
assert np.allclose(bn_with_b, bn_no_b)

ln_no_b = U - U.mean(axis=1, keepdims=True)
ln_with_b = (U + b_vec) - (U + b_vec).mean(axis=1, keepdims=True)
assert not np.allclose(ln_with_b, ln_no_b)
assert np.allclose(ln_with_b - ln_no_b, b_vec - b_vec.mean())
assert np.allclose(b_vec - b_vec.mean(), [1.0, -1.0])

# AI §3: multi-class no-bias partitions R^2 into cones from origin
W3 = np.array([[1.0, 0.0], [0.0, 1.0], [-1.0, -1.0]])
for pt in ([2.0, 1.0], [-1.0, 3.0], [-2.0, -2.0]):
    pt = np.array(pt)
    assert np.argmax(W3 @ pt) == np.argmax(W3 @ (5.0 * pt))

print("p54 ok")
