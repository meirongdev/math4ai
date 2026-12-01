"""Problem 36: identity matrix (chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md)."""
import numpy as np

I3 = np.eye(3)
x = np.array([3.0, -1.0, 7.0])

# Step 1-4: row dot products
assert I3[0] @ x == 3 and I3[1] @ x == -1 and I3[2] @ x == 7
assert np.array_equal(I3 @ x, x)
# Step 5: column view
assert np.array_equal(3 * I3[:, 0] + (-1) * I3[:, 1] + 7 * I3[:, 2], x)
# Step 6: row vector and rectangular A
assert np.array_equal(x @ I3, x)
A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)
assert np.array_equal(np.eye(2) @ A, A) and np.array_equal(A @ np.eye(3), A)

# Concept section 1: one 1 per row is not enough
P = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
copy1 = np.array([[1, 0, 0], [1, 0, 0], [1, 0, 0]])
assert np.array_equal(P @ x, [-1, 7, 3]) and np.array_equal(copy1 @ x, [3, 3, 3])
assert np.array_equal(np.ones((3, 3)) @ x, [9, 9, 9])

# Concept section 2: properties
assert np.array_equal(I3.T, I3) and np.array_equal(I3 @ I3, I3) and np.array_equal(np.linalg.inv(I3), I3)
assert np.isclose(np.linalg.det(I3), 1) and np.trace(I3) == 3
M = np.random.default_rng(0).normal(size=(3, 3))
for c in (1.0, 2.5, -3.0):                      # every scalar matrix commutes with M
    assert np.allclose((c * I3) @ M, M @ (c * I3))
assert not np.allclose((2.5 * I3) @ M, M)       # but only I is the multiplicative identity
D = np.diag([2.0, -1.0, 0.5])
assert np.allclose(D @ x, [6, 1, 3.5]) and np.allclose((2 * I3) @ x, 2 * x)

# Concept section 3: an explicit 4096 x 4096 identity
assert 4096**2 == 16_777_216

# np.eye(3, 4) is not an identity map
E = np.eye(3, 4)
assert np.array_equal(E @ np.array([1, 2, 3, 4]), [1, 2, 3])
assert np.array_equal(E.T @ np.array([1, 2, 3]), [1, 2, 3, 0])

# Ridge: lambda * I lifts every eigenvalue by lambda
X = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])   # collinear columns: X^T X singular
lam = 0.1
ev = np.linalg.eigvalsh(X.T @ X)
assert np.isclose(ev.min(), 0, atol=1e-9)
assert np.allclose(np.linalg.eigvalsh(X.T @ X + lam * np.eye(2)), ev + lam)
y = np.array([1.0, 2.0, 2.0])
w_ridge = np.linalg.solve(X.T @ X + lam * np.eye(2), X.T @ y)
w_min = np.linalg.pinv(X) @ y
assert not np.allclose(w_ridge, w_min)                 # ridge (lambda > 0) != min-norm solution
w_small = np.linalg.solve(X.T @ X + 1e-9 * np.eye(2), X.T @ y)
assert np.allclose(w_small, w_min, atol=1e-6)          # only the lambda -> 0+ limit matches

print("p36 ok")
