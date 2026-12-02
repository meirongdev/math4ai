"""Problem 56: 2D rotation matrix — exact results, norm/angle preservation, and geometric taxonomy."""
import numpy as np

theta = np.deg2rad(45.0)
c, s = np.cos(theta), np.sin(theta)
W = np.array([[c, -s], [s, c]])

# Step 1: matrix entries, orthogonality, determinant
assert np.allclose(W, np.array([[1.0, -1.0], [1.0, 1.0]]) / np.sqrt(2.0))
assert np.allclose(W, [[0.7071, -0.7071], [0.7071, 0.7071]], atol=5e-5)
assert np.allclose(W, [[0.707, -0.707], [0.707, 0.707]], atol=5e-4)
assert np.allclose(W.T @ W, np.eye(2))
assert np.isclose(np.linalg.det(W), 1.0)

# Step 2-4: rotate [2, 0], [0, 2], [1.5, 1] counterclockwise by 45 deg
v1 = np.array([2.0, 0.0])
v2 = np.array([0.0, 2.0])
v3 = np.array([1.5, 1.0])

w1, w2, w3 = W @ v1, W @ v2, W @ v3
assert np.allclose(w1, [1.4142, 1.4142], atol=5e-5) and np.allclose(w1, [1.414, 1.414], atol=5e-4)
assert np.allclose(w2, [-1.4142, 1.4142], atol=5e-5) and np.allclose(w2, [-1.414, 1.414], atol=5e-4)
assert np.allclose(w3, [0.3536, 1.7678], atol=5e-5) and np.allclose(w3, [0.354, 1.768], atol=5e-4)

# Angles via atan2 (safe in all quadrants, unlike naive arctan(y/x))
angles_before = [np.rad2deg(np.arctan2(v[1], v[0])) for v in (v1, v2, v3)]
angles_after = [np.rad2deg(np.arctan2(w[1], w[0])) for w in (w1, w2, w3)]
assert np.allclose(angles_before, [0.0, 90.0, 33.6901], atol=5e-5)
assert np.allclose(angles_after, [45.0, 135.0, 78.6901], atol=5e-5)
assert np.allclose(np.array(angles_after) - np.array(angles_before), 45.0)

# Step 5: preserve lengths and pairwise dot products
for v, w in ((v1, w1), (v2, w2), (v3, w3)):
    assert np.isclose(np.linalg.norm(w), np.linalg.norm(v))
assert np.isclose(np.linalg.norm(v3), np.sqrt(3.25))
assert np.isclose(np.linalg.norm(v3), 1.8028, atol=5e-5)
assert np.isclose(v1 @ v3, 3.0) and np.isclose(w1 @ w3, 3.0)

# Adding bias preserves pairwise distances, NOT norm from origin
b = np.array([1.0, -0.5])
assert not np.isclose(np.linalg.norm(W @ v1 + b), np.linalg.norm(v1))
assert np.isclose(np.linalg.norm((W @ v1 + b) - (W @ v3 + b)), np.linalg.norm(v1 - v3))

# AI §1: taxonomy — reflection (det=-1, orthogonal) and shear (det=1, non-orthogonal)
Q_ref = np.array([[1.0, 0.0], [0.0, -1.0]])
assert np.allclose(Q_ref.T @ Q_ref, np.eye(2)) and np.isclose(np.linalg.det(Q_ref), -1.0)
assert np.isclose(np.linalg.norm(Q_ref @ v3), np.linalg.norm(v3))

S_shear = np.array([[1.0, 1.0], [0.0, 1.0]])
assert np.isclose(np.linalg.det(S_shear), 1.0) and not np.allclose(S_shear.T @ S_shear, np.eye(2))
assert np.allclose(S_shear @ v3, [2.5, 1.0]) and np.isclose(np.linalg.norm(S_shear @ v3), 2.6926, atol=5e-5)

# SVD decomposition of A = [[2, 1], [0, 1]] into pure rotation * scaling * pure rotation
A = np.array([[2.0, 1.0], [0.0, 1.0]])
U, Sigma, Vt = np.linalg.svd(A)
assert np.isclose(np.linalg.det(U), 1.0) and np.isclose(np.linalg.det(Vt), 1.0)
assert np.allclose(Sigma, [2.2882, 0.8740], atol=5e-5)
assert np.allclose(U @ np.diag(Sigma) @ Vt, A)

print("p56 ok")
