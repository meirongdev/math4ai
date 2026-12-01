"""Problem 13: standard basis vectors in 2D (chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)."""
import math

import numpy as np

v = np.array([7.0, -3.0])
e1, e2 = np.array([1.0, 0.0]), np.array([0.0, 1.0])

# Step 1: coefficients and reconstruction
assert np.array_equal(7 * e1 + (-3) * e2, v)

# Step 2-4: orthogonal, unit length, Gram matrix = I
assert e1 @ e2 == 0 and np.linalg.norm(e1) == np.linalg.norm(e2) == 1
Q = np.column_stack([e1, e2])
assert np.array_equal(Q.T @ Q, np.eye(2))

# Step 5: read the coordinates with dot products
assert v @ e1 == 7 and v @ e2 == -3

# Step 6: length, direction cosines, polar angle
assert v @ v == 49 + 9 == 58
assert np.isclose(np.sqrt(58), 7.616, atol=5e-4)
c1, c2 = 7 / np.sqrt(58), -3 / np.sqrt(58)
assert np.isclose(c1, 0.919, atol=5e-4) and np.isclose(c2, -0.394, atol=5e-4)
assert np.isclose(c1**2 + c2**2, 1)
assert np.isclose(math.degrees(math.atan2(-3, 7)), -23.2, atol=0.05)

# AI 拓展 §1: three bases for the same vector
u1, u2 = np.array([1.0, 1.0]) / np.sqrt(2), np.array([-1.0, 1.0]) / np.sqrt(2)
coords = np.array([v @ u1, v @ u2])
assert np.allclose(coords, [2 * np.sqrt(2), -5 * np.sqrt(2)])
assert np.allclose(coords, [2.828, -7.071], atol=5e-4)
assert np.isclose(coords @ coords, 8 + 50)
assert np.allclose(coords[0] * u1, [2, 2]) and np.allclose(coords[1] * u2, [5, -5])
B = np.column_stack([[1.0, 0.0], [1.0, 1.0]])
c = np.linalg.solve(B, v)
assert np.allclose(c, [10, -3]) and np.isclose(c @ c, 109)
assert v @ B[:, 0] == 7  # dot-product reading fails for the oblique basis
assert 100 * 1 + 9 * 2 + 2 * 10 * (-3) * 1 == 58

# AI 拓展 §2: one-hot vectors and embedding lookup
assert np.isclose(np.linalg.norm(np.eye(4)[0] - np.eye(4)[1]), np.sqrt(2))
E = np.array([[0.2, 0.9], [-0.5, 0.1], [0.7, -0.3], [0.0, 0.4]])
assert np.allclose(E.T @ np.eye(4)[2], [0.7, -0.3])

# AI 拓展 §3: W e_j picks column j; A invertible, B not
A = np.array([[1.0, -1.0], [1.0, 1.0]])
assert np.allclose(A @ e1, [1, 1]) and np.allclose(A @ e2, [-1, 1])
assert np.allclose(A @ v, [10, 4])
Bs = np.array([[1.0, 2.0], [2.0, 4.0]])
assert np.isclose(np.linalg.det(A), 2) and np.isclose(np.linalg.det(Bs), 0)
assert np.linalg.matrix_rank(A) == 2 and np.linalg.matrix_rank(Bs) == 1
Ainv = 0.5 * np.array([[1.0, 1.0], [-1.0, 1.0]])
assert np.allclose(Ainv, np.linalg.inv(A)) and np.allclose(Ainv @ [10, 4], v)
assert np.allclose(Bs @ [2, 0], [2, 4]) and np.allclose(Bs @ [0, 1], [2, 4])
# m > n: the column space of a 3x2 matrix with dependent columns has dimension 1 (< n = 2)
assert np.linalg.matrix_rank(np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])) == 1

# AI 拓展 §4: orthogonal matrices keep lengths; Q^T is the inverse; growth over 100 layers
Qr = np.column_stack([u1, u2])
assert np.allclose(Qr.T @ Qr, np.eye(2)) and np.allclose(Qr.T @ v, coords) and np.allclose(Qr @ coords, v)
assert np.isclose(1.1**100, 1.4e4, rtol=0.02) and np.isclose(0.9**100, 2.7e-5, rtol=0.02)


def R(phi):
    return np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])


q, k = np.array([0.3, -1.2]), np.array([0.8, 0.5])
m, n, th = 5, 2, 0.3
assert np.allclose(R(0.4).T @ R(1.1), R(0.7))
assert np.isclose((R(m * th) @ q) @ (R(n * th) @ k), q @ (R((n - m) * th) @ k))
assert np.allclose(R(math.pi / 4)[:, 0], u1) and np.allclose(R(math.pi / 4)[:, 1], u2)

# AI 拓展 §5: random unit vectors have cosine std 1/sqrt(d)
assert np.isclose(1 / np.sqrt(768), 0.036, atol=5e-4) and np.isclose(1 / np.sqrt(2), 0.71, atol=5e-3)
assert np.isclose(0.1 * np.sqrt(768), 2.8, atol=0.05) and np.isclose(0.2 / 0.036, 5.5, atol=0.06)
rng = np.random.default_rng(0)
for d in (2, 768):
    a = rng.standard_normal((20000, d))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal((20000, d))
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    cos = (a * b).sum(1)
    assert abs(cos.mean()) < 0.02 and np.isclose(cos.std(), 1 / np.sqrt(d), rtol=0.03)
    if d == 768:
        assert (np.abs(cos) < 0.1).mean() > 0.99
# sum of L random-direction vectors of length ell: E||sum||^2 = L * ell^2
L, ell, d = 16, 2.0, 256
dirs = rng.standard_normal((4000, L, d))
dirs = ell * dirs / np.linalg.norm(dirs, axis=2, keepdims=True)
assert np.isclose((dirs.sum(1) ** 2).sum(1).mean(), L * ell**2, rtol=0.03)
# unnormalized vectors with iid zero-mean unit-variance components: dot-product std = sqrt(d)
qs, ks = rng.standard_normal((20000, 64)), rng.standard_normal((20000, 64))
assert np.isclose((qs * ks).sum(1).std(), 8.0, rtol=0.03)

print("p13 ok")
