"""Problem 19: zero dot product, orthogonality (chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)."""
import math

import numpy as np

a = np.array([4.0, 0.0])
b = np.array([0.0, 3.0])

# Concept §4: three vectors with cross terms summing to 0, only the first pair orthogonal
v = np.array([[1.0, 0], [0, 1], [1, -1]])
G = v @ v.T
assert [G[0, 1], G[0, 2], G[1, 2]] == [0, 1, -1]
s = v.sum(axis=0)
assert np.allclose(s, [2, 0]) and s @ s == 4 == sum(np.sum(v ** 2, axis=1))

# Steps 1-2: dot 0, cos 0, projections 0, det 12 -> sin = 1
assert a @ b == 0
assert a @ b / (np.linalg.norm(a) * np.linalg.norm(b)) == 0
assert a @ b / np.linalg.norm(b) == 0 and a @ b / np.linalg.norm(a) == 0
det = a[0] * b[1] - a[1] * b[0]
assert det == 12 and det / (4 * 3) == 1

# Steps 3-4: 16 + 9 = 25, |a+b| = 5, a-b same length
assert a @ a == 16 and b @ b == 9
c = a + b
assert np.allclose(c, [4, 3]) and c @ c == 25 and np.linalg.norm(c) == 5
assert (a - b) @ (a - b) == 25

# Step 5: rotated pair
q1, q2 = np.array([0.6, 0.8]), np.array([-0.8, 0.6])
a2, b2 = 4 * q1, 3 * q2
assert np.allclose(a2, [2.4, 3.2]) and np.allclose(b2, [-2.4, 1.8])
assert np.isclose(a2 @ b2, 0) and np.isclose(a2 @ a2, 16) and np.isclose(b2 @ b2, 9)
assert np.allclose(a2 + b2, [0, 5]) and np.isclose((a2 + b2) @ (a2 + b2), 25)
assert np.isclose(math.degrees(math.atan2(0.8, 0.6)), 53.13, atol=5e-3)

# Step 6: |a+b|^2 = 25 + 24 cos(theta)
for th, sq, n in ((0, 49, 7), (60, 37, 6.083), (90, 25, 5), (120, 13, 3.606), (180, 1, 1)):
    bb = 3 * np.array([math.cos(math.radians(th)), math.sin(math.radians(th))])
    s2 = (a + bb) @ (a + bb)
    assert np.isclose(s2, sq) and np.isclose(math.sqrt(s2), n, atol=5e-4)
assert np.isclose(3 * math.sqrt(3) / 2, 2.598, atol=5e-4) and np.isclose(5.5 ** 2 + 2.598 ** 2, 37, atol=5e-3)

# AI 拓展 §1: 64% / 36%, Parseval on [0, 5]
assert np.isclose(16 / 25, 0.64) and np.isclose(9 / 25, 0.36)
assert np.isclose(np.array([0, 5]) @ q1, 4) and np.isclose(np.array([0, 5]) @ q2, 3)

# AI 拓展 §2: one-hot columns orthogonal but corr -1; y = x^2 uncorrelated
xa, xb = np.array([1.0, 0, 1, 0]), np.array([0.0, 1, 0, 1])
assert xa @ xb == 0 and np.isclose(np.corrcoef(xa, xb)[0, 1], -1)
x, y = np.array([-1.0, 0, 1]), np.array([1.0, 0, 1])
assert np.isclose(y.mean(), 2 / 3) and np.isclose((x - x.mean()) @ (y - y.mean()), 0)
assert np.isclose(np.cov(x, y, bias=True)[0, 1] / (x.std() * y.std()), np.corrcoef(x, y)[0, 1])

# AI 拓展 §3: std 4 and 3 -> 5; corr 0.5 -> sqrt(37) ~ 6.083 (simulations ~4.9998 and ~6.084)
assert np.isclose(16 + 9 + 2 * 0.5 * 4 * 3, 37) and np.isclose(math.sqrt(37), 6.083, atol=5e-4)
rng = np.random.default_rng(1)
N = 10 ** 6
assert np.isclose((rng.normal(0, 4, N) + rng.normal(0, 3, N)).std(), 5, atol=0.01)
z1, z2 = rng.standard_normal(N), rng.standard_normal(N)
assert np.isclose((4 * z1 + 3 * (0.5 * z1 + math.sqrt(0.75) * z2)).std(), 6.083, atol=0.01)

# AI 拓展 §4: orthogonal columns -> projection weights; non-orthogonal -> 1.5, 2; perfect collinearity
y = np.array([8.0, 6.0])
x1, x2 = np.array([4.0, 0]), np.array([0.0, 3])
assert y @ x1 / (x1 @ x1) == 2 and y @ x2 / (x2 @ x2) == 2
x2 = np.array([1.0, 3])
assert x1 @ x2 == 4 and y @ x2 / (x2 @ x2) == 2.6
w = np.linalg.solve(np.array([[16.0, 4], [4, 10]]), np.array([32.0, 26]))
assert np.allclose(w, [1.5, 2]) and np.allclose(1.5 * x1 + 2 * x2, y)
xm = np.array([1.6, 1.7, 1.8, 1.9])
for w1, w2 in ((2, 0), (0, 0.02), (102, -1)):
    assert np.isclose(w1 + 100 * w2, 2) and np.allclose(w1 * xm + w2 * 100 * xm, 2 * xm)

# AI 拓展 §5: d = 768, cosine std ~ 1/sqrt(d) ~ 0.036 (1000 pairs ~ 0.0364)
A, B = rng.standard_normal((1000, 768)), rng.standard_normal((1000, 768))
cs = np.sum(A * B, axis=1) / np.linalg.norm(A, axis=1) / np.linalg.norm(B, axis=1)
assert np.isclose(1 / math.sqrt(768), 0.036, atol=5e-4) and np.isclose(cs.std(), 0.036, atol=0.003)

# AI 拓展 §6: floating-point details
assert np.isclose(a2 @ b2, -8.9e-16, rtol=0.01)
assert np.isclose((1e5 * a2) @ (1e5 * b2), -1.5e-5, rtol=0.03)
A2, B2 = 1e5 * a2, 1e5 * b2
assert not np.isclose(A2 @ B2, 0.0) and abs(A2 @ B2 / (np.linalg.norm(A2) * np.linalg.norm(B2))) < 1e-15
assert np.isclose(np.array([1e-5, 0]) @ np.array([1e-5, 1e-5]), 0.0)
Q = np.column_stack([q1, q2])
assert np.allclose(Q.T @ Q, np.eye(2))

print("p19 ok")
