"""Problem 20: maximum dot product, parallel vectors (chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md)."""
import math

import numpy as np

a = np.array([3.0, 0.0])
b = np.array([5.0, 0.0])

# Concept §4: chord / half angle at 60 deg; small-angle approximation at 0.01 rad
u, v = np.array([1.0, 0]), np.array([math.cos(math.pi / 3), math.sin(math.pi / 3)])
assert np.isclose(np.linalg.norm(u - v), 1) and np.isclose(np.linalg.norm(u + v), math.sqrt(3))
assert np.isclose(np.linalg.norm(u - v), math.sqrt(2 - 2 * math.cos(math.pi / 3)))
assert np.isclose(1 - math.cos(0.01), 0.0000499996, atol=5e-11) and np.isclose(0.01 ** 2 / 2, 0.00005)

# Steps 1-3: 15, lengths 3 and 5, ratio 5/3, det 0, cos 1
assert a @ b == 15 and np.linalg.norm(a) == 3 and np.linalg.norm(b) == 5
assert np.allclose(b, 5 / 3 * a) and a[0] * b[1] - a[1] * b[0] == 0
assert a @ b / (3 * 5) == 1

# Step 4: rotating b keeps a.b = 15 cos(theta) in [-15, 15]
for th, bb, dot in ((0, [5, 0], 15), (60, [2.5, 4.330], 7.5), (90, [0, 5], 0), (120, [-2.5, 4.330], -7.5), (180, [-5, 0], -15)):
    r = math.radians(th)
    vec = 5 * np.array([math.cos(r), math.sin(r)])
    assert np.allclose(vec, bb, atol=5e-4) and np.isclose(a @ vec, dot)
assert np.array([10.0, 0]) @ a == 30

# Step 5: a' = [1.8, 2.4], b' = [3, 4]: dot 15, det 0, opposite -15
q = np.array([0.6, 0.8])
a2, b2 = 3 * q, 5 * q
assert np.allclose(a2, [1.8, 2.4]) and np.allclose(b2, [3, 4])
assert np.isclose(a2 @ b2, 15) and np.isclose(a2[0] * b2[1] - a2[1] * b2[0], 0) and np.isclose(a2 @ -b2, -15)

# Step 6: projection = a, triangle inequality with equality
assert np.allclose((a @ b) / (b @ b) * b, a) and (a @ b) / 5 == 3
assert np.linalg.norm(a + b) == 8 and np.linalg.norm(a - b) == 2

# AI 拓展 §1: inputs [5,0], [3,4], [6,8] against w = [3,0]
w = a
for x, n, c, d in (([5, 0], 5, 1, 15), ([3, 4], 5, 0.6, 9), ([6, 8], 10, 0.6, 18)):
    x = np.array(x, float)
    assert np.linalg.norm(x) == n and np.isclose(w @ x / (3 * n), c) and w @ x == d

# AI 拓展 §2: directions, adversarial perturbations
for d, val in (([1, 0], 3), ([0.6, 0.8], 1.8), ([0, 1], 0), ([-1, 0], -3)):
    assert np.isclose(w @ np.array(d), val)
wv = np.array([1.0, -2, 2])
assert np.linalg.norm(wv) == 3 and np.abs(wv).sum() == 5
d2 = 0.1 * wv / 3
assert np.allclose(d2, [0.0333, -0.0667, 0.0667], atol=5e-5) and np.isclose(wv @ d2, 0.3)
assert np.isclose(wv @ (0.1 * np.sign(wv)), 0.5)
assert 224 * 224 * 3 == 150528 and np.isclose(math.sqrt(3) * 3, 5.196, atol=5e-4)

# AI 拓展 §3: Softmax upper bound vs the regular-simplex arrangement, n = 1000
n = 1000
for s, top, opt in ((1, 0.0073, 0.0027), (5, 0.9566, 0.1299), (10, 0.999998, 0.9570), (1 / 0.07, 1 - 4e-10, 0.9994)):
    p_top = 1 / (1 + (n - 1) * math.exp(-2 * s))
    p_opt = 1 / (1 + (n - 1) * math.exp(-s * (1 + 1 / (n - 1))))
    assert np.isclose(p_top, top, atol=5e-5 if s < 10 else 5e-7 if s == 10 else 5e-11)
    assert np.isclose(p_opt, opt, atol=5e-5)
assert np.isclose(-math.log(0.0073), 4.91, atol=0.01) and np.isclose(math.log(1000), 6.91, atol=5e-3)
assert np.isclose(1 / 0.07, 14.3, atol=0.05)
# regular simplex: k unit vectors with pairwise cosine -1/(k-1) need k-1 dimensions
k = 5
S = np.eye(k) - 1 / k
S /= np.linalg.norm(S, axis=1, keepdims=True)
assert np.allclose((S @ S.T)[np.triu_indices(k, 1)], -1 / (k - 1)) and np.linalg.matrix_rank(S) == k - 1

# AI 拓展 §4: metres vs centimetres, minimum-norm solution
xm = np.array([1.6, 1.7, 1.8, 1.9])
X = np.column_stack([xm, 100 * xm])
wls = np.linalg.lstsq(X, 2 * xm, rcond=None)[0]
vv = np.array([1.0, 100])
assert np.allclose(wls, 2 * vv / (vv @ vv)) and np.allclose(wls, [0.0002, 0.0200], atol=5e-5)
Xs = (X - X.mean(0)) / X.std(0)
ws = np.linalg.lstsq(Xs, 2 * xm - (2 * xm).mean(), rcond=None)[0]
assert np.isclose(ws[0], ws[1])
lam = 1e-4
wr = np.linalg.solve(X.T @ X + lam * np.eye(2), X.T @ (2 * xm))
assert np.allclose(wr, wls, rtol=1e-3)

# AI 拓展 §5: floating point near cos = 1
e64 = 1 - np.nextafter(1.0, 0)
assert np.isclose(e64, 2 ** -53) and np.isclose(math.sqrt(2 * e64), 1.5e-8, rtol=0.01)
assert math.cos(1e-8) == 1.0 and math.cos(1.04e-8) == 1.0 and math.cos(1.06e-8) < 1  # below ~1e-8 rad cos rounds to 1
assert np.isclose((1e-8) ** 2 / 2, 5e-17)
e32 = float(1 - np.nextafter(np.float32(1), np.float32(0)))
assert np.isclose(e32, 2 ** -24) and np.isclose(math.sqrt(2 * e32), 3.5e-4, rtol=0.02)
assert np.isclose(a2[0] * b2[1] - a2[1] * b2[0], -1.8e-15, rtol=0.02)


def cosine(p, r):
    return p @ r / (np.linalg.norm(p) * np.linalg.norm(r))


def angle(p, r):
    p, r = p / np.linalg.norm(p), r / np.linalg.norm(r)
    return 2 * np.arctan2(np.linalg.norm(p - r), np.linalg.norm(p + r))


x, y = np.array([0.1, 0.7]), np.array([0.1, 0.2, 0.3])
assert cosine(x, 3 * x) > 1 and cosine(y, 3 * y) < 1
assert np.isclose(np.arccos(cosine(y, 3 * y)), 1.49e-8, rtol=0.01)
assert angle(x, 3 * x) < 1e-15 and angle(y, 3 * y) == 0
rng = np.random.default_rng(0)
uu = rng.standard_normal(768); uu /= np.linalg.norm(uu)
pp = rng.standard_normal(768); pp -= (pp @ uu) * uu; pp /= np.linalg.norm(pp)
vv768 = math.cos(1e-9) * uu + math.sin(1e-9) * pp
assert np.arccos(np.clip(cosine(uu, vv768), -1, 1)) == 0 and np.isclose(angle(uu, vv768), 1e-9, rtol=1e-6)

print("p20 ok")
