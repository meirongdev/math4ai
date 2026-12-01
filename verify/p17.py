"""Problem 17: dot product as similarity (chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)."""
import math

import numpy as np


def cos(u, v):
    u, v = np.asarray(u, float), np.asarray(v, float)
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))


def det(u, v):
    return u[0] * v[1] - u[1] * v[0]


deg = math.degrees

# Concept §2: (a,b).(-b,a) = 0; mirror (a,b).(b,a) = 2ab, cos = 2r/(1+r^2)
for p, q in ((3, 2), (1, 3), (-2.5, 7)):
    assert p * -q + q * p == 0
    r = q / p
    assert np.isclose(cos([p, q], [q, p]), 2 * r / (1 + r * r))
assert np.isclose(cos([100, 101], [101, 100]), 1, atol=1e-4)   # depends on the ratio only

# Concept §3: det Pair 1 = 5; area example a=(3,0), b=(1,3) -> 9; identity 12^2 + 5^2 = 13^2
assert det((3, 2), (2, 3)) == 5 and det((3, 0), (1, 3)) == 9
assert det((1, 2), (2, 4)) == 0
a, b = np.array([3.0, 2.0]), np.array([2.0, 3.0])
a_perp = np.array([-a[1], a[0]])
assert a_perp @ b == det(a, b)
assert (a @ b) ** 2 + det(a, b) ** 2 == (a @ a) * (b @ b) == 169

# Steps 1-3
assert a @ b == 12 and np.isclose(np.linalg.norm(a), 3.6056, atol=5e-5)
assert np.isclose(cos(a, b), 0.9231, atol=5e-5) and np.isclose(deg(math.acos(12 / 13)), 22.62, atol=5e-3)
assert np.isclose(deg(math.atan2(2, 3)), 33.69, atol=5e-3) and np.isclose(deg(math.atan2(3, 2)), 56.31, atol=5e-3)
assert np.isclose(deg(math.atan2(3, 2)) - deg(math.atan2(2, 3)), 22.62, atol=5e-3)
assert np.dot([-3, 1], [1, 3]) == 0 and np.dot([3, 0], [0, 3]) == 0
assert np.isclose(deg(math.atan2(1, -3)), 161.57, atol=5e-3) and np.isclose(deg(math.atan2(3, 1)), 71.57, atol=5e-3)
assert np.isclose(deg(math.atan(1 / -3)), -18.43, atol=5e-3)

# Step 5: Pair 2' (-3,-1) & (1,3): dot -6, cos -0.6, 126.87 deg
assert np.dot([-3, -1], [1, 3]) == -6 and np.isclose(cos([-3, -1], [1, 3]), -0.6)
assert np.isclose(deg(math.acos(-0.6)), 126.87, atol=5e-3)

# Step 6: signed angles
for u, v, d, dot, ang in (((3, 2), (2, 3), 5, 12, 22.62), ((-3, 1), (1, 3), -10, 0, -90),
                          ((3, 0), (0, 3), 9, 0, 90), ((-3, -1), (1, 3), -8, -6, -126.87)):
    assert det(u, v) == d and np.dot(u, v) == dot
    assert np.isclose(deg(math.atan2(d, dot)), ang, atol=5e-3)

# Direction-angle diagram: 0.4 column per degree
for angle_deg, col in ((33.7, 13), (56.3, 23), (71.6, 29), (90, 36), (161.6, 65), (180, 72)):
    assert round(angle_deg * 0.4) == col

# AI 拓展 §1: Pair 4 (10,0)&(5,5): dot 50, cos 0.7071; unit vectors: |q-d|^2 = 2 - 2 q.d
assert np.dot([10, 0], [5, 5]) == 50 and np.isclose(cos([10, 0], [5, 5]), 0.7071, atol=5e-5)
rng = np.random.default_rng(0)
q = rng.normal(size=8); q /= np.linalg.norm(q)
D = rng.normal(size=(5, 8)); D /= np.linalg.norm(D, axis=1, keepdims=True)
assert np.allclose(np.sum((q - D) ** 2, axis=1), 2 - 2 * D @ q)
assert (np.argsort(-D @ q) == np.argsort(np.sum((q - D) ** 2, axis=1))).all()
assert (np.argsort(-D @ (3 * q)) == np.argsort(-D @ q)).all()     # scaling the query keeps the ranking

# AI 拓展 §2: attention weights
s = np.array([12, 0, -13]) / math.sqrt(2)
w = np.exp(s - s.max()); w /= w.sum()
assert np.allclose(s, [8.485, 0, -9.192], atol=5e-4)
assert np.isclose(w[0], 0.9998, atol=5e-5) and np.isclose(w[1], 0.0002, atol=5e-5) and w[2] < 1e-7
s2 = np.array([0, -13]) / math.sqrt(2)
w2 = np.exp(s2) / np.exp(s2).sum()
assert np.isclose(w2[0], 0.9999, atol=5e-5)

# AI 拓展 §3: 1/sqrt(768) ~ 0.036
assert np.isclose(1 / math.sqrt(768), 0.036, atol=5e-4)

# AI 拓展 §4: average pairwise cosine >= -1/(k-1); counterexample e1, -e1, e2
V = np.array([[1.0, 0], [-1, 0], [0, 1]])
G = V @ V.T
pairs = G[np.triu_indices(3, 1)]
assert pairs.min() == -1 and np.isclose(pairs.mean(), -1 / 3) and pairs.mean() >= -1 / 2
for k in (2, 3, 4, 1000):
    U = rng.normal(size=(k, 6 if k < 1000 else 50)); U /= np.linalg.norm(U, axis=1, keepdims=True)
    assert (U @ U.T)[np.triu_indices(k, 1)].mean() >= -1 / (k - 1) - 1e-12
tri = np.array([[math.cos(t), math.sin(t)] for t in (0, 2 * math.pi / 3, 4 * math.pi / 3)])
assert np.allclose((tri @ tri.T)[np.triu_indices(3, 1)], -0.5)

# AI 拓展 §5: float32 small angle, arccos vs arctan2
th = 1e-4
u32 = np.array([1, 0], dtype=np.float32)
v32 = np.array([math.cos(th), math.sin(th)], dtype=np.float32)
c32 = (u32 @ v32) / (np.linalg.norm(u32) * np.linalg.norm(v32))
assert np.arccos(np.clip(c32, -1, 1)) == 0
assert np.isclose(np.arctan2(det(u32, v32), u32 @ v32), 1e-4, rtol=1e-3)

print("p17 ok")
