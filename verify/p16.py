"""Problem 16: dot product of two 2D vectors (chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)."""
import math

import numpy as np

a = np.array([3.0, 1.0])
b = np.array([1.0, 2.0])

# Steps 1-3: 3 + 2 = 5
assert np.allclose(a * b, [3, 2])
assert a @ b == 5

# Step 4: |a| = sqrt(10) ~ 3.1623, |b| = sqrt(5) ~ 2.2361, cos = 1/sqrt(2), theta = 45 deg
na, nb = np.linalg.norm(a), np.linalg.norm(b)
assert np.isclose(na, 3.1623, atol=5e-5) and np.isclose(nb, 2.2361, atol=5e-5)
cos = a @ b / (na * nb)
assert np.isclose(cos, 0.7071, atol=5e-5) and np.isclose(math.degrees(math.acos(cos)), 45)
alpha, beta = math.degrees(math.atan2(1, 3)), math.degrees(math.atan2(2, 1))
assert np.isclose(alpha, 18.43, atol=5e-3) and np.isclose(beta, 63.43, atol=5e-3)
assert np.isclose(beta - alpha, 45.00, atol=5e-3)
assert np.isclose(math.sqrt(50) * math.sqrt(2) / 2, 5)

# Step 5: comp_b(a) = sqrt(5), proj = b, residual [2, -1] orthogonal to b, isosceles right triangle
comp = a @ b / nb
assert np.isclose(comp, math.sqrt(5)) and np.isclose(nb * comp, 5)
assert np.allclose((a @ b) / (b @ b) * b, b)
r = a - b
assert np.allclose(r, [2, -1]) and r @ b == 0
assert np.isclose(np.linalg.norm(r), nb) and np.isclose(na, math.sqrt(2) * nb)
assert np.isclose(na * (a @ b / na), 5)

# AI 拓展 §1: attention 5/sqrt(2) ~ 3.536, sigmoid(5) ~ 0.9933
assert np.isclose(5 / math.sqrt(2), 3.536, atol=5e-4)
assert np.isclose(1 / (1 + math.exp(-5)), 0.9933, atol=5e-5)

# AI 拓展 §2: 4096 dot products of length 4096 ~ 16.78 million MACs
assert 4096 ** 2 == 16_777_216

# AI 拓展 §3: four inputs on the level set x1 + 2 x2 = 5
for x in ([3, 1], [5, 0], [1, 2], [-1, 3]):
    assert np.array(x) @ b == 5
assert np.array([2, -1]) @ b == 0

# AI 拓展 §4: a vs b, a, 4b
for v, dot, c in (([1, 2], 5, 0.7071), ([3, 1], 10, 1.0), ([4, 8], 20, 0.7071)):
    v = np.array(v, dtype=float)
    assert a @ v == dot and np.isclose(a @ v / (na * np.linalg.norm(v)), c, atol=5e-5)

# AI 拓展 §5: properties
assert b @ a == 5 and (2 * a) @ b == 10
assert a @ (b + np.array([1, 0])) == 8 == 5 + 3
assert a @ a == 10 and a @ np.array([1, 0]) == 3

print("p16 ok")
