"""Problem 7: angle and cosine similarity (chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)."""
import math

import numpy as np

a = np.array([1.0, 0.0])
b = np.array([1.0, 1.0])

# Steps 1-3
assert a @ b == 1
assert np.linalg.norm(a) == 1 and np.isclose(np.linalg.norm(b), np.sqrt(2))
assert np.isclose(np.sqrt(2), 1.4142, atol=5e-5)
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
assert np.isclose(cos, 1 / np.sqrt(2)) and np.isclose(cos, 0.7071, atol=5e-5)

# Step 4: pi/4 rad = 45 deg; rounded 0.7071 gives ~45.0005 deg
theta = np.arccos(cos)
assert np.isclose(theta, math.pi / 4) and np.isclose(theta, 0.7854, atol=5e-5)
assert np.isclose(np.degrees(theta), 45)
assert np.isclose(np.degrees(np.arccos(0.7071)), 45.0005, atol=5e-5)

# Step 5: b lies on y = x
assert np.isclose(np.degrees(np.arctan2(b[1], b[0])), 45)

# 概念入门 §2: distance-cosine identity, raw and unit vectors
assert np.isclose(np.sum((a - b) ** 2), 1) and np.isclose(a @ a + b @ b - 2 * (a @ b), 1)
bh = b / np.linalg.norm(b)
assert np.allclose(a - bh, [0.2929, -0.7071], atol=5e-5)
assert np.isclose(np.sum((a - bh) ** 2), 2 - 2 * cos) and np.isclose(2 - 2 * cos, 0.5858, atol=5e-5)

# AI 拓展 §1-2: scaling b keeps the cosine but triples the dot product
b3 = 3 * b
assert np.isclose(a @ b3 / (np.linalg.norm(a) * np.linalg.norm(b3)), cos) and a @ b3 == 3

# AI 拓展 §2: RMSNorm (d = 2) gives d * cos, not cos
rmsnorm = lambda t: t / np.sqrt(np.mean(t**2))
assert np.allclose(rmsnorm(a), [1.414, 0], atol=5e-4) and np.allclose(rmsnorm(b), [1, 1])
assert np.isclose(rmsnorm(a) @ rmsnorm(b), 2 * cos) and np.isclose(2 * cos, 1.414, atol=5e-4)
# uniform gains scale it by a constant; L2 normalization gives exactly cos
assert np.isclose((1.5 * rmsnorm(a)) @ (2.0 * rmsnorm(b)), 3.0 * 2 * cos)
assert np.isclose((a / np.linalg.norm(a)) @ (b / np.linalg.norm(b)), cos)

print("p07 ok")
