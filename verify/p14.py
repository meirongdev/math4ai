"""Problem 14: adding three feature vectors (chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)."""
import math

import numpy as np

f1, f2, f3 = np.array([1, 4, -2]), np.array([3, -1, 5]), np.array([-2, 2, 1])

# Step 1-4: component-wise sums
assert 1 + 3 + (-2) == 2 and 4 + (-1) + 2 == 5 and (-2) + 5 + 1 == 4
m = f1 + f2 + f3
assert np.array_equal(m, [2, 5, 4])

# Step 5: grouping and order do not matter
assert np.array_equal(f1 + f2, [4, 3, 3]) and np.array_equal(f2 + f3, [1, 1, 6])
assert np.array_equal((f1 + f2) + f3, m) and np.array_equal(f1 + (f2 + f3), m) and np.array_equal(f3 + f1 + f2, m)

# Step 6: norms
assert (f1 @ f1, f2 @ f2, f3 @ f3, m @ m) == (21, 35, 9, 45)
assert np.isclose(np.sqrt(45), 6.708, atol=5e-4)
lens = [np.linalg.norm(f) for f in (f1, f2, f3)]
assert np.allclose(lens, [4.583, 5.916, 3], atol=5e-4)
assert np.isclose(sum(lens), 13.499, atol=5e-4)

# AI 拓展 §1: Jacobian of y = x + F(x) is I + J_F (finite differences), and the scalar toy model
rng = np.random.default_rng(0)
W = rng.standard_normal((3, 3)) * 0.1
x = rng.standard_normal(3)
F = lambda v: np.tanh(W @ v)
J_F = (1 - np.tanh(W @ x) ** 2)[:, None] * W
eps = 1e-6
J_num = np.column_stack([((x + eps * e) + F(x + eps * e) - (x - eps * e) - F(x - eps * e)) / (2 * eps) for e in np.eye(3)])
assert np.allclose(J_num, np.eye(3) + J_F, atol=1e-8)
assert np.isclose(0.1**20, 1e-20) and np.isclose(1.1**20, 6.73, atol=5e-3)

# AI 拓展 §3: concatenation followed by W = [I I I] equals addition
cat = np.concatenate([f1, f2, f3])
assert np.array_equal(cat, [1, 4, -2, 3, -1, 5, -2, 2, 1])
assert np.array_equal(np.hstack([np.eye(3)] * 3) @ cat, m)

# AI 拓展 §4: cancellation, triangle inequality, cross terms
assert np.array_equal(np.abs(np.stack([f1, f2, f3])).sum(0), [6, 7, 8])
assert np.linalg.norm(m) <= sum(lens)
assert (f1 @ f2, f1 @ f3, f2 @ f3) == (-11, 4, -3)
assert 21 + 35 + 9 == 65 and 2 * (-11 + 4 - 3) == -20 and 65 - 20 == 45

# AI 拓展 §5, case 1: orthonormal write directions can be read back exactly
q1, q2 = np.array([0.6, 0.8, 0.0]), np.array([-0.8, 0.6, 0.0])
assert np.isclose(q1 @ q1, 1) and np.isclose(q2 @ q2, 1) and np.isclose(q1 @ q2, 0)
a, b = 3 * q1, 2 * q2
assert np.allclose(a, [1.8, 2.4, 0]) and np.allclose(b, [-1.6, 1.2, 0])
mm = a + b
assert np.allclose(mm, [0.2, 3.6, 0])
assert np.isclose(mm @ q1, 3.0) and np.isclose(mm @ q2, 2.0)
m_axes = np.array([3, 0, 0]) + np.array([0, 2, 0])  # example 1: write along the axes
assert np.array_equal(m_axes, [3, 2, 0]) and m_axes @ np.eye(3)[0] == 3 and m_axes @ np.eye(3)[1] == 2

# case 2: overlapping directions add interference = other strength x cosine
for deg, read_e1, read_f in [(90, 3, 2), (60, 4, 3.5), (0, 5, 5)]:
    t = math.radians(deg)
    fhat = np.array([math.cos(t), math.sin(t), 0.0])
    mix = 3 * np.eye(3)[0] + 2 * fhat
    assert np.isclose(mix @ np.eye(3)[0], read_e1) and np.isclose(mix @ fhat, read_f)
    if deg == 60:
        assert np.allclose(mix, [4, 1.732, 0], atol=5e-4)

# case 3: typical interference ~ strength / sqrt(d)
assert np.isclose(1 / np.sqrt(3), 0.58, atol=5e-3)
assert np.isclose(2 * 0.036, 0.07, atol=5e-3)

# AI 拓展 §6: sum vs. mean
assert np.allclose(m / 3, [0.667, 1.667, 1.333], atol=5e-4)

print("p14 ok")
