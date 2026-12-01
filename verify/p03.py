"""Problem 3: displacement between two points (chapter-01-vector-foundations/03-vector-subtraction-measuring-displacement.md)."""
import numpy as np

p = np.array([7, 3])
q = np.array([2, 8])

# Steps 1-3: d = p - q, d' = q - p = -d
d = p - q
d2 = q - p
assert d.tolist() == [5, -5] and d2.tolist() == [-5, 5]
assert (d2 == -d).all()

# Step 4: q + d = p
assert (q + d).tolist() == p.tolist()

# Step 5: both have length sqrt(50) ~ 7.071
assert np.isclose(np.linalg.norm(d), np.sqrt(50)) and np.isclose(np.linalg.norm(d2), np.sqrt(50))
assert np.isclose(np.sqrt(50), 7.071, atol=5e-4)

# 概念入门 §2: displacement does not depend on the origin
t = np.array([-11, 4])
assert ((p + t) - (q + t)).tolist() == d.tolist()

# AI 拓展 §1: error vector, MSE and its gradient (2/n) e
y_hat = np.array([2.5, 0.0, 2.1])
y = np.array([3.0, -0.5, 2.0])
e = y_hat - y
assert np.allclose(e, [-0.5, 0.5, 0.1])
assert np.isclose(np.mean(e**2), 0.17)
assert np.allclose(2 / 3 * e, [-0.333, 0.333, 0.067], atol=5e-4)

# AI 拓展 §3: centering keeps the displacement
mu = (p + q) / 2
assert np.allclose(mu, [4.5, 5.5])
assert np.allclose(p - mu, [2.5, -2.5]) and np.allclose(q - mu, [-2.5, 2.5])
assert np.allclose((p - mu) - (q - mu), d)

# AI 拓展 §5: uint8 wrap-around
img = np.array([2, 200], dtype=np.uint8)
ref = np.array([7, 100], dtype=np.uint8)
assert (img - ref).tolist() == [251, 100]
assert (img.astype(np.int16) - ref).tolist() == [-5, 100]

print("p03 ok")
