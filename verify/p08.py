"""Problem 8: a 2D feature vector in the plane (chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)."""
import math

import numpy as np

x = np.array([5.8, 3.2])

# Step 1: both components positive -> quadrant I
assert x[0] > 0 and x[1] > 0

# Step 2: magnitude
assert np.isclose(5.8**2, 33.64) and np.isclose(3.2**2, 10.24)
assert np.isclose(x @ x, 43.88)
r = np.linalg.norm(x)
assert np.isclose(r, 6.624, atol=5e-4)

# Step 3: angle with the X axis; arctan agrees with atan2 only for x1 > 0
theta = math.degrees(math.atan2(x[1], x[0]))
assert np.isclose(theta, 28.89, atol=5e-3)
assert np.isclose(math.degrees(math.atan(x[1] / x[0])), theta)
assert np.isclose(math.degrees(math.atan((-3.2) / (-5.8))), theta)  # [-5.8, -3.2] gives the same arctan
assert np.isclose(math.degrees(math.atan2(-3.2, -5.8)), theta - 180)  # atan2 tells them apart

# Polar form maps back to the same point
assert np.allclose([r * math.cos(math.radians(theta)), r * math.sin(math.radians(theta))], x)

# AI 拓展 §1: column-wise Z-score and Min-Max on the three-sample table (population std, ddof=0)
height = np.array([5.8, 4.1, 6.5])
weight = np.array([3.2, 2.5, 4.8])
for col, mu, sd, z, mm in [
    (height, 5.467, 1.008, [0.331, -1.356, 1.025], [0.708, 0, 1]),
    (weight, 3.500, 0.963, [-0.312, -1.039, 1.350], [0.304, 0, 1]),
]:
    assert np.isclose(col.mean(), mu, atol=5e-4)
    assert np.isclose(col.std(), sd, atol=5e-4)
    assert np.allclose((col - col.mean()) / col.std(), z, atol=5e-4)
    assert np.allclose((col - col.min()) / (col.max() - col.min()), mm, atol=5e-4)

print("p08 ok")
