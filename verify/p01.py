"""Problem 1: scalars vs. vectors in one neuron (chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md)."""
import math

import numpy as np

b, eta = 0.5, 0.01
x = np.array([3.0, -1.0, 4.0])
w = np.array([0.2, -0.3, 0.7])

# Steps 1-3, 6: b and eta are single numbers, x and w are 3D vectors of the same dimension
assert np.shape(b) == () and np.shape(eta) == ()
assert x.shape == (3,) and w.shape == (3,) and x.ndim == 1

# Step 4: dot product 0.6 + 0.3 + 2.8 = 3.7, z = 4.2
assert np.allclose(w * x, [0.6, 0.3, 2.8])
assert np.isclose(w @ x, 3.7)
z = w @ x + b
assert np.isclose(z, 4.2) and np.shape(z) == ()

# Step 5: e^-4.2 ~ 0.0150, a = sigmoid(4.2) ~ 0.985 (0.9852 in the code block)
assert np.isclose(math.exp(-4.2), 0.0150, atol=5e-5)
a = 1 / (1 + math.exp(-z))
assert np.isclose(a, 0.985, atol=5e-4) and round(a, 4) == 0.9852

# Step 7: 4 scalars (b, z, a, eta) and 2 vectors (x, w)
shapes = [np.shape(v) for v in (b, x, w, z, a, eta)]
assert shapes.count(()) == 4 and shapes.count((3,)) == 2

# AI 拓展 §3: shapes () vs (1,) vs (1, 3)
assert np.array(0.5).shape == () and np.array([0.5]).shape == (1,)
assert np.array([[3, -1, 4]]).shape == (1, 3)

print("p01 ok")
