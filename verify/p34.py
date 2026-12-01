"""Problem 34: z = W x with a 2x3 W (chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md)."""
import numpy as np

W = np.array([[0.5, -0.3, 0.8], [0.2, 0.7, -0.1]])
x = np.array([2.0, -1.0, 3.0])

# Step 1-3
assert np.allclose([0.5 * 2, -0.3 * -1, 0.8 * 3], [1.0, 0.3, 2.4])
assert np.allclose([0.2 * 2, 0.7 * -1, -0.1 * 3], [0.4, -0.7, -0.3])
z = W @ x
assert np.allclose(z, [3.7, -0.6])
assert np.allclose(W.sum(axis=0), [0.7, 0.4, 0.7]) and np.isclose(W.sum(axis=0) @ x, 3.1)

# Step 4: row norms, dot product, angle
norms = np.linalg.norm(W, axis=1)
assert np.allclose(norms, [0.990, 0.735], atol=5e-4)
assert np.isclose(W[0] @ W[1], -0.19)
assert np.isclose(np.degrees(np.arccos(W[0] @ W[1] / norms.prod())), 105.14, atol=5e-3)

# Step 5: column view
assert np.allclose(2 * W[:, 0] + (-1) * W[:, 1] + 3 * W[:, 2], [3.7, -0.6])

# Step 6: cross product spans the null space
a, b = W
n = np.array([a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]])
assert np.allclose(n, [-0.53, 0.21, 0.41]) and np.allclose(n, np.cross(a, b))
assert np.allclose([0.03 - 0.56, 0.16 + 0.05, 0.35 + 0.06], n)
assert np.isclose(-0.265 - 0.063 + 0.328, 0) and np.isclose(-0.106 + 0.147 - 0.041, 0)
assert np.allclose(W @ n, 0)
assert np.linalg.matrix_rank(W) == 2  # rank + nullity = 3
x_alt = x + 10 * np.array([-0.53, 0.21, 0.41])   # as in the code block
assert np.allclose(x_alt, [-3.3, 1.1, 7.1]) and np.allclose(W @ x_alt, [3.7, -0.6])

# Code block: == fails on both entries, allclose passes
assert list(W @ x_alt == W @ x) == [False, False] and np.allclose(W @ x_alt, W @ x)

# Concept section 3: affine maps keep the XOR midpoints together; ReLU separates them
rng = np.random.default_rng(0)
M, c = rng.normal(size=(4, 2)), rng.normal(size=4)
f = lambda p: M @ np.array(p) + c
assert np.allclose(f((0, 0)) + f((1, 1)), f((1, 0)) + f((0, 1)))
H = np.array([[1, 1], [1, 0], [0, 1]]); bias = np.array([-1, 0, 0])
h = lambda p: np.maximum(H @ np.array(p) + bias, 0)
pts = [(0, 0), (1, 1), (1, 0), (0, 1)]
assert [h(p).tolist() for p in pts] == [[0, 0, 0], [1, 1, 1], [0, 1, 0], [0, 0, 1]]
assert [int(np.array([-2, 1, 1]) @ h(p)) for p in pts] == [0, 0, 1, 1]

print("p34 ok")
