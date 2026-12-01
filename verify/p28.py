"""Problem 28: dot product vs element-wise (Hadamard) product."""
import numpy as np

close = lambda a, b, tol=1e-9: np.allclose(a, b, atol=tol)

# Given values
a = np.array([3.0, -1.0, 2.0])
b = np.array([2.0, 4.0, -1.0])

# Step 1: Hadamard product
h = a * b
assert close(h, [6, -4, -2])

# Steps 2 and 4: dot product = sum of the Hadamard product = 1 . (a o b)
assert close(a @ b, 0) and close(h.sum(), 0) and close(np.ones(3) @ h, 0)

# Step 3: diag(a) b -- channel 1 x3 (2 -> 6), channel 2 sign flip (4 -> -4), channel 3 x2 (-1 -> -2)
assert close(np.diag(a) @ b, h)
assert close(h / b, [3, -1, 2])

# Step 5.2: norms
assert close(np.linalg.norm(a), np.sqrt(14)) and close(np.sqrt(14), 3.742, 5e-4)
assert close(np.linalg.norm(b), np.sqrt(21)) and close(np.sqrt(21), 4.583, 5e-4)
assert close(np.linalg.norm(h), np.sqrt(56)) and close(np.sqrt(56), 7.483, 5e-4)
assert close(np.sqrt(294), 17.146, 5e-4) and np.linalg.norm(h) < np.sqrt(294)
assert close(np.abs(h).sum(), 12) and np.abs(h).sum() <= np.sqrt(294)

# Concept section 3: rotations keep the dot product but not the Hadamard product;
# permutations commute with it
rng = np.random.default_rng(0)
Q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
assert close((Q @ a) @ (Q @ b), a @ b)
assert not close((Q @ a) * (Q @ b), Q @ h)
assert not close(np.linalg.norm((Q @ a) * (Q @ b)), np.linalg.norm(h))
P = np.eye(3)[[2, 0, 1]]
assert close((P @ a) * (P @ b), P @ h)

# AI section 1: SwiGLU gating example
g = np.array([2.0, -2.0, 0.5])
u = np.array([1.5, 3.0, -4.0])
silu = g / (1 + np.exp(-g))
assert close(silu, [1.7616, -0.2384, 0.3112], 5e-5)
assert close(silu * u, [2.6424, -0.7152, -1.2449], 5e-5)

# AI section 3: broadcasting (3,1) * (1,3) gives the 3x3 outer product
outer = a.reshape(3, 1) * b.reshape(1, 3)
assert outer.shape == (3, 3) and close(outer, np.outer(a, b))

print("p28 ok")
