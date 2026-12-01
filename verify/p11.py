"""Problem 11: vector projection and residual (chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)."""
import numpy as np

a = np.array([4.0, 3.0])
b = np.array([1.0, 0.0])

# Step 1: scalar projection
assert a @ b == 4 and np.linalg.norm(b) == 1
comp = a @ b / np.linalg.norm(b)
assert comp == 4

# Step 2: vector projection; the general formula gives the same shadow for b = [2, 0]
proj = (a @ b) / (b @ b) * b
assert np.array_equal(proj, [4, 0])
b2 = np.array([2.0, 0.0])
assert a @ b2 == 8 and np.array_equal((a @ b2) / (b2 @ b2) * b2, [4, 0])

# Step 3: residual
r = a - proj
assert np.array_equal(r, [0, 3])

# Step 4: orthogonality and Pythagoras
assert r @ b == 0
assert a @ a == 25 == proj @ proj + r @ r == 16 + 9

# AI 拓展 §1: q . k = ||k|| * comp_k(q); a longer key with a smaller projection can score higher
rng = np.random.default_rng(0)
q, k = rng.standard_normal(8), rng.standard_normal(8)
assert np.isclose(q @ k, np.linalg.norm(k) * (q @ k / np.linalg.norm(k)))
q2 = np.array([1.0, 0.0])
k_short, k_long = np.array([1.0, 0.0]), np.array([1.5, 3.0])
comp_short, comp_long = q2 @ k_short / np.linalg.norm(k_short), q2 @ k_long / np.linalg.norm(k_long)
assert comp_long < comp_short and q2 @ k_long > q2 @ k_short

# AI 拓展 §3: Gram-Schmidt on {[1, 1], [1, 0]}
b1, bb2 = np.array([1.0, 1.0]), np.array([1.0, 0.0])
q1 = b1 / np.linalg.norm(b1)
assert np.allclose(q1, [0.7071, 0.7071], atol=5e-5)
assert np.isclose(bb2 @ q1, 1 / np.sqrt(2))
assert np.allclose((bb2 @ q1) * q1, [0.5, 0.5])
r2 = bb2 - (bb2 @ q1) * q1
assert np.allclose(r2, [0.5, -0.5])
assert np.isclose(r2[0] * q1[0], 0.3536, atol=5e-5) and np.isclose(r2 @ q1, 0)
assert np.isclose(np.linalg.norm(r2), np.sqrt(0.5)) and np.isclose(np.sqrt(0.5), 0.7071, atol=5e-5)
qq2 = r2 / np.linalg.norm(r2)
assert np.allclose(qq2, [0.7071, -0.7071], atol=5e-5)
u2 = np.array([-1.0, 1.0]) / np.sqrt(2)  # Problem 13's rotated basis vector
assert np.allclose(qq2, -u2)

# Concept erasure: the cleaned vector has no component along b
assert np.isclose((a - proj) @ b, 0)

print("p11 ok")
