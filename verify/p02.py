"""Problem 2: adding two 3D vectors (chapter-01-vector-foundations/02-vector-addition-combining-signals.md)."""
import numpy as np

a = np.array([2, 5, -1])
b = np.array([4, -3, 6])

# Steps 1-4: component-wise sums
c = a + b
assert c.tolist() == [6, 2, 5]
assert (b + a).tolist() == [6, 2, 5]  # commutativity

# Step 5: 2D head-to-tail example
assert (np.array([2, 1]) + np.array([1, 3])).tolist() == [3, 4]

# AI 拓展 §2: average of the two channels
assert np.allclose((a + b) / 2, [3, 1, 2.5])

# AI 拓展 §3: other pairs with the same sum; triangle inequality
assert (np.array([0, 0, 0]) + np.array([6, 2, 5])).tolist() == c.tolist()
assert (np.array([1, 1, 1]) + np.array([5, 1, 4])).tolist() == c.tolist()
na, nb, nc = (np.linalg.norm(v) for v in (a, b, c))
assert np.isclose(na, np.sqrt(30)) and np.isclose(nb, np.sqrt(61)) and np.isclose(nc, np.sqrt(65))
assert np.isclose(na, 5.477, atol=5e-4) and np.isclose(nb, 7.810, atol=5e-4)
assert np.isclose(nc, 8.062, atol=5e-4) and np.isclose(na + nb, 13.287, atol=5e-4)
assert nc < na + nb

# AI 拓展 §4: list concatenation, broadcasting, uint8 overflow
assert [2, 5, -1] + [4, -3, 6] == [2, 5, -1, 4, -3, 6]
assert (a + b.reshape(3, 1)).shape == (3, 3)
assert (np.array([200, 100], dtype=np.uint8) + np.uint8(100)).tolist() == [44, 200]

print("p02 ok")
