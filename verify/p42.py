"""Problem 42: shapes through two layers, linear collapse, cost of merging."""
import numpy as np

x = np.array([1.0, -1.0, 2.0, 0.0])
W1 = np.array([[1, 0, -1, 2], [0, 1, 1, -1], [2, -1, 0, 1]], dtype=float)
W2 = np.array([[1, 2, 0], [-1, 1, 1]], dtype=float)

# Steps 1-4: (3x4)(4x1) -> (3x1), (2x3)(3x1) -> (2x1), W2 W1 is (2x4)
assert W1.shape == (3, 4) and W2.shape == (2, 3) and (W2 @ W1).shape == (2, 4)
assert W1.size == 12 and W2.size == 6

# Step 6: numbers
z1 = W1 @ x; z2 = W2 @ z1; W_eq = W2 @ W1
assert np.allclose(z1, [-1, 1, 3]) and np.allclose(z2, [1, 5])
assert np.allclose(W_eq, [[1, 2, 1, 0], [1, 0, 2, -2]])
assert np.allclose(W_eq @ x, z2)
f = lambda v: W2 @ np.maximum(W1 @ v, 0)
assert np.allclose(np.maximum(z1, 0), [0, 1, 3]) and np.allclose(f(x), [2, 4])
# homogeneity check: f(-x) != -f(x), so no matrix M gives f(x) = M x
assert np.allclose(W1 @ -x, [1, -1, -3]) and np.allclose(f(-x), [1, -1])
assert not np.allclose(f(-x), -f(x))
# W1 @ W2 has incompatible inner dimensions (4 != 2)
try:
    W1 @ W2
    raise AssertionError("W1 @ W2 should fail")
except ValueError:
    pass

# Concept §2: MACs. n -> k -> m with n=4, k=3, m=2
n, k, m = 4, 3, 2
layerwise, merged, one_time = k * (n + m), m * n, m * k * n
assert (layerwise, merged, one_time) == (18, 8, 24)
assert one_time + merged == 32                       # merge then multiply, N = 1
N = 1000
assert layerwise * N == 18_000 and one_time + merged * N == 8_024
# merging pays only when mn < k(n+m); a 4096 -> 64 -> 4096 bottleneck does not
d, r = 4096, 64
assert r * 2 * d == 524_288 and d * d == 16_777_216 and d * d // (2 * r * d) == 32

# Concept §3: rank of the collapsed matrix <= 2, kernel dimension >= 2
assert np.linalg.matrix_rank(W_eq) <= 2

print("p42 ok")
