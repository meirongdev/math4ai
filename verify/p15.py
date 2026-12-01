"""Problem 15: which vector is closer to the origin (chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)."""
import math

import numpy as np

u = np.array([2.0, -1.0, 2.0, 0.0])
v = np.array([1.0, 1.0, 1.0, 1.0])
L1 = lambda x: np.abs(x).sum()
L2 = np.linalg.norm

# Step 1-5: v is closer under both L2 and L1
assert u @ u == 9 and L2(u) == 3.0
assert v @ v == 4 and L2(v) == 2.0
assert L1(u) == 5 and L1(v) == 4
assert L2(v) < L2(u) and L1(v) < L1(u)

# Step 7: ||x||_2 <= ||x||_1 <= sqrt(n) ||x||_2 and the L1/L2 ratio
assert 3 <= 5 <= 2 * 3 and 2 <= 4 <= 2 * 2
assert np.isclose(L1(u) / L2(u), 1.667, atol=5e-4) and L1(v) / L2(v) == 2

# Step 8: angle between u and v
assert u @ v == 3
cos = u @ v / (L2(u) * L2(v))
assert cos == 0.5 and np.isclose(math.degrees(math.acos(cos)), 60)

# AI 拓展 §1: L0 / L1 / L2 / Linf table; a and b disagree between L1 and L2
a = np.array([3.0, 0, 0, 0])
b = np.array([2.0, 2, 0, 0])
for x, l0, l1, l2, linf in [(u, 3, 5, 3, 2), (v, 4, 4, 2, 1), (a, 1, 3, 3, 3), (b, 2, 4, 2.83, 2)]:
    assert np.count_nonzero(x) == l0 and L1(x) == l1 and np.isclose(L2(x), l2, atol=5e-3) and np.abs(x).max() == linf
assert L1(a) < L1(b) and L2(b) < L2(a)
assert L1(b) == L1(v) and L2(v) < L2(b)

# AI 拓展 §2: Var(w.x) = ||w||^2 for uncorrelated, zero-mean, unit-variance inputs
rng = np.random.default_rng(0)
X = rng.standard_normal((200000, 4))
assert np.isclose((X @ u).var(), 9, rtol=0.02) and np.isclose((X @ v).var(), 4, rtol=0.02)
# ten layers of the idealized "variance x g" model
assert np.isclose(9.0**10, 3.5e9, rtol=0.02) and np.isclose(4.0**10, 1.0e6, rtol=0.05)
assert np.isclose(0.25**10, 9.5e-7, rtol=0.01)
# Var(q.k) = d_k, so d_k = 64 gives std 8
Q, K = rng.standard_normal((50000, 64)), rng.standard_normal((50000, 64))
assert np.isclose((Q * K).sum(1).std(), 8, rtol=0.02)
softmax = lambda s: np.exp(s - s.max()) / np.exp(s - s.max()).sum()
assert np.allclose(softmax(np.array([8.0, 0.0])), [0.99966, 0.00034], atol=5e-6)
assert np.allclose(softmax(np.array([1.0, 0.0])), [0.731, 0.269], atol=5e-4)

# AI 拓展 §3: E||w||^2 = n_in * sigma^2; 10-layer ReLU net, width 200, averaged over seeds
assert np.isclose(2.0**-10, 0.00098, atol=5e-6)
for s2, lo, hi in [(1, 0.0005, 0.0015), (2, 0.6, 1.2)]:
    vals = []
    for seed in range(50):
        r = np.random.default_rng(seed)
        h = r.standard_normal(200)
        for _ in range(10):
            h = np.maximum((r.standard_normal((200, 200)) * np.sqrt(s2 / 200)) @ h, 0)
        vals.append((h**2).mean())
    assert lo < np.mean(vals) < hi
# He init for n_in = 4: E||w||^2 = 2, ||w|| ~ 1.41
assert np.isclose(np.sqrt(2), 1.41, atol=5e-3)
# an all-ones vector in n dims has L2 norm sqrt(n)
assert L2(np.ones(4)) == 2 and L2(np.ones(100)) == 10

# AI 拓展 §4: normalization undoes a positive rescaling of the previous layer, a negative one flips the sign
W = rng.standard_normal((6, 4))
x = rng.standard_normal(4)
ln = lambda z: (z - z.mean()) / z.std()
assert np.allclose(ln((3.0 * W) @ x), ln(W @ x))
assert np.allclose(ln((-3.0 * W) @ x), -ln(W @ x))

print("p15 ok")
