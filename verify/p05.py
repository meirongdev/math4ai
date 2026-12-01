"""Problem 5: L2 norm (chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)."""
import numpy as np

w = np.array([3.0, 4.0])
v = np.array([1.0, -2.0, 2.0])

# Steps 1-2
assert np.linalg.norm(w) == 5 and np.linalg.norm(v) == 3

# Step 3: norm axioms checked on w
assert np.linalg.norm(2 * w) == 10
b = np.array([-3.0, 0.0])
assert np.linalg.norm(w + b) == 4 and 4 <= 5 + 3

# Step 4: squared norm = dot with itself
assert w @ w == 25 and v @ v == 9

# AI 拓展 §1: weight decay with lambda = 0.01, eta = 0.1
lam, eta = 0.01, 0.1
assert np.isclose(lam / 2 * (w @ w), 0.125)
assert np.allclose(lam * w, [0.03, 0.04])
assert np.isclose(1 - eta * lam, 0.999)
g = np.array([0.7, -0.2])  # any data gradient: the two update forms agree
assert np.allclose(w - eta * (g + lam * w), (1 - eta * lam) * w - eta * g)

# AI 拓展 §2: clip g = [3, 4] to c = 1
g = np.array([3.0, 4.0])
clipped = g * min(1.0, 1.0 / np.linalg.norm(g))
assert np.allclose(clipped, [0.6, 0.8]) and np.isclose(np.linalg.norm(clipped), 1)

# AI 拓展 §3: Cauchy-Schwarz bound reached at x = [0.6, 0.8]
x = np.array([0.6, 0.8])
assert np.isclose(np.linalg.norm(x), 1) and np.isclose(w @ x, 5)
rng = np.random.default_rng(0)
u = rng.normal(size=(1000, 2))
u /= np.linalg.norm(u, axis=1, keepdims=True)
assert np.all(np.abs(u @ w) <= 5 + 1e-12)

# AI 拓展 §4: float16 overflow when squaring
h = np.array([300, 400], dtype=np.float16)
with np.errstate(over="ignore"):
    assert np.isinf(np.linalg.norm(h))
assert np.linalg.norm(h.astype(np.float32)) == 500
assert np.linalg.norm(np.array([[3.0, 4.0], [0.0, 0.0]])) == 5  # Frobenius = flatten

print("p05 ok")
