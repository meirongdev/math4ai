"""Problem 6: normalizing to unit length (chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)."""
import numpy as np

x = np.array([6.0, 0.0, 8.0])
d = 3

# Steps 1-3
n = np.linalg.norm(x)
assert n == 10
u = x / n
assert np.allclose(u, [0.6, 0, 0.8]) and np.isclose(np.linalg.norm(u), 1)
assert np.allclose(10 * u, x)

# 概念入门 §2: mean, std, RMS and RMS^2 = mu^2 + sigma^2
mu, sd = x.mean(), x.std()
rms = np.sqrt(np.mean(x**2))
assert np.isclose(mu, 14 / 3) and np.isclose(mu, 4.667, atol=5e-4)
assert np.isclose(sd, 3.399, atol=5e-4)
assert np.isclose(rms, np.sqrt(100 / 3)) and np.isclose(rms, 5.774, atol=5e-4)
assert np.isclose(rms, n / np.sqrt(d)) and np.isclose(rms**2, mu**2 + sd**2)

# AI 拓展 §1: normalizing one sample does not fix feature scales
s = np.array([1.8, 50000.0])
su = s / np.linalg.norm(s)
assert np.isclose(su[0], 0.000036, atol=5e-7) and np.isclose(su[1], 1.0)

# AI 拓展 §2: RMSNorm = sqrt(d) * u; LayerNorm has mean 0 and norm sqrt(d)
rmsn = x / rms
assert np.allclose(rmsn, [1.039, 0, 1.386], atol=5e-4) and np.allclose(rmsn, np.sqrt(d) * u)
assert np.allclose(x - mu, [1.333, -4.667, 3.333], atol=5e-4)
ln = (x - mu) / sd
assert np.allclose(ln, [0.392, -1.373, 0.981], atol=5e-4)
assert np.isclose(ln.mean(), 0) and np.isclose(np.linalg.norm(ln), np.sqrt(3))
assert np.isclose(np.sqrt(3), 1.732, atol=5e-4)

# AI 拓展 §4: keepdims vs silent column-wise division
X = np.array([[6.0, 0.0, 8.0], [3.0, 4.0, 0.0], [0.0, 0.0, 2.0]])
assert np.allclose(np.linalg.norm(X, axis=1), [10, 5, 2])
assert np.allclose(X / np.linalg.norm(X, axis=1, keepdims=True), [[0.6, 0, 0.8], [0.6, 0.8, 0], [0, 0, 1]])
assert np.allclose(X / np.linalg.norm(X, axis=1), [[0.6, 0, 4], [0.3, 0.8, 0], [0, 0, 1]])

# AI 拓展 §5: dividing by the sum is not a unit vector
xs = x / x.sum()
assert np.allclose(xs, [0.429, 0, 0.571], atol=5e-4)
assert np.isclose(np.linalg.norm(xs), 0.714, atol=5e-4)

print("p06 ok")
