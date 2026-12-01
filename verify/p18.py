"""Problem 18: dot product in a single neuron (chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)."""
import math

import numpy as np


def sig(z):
    return 1 / (1 + math.exp(-z))


x = np.array([2.0, 3.0, -1.0])
w = np.array([0.5, -0.3, 0.8])
b = 0.5

# Concept §2: exponential facts and the sigmoid table
assert np.isclose(math.exp(-10), 0.0000454, atol=5e-8)
assert np.isclose(math.exp(-0.2), 0.8187, atol=5e-5) and np.isclose(math.exp(0.2), 1.2214, atol=5e-5)
assert np.isclose(math.exp(5), 148.4, atol=0.05) and np.isclose(math.exp(10), 22026, atol=0.5)
for z, s in ((-4, 0.0180), (-2, 0.1192), (-1, 0.2689), (-0.2, 0.4502), (0, 0.5), (1, 0.7311), (2, 0.8808), (4, 0.9820)):
    assert np.isclose(sig(z), s, atol=5e-5)
    assert np.isclose(sig(-z), 1 - sig(z))

# Steps 1-3
assert np.allclose(x * w, [1.0, -0.9, -0.8])
assert np.isclose(x @ w, -0.7)
z = x @ w + b
assert np.isclose(z, -0.2)

# Step 4-5: sigma(-0.2) = 1/2.2214 ~ 0.4502; wrong variants 0.8187 and 0.5498
a = sig(z)
assert np.isclose(1 + math.exp(0.2), 2.2214, atol=5e-5) and np.isclose(a, 0.4502, atol=5e-5)
assert np.isclose(1 / math.exp(0.2), 0.8187, atol=5e-5)
assert np.isclose(1 / (1 + math.exp(-0.2)), 0.5498, atol=5e-5) and np.isclose(1 - a, 0.5498, atol=5e-5)
assert np.isclose(0.5 + z / 4, 0.45)

# Step 6: norms, angle, projection vs threshold, signed distance, output range
nx, nw = np.linalg.norm(x), np.linalg.norm(w)
assert np.isclose(nx, math.sqrt(14)) and np.isclose(nx, 3.7417, atol=5e-5)
assert np.isclose(nw, 0.7 * math.sqrt(2)) and np.isclose(nw, 0.9899, atol=5e-5)
c = (x @ w) / (nx * nw)
assert np.isclose(c, -1 / (2 * math.sqrt(7))) and np.isclose(c, -0.1890, atol=5e-5)
assert np.isclose(math.degrees(math.acos(c)), 100.89, atol=5e-3)
comp, thr = (x @ w) / nw, -b / nw
assert np.isclose(comp, -0.7071, atol=5e-5) and np.isclose(thr, -0.5051, atol=5e-5)
assert np.isclose(comp - thr, z / nw) and np.isclose(z / nw, -0.2020, atol=5e-5)
m = nw * nx
assert np.isclose(m, math.sqrt(13.72)) and np.isclose(m, 3.7041, atol=5e-5)
assert np.isclose(sig(m + b), 0.9853, atol=5e-5) and np.isclose(sig(-m + b), 0.0390, atol=5e-5)
assert np.isclose(0.7 / m, 0.189, atol=5e-4) and np.isclose(0.7 / m, abs(c))

# AI 拓展 §1: contributions and the changes that bring z to 0
assert np.isclose(1.0 + 0.5, 1.5) and np.isclose(-0.9 - 0.8, -1.7)
for i, new in ((0, 2.4), (1, 7 / 3), (2, -0.75)):
    x2 = x.copy(); x2[i] = new
    assert np.isclose(x2 @ w + b, 0)
x12, w12 = np.array([2.0, -1.0, 3.0]), np.array([0.5, 0.8, -0.3])
assert np.isclose(x12 @ w12, -0.7) and np.isclose(x @ w12, 3.7)
assert np.isclose(sig(-0.3), 0.4256, atol=5e-5)

# AI 拓展 §2: other activations at z = -0.2
assert np.isclose(math.tanh(-0.2), -0.1974, atol=5e-5) and np.isclose(2 * sig(-0.4) - 1, math.tanh(-0.2))
assert np.isclose(sig(-0.4), 0.4013, atol=5e-5)
Phi = 0.5 * (1 + math.erf(-0.2 / math.sqrt(2)))
assert np.isclose(Phi, 0.4207, atol=5e-5) and np.isclose(-0.2 * Phi, -0.0841, atol=5e-5)
assert np.isclose(-0.2 * sig(-0.2), -0.0900, atol=5e-5)

# AI 拓展 §3: odds e^z, log-odds; scaling w and b by 10 keeps the distance, z = -2 -> 0.1192
assert np.isclose(a / (1 - a), math.exp(-0.2)) and np.isclose(math.log(a / (1 - a)), -0.2)
assert np.isclose((10 * x @ w + 10 * b) / (10 * nw), z / nw) and np.isclose(sig(10 * z), 0.1192, atol=5e-5)

# AI 拓展 §4: w1 0.5 -> 0.51, slope 0.2475, slope table
assert np.isclose(sig(-0.18), 0.4551, atol=5e-5) and np.isclose(sig(-0.18) - a, 0.00496, atol=5e-6)
assert np.isclose(a * (1 - a), 0.2475, atol=5e-5) and np.isclose(0.2475 * 0.02, 0.00495)
for zz, s in ((0, 0.25), (0.2, 0.2475), (1, 0.1966), (2, 0.1050), (4, 0.0177), (6, 0.0025)):
    assert np.isclose(sig(zz) * (1 - sig(zz)), s, atol=5e-5)
rng = np.random.default_rng(0)
X = rng.standard_normal((200_000, 3))            # uncorrelated, zero mean, unit variance
assert np.isclose((X @ w).std(), nw, rtol=0.01)

# AI 拓展 §5: bias trick
assert np.isclose(np.append(w, b) @ np.append(x, 1), z)

# AI 拓展 §6: batch, LLaMA-7B count, float16 overflow
Xb = np.array([[2.0, 3.0, -1.0], [2.0, -1.0, 3.0], [0.0, 0.0, 0.0]])
Z = Xb @ w + b
assert np.allclose(Z, [-0.2, 4.2, 0.5])
assert np.allclose([sig(t) for t in Z], [0.4502, 0.9852, 0.6225], atol=5e-5)
h, f, L, V = 4096, 11008, 32, 32000
assert 4 * h + 2 * f + h == 42_496
assert np.isclose((4 * h + 2 * f + h) * L + V, 1.4e6, rtol=0.01)
assert np.isclose((4 * h * h + 3 * h * f) * L + V * h, 6.6e9, rtol=0.01)
assert np.isclose(math.log(65504), 11.09, atol=5e-3)
assert np.isclose(3 * 0.5 - 0.7, 0.8)

print("p18 ok")
