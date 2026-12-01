"""Problem 24: compare two dot products — difference vector, cosine vs dot, margin, training step."""
import math
import numpy as np

x = np.array([3.0, 5.0])
wA, wB = np.array([0.6, 0.4]), np.array([-0.2, 0.9])
W = np.vstack([wA, wB])
deg = np.degrees

# Steps 1-3: z_A = 3.8, z_B = 3.9, d = w_B - w_A, d.x = 0.1
zA, zB = x @ wA, x @ wB
assert np.isclose(zA, 3.8) and np.isclose(zB, 3.9) and np.allclose(W @ x, [3.8, 3.9])
d = wB - wA
assert np.allclose(d, [-0.8, 0.5]) and np.isclose(x @ d, 0.1) and np.isclose(zB - zA, 0.1)

# Step 4: per-feature terms
assert np.allclose(x * wA, [1.8, 2.0]) and np.allclose(x * wB, [-0.6, 4.5]) and np.allclose(x * d, [-2.4, 2.5])

# Step 5: lengths, cosines, angles, projections, normalized weights
nx = np.linalg.norm(x); nA, nB = np.linalg.norm(wA), np.linalg.norm(wB)
assert np.isclose(nx, 5.831, atol=5e-4) and np.isclose(nA, 0.7211, atol=5e-5) and np.isclose(nB, 0.9220, atol=5e-5)
cos = np.array([zA / (nA * nx), zB / (nB * nx)])
assert np.allclose(cos, [0.9037, 0.7255], atol=5e-5)
assert np.allclose(deg(np.arccos(cos)), [25.35, 43.49], atol=5e-3)
assert np.allclose(np.array([zA, zB]) / nx, [0.6517, 0.6688], atol=5e-5)
assert np.allclose([zA / nA, zB / nB], [5.270, 4.230], atol=5e-4)
assert np.isclose(5.831 * 0.7211, 4.205, atol=5e-4)
assert np.isclose(0.85 / 0.52 - 1, 0.63, atol=5e-3)                  # about 63 % longer (squared)
assert np.isclose(0.7211 * 0.9037, 0.652, atol=5e-4) and np.isclose(0.9220 * 0.7255, 0.669, atol=5e-4)

# Direction-angle diagram: 33.69, 57.99 (boundary), 59.04 (x), 102.53; 1 column = 3 deg
angA, angX, angB = (deg(np.arctan2(v[1], v[0])) for v in (wA, x, wB))
angBd = deg(np.arctan(1.6))
assert np.allclose([angA, angBd, angX, angB], [33.69, 57.99, 59.04, 102.53], atol=5e-3)
assert np.isclose(angX - angA, 25.35, atol=5e-3) and np.isclose(angB - angX, 43.49, atol=5e-3)
assert np.isclose(angX - angBd, 1.04, atol=5e-3) and np.allclose([angX, angBd], [59.036, 57.995], atol=5e-4) and np.isclose(angBd + 180, 237.99, atol=5e-3)
assert [2 + round(a / 3) for a in (angA, angBd, angX, angB, 180)] == [13, 21, 22, 36, 62]

# Step 6: boundary x2 = 1.6 x1 and the table of inputs
assert np.isclose(0.8 / 0.5, 1.6) and np.isclose(1.6 * 3, 4.8)
for xv, a, b, m in [([3, 5], 3.8, 3.9, 0.1), ([3, 4.8], 3.72, 3.72, 0), ([3, 4], 3.4, 3.0, -0.4),
                    ([5, 3], 4.2, 1.7, -2.5), ([0, 1], 0.4, 0.9, 0.5), ([1, 0], 0.6, -0.2, -0.8),
                    ([6, 10], 7.6, 7.8, 0.2), ([-3, -5], -3.8, -3.9, -0.1)]:
    assert np.allclose(W @ np.array(xv, float), [a, b]) and np.isclose(np.array(xv, float) @ d, m)
nd = np.linalg.norm(d)
assert np.isclose(nd, 0.9434, atol=5e-5) and np.isclose(0.1 / nd, 0.106, atol=5e-4)

# Step 7: bias, Sigmoid, Softmax, temperature
assert np.isclose(zA + 0.5, 4.3)
sig = lambda t: 1 / (1 + math.exp(-t))
assert np.isclose(sig(3.8), 0.9781, atol=5e-5) and np.isclose(sig(3.9), 0.9802, atol=5e-5)
assert np.isclose(sig(3.9) - sig(3.8), 0.0020, atol=5e-5)
pB = sig(0.1); pA = 1 - pB
assert np.isclose(pB, 0.525, atol=5e-4) and np.isclose(pA, 0.475, atol=5e-4)
assert np.isclose(sig(0.1 / 0.1), 0.731, atol=5e-4)
gelu = lambda t: t * 0.5 * (1 + math.erf(t / math.sqrt(2)))
assert -1.5 < -0.5 and gelu(-1.5) > gelu(-0.5)        # GELU is not monotone on the negative side

# AI §3: cross-entropy gradient (p_j - y_j) x and one step with eta = 0.1
gA, gB = (pA - 1) * x, (pB - 0) * x
assert np.allclose(gA, [-1.575, -2.625], atol=5e-4) and np.allclose(gB, [1.575, 2.625], atol=5e-4)
# check dL/dz_j = p_j - y_j numerically for L = -ln p_A
L = lambda za, zb: -math.log(math.exp(za) / (math.exp(za) + math.exp(zb)))
h = 1e-6
assert np.isclose((L(zA + h, zB) - L(zA - h, zB)) / (2 * h), pA - 1, atol=1e-6)
assert np.isclose((L(zA, zB + h) - L(zA, zB - h)) / (2 * h), pB, atol=1e-6)
wA2, wB2 = wA - 0.1 * gA, wB - 0.1 * gB
assert np.allclose(wA2, [0.7575, 0.6625], atol=5e-4) and np.allclose(wB2, [-0.3575, 0.6375], atol=5e-4)
assert np.isclose(wA2 @ x, 5.585, atol=5e-4) and np.isclose(wB2 @ x, 2.115, atol=5e-4)
assert np.isclose(0.1 * 0.525 * 34, 1.785) and x @ x == 34

# AI §4: Gaussian noise with sd 0.1 flips the winner about 14.5 % of the time
sd = 0.1 * nd
assert np.isclose(sd, 0.0943, atol=5e-5)
Phi = lambda t: 0.5 * (1 + math.erf(t / math.sqrt(2)))
assert np.isclose(Phi(-0.1 / sd), 0.145, atol=5e-4)
noise = np.random.default_rng(0).normal(0, 0.1, size=(100_000, 2))
assert np.isclose(((x + noise) @ d < 0).mean(), 0.146, atol=5e-4)
assert 3.9 - 3.8 == 0.10000000000000009 and x @ d == 0.09999999999999964

# AI §5: x @ W is the wrong product
assert np.allclose(x @ W, [0.8, 5.7])

print("p24 ok")
