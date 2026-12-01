"""Problem 21: dot product with negative weights — sign, obtuse angle, supplementary angle."""
import math
import numpy as np

x = np.array([3.0, 2.0])
w = np.array([-2.0, -1.0])
deg = np.degrees

# Concept §1: positive / negative parts, w = [1.5, -0.5, -1], x = [2, 1, 3]
w0, x0 = np.array([1.5, -0.5, -1.0]), np.array([2.0, 1.0, 3.0])
wp, wn = np.maximum(w0, 0), np.maximum(-w0, 0)
assert np.allclose(wp, [1.5, 0, 0]) and np.allclose(wn, [0, 0.5, 1])
assert np.isclose(wp @ x0, 3) and np.isclose(wn @ x0, 3.5) and np.isclose(w0 @ x0, -0.5)

# Step 1: terms -6, -2, dot -8; first term is 75 %
assert np.allclose(x * w, [-6, -2]) and x @ w == -8
assert np.isclose(6 / 8, 0.75)

# Step 3: norms, cosine, angle, determinant check
nx, nw = np.linalg.norm(x), np.linalg.norm(w)
assert np.isclose(nx, 3.606, atol=5e-4) and np.isclose(nw, 2.236, atol=5e-4)
cos = (x @ w) / (nx * nw)
assert np.isclose(math.sqrt(65), 8.062, atol=5e-4) and np.isclose(cos, -0.99228, atol=5e-6)
theta = deg(np.arccos(cos))
assert np.isclose(theta, 172.87, atol=5e-3)
assert round(deg(np.arccos(-0.99228)), 2) == 172.88   # so the article uses arccos(-8/sqrt(65)), not the rounded cosine
det = x[0] * w[1] - x[1] * w[0]
assert det == 1 and np.isclose(deg(np.arctan2(det, x @ w)), theta)
assert (x @ w) ** 2 + det ** 2 == 65 == 13 * 5
assert np.isclose(deg(np.arctan(0.5)), 26.57, atol=5e-3)
# rounding the cosine first: 172.75, about 0.13 deg too small; 0.001 in cos ~ 0.46 deg here
assert np.isclose(deg(np.arccos(-0.992)), 172.75, atol=5e-3)
assert np.isclose(theta - deg(np.arccos(-0.992)), 0.13, atol=5e-3)
assert np.isclose(deg(0.001 / math.sin(math.radians(theta))), 0.46, atol=5e-3)

# Step 4: lower bound, projection, residual, supplementary angle
assert np.isclose(8 / math.sqrt(65), 0.992, atol=5e-4)          # 99.2 %
comp = (x @ w) / nw
proj = (x @ w) / (w @ w) * w
r = x - proj
assert np.isclose(comp, -3.578, atol=5e-4)
assert np.allclose(proj, [3.2, 1.6]) and np.allclose(r, [-0.2, 0.4]) and np.isclose(r @ w, 0)
assert np.isclose(comp ** 2, 12.8) and np.isclose(r @ r, 0.2) and np.isclose(12.8 + 0.2, 13)
assert np.isclose(12.8 / 13, 0.985, atol=5e-4)
assert np.isclose(np.linalg.norm(r), 0.447, atol=5e-4)
assert np.isclose(np.linalg.norm(r), nx * math.sin(math.radians(theta)))
assert x @ -w == 8 and np.isclose(180 - theta, 7.13, atol=5e-3)

# Step 5: sign tables
for wv, dot in [([-2, -1], -8), ([2, 1], 8), ([-2, 1], -4), ([2, -1], 4), ([-2, 4], 2)]:
    assert x @ np.array(wv, float) == dot
for xv, dot in [([3, 2], -8), ([1, 4], -6), ([3, -2], -4), ([-3, -2], 8)]:
    assert np.array(xv, float) @ w == dot

# AI §2: bias table, threshold b > 8, activations at z = -8
sig = lambda z: 1 / (1 + math.exp(-z))
for b, s in [(0, 0.000335), (5, 0.0474), (8, 0.5), (10, 0.8808)]:
    assert np.isclose(sig(-8 + b), s, rtol=2e-3)
assert np.isclose(3.578 * 2.236, 8, atol=5e-3) and np.isclose(-comp * nw, 8)
gelu = -8 * 0.5 * math.erfc(8 / math.sqrt(2))
assert np.isclose(gelu, -5e-15, rtol=0.1)
assert np.isclose(0.01 * -8, -0.08)
slope = sig(-8) * (1 - sig(-8))
assert np.isclose(slope, 0.000335, rtol=2e-3) and np.isclose(0.25 / slope, 746, atol=1)
assert np.isclose(math.tanh(-8), -0.99999977, atol=5e-9)
assert np.isclose(1 - math.tanh(-8) ** 2, 4.5e-7, rtol=2e-2)
assert np.isclose(math.exp(8), 2981, atol=0.5)
l = np.array([-8.0, -10, -12]); p = np.exp(l) / np.exp(l).sum()
assert np.allclose(p, [0.867, 0.117, 0.016], atol=5e-4)

# AI §4: kernels [1,1,1] vs [-1,0,1]
for patch, s1, s2 in [([.2, .2, .2], .6, 0), ([.9, .9, .9], 2.7, 0), ([0, .5, 1], 1.5, 1),
                      ([1, .5, 0], 1.5, -1), ([.2, .3, .4], .9, .2), ([.7, .8, .9], 2.4, .2)]:
    patch = np.array(patch)
    assert np.isclose(patch.sum(), s1) and np.isclose(patch @ [-1, 0, 1], s2)

# AI §5: gradient conflict and PCGrad
g1, g2 = x, w
for d, (c1, c2) in [(-g1, (-13, 8)), (-(g1 + g2), (-5, 3))]:
    assert np.isclose(g1 @ d, c1) and np.isclose(g2 @ d, c2)
g1p = g1 - (g1 @ g2) / (g2 @ g2) * g2
g2p = g2 - (g2 @ g1) / (g1 @ g1) * g1
assert np.allclose(g1p, [-0.2, 0.4]) and np.allclose(g2p, [-0.154, 0.231], atol=5e-4)
d = g1p + g2p
assert np.allclose(d, [-0.354, 0.631], atol=5e-4)
assert np.isclose(d @ g1, 0.2) and np.isclose(d @ g2, 1 / 13) and np.isclose(1 / 13, 0.077, atol=5e-4)
assert np.isclose(math.sin(math.radians(theta)), 0.124, atol=5e-4)

# AI §6: error amplification near 180 deg, ||x_hat + w_hat||, He init
phi = math.radians(180 - theta)
assert np.isclose(phi, 0.1244, atol=5e-5) and np.isclose(phi ** 2 / 2, 0.0077, atol=5e-5)
assert np.isclose(1 / phi, 8, atol=0.1)
assert np.isclose(abs(cos) - 0.992, 0.00028, atol=5e-6)
assert np.isclose((abs(cos) - 0.992) / phi, 0.0022, atol=5e-5) and np.isclose(deg(0.0022), 0.13, atol=5e-3)
s = np.linalg.norm(x / nx + w / nw)
assert np.isclose(s, 0.124, atol=5e-4) and np.isclose(s, 2 * math.cos(math.radians(theta / 2)))
rng = np.random.default_rng(0)
W = rng.normal(0.0, np.sqrt(2 / 512), size=(512, 512))
assert np.isclose((W < 0).mean(), 0.49996, atol=5e-6)

print("p21 ok")
