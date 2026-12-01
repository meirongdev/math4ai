"""Problem 25: cosine similarity — dot product over the product of norms, scale invariance."""
import math
import numpy as np

a = np.array([2.0, 1.0])
b = np.array([1.0, 2.5])
deg = np.degrees

# Steps 1-4: dot, norms, product, cosine
assert a @ b == 4.5
na, nb = np.linalg.norm(a), np.linalg.norm(b)
assert np.isclose(na, 2.236068, atol=5e-7) and np.isclose(nb, 2.692582, atol=5e-7)
assert np.isclose(nb, math.sqrt(29) / 2)
assert np.isclose(na * nb, math.sqrt(36.25)) and np.isclose(na * nb, 6.020797, atol=5e-7)
cos = (a @ b) / (na * nb)
assert np.isclose(cos, 0.747409, atol=5e-7) and round(cos, 4) == 0.7474
# rounding the norms to 3 decimals first gives 0.7473, not 0.7474
assert np.isclose(2.236 * 2.693, 6.021548) and np.isclose(4.5 / 6.021548, 0.747316, atol=5e-7)
assert round(4.5 / (2.236 * 2.693), 4) == 0.7473

# Step 5: angle and direction-angle check
theta = np.arccos(cos)
assert np.isclose(theta, 0.72664, atol=5e-6) and np.isclose(deg(theta), 41.6335, atol=5e-5)
alpha, beta = deg(np.arctan2(1, 2)), deg(np.arctan2(2.5, 1))
assert np.isclose(alpha, 26.5651, atol=5e-5) and np.isclose(beta, 68.1986, atol=5e-5)
assert np.isclose(beta - alpha, deg(theta))
assert np.isclose(1 / math.sqrt(768), 0.036, atol=5e-4)

# Step 6: scaling a by 10 changes the dot product and distance, not the cosine
a10 = 10 * a
assert a10 @ b == 45
assert np.isclose(np.linalg.norm(a - b), 1.803, atol=5e-4) and np.isclose(np.linalg.norm(a10 - b) ** 2, 417.25)
assert np.isclose(np.linalg.norm(a10 - b), 20.427, atol=5e-4)
assert np.isclose(np.linalg.norm(a10 - b) / np.linalg.norm(a - b), 11.3, atol=0.05)
assert np.isclose(math.sqrt(500 * 7.25), math.sqrt(3625)) and np.isclose(math.sqrt(3625), 60.20797, atol=5e-6)
assert np.isclose(45 / math.sqrt(3625), cos)

# Step 7: unit vectors and chord length sqrt(2 - 2 cos)
ah, bh = a / na, b / nb
assert np.allclose(ah, [0.8944, 0.4472], atol=5e-5) and np.allclose(bh, [0.3714, 0.9285], atol=5e-5)
assert np.isclose(0.8944 * 0.3714, 0.3322, atol=5e-5) and np.isclose(0.4472 * 0.9285, 0.4152, atol=5e-5)
assert np.isclose(ah @ bh, cos)
assert np.isclose(0.5230 ** 2 + 0.4813 ** 2, 0.5052, atol=5e-5)
assert np.isclose(np.linalg.norm(ah - bh), 0.7108, atol=5e-5)
assert np.isclose(2 - 2 * 0.747409, 0.505182) and np.isclose(math.sqrt(2 - 2 * cos), np.linalg.norm(ah - bh))

# Concept §3: cos 10 deg, cos 20 deg
assert np.isclose(math.cos(math.radians(10)), 0.9848, atol=5e-5) and np.isclose(math.cos(math.radians(20)), 0.9397, atol=5e-5)

# AI §2: 10 million 768-dim vectors -> 7.68e9 multiply-adds per query, doubled by recomputing norms
assert 768 * 10 ** 7 == 7_680_000_000
q, D = np.array([3.0, 1.0]), np.array([[1.0, 2.5], [2.0, 1.0], [-1.0, 0.0], [0.5, 0.5]])
Du = D / np.linalg.norm(D, axis=1, keepdims=True)
qu = q / np.linalg.norm(q)
assert np.array_equal(np.argsort(-(Du @ q)), np.argsort(-(Du @ qu)))   # normalizing q keeps the ranking
assert np.allclose(np.sum((qu - Du) ** 2, axis=1), 2 - 2 * Du @ qu)

# AI §4: 1.0000000000000002 is out of arccos's domain; clipping fixes it
bad = 1.0000000000000002
with np.errstate(invalid="ignore"):
    assert np.isnan(np.arccos(bad))
try:
    math.acos(bad); raise AssertionError
except ValueError:
    pass
assert np.degrees(np.arccos(np.clip(bad, -1, 1))) == 0.0
zero = np.zeros(2)
assert (zero @ b) / max(0.0 * nb, 1e-8) == 0 and (zero @ b) / (0.0 * nb + 1e-8) == 0

# AI §5: batch cosine matrix
Q = np.array([[2.0, 1.0], [0.0, 3.0]])
Dm = np.array([[1.0, 2.5], [2.0, 1.0], [-1.0, 0.0]])
Qu = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
Dmu = Dm / np.maximum(np.linalg.norm(Dm, axis=1, keepdims=True), 1e-12)
assert np.allclose(Qu @ Dmu.T, [[0.7474, 1.0, -0.8944], [0.9285, 0.4472, 0.0]], atol=5e-5)

# AI §6: cosine distance breaks the triangle inequality (0, 45, 90 degrees)
dcos = lambda t: 1 - math.cos(math.radians(t))
assert np.isclose(dcos(90), 1) and np.isclose(2 * dcos(45), 0.586, atol=5e-4) and dcos(90) > 2 * dcos(45)

print("p25 ok")
