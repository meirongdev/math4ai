"""Problem 23: reconstruct x from its projection on a unit direction — projection, residual, PCA."""
import math
import numpy as np

x = np.array([4.0, 3.0])
u = np.array([1.0, 0.0])

# Step 1: scalar projection
assert np.linalg.norm(u) == 1 and x @ u == 4
c = x @ u

# Step 2: vector projection, also via the outer-product matrix P
x_hat = c * u
P = np.outer(u, u)
assert np.allclose(x_hat, [4, 0]) and np.allclose(P, [[1, 0], [0, 0]]) and np.allclose(P @ x, x_hat)
assert np.linalg.matrix_rank(P) == 1 and np.isclose(np.linalg.det(P), 0)

# Step 3: residual, orthogonal to u; equals (I - P) x
e = x - x_hat
assert np.allclose(e, [0, 3]) and e @ u == 0 and np.allclose((np.eye(2) - P) @ x, e)

# Step 4: ||e|| = 3, 25 = 16 + 9, 64 % / 36 %
assert np.linalg.norm(e) == 3 and x @ x == 25 == x_hat @ x_hat + e @ e
assert np.isclose(16 / 25, (4 / 5) ** 2) and np.isclose(9 / 25, (3 / 5) ** 2)

# Step 5: non-unit direction, flipped direction, obtuse input, oblique direction
u2 = np.array([2.0, 0.0])
assert np.allclose((x @ u2) * u2, [16, 0]) and np.allclose((x @ u2) / (u2 @ u2) * u2, [4, 0])
assert x @ -u == -4 and np.allclose((x @ -u) * -u, [4, 0]) and np.allclose(np.outer(-u, -u), P)
x_obt = np.array([-4.0, 3.0])
assert np.allclose((x_obt @ u) * u, [-4, 0]) and np.allclose(x_obt - (x_obt @ u) * u, [0, 3])
v = np.array([0.6, 0.8])
cv = x @ v
assert np.isclose(cv, 4.8) and np.allclose(cv * v, [2.88, 3.84])
assert np.allclose(np.outer(v, v), [[0.36, 0.48], [0.48, 0.64]]) and np.allclose(np.outer(v, v) @ x, [2.88, 3.84])
ev = x - cv * v
assert np.allclose(ev, [1.12, -0.84]) and np.isclose(np.linalg.norm(ev), 1.4) and np.isclose(ev @ v, 0)
assert np.isclose(cv ** 2 + ev @ ev, 25) and np.isclose(cv ** 2 / 25, 0.9216)
v2 = np.array([0.8, 0.6])
assert np.isclose(x @ v2, 5) and np.allclose((x @ v2) * v2, x)

# Step 6: other coefficients give larger error, 9 + (c - 4)^2
for cc, err2 in [(3, 10), (4, 9), (5, 10)]:
    r = x - cc * u
    assert np.isclose(r @ r, err2) and np.isclose(r @ r, 9 + (cc - 4) ** 2)
assert np.isclose(math.sqrt(10), 3.162, atol=5e-4)

# Concept §4: idempotence, symmetry, P P_perp = 0
Pp = np.eye(2) - P
assert np.allclose(P @ P, P) and np.allclose(P.T, P) and np.allclose(Pp @ Pp, Pp) and np.allclose(P @ Pp, 0)

# AI §1: k = 1 PCA on centered data
X = np.array([[2.6, 3.2], [3.8, 1.6], [-3.8, -1.6], [-2.6, -3.2]])
mu = X.mean(axis=0); Xc = X - mu
assert np.allclose(mu, 0)
_, S, Vt = np.linalg.svd(Xc, full_matrices=False)
u1 = Vt[0] * np.sign(Vt[0][0])
assert np.allclose(u1, [0.8, 0.6])
Z = Xc @ u1; X_hat = mu + np.outer(Z, u1)
total, kept = np.mean(np.sum(Xc ** 2, axis=1)), np.mean(Z ** 2)
mse = np.mean(np.sum((X - X_hat) ** 2, axis=1))
assert np.isclose(total, 17) and np.isclose(kept, 16) and np.isclose(mse, 1) and np.isclose(kept / total, 0.941, atol=5e-4)
assert np.allclose((X - X_hat) @ u1, 0)
assert np.isclose(1 / 768, 0.0013, atol=5e-5) and np.isclose(math.sqrt(767 / 768), 0.9993, atol=5e-5)
# centering matters: [-3, 10] ... [3, 10]
Y = np.array([[-3, 10], [-1, 10], [1, 10], [3, 10.0]])
assert np.isclose(Y[:, 0].var(), 5) and Y[:, 1].var() == 0
best = np.linalg.eigh(Y.T @ Y)[1][:, -1]
assert np.allclose(abs(best), [0, 1])
assert np.isclose(np.mean(np.sum((Y - np.outer(Y @ best, best)) ** 2, axis=1)), 5)
Yc = Y - Y.mean(axis=0)
assert np.allclose(abs(np.linalg.eigh(Yc.T @ Yc)[1][:, -1]), [1, 0])
# variance is not discriminative information
C = np.array([[-2, -0.5], [2, -0.5], [-2, 0.5], [2, 0.5]])
assert np.isclose(C[:, 0].var(), 4) and np.isclose(C[:, 1].var(), 0.25)

# AI §2: directional ablation leaves zero component along r_hat; repeating changes nothing
rng = np.random.default_rng(0)
r = rng.normal(size=8); r /= np.linalg.norm(r); h = rng.normal(size=8)
abl = lambda v: v - (v @ r) * r
assert np.isclose(abl(h) @ r, 0) and np.allclose(abl(abl(h)), abl(h))

# AI §3: the optimum fixes only the subspace (tied: up to an orthogonal Q; untied: up to invertible C)
U = rng.normal(size=(5, 2)); U, _ = np.linalg.qr(U)
Q, _ = np.linalg.qr(rng.normal(size=(2, 2)))
assert np.allclose((U @ Q) @ (U @ Q).T, U @ U.T) and np.allclose((U @ Q).T @ (U @ Q), np.eye(2))
Cm = rng.normal(size=(2, 2))
W_dec, W_enc = U @ Cm, np.linalg.inv(Cm) @ U.T
assert np.allclose(W_dec @ W_enc, U @ U.T) and not np.allclose(W_dec.T @ W_dec, np.eye(2))
# non-orthogonal dictionary
d1, d2 = np.array([1.0, 0.0]), np.array([0.6, 0.8])
assert np.isclose(d1 @ d2, 0.6)
assert np.allclose((x @ d1) * d1 + (x @ d2) * d2, [6.88, 3.84])
D = np.column_stack([d1, d2])
assert np.allclose(np.linalg.solve(D, x), [1.75, 3.75])

# AI §5: [4, 3] vs [2, 0] along u
assert np.isclose(np.degrees(np.arctan2(3, 4)), 36.87, atol=5e-3)
assert x @ u == 4 and np.array([2.0, 0.0]) @ u == 2

# AI §6: n = 4096, k = 64 -> memory n/k = 64x, compute n/(2k) = 32x
n, k = 4096, 64
assert n * n == 16_777_216 and n * k == 262_144 and 2 * n * k == 524_288
assert n * n / (n * k) == 64 and n * n / (2 * n * k) == 32
assert np.isclose(n * n * k / 1e8, 10.7, atol=0.05)   # extra MACs to build P: about 1.07e9
assert np.isclose(u @ u.T, 1.0)                         # 1-D .T does nothing

print("p23 ok")
