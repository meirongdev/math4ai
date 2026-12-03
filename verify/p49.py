"""Problem 49: stacking two linear layers (3 -> 2 -> 3) without activation collapses to W'x + b'."""
import numpy as np

W1 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]])        # (2, 3)
b1 = np.array([1.0, -1.0])
W2 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])       # (3, 2)
b2 = np.array([0.0, 2.0, 1.0])
x = np.array([2.0, 1.0, -1.0])

# Steps 1-5: shapes
assert W1.shape == (2, 3) and W2.shape == (3, 2) and (W2 @ W1).shape == (3, 3)
assert (W2 @ b1 + b2).shape == (3,)

# Step 6: layer by layer vs. merged
assert np.allclose(W1 @ x, [1, 2])
z1 = W1 @ x + b1
assert np.allclose(z1, [2, 1])
assert np.allclose(W2 @ z1, [2, 1, 3])
z2 = W2 @ z1 + b2
assert np.allclose(z2, [2, 3, 4])
Wp = W2 @ W1
bp = W2 @ b1 + b2
assert np.allclose(Wp, [[1, 0, 1], [0, 1, -1], [1, 1, 0]])
assert np.allclose(W2 @ b1, [1, -1, 0]) and np.allclose(bp, [1, 1, 1])
assert np.allclose(Wp @ x, [1, 2, 3]) and np.allclose(Wp @ x + bp, z2)
rng = np.random.default_rng(0)
for _ in range(100):                                       # holds for every input
    v = rng.standard_normal(3)
    assert np.allclose(W2 @ (W1 @ v + b1) + b2, Wp @ v + bp)

# Step 7: rank 2, null direction n, output plane u . z2 = 1
assert np.isclose(np.linalg.det(Wp), 0) and np.linalg.matrix_rank(Wp) == 2
# det by cofactor expansion along row 1: 1*(1*0 - (-1)*1) - 0 + 1*(0*1 - 1*1) = 1 - 1 = 0
assert 1 * (1 * 0 - (-1) * 1) - 0 + 1 * (0 * 1 - 1 * 1) == 0
n = np.array([-1.0, 1.0, 1.0])
assert np.allclose(W1 @ n, 0) and np.allclose(Wp @ n, 0)
assert np.allclose(x + n, [1, 2, 0]) and np.allclose(Wp @ (x + n) + bp, [2, 3, 4])
u = np.array([1.0, 1.0, -1.0])
assert np.allclose(u @ W2, 0) and np.allclose(u @ Wp, 0)
assert np.isclose(u @ bp, 1) and np.isclose(u @ z2, 1)            # 2 + 3 - 4 = 1
assert np.allclose(Wp[2], Wp[0] + Wp[1])                          # row 3 = row 1 + row 2
for _ in range(100):
    v = rng.standard_normal(3)
    assert np.isclose(u @ (Wp @ v + bp), 1)
assert not np.isclose(u @ np.zeros(3), 1)                         # cannot output 0
# Step 7 diagram: x - n, x, x + n share z1 = [2, 1]; two more inputs land on the plane
assert np.allclose(x - n, [3, 0, -2])
for v in (x - n, x, x + n):
    assert np.allclose(W1 @ v + b1, [2, 1]) and np.allclose(W2 @ (W1 @ v + b1) + b2, [2, 3, 4])
for v, z1_v, z2_v in (([0, 0, 0], [1, -1], [1, 1, 1]), ([1, 0, 0], [2, -1], [2, 1, 2])):
    v = np.array(v, dtype=float)
    assert np.allclose(W1 @ v + b1, z1_v) and np.allclose(W2 @ (W1 @ v + b1) + b2, z2_v)
    assert np.isclose(u @ np.array(z2_v), 1)
assert np.linalg.matrix_rank(np.eye(3)) == 3                      # cannot represent I_3

# Step 8: parameters vs. degrees of freedom
stack = W1.size + b1.size + W2.size + b2.size
assert (W1.size, b1.size, W2.size, b2.size) == (6, 2, 6, 3) and stack == 17
assert 3 * 3 + 3 == 12
dof_rank = lambda m, n, r: r * (m + n - r)
assert dof_rank(3, 3, 2) == 8 and dof_rank(3, 3, 3) == 9 and dof_rank(3, 3, 2) + 3 == 11
assert 2 * (3 + 3) - 2 * 2 == 8 and 17 - 11 == 6 == 2 * 2 + 2
# numerical check: Jacobian of (W1, b1, W2, b2) -> (W', b') has rank 11 at a random point
def merged(theta):
    A = theta[:6].reshape(2, 3); c = theta[6:8]; B = theta[8:14].reshape(3, 2); d = theta[14:17]
    return np.concatenate([(B @ A).ravel(), B @ c + d])
theta = rng.standard_normal(17)
eps = 1e-6
J = np.column_stack([(merged(theta + eps * e) - merged(theta - eps * e)) / (2 * eps) for e in np.eye(17)])
assert J.shape == (12, 17) and np.linalg.matrix_rank(J, tol=1e-6) == 11
# reparametrisation: W2 G^-1, G W1, G b1 gives the same (W', b')
G = np.array([[2.0, 1.0], [0.0, 3.0]])
Gi = np.linalg.inv(G)
assert np.allclose((W2 @ Gi) @ (G @ W1), Wp) and np.allclose((W2 @ Gi) @ (G @ b1) + b2, bp)

# AI §1: attention scores x_i^T (W_Q^T W_K) x_j, rank <= d_k; merge cost
d, dk = 4096, 128
assert 2 * d * dk == 1_048_576 and d * d == 16_777_216 and d * d // (2 * d * dk) == 16
WQ, WK = rng.standard_normal((8, 32)), rng.standard_normal((8, 32))   # d_k = 8, d = 32
xi, xj = rng.standard_normal(32), rng.standard_normal(32)
assert np.isclose((WQ @ xi) @ (WK @ xj), xi @ (WQ.T @ WK) @ xj)
assert np.linalg.matrix_rank(WQ.T @ WK) == 8
assert 3 * 3 == 9 and 2 * (3 + 3) == 12 and 9 < 12                   # merged 9 MACs vs. stacked 12

# AI §2: scalar deep linear model f = w2 w1 x, L = (w1 w2 - 1)^2 / 2, lr 0.1
H = np.array([[0.0, -1.0], [-1.0, 0.0]])                              # Hessian at the origin
assert np.allclose(np.linalg.eigvalsh(H), [-1, 1])
lr = 0.1
w, steps1 = 1e-4, 0
while abs(w - 1) >= 0.01:
    w -= lr * (w - 1); steps1 += 1
a = bb = 0.01; steps2 = 0; hist = []
while abs(a * bb - 1) >= 0.01:
    hist.append(0.5 * (a * bb - 1) ** 2)
    p = a * bb
    a, bb = a - lr * (p - 1) * bb, bb - lr * (p - 1) * a
    steps2 += 1
assert steps1 == 44 and steps2 == 69
assert np.isclose(hist[0], 0.4999, atol=5e-5) and np.isclose(hist[30], 0.4708, atol=5e-5)
assert np.isclose(hist[40], 0.3414, atol=5e-5) and np.isclose(hist[60], 0.0024, atol=5e-5)

# AI §3: what does not break the collapse
mask = np.array([1.0, 0.0])                                           # one dropout mask (scale 1/(1-p) omitted)
assert np.allclose(W2 @ (mask * (W1 @ x + b1)) + b2, (W2 @ np.diag(mask) @ W1) @ x + W2 @ (mask * b1) + b2)
g, beta, mu, var = np.array([2.0, 0.5]), np.array([0.1, -0.2]), np.array([0.3, 0.4]), np.array([4.0, 1.0])
bn = lambda h: g * (h - mu) / np.sqrt(var) + beta                     # eval-mode BatchNorm: affine
S = np.diag(g / np.sqrt(var))
assert np.allclose(W2 @ bn(W1 @ x + b1) + b2, (W2 @ S @ W1) @ x + W2 @ (S @ (b1 - mu) + beta) + b2)
# residual: x + W2 W1 x = (I + W2 W1) x
assert np.allclose(x + Wp @ x, (np.eye(3) + Wp) @ x)
# ReLU breaks it: additivity test fails
F = lambda v: W2 @ np.maximum(W1 @ v + b1, 0) + b2
y = np.array([-3.0, 0.5, 2.0])
assert not np.allclose(F(x + y), F(x) + F(y) - F(np.zeros(3)))
L = lambda v: W2 @ (W1 @ v + b1) + b2
assert np.allclose(L(x + y), L(x) + L(y) - L(np.zeros(3)))

print("p49 ok")
