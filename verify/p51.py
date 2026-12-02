"""Problem 51: reading a 3x4 weight matrix as a heatmap — extremes, colour scale, norms, attribution."""
import numpy as np

W = np.array([[0.8, -0.3, 0.5, 0.1],
              [-0.6, 0.9, -0.2, 0.4],
              [0.3, -0.7, 0.6, -0.5]])
assert W.shape == (3, 4)                                       # 3 outputs (rows), 4 inputs (columns)

# Step 2-4: extremes (1-based W_ij = row i, column j)
i, j = np.unravel_index(W.argmax(), W.shape)
assert (i + 1, j + 1) == (2, 2) and W[i, j] == 0.9
i, j = np.unravel_index(W.argmin(), W.shape)
assert (i + 1, j + 1) == (3, 2) and W[i, j] == -0.7
assert W[1, 2] == -0.2                                         # W_23 is -0.2, not -0.7
i, j = np.unravel_index(np.abs(W).argmin(), W.shape)
assert (i + 1, j + 1) == (1, 4) and W[i, j] == 0.1
assert np.isclose(np.abs(W).max(), 0.9)
assert sorted(np.round(W[W < 0], 1)) == [-0.7, -0.6, -0.5, -0.3, -0.2]

# Step 5: symmetric diverging scale t = (w + m) / (2m), m = 0.9
m = np.abs(W).max()
t = lambda w: (w + m) / (2 * m)
assert np.isclose(t(0), 0.5) and np.isclose(t(0.9), 1) and np.isclose(t(-0.7), 0.1111, atol=5e-5)
assert np.isclose(t(0.1), 0.5556, atol=5e-5)

# Step 6: row reading
assert np.allclose(W[1][[1, 0]], [0.9, -0.6]) and np.allclose(W[2][[2, 1, 3]], [0.6, -0.7, -0.5])

# Step 7: ranking and norms
mags = sorted(np.round(np.abs(W).ravel(), 1), reverse=True)
assert mags == [0.9, 0.8, 0.7, 0.6, 0.6, 0.5, 0.5, 0.4, 0.3, 0.3, 0.2, 0.1]
row = np.linalg.norm(W, axis=1); col = np.linalg.norm(W, axis=0)
assert np.allclose((W**2).sum(axis=1), [0.99, 1.37, 1.19])
assert np.allclose(row, [0.9950, 1.1705, 1.0909], atol=5e-5)
assert np.allclose((W**2).sum(axis=0), [1.09, 1.39, 0.65, 0.42])
assert np.allclose(col, [1.0440, 1.1790, 0.8062, 0.6481], atol=5e-5)
assert col.argmax() == 1 and col.argmin() == 3

# Step 8: asymmetric limits vmin = -0.7, vmax = 0.9 put white at 0.1
vmin, vmax = W.min(), W.max()
mid = (vmin + vmax) / 2
assert np.isclose(mid, 0.1)
t2 = lambda w: (w - vmin) / (vmax - vmin)
assert np.isclose(t2(0.1), 0.5) and np.isclose(t2(0), 0.4375)

# AI §1: sensitivity (W) vs. contribution (W * x)
x = np.array([1.0, -1.0, 1.0, 1.0])
C = W * x
assert np.allclose(C, [[0.8, 0.3, 0.5, 0.1], [-0.6, -0.9, -0.2, 0.4], [0.3, 0.7, 0.6, -0.5]])
assert np.allclose(C.sum(axis=1), [1.7, -1.3, 1.1]) and np.allclose(W @ x, [1.7, -1.3, 1.1])
assert np.isclose(C[2, 1], 0.7) and np.isclose(C[1, 1], -0.9)

# AI §2: input 4 with standard deviation 10, others 1
sigma = np.array([1.0, 1.0, 1.0, 10.0])
S = W * sigma
assert np.allclose(S[:, 3], [1.0, 4.0, -5.0])
i, j = np.unravel_index(np.abs(S).argmax(), S.shape)
assert (i + 1, j + 1) == (3, 4) and np.isclose(S[i, j], -5.0)

# AI §3: permuting hidden units leaves the network unchanged
b1 = np.array([0.1, -0.2, 0.05])
W2 = np.array([[1.0, -1.0, 0.5], [0.2, 0.3, -0.4]])
net = lambda A, c, B, v: B @ np.maximum(A @ v + c, 0)
P = np.eye(3)[[2, 1, 0]]                                       # swap hidden units 1 and 3
rng = np.random.default_rng(0)
for _ in range(50):
    v = rng.standard_normal(4)
    assert np.allclose(net(W, b1, W2, v), net(P @ W, P @ b1, W2 @ P.T, v))
assert not np.allclose(P @ W, W)
import math
assert math.factorial(3) == 6                                  # orderings of 3 hidden units
# symmetric (constant) init: identical rows stay identical under any shared update
Wc = np.full((3, 4), 0.2)
assert np.allclose(Wc[0], Wc[1]) and np.allclose(Wc[1], Wc[2])

# Concept §3: default init bound 1/sqrt(n_in) = 0.5; five weights lie outside it
assert 1 / np.sqrt(4) == 0.5
assert sorted(W[np.abs(W) > 0.5].tolist()) == sorted([0.8, -0.6, 0.9, -0.7, 0.6])
# one SGD step: dW_ij = -eta * delta_i * x_j is zero wherever x_j = 0 or delta_i = 0
eta, delta, xs = 0.1, np.array([0.0, -0.5, 0.2]), np.array([1.0, 0.0, 2.0, -1.0])
dW = -eta * np.outer(delta, xs)
assert np.allclose(dW[0], 0) and np.allclose(dW[:, 1], 0) and np.isclose(dW[1, 0], 0.05)

# AI §3: MNIST softmax regression is 10 x 784, a row reshapes to 28 x 28; 4096^2 elements
assert 28 * 28 == 784 and np.zeros((10, 784))[0].reshape(28, 28).shape == (28, 28)
assert 4096 ** 2 == 16_777_216 and round(4096 ** 2 / 1e4) == 1678
assert 4096 ** 2 > 3840 * 2160                                  # more than a 4K screen's pixels

print("p51 ok")
