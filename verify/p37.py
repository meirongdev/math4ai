"""Problem 37: matrix times the zero vector (chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md)."""
import numpy as np

W = np.array([[2.0, 3.0], [4.0, 1.0]])
zero = np.zeros(2)

# Step 1-5
assert 2 * 0 + 3 * 0 == 0 and 4 * 0 + 1 * 0 == 0
assert np.array_equal(W @ zero, [0, 0])
for M in (np.array([[-9, 100], [0.5, 7]]), np.zeros((2, 2)), np.random.default_rng(0).normal(size=(5, 2))):
    assert np.array_equal(M @ zero, np.zeros(M.shape[0]))

# Concept section 2: sigmoid(0) = 0.5, softmax of zeros is uniform
assert 1 / (1 + np.exp(-0.0)) == 0.5
assert np.allclose(np.exp(np.zeros(4)) / np.exp(np.zeros(4)).sum(), 0.25)


# Step 6: two-layer net, x = 0, W2 = [1, -2], y = 1, L = (yhat - 1)^2 / 2
def grads(act, dact, x, W1, W2, y):
    z1 = W1 @ x
    a1 = act(z1)
    yhat = W2 @ a1
    e = yhat - y
    dW2 = e * a1
    da1 = W2 * e
    dz1 = da1 * dact(z1)
    return dW2, np.outer(dz1, x), W1.T @ dz1, dz1


x = np.zeros(2)
W2 = np.array([1.0, -2.0])
dW2, dW1, dx, dz1 = grads(np.tanh, lambda z: 1 - np.tanh(z) ** 2, x, W, W2, 1.0)
assert np.allclose(W2 * -1, [-1, 2]) and np.allclose(dz1, [-1, 2])
assert np.allclose(dW2, 0) and np.allclose(dW1, 0)
assert np.allclose(W.T, [[2, 4], [3, 1]]) and np.allclose(dx, [6, -1])
relu = lambda z: np.maximum(z, 0)
drelu = lambda z: (z > 0).astype(float)                # framework convention ReLU'(0) = 0
dW2, dW1, dx, dz1 = grads(relu, drelu, x, W, W2, 1.0)
assert np.allclose(dz1, 0) and np.allclose(dx, 0) and np.allclose(dW1, 0)

# Experiment B: W1 = 0 with sigmoid, x = [1, 2], target 2
sig = lambda z: 1 / (1 + np.exp(-z))
dsig = lambda z: sig(z) * (1 - sig(z))
xs = np.array([1.0, 2.0])
_, dW1_same, _, _ = grads(sig, dsig, xs, np.zeros((2, 2)), np.array([1.0, 1.0]), 2.0)
assert np.allclose(dW1_same, [[-0.25, -0.5], [-0.25, -0.5]])            # equal outgoing weights -> equal rows
_, dW1_diff, _, _ = grads(sig, dsig, xs, np.zeros((2, 2)), np.array([1.0, -2.0]), 2.0)
assert np.allclose(dW1_diff, [[-0.625, -1.25], [1.25, 2.5]])            # different outgoing weights -> rows differ

# Experiment C: LoRA with B = 0, A random-ish
A = np.array([[0.5, -0.3]])
B = np.zeros((2, 1))
y = (np.eye(2) + B @ A) @ xs
g = y - np.array([2.0, 1.0])                  # dL/dy for L = sum((y - t)^2) / 2
assert np.allclose(A @ xs, [-0.1])
assert np.allclose(np.outer(g, A @ xs), [[0.1], [-0.1]])   # dL/dB
assert np.allclose(B.T @ np.outer(g, xs), [[0, 0]])         # dL/dA = B^T g x^T

print("p37 ok")
