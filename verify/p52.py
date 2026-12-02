"""Problem 52: full forward pass through a linear layer and sigmoid activation."""
import numpy as np

x = np.array([2.0, -1.0])
W = np.array([[0.5, 0.3], [0.2, -0.5]])
b = np.array([0.1, -0.2])

assert x.shape == (2,) and W.shape == (2, 2) and b.shape == (2,)

# Step 1: u = W x
u = W @ x
assert np.allclose([0.5 * 2 + 0.3 * (-1), 0.2 * 2 + (-0.5) * (-1)], [0.7, 0.9])
assert np.allclose(u, [0.7, 0.9])

# Step 2: z = u + b and checksum 1^T z = (1^T W) x + 1^T b
z = u + b
assert np.allclose(z, [0.8, 0.7])
col_sum = W.sum(axis=0)
assert np.allclose(col_sum, [0.7, -0.2])
assert np.isclose(col_sum @ x + b.sum(), 1.5) and np.isclose(z.sum(), 1.5)

# Step 3-5: sigmoid activation
exp_neg_z = np.exp(-z)
assert np.allclose(exp_neg_z, [0.4493, 0.4966], atol=5e-5)
assert np.allclose(1.0 + exp_neg_z, [1.4493, 1.4966], atol=5e-5)
a = 1.0 / (1.0 + exp_neg_z)
assert np.allclose(a, [0.6900, 0.6682], atol=5e-5)
assert np.allclose(a, [0.69, 0.67], atol=5e-3)
assert np.isclose(a.sum(), 1.3582, atol=5e-5)

# Step 6: reverse pass with L = 0.5 * ||a - y||^2, y = [1, 0]
y = np.array([1.0, 0.0])
L = 0.5 * np.sum((a - y) ** 2)
assert np.isclose(L, 0.2713, atol=5e-5)
delta_a = a - y
assert np.allclose(delta_a, [-0.3100, 0.6682], atol=5e-5)
sig_prime = a * (1.0 - a)
assert np.allclose(sig_prime, [0.2139, 0.2217], atol=5e-5)
delta_z = delta_a * sig_prime
assert np.allclose(delta_z, [-0.0663, 0.1481], atol=5e-5)
grad_b = delta_z
grad_W = np.outer(delta_z, x)
delta_x = W.T @ delta_z
assert np.allclose(grad_b, [-0.0663, 0.1481], atol=5e-5)
assert np.allclose(grad_W, [[-0.1326, 0.0663], [0.2963, -0.1481]], atol=5e-5)
assert np.allclose(delta_x, [-0.0035, -0.0940], atol=5e-5)

# Verify gradients via central finite differences
eps = 1e-6
def loss_fn(x_, W_, b_):
    a_ = 1.0 / (1.0 + np.exp(-(W_ @ x_ + b_)))
    return 0.5 * np.sum((a_ - y) ** 2)

fd_W = np.zeros_like(W)
for i in range(2):
    for j in range(2):
        dW = np.zeros_like(W)
        dW[i, j] = eps
        fd_W[i, j] = (loss_fn(x, W + dW, b) - loss_fn(x, W - dW, b)) / (2 * eps)
assert np.allclose(fd_W, grad_W, atol=1e-8)

fd_b = np.array([(loss_fn(x, W, b + eps * e) - loss_fn(x, W, b - eps * e)) / (2 * eps) for e in np.eye(2)])
assert np.allclose(fd_b, grad_b, atol=1e-8)

fd_x = np.array([(loss_fn(x + eps * e, W, b) - loss_fn(x - eps * e, W, b)) / (2 * eps) for e in np.eye(2)])
assert np.allclose(fd_x, delta_x, atol=1e-8)

# AI §2: Softmax vs independent Sigmoid on z = [0.8, 0.7]
e_z = np.exp(z - z.max())
sm = e_z / e_z.sum()
assert np.allclose(sm, [0.5250, 0.4750], atol=5e-5) and np.isclose(sm.sum(), 1.0)
assert np.isclose(a[0] + a[1], 1.3582, atol=5e-5)

# AI §3: batch forward and full Jacobian J = diag(sigma'(z)) W
X = np.array([[2.0, -1.0], [0.0, 0.0]])
Z_batch = X @ W.T + b
A_batch = 1.0 / (1.0 + np.exp(-Z_batch))
assert Z_batch.shape == (2, 2) and A_batch.shape == (2, 2)
assert np.allclose(A_batch[0], a)
assert np.allclose(A_batch[1], 1.0 / (1.0 + np.exp(-b)))

J = np.diag(sig_prime) @ W
assert np.allclose(J, [[0.1070, 0.0642], [0.0443, -0.1109]], atol=5e-5)

dx_small = np.array([0.1, 0.0])
a_small_exact = 1.0 / (1.0 + np.exp(-(W @ (x + dx_small) + b)))
a_small_lin = a + J @ dx_small
assert np.allclose(a_small_exact, [0.7006, 0.6726], atol=5e-5)
assert np.allclose(a_small_lin, [0.7007, 0.6726], atol=5e-5)

dx_large = np.array([5.0, 0.0])
a_large_exact = 1.0 / (1.0 + np.exp(-(W @ (x + dx_large) + b)))
a_large_lin = a + J @ dx_large
assert np.allclose(a_large_exact, [0.9644, 0.8455], atol=5e-5)
assert np.allclose(a_large_lin, [1.2247, 0.8899], atol=5e-5)

print("p52 ok")
