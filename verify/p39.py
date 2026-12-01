"""Problem 39: linear layer z = Wx + b — shapes, parameter counts, bias trick."""
import numpy as np

n, m = 3, 2

# Step 1: shapes (m x n)(n x 1) + (m x 1) = (m x 1)
W = np.zeros((m, n)); x = np.zeros((n, 1)); b = np.zeros((m, 1))
assert (W @ x + b).shape == (2, 1)

# Step 2-3: 6 weights + 2 biases = 8 parameters
assert W.size == 6 and b.size == 2 and W.size + b.size == 8

# Step 5: general rule n*m + m = m(n+1); bias=False gives n*m
params = lambda n, m: n * m + m
assert params(3, 2) == 2 * (3 + 1) == 8

# Step 6: numbers from Problem 34 plus bias, checked with the augmented matrix
W = np.array([[0.5, -0.3, 0.8], [0.2, 0.7, -0.1]])
x = np.array([2.0, -1.0, 3.0]); b = np.array([0.1, -0.4])
assert np.allclose(W @ x, [3.7, -0.6])
z = W @ x + b
assert np.allclose(z, [3.8, -1.0])
W_aug = np.column_stack([W, b]); x_aug = np.append(x, 1.0)
assert W_aug.shape == (2, 4) and W_aug.size == 8
assert np.allclose(W_aug @ x_aug, z)

# Concept §3 and AI §1: nn.Linear(512, 256)
assert 512 * 256 == 131_072 and params(512, 256) == 131_328
assert np.isclose(256 / 131_328 * 100, 0.195, atol=5e-4)
assert np.isclose(131_328 * 4 / 1024, 513.00) and np.isclose(131_328 * 2 / 1024, 256.50)

# AI §2: LLaMA-7B SwiGLU FFN (gate, up, down), no bias
assert 3 * 4096 * 11008 == 135_266_304

print("p39 ok")
