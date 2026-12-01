"""Problem 46: design a 3-input, 2-output linear layer — parameter count, init, memory, FLOPs."""
import numpy as np

n_in, n_out = 3, 2
params = lambda n_in, n_out, bias=True: n_in * n_out + (n_out if bias else 0)

# Step 1-3: 6 weight edges + 2 biases = 8; per neuron 3 + 1 = 4, times 2
weights, biases = n_in * n_out, n_out
assert weights == 6 and biases == 2 and weights + biases == 8
assert n_out * (n_in + 1) == 8

# Step 4: shapes (2 x 3)(3 x 1) + (2 x 1) = (2 x 1)
W = np.zeros((n_out, n_in)); x = np.zeros((n_in, 1)); b = np.zeros((n_out, 1))
assert (W @ x + b).shape == (2, 1) and W.size + b.size == 8

# Step 5: general formula; bias=False
assert params(3, 2) == 8 and params(3, 2, bias=False) == 6

# Step 6: one more output neuron (+4), one more input (+2), no bias (-2)
assert params(3, 3) == 12 and params(3, 3) - params(3, 2) == n_in + 1
assert params(4, 2) == 10 and params(4, 2) - params(3, 2) == n_out

# Step 7: bytes and forward FLOPs of one sample
assert 8 * 4 == 32 and 8 * 2 == 16
mults = n_in * n_out                       # each weight: one multiplication
adds = n_out * (n_in - 1) + n_out          # sum 3 products (2 adds) + bias (1 add), per output
assert mults == 6 and adds == 6 and mults + adds == 12 == 2 * weights
assert mults + n_out * (n_in - 1) == 10    # without bias

# AI §1: PyTorch default init U(-1/sqrt(n_in), 1/sqrt(n_in)) for weight and bias
bound = 1 / np.sqrt(n_in)
assert np.isclose(bound, 0.5774, atol=5e-5)
var_default = bound**2 / 3                 # variance of U(-a, a) is a^2 / 3
assert np.isclose(var_default, 1 / 9) and np.isclose(var_default, 0.1111, atol=5e-5)
var_he = 2 / n_in
assert np.isclose(var_he, 0.6667, atol=5e-5) and np.isclose(var_default / var_he, 1 / 6)
assert np.isclose(n_in * var_default, 1 / 3)   # Var((Wx)_i) for unit-variance inputs
rng = np.random.default_rng(0)
Ws = rng.uniform(-bound, bound, size=(200_000, n_in))
xs = rng.standard_normal((200_000, n_in))
assert abs((Ws * xs).sum(axis=1).var() - 1 / 3) < 0.01

# AI §2: memory — inference bytes per parameter, mixed-precision Adam = 16 bytes
assert 2 + 2 + 4 + 4 + 4 == 16 and 4 + 4 + 4 + 4 == 16
assert 8 * 16 == 128
P7B = 7e9
assert np.isclose(P7B * 4 / 1e9, 28) and np.isclose(P7B * 2 / 1e9, 14) and np.isclose(P7B * 1 / 1e9, 7)
assert np.isclose(P7B * 16 / 1e9, 112)

# AI §3: FLOPs — forward 2 per weight, backward 4 per weight, training 6 per weight
fwd_macs = weights                         # Wx
bwd_macs = weights + weights               # dL/dW = delta x^T, dL/dx = W^T delta
assert 2 * fwd_macs == 12 and 2 * (fwd_macs + bwd_macs) == 36 == 6 * weights
assert np.isclose(2 * P7B, 1.4e10) and np.isclose(6 * P7B, 4.2e10)

# AI §4: two logits + Softmax only depend on the row difference (4 effective parameters)
W = np.array([[0.5, -0.3, 0.8], [0.2, 0.7, -0.1]])
b = np.array([0.1, -0.4]); x = np.array([2.0, -1.0, 3.0])
softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
sigmoid = lambda t: 1 / (1 + np.exp(-t))
z = W @ x + b
assert np.allclose(z, [3.8, -1.0])
p = softmax(z)
assert np.allclose(p, [0.9918, 0.0082], atol=5e-5)
W2, b2 = W + np.array([1.0, 1.0, 1.0]), b + 0.5
assert np.isclose(np.array([1.0, 1.0, 1.0]) @ x + 0.5, 4.5)
z2 = W2 @ x + b2
assert np.allclose(z2, [8.3, 3.5]) and np.allclose(softmax(z2), p)
d, db = W[0] - W[1], b[0] - b[1]
assert np.allclose(d, [0.3, -1.0, 0.9]) and np.isclose(db, 0.5)
assert np.isclose(d @ x + db, 4.8) and np.isclose(sigmoid(4.8), p[0])
K = 2
assert K * (n_in + 1) == 8 and (K - 1) * (n_in + 1) == 4

print("p46 ok")
