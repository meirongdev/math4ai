"""Problem 50: parameter inventory of a 3 -> 4 linear layer, a Transformer block and whole models."""
import numpy as np

n_in, n_out = 3, 4
W = np.zeros((n_out, n_in)); b = np.zeros(n_out)

# Steps 1-5
assert W.shape == (4, 3) and W.size == 12 and b.size == 4 and W.size + b.size == 16
assert n_in * n_out + n_out == 16 and n_out * (n_in + 1) == 16
assert all(W[i].size + 1 == 4 for i in range(n_out))          # each output neuron owns 3 + 1

# Step 6: 1024 -> 1024
P = 1024 * 1024 + 1024
assert 1024 * 1024 == 1_048_576 and P == 1_049_600
assert np.isclose(1024 / P * 100, 0.098, atol=5e-4)

# AI §1: GPT-2-style block = 12 d^2 + 13 d
block = lambda d: (2 * d) + (3 * d * d + 3 * d) + (d * d + d) + (2 * d) + (4 * d * d + 4 * d) + (4 * d * d + d)
for d in (8, 64, 768, 1600):
    assert block(d) == 12 * d * d + 13 * d
d = 768
assert d * d == 589_824 and 12 * d * d == 7_077_888 and 13 * d == 9_984 and block(d) == 7_087_872
attn = 4 * d * d + 4 * d
assert attn == 2_362_368                                       # independent of the number of heads
ffn = 8 * d * d + 5 * d
assert ffn == 4_722_432 and attn + ffn + 4 * d == block(d)
assert np.isclose(8 * d * d / (12 * d * d), 2 / 3)

# AI §2: GPT-2 small (V = 50257, n_ctx = 1024, d = 768, L = 12, tied LM head)
V, T, L = 50_257, 1_024, 12
wte, wpe, lnf = V * d, T * d, 2 * d
assert wte == 38_597_376 and wpe == 786_432 and lnf == 1_536
blocks = L * block(d)
assert blocks == 85_054_464
total = wte + wpe + blocks + lnf
assert total == 124_439_808
linear = L * (12 * d * d + 9 * d)                               # biases: 3d + d + 4d + d = 9d
norms = L * 4 * d + lnf
emb = wte + wpe
assert linear == 85_017_600 and norms == 38_400 and emb == 39_383_808
assert linear + norms + emb == total
assert np.isclose(linear / total * 100, 68.3, atol=0.05)
assert np.isclose(emb / total * 100, 31.6, atol=0.05) and np.isclose(wte / total * 100, 31.0, atol=0.05)
assert np.isclose(norms / total * 100, 0.03, atol=0.005)
# untied output head; Q/K/V without bias
assert total + wte == 163_037_184
assert L * 3 * d == 27_648 and total - L * 3 * d == 124_412_160 and total - L * 3 * d + wte == 163_009_536

# AI §2: LLaMA-7B (d = 4096, L = 32, d_ff = 11008, V = 32000, no biases, RMSNorm, untied head)
d, L, dff, V = 4096, 32, 11_008, 32_000
attn7 = 4 * d * d
mlp7 = 3 * d * dff
assert attn7 == 67_108_864 and mlp7 == 135_266_304
blk7 = attn7 + mlp7 + 2 * d
assert blk7 == 202_383_360
emb7 = V * d
assert emb7 == 131_072_000
total7 = L * blk7 + emb7 + emb7 + d
assert total7 == 6_738_415_616
linear7 = L * (attn7 + mlp7) + emb7                             # LM head is a linear layer
assert linear7 == 6_607_077_376
assert np.isclose(linear7 / total7 * 100, 98.05, atol=0.005)
assert np.isclose(emb7 / total7 * 100, 1.95, atol=0.005)
assert L * 2 * d + d == 266_240 and np.isclose(266_240 / total7 * 100, 0.004, atol=0.0005)

# embedding vs. block share: 12 d L / V for GPT-2-style models
assert np.isclose(12 * 768 * 12 / 50_257, 2.2, atol=0.01)

print("p50 ok")
