"""Problem 30: simplified multi-head dot product."""
import numpy as np

close = lambda a, b, tol=1e-9: np.allclose(a, b, atol=tol)


def softmax(t):
    e = np.exp(t - np.max(t))
    return e / e.sum()


# Given values
q1, k1 = np.array([2.0, 1.0]), np.array([1.0, 3.0])
q2, k2 = np.array([-1.0, 2.0]), np.array([2.0, 1.0])
w_p = np.array([0.5, 0.5])

# Step 1: head 1 score and its cosine (45 degrees)
s1 = q1 @ k1
assert close(s1, 5)
cos1 = s1 / (np.linalg.norm(q1) * np.linalg.norm(k1))
assert close(cos1, 1 / np.sqrt(2)) and close(cos1, 0.7071, 5e-5)
assert close(np.degrees(np.arccos(cos1)), 45)

# Step 2: head 2 score is 0 (orthogonal)
s2 = q2 @ k2
assert close(s2, 0)

# Steps 3-4: concatenate and project
s = np.array([s1, s2])
assert close(s, [5, 0]) and close(s @ w_p, 2.5)

# Step 6.1: without softmax this equals half the 4D dot product
q_full, k_full = np.concatenate([q1, q2]), np.concatenate([k1, k2])
assert close(q_full @ k_full, 5) and close(0.5 * (q_full @ k_full), 2.5)

# Step 6.2: real MHA with a second candidate B
K1 = np.array([[1.0, 3.0], [-1.0, -1.0]])  # A, B in head 1
K2 = np.array([[2.0, 1.0], [-1.0, 2.0]])   # A, B in head 2
assert close(K1 @ q1, [5, -3]) and close(K2 @ q2, [0, 5])
sc1, sc2 = K1 @ q1 / np.sqrt(2), K2 @ q2 / np.sqrt(2)
assert close(sc1, [3.5355, -2.1213], 5e-5) and close(sc2, [0, 3.5355], 5e-5)
a1, a2 = softmax(sc1), softmax(sc2)
assert close(a1, [0.9965, 0.0035], 5e-5) and close(a2, [0.0283, 0.9717], 5e-5)
V = np.eye(2)  # v_A = [1, 0], v_B = [0, 1] in both heads
assert close(np.concatenate([a1 @ V, a2 @ V]), [0.9965, 0.0035, 0.0283, 0.9717], 5e-5)
# single 4D head
single = np.concatenate([K1, K2], axis=1) @ q_full
assert close(single, [5, 2]) and close(single / np.sqrt(4), [2.5, 1.0])
assert close(softmax(single / 2), [0.8176, 0.1824], 5e-5)
# Step 6 diagram: share of A in 30-character bars (AAA...B), outputs equal the weights
bar = lambda w: round(w[0] * 30)
assert (bar(a1), bar(a2), bar(softmax(single / 2))) == (30, 1, 25)
assert close(softmax(single / 2) @ V, [0.8176, 0.1824], 5e-5)

# Concept section 1: two 2D heads use as many multiplications as one 4D head
assert 2 + 2 == 4

# AI section 2: KV cache bytes = 2 * layers * kv_heads * d_h * L * bytes
kv = lambda layers, n_kv, d_h, L, nbytes=2: 2 * layers * n_kv * d_h * L * nbytes
assert 64 * 128 == 8192  # LLaMA 2 70B: H * d_h = d_model
mha_token = kv(80, 64, 128, 1)
assert mha_token == 2 * 80 * 8192 * 2 == 2.5 * 2**20  # 2.5 MiB per token
assert kv(80, 64, 128, 4096) == 10 * 2**30            # 10 GiB for 4096 tokens
# more heads at fixed d_model do not change the MHA cache
assert kv(80, 32, 256, 1) == kv(80, 64, 128, 1) == kv(80, 128, 64, 1)
gqa_token = kv(80, 8, 128, 1)
assert gqa_token == 320 * 2**10 and mha_token / gqa_token == 8  # 320 KiB, 1/8

print("p30 ok")
