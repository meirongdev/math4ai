"""Problem 45: outer product, rank 1, trace, SVD of a perturbed matrix, LoRA sizes."""
import numpy as np

a = np.array([2.0, 3.0, 1.0]); b = np.array([4.0, -1.0, 5.0])

# Steps 1-5
M = np.outer(a, b)
assert (M[0] == [8, -2, 10]).all() and (M[1] == [12, -3, 15]).all() and (M[2] == [4, -1, 5]).all()
# Step 6: rows proportional, rank 1
assert np.allclose(1.5 * M[0], M[1]) and np.allclose(0.5 * M[0], M[2])
assert np.linalg.matrix_rank(M) == 1
# Step 7: columns 4a, -a, 5a; trace = a.b = 10; rescaled factors give the same M
assert np.allclose(M[:, 0], 4 * a) and np.allclose(M[:, 1], -a) and np.allclose(M[:, 2], 5 * a)
assert np.trace(M) == a @ b == 10
assert np.allclose(np.outer([4, 6, 2], [2, -0.5, 2.5]), M)
# Step 7: M = s u v^T with s = |a||b| = sqrt(14) sqrt(42)
s = np.linalg.norm(a) * np.linalg.norm(b)
assert np.isclose(s, 24.2487, atol=5e-5) and np.isclose(np.linalg.svd(M, compute_uv=False)[0], s)

# Concept §3: 1000 x 1000 rank-1 matrix stored as 2000 numbers
assert 1000 * 1000 / 2000 == 500

# AI §1: perturbed matrix is rank 2 (rows 1 and 2 still proportional)
W = np.array([[8.0, -2.0, 10.0], [12.0, -3.0, 15.0], [4.2, -0.8, 5.1]])
assert np.allclose(W[1] / W[0], 1.5) and np.linalg.matrix_rank(W) == 2
U, S, Vt = np.linalg.svd(W)
assert np.allclose(S.round(4), [24.2947, 0.2379, 0.0]) and S[2] < 1e-12
W1 = S[0] * np.outer(U[:, 0], Vt[0])
assert np.isclose(np.linalg.norm(W - W1), 0.2379, atol=5e-5)
assert np.isclose(np.linalg.norm(W - W1), np.sqrt(S[1]**2 + S[2]**2))
# 4096 x 4096 at rank 64: 16.78M -> 524,288 (32x)
assert 4096**2 == 16_777_216 and 2 * 64 * 4096 == 524_288 and 4096**2 // 524_288 == 32
# LoRA r = 8 on 4096 x 4096: 65,536 trainable parameters (256x fewer)
assert 8 * (4096 + 4096) == 65_536 and 4096**2 // 65_536 == 256

# AI §2: P V equals the sum of column-times-row outer products
P = np.array([[0.7, 0.2, 0.1], [0.1, 0.6, 0.3], [0.2, 0.3, 0.5]])
V = np.array([[1.0, 0.0], [0.0, 2.0], [-1.0, 1.0]])
assert np.allclose(P @ V, sum(np.outer(P[:, j], V[j]) for j in range(3)))

print("p45 ok")
