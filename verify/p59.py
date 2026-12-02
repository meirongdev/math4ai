"""Problem 59: layer composition L2 o L1 (3->2->4) — homogeneous matrices, parameter crossover, and ReLU chambers."""
import numpy as np

# Shapes and parameter counts (Step 1-5)
n, k, m = 3, 2, 4
p_L1 = k * n + k                            # 2*3 + 2 = 8
p_L2 = m * k + m                            # 4*2 + 4 = 12
p_two = p_L1 + p_L2                         # 20
p_single = m * n + m                        # 4*3 + 4 = 16
dof_two = k * (m + n - k) + m               # 2*(4+3-2) + 4 = 14
assert (p_L1, p_L2, p_two, p_single, dof_two) == (8, 12, 20, 16, 14)

# Parameter crossover k < m*n / (m + n + 1) = 12 / 8 = 1.5
assert np.isclose(m * n / (m + n + 1), 1.5)
assert (1 * (m + n + 1) + m) == 12 < p_single   # k = 1 uses fewer parameters (12 < 16)
# Large-scale comparison: 3000 -> 20 -> 4000
n_big, k_big, m_big = 3000, 20, 4000
p_two_big = (k_big * n_big + k_big) + (m_big * k_big + m_big)
p_one_big = m_big * n_big + m_big
assert p_two_big == 144_020 and p_one_big == 12_004_000
assert np.isclose((p_one_big - p_two_big) / p_one_big * 100, 98.80, atol=1e-2)

# Concrete numerical verification
W1 = np.array([[1.0, -1.0,  0.5],
               [0.0,  1.0, -1.0]])          # (2, 3)
b1 = np.array([0.5, -0.5])                  # (2,)
W2 = np.array([[1.0,  0.0],
               [0.0,  1.0],
               [1.0, -1.0],
               [0.5,  1.0]])                # (4, 2)
b2 = np.array([0.2, -0.1, 0.0, 0.3])        # (4,)

Wp = W2 @ W1
bp = W2 @ b1 + b2
assert Wp.shape == (4, 3) and bp.shape == (4,)
assert np.allclose(Wp, [[1.0, -1.0, 0.5],
                        [0.0,  1.0, -1.0],
                        [1.0, -2.0, 1.5],
                        [0.5,  0.5, -0.75]])
assert np.allclose(bp, [0.7, -0.6, 1.0, 0.05])
assert np.linalg.matrix_rank(Wp) == 2

# Homogeneous (augmented) matrix multiplication: (5x3) @ (3x4) = (5x4)
L1_aug = np.block([[W1, b1[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
L2_aug = np.block([[W2, b2[:, None]], [np.zeros((1, 2)), np.ones((1, 1))]])
Lp_aug = L2_aug @ L1_aug
assert L2_aug.shape == (5, 3) and L1_aug.shape == (3, 4) and Lp_aug.shape == (5, 4)
assert np.allclose(Lp_aug[:4, :3], Wp) and np.allclose(Lp_aug[:4, 3], bp)
assert np.allclose(Lp_aug[4], [0.0, 0.0, 0.0, 1.0])

x = np.array([2.0, 1.0, 0.0])
h = W1 @ x + b1
z_seq = W2 @ h + b2
z_merged = Wp @ x + bp
z_aug = (Lp_aug @ np.append(x, 1.0))[:4]
assert np.allclose(h, [1.5, 0.5])
assert np.allclose(z_seq, [1.7, 0.4, 1.0, 1.55])
assert np.allclose(z_merged, z_seq) and np.allclose(z_aug, z_seq)

# Row-batch order reverses matrix order: (X @ W1.T + b1) @ W2.T + b2 == X @ (W1.T @ W2.T) + bp
X_batch = np.array([[2.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 0.0]])
assert np.allclose((X_batch @ W1.T + b1) @ W2.T + b2, X_batch @ Wp.T + bp)

# AI §2: 4 ReLU chambers have effective matrices of ranks 2, 1, 1, 0
expected_gates = [(1, 1, 2), (1, 0, 1), (0, 1, 1), (0, 0, 0)]
for pt, (g1, g2, r_exp) in zip(X_batch, expected_gates):
    gate = ((W1 @ pt + b1) > 0).astype(float)
    assert np.allclose(gate, [g1, g2])
    W_eff = W2 @ np.diag(gate) @ W1
    assert np.linalg.matrix_rank(W_eff) == r_exp

# Linear span in R^4: L2(ReLU(L1(x))) - b2 has rank 2, ReLU(L2(ReLU(L1(x)))) has rank 4
rng = np.random.default_rng(42)
X_rand = rng.standard_normal((50, 3))
Y_mid = np.maximum(X_rand @ W1.T + b1, 0.0) @ W2.T
Y_both = np.maximum(Y_mid + b2, 0.0)
assert np.linalg.matrix_rank(Y_mid) == 2
assert np.linalg.matrix_rank(Y_both) == 4

print("p59 ok")
