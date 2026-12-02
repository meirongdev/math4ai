"""Problem 57: 2->5 (overdetermined/overcomplete) vs 5->2 (underdetermined/undercomplete) layers."""
import numpy as np

# Parameter counts (with bias and without bias)
assert 5 * 2 + 5 == 15 and 5 * 2 == 10
assert 2 * 5 + 2 == 12 and 2 * 5 == 10

# 1. Expansion layer 2 -> 5 (tall matrix W_exp, column full rank = 2)
W_exp = np.array([[1.0,  0.0],
                  [0.0,  1.0],
                  [1.0,  1.0],
                  [1.0, -1.0],
                  [0.0,  1.0]])
assert W_exp.shape == (5, 2) and np.linalg.matrix_rank(W_exp) == 2

x2 = np.array([2.0, -1.0])
z5 = W_exp @ x2
assert np.allclose(z5, [2.0, -1.0, 1.0, 3.0, -1.0])
# Every output satisfies 3 linear constraints: z3 = z1 + z2, z4 = z1 - z2, z5 = z2
assert np.isclose(z5[2], z5[0] + z5[1]) and np.isclose(z5[3], z5[0] - z5[1]) and np.isclose(z5[4], z5[1])

# Left pseudoinverse recovers x2 losslessly
WTW = W_exp.T @ W_exp
assert np.allclose(WTW, [[3.0, 0.0], [0.0, 4.0]])
W_exp_pinv = np.linalg.inv(WTW) @ W_exp.T
assert np.allclose(W_exp_pinv, np.linalg.pinv(W_exp))
assert np.allclose(W_exp_pinv @ W_exp, np.eye(2))
assert np.allclose(W_exp_pinv @ z5, x2)

# Off-subspace target y5 = [2, -1, 1, 3, 3] has NO exact solution (overdetermined), least-squares gives [2, 0]
y5 = np.array([2.0, -1.0, 1.0, 3.0, 3.0])
x2_ls = W_exp_pinv @ y5
y5_proj = W_exp @ x2_ls
residual = y5 - y5_proj
assert np.allclose(x2_ls, [2.0, 0.0])
assert np.allclose(y5_proj, [2.0, 0.0, 2.0, 2.0, 0.0])
assert np.allclose(W_exp.T @ residual, 0.0)                      # residual orthogonal to col(W_exp)
assert np.isclose(np.sum(residual ** 2), 12.0)

# 2. Compression layer 5 -> 2 (wide matrix W_comp, row full rank = 2, nullity = 3)
W_comp = np.array([[1.0, 0.0, 1.0, -1.0,  0.0],
                   [0.0, 1.0, 0.0,  1.0, -1.0]])
assert W_comp.shape == (2, 5) and np.linalg.matrix_rank(W_comp) == 2

x5 = np.array([2.0, -1.0, 1.0, 3.0, 0.0])
z2 = W_comp @ x5
assert np.allclose(z2, [0.0, 2.0])

# 3D nullspace basis
N = np.array([[-1.0,  0.0, 1.0, 0.0, 0.0],
              [ 1.0, -1.0, 0.0, 1.0, 0.0],
              [ 0.0,  1.0, 0.0, 0.0, 1.0]])
assert np.linalg.matrix_rank(N) == 3 and np.allclose(W_comp @ N.T, 0.0)
assert np.allclose(W_comp @ (x5 + 2 * N[0] - N[1] + 3 * N[2]), z2)

# Right pseudoinverse gives minimum-norm preimage, NOT x5
W_comp_pinv = np.linalg.pinv(W_comp)
x5_min = W_comp_pinv @ z2
assert np.allclose(W_comp @ x5_min, z2)
assert np.linalg.norm(x5_min) < np.linalg.norm(x5)

# 3. Hourglass (5->2->5) vs Inverted Bottleneck (2->5->2)
M_hourglass = W_exp @ W_comp
M_inverted = W_comp @ W_exp
assert M_hourglass.shape == (5, 5) and np.linalg.matrix_rank(M_hourglass) == 2
assert np.allclose(M_inverted, [[1.0, 2.0], [1.0, -1.0]]) and np.linalg.matrix_rank(M_inverted) == 2

f_relu = lambda v: W_comp @ np.maximum(W_exp @ v, 0.0)
u, v = np.array([1.0, -2.0]), np.array([-1.0, 2.0])
assert np.allclose(f_relu(u) + f_relu(v), [-1.0, 3.0])
assert np.allclose(f_relu(u + v), [0.0, 0.0])

print("p57 ok")
