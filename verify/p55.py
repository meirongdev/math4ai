"""Problem 55: shared weight layer — parameter counts, block-diagonal vs batch, equivariance, and grad sum."""
import numpy as np

# Step 1-3: parameter counts (n_in=3 per group, n_out=2 per group, G=2 groups)
n_in, n_out, G = 3, 2, 2
p_single = n_in * n_out + n_out                 # 3*2 + 2 = 8
p_unshared = G * p_single                       # 2 * 8 = 16
p_shared = p_single                             # 8
p_full_coupled = (G * n_in) * (G * n_out) + G * n_out   # 6*4 + 4 = 28
assert p_unshared == 16 and p_shared == 8 and p_full_coupled == 28
assert np.isclose((p_unshared - p_shared) / p_unshared, 0.5)
assert np.isclose((p_full_coupled - p_shared) / p_full_coupled, 20 / 28)

# Without bias: 12 vs 6 (still 50% saving)
assert G * (n_in * n_out) == 12 and n_in * n_out == 6

# Step 4 & 6: worked example with shared (W, b)
W = np.array([[1.0, -0.5, 0.2],
              [0.0,  0.4, 0.5]])
b = np.array([0.1, -0.2])
xA = np.array([2.0, 1.0, 0.0])
xB = np.array([0.0, 2.0, -1.0])

zA = W @ xA + b
zB = W @ xB + b
assert np.allclose(zA, [1.6, 0.2]) and np.allclose(zB, [-1.1, 0.1])

# Block-diagonal 4x6 form == batched (2, 3) @ (3, 2) + b
W_blk = np.block([[W, np.zeros_like(W)],
                  [np.zeros_like(W), W]])
b_blk = np.concatenate([b, b])
z_concat = W_blk @ np.concatenate([xA, xB]) + b_blk
X_batch = np.vstack([xA, xB])
Z_batch = X_batch @ W.T + b
assert W_blk.shape == (4, 6) and Z_batch.shape == (2, 2)
assert np.allclose(z_concat, [1.6, 0.2, -1.1, 0.1])
assert np.allclose(Z_batch.ravel(), z_concat)

# Compute (MACs) stays the same vs unshared group-wise (12 MACs), half of dense 6->4 (24 MACs)
assert G * n_in * n_out == 12 and (G * n_in) * (G * n_out) == 24

# Equivariance vs Invariance
X_swapped = np.vstack([xB, xA])
Z_swapped = X_swapped @ W.T + b
assert np.allclose(Z_swapped, np.vstack([zB, zA]))
assert not np.allclose(Z_swapped, Z_batch)                      # equivariant, NOT invariant
assert np.allclose(Z_swapped.mean(axis=0), Z_batch.mean(axis=0))
assert np.allclose(Z_batch.mean(axis=0), [0.25, 0.15])

# AI §2: Backprop through shared weights sums per-group gradients
deltaA = np.array([0.5, -1.0])
deltaB = np.array([-0.2, 0.4])
Delta = np.vstack([deltaA, deltaB])
grad_A = np.outer(deltaA, xA)
grad_B = np.outer(deltaB, xB)
assert np.allclose(grad_A, [[1.0, 0.5, 0.0], [-2.0, -1.0, 0.0]])
assert np.allclose(grad_B, [[0.0, -0.4, 0.2], [0.0, 0.8, -0.4]])
grad_W = Delta.T @ X_batch
grad_b = Delta.sum(axis=0)
assert np.allclose(grad_W, grad_A + grad_B)
assert np.allclose(grad_W, [[1.0, 0.1, 0.2], [-2.0, -0.2, -0.4]])
assert np.allclose(grad_b, [0.3, -0.6])

print("p55 ok")
