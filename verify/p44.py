"""Problem 44: sparse weights — operation counts, sparsity, CSR storage."""
import numpy as np

W_dense = np.array([[2.0, -0.1, 1.5], [0.05, 3.0, -0.2], [-0.1, 0.2, 4.0]])
W_sparse = np.where(np.abs(W_dense) > 0.2, W_dense, 0.0)
x = np.array([1.0, 2.0, -1.0])

# Step 1: dense 9 mults, 6 adds
assert W_dense.size == 9 and 3 * (3 - 1) == 6

# Steps 2-3: nnz = 4, adds = nnz - nonempty rows
nnz = np.count_nonzero(W_sparse)
rows_nz = np.count_nonzero(np.count_nonzero(W_sparse, axis=1))
assert nnz == 4 and rows_nz == 3 and nnz - rows_nz == 1
assert list(np.count_nonzero(W_sparse, axis=1)) == [2, 1, 1]
assert 4 - 2 == 2                                     # if one row were empty

# Steps 4-5: 9/4 = 2.25x fewer mults; sparsity 5/9
assert 9 / 4 == 2.25 and np.isclose(5 / 9, 0.556, atol=5e-4)
assert (9 + 6) / (4 + 1) == 3.0

# Step 6: outputs before/after pruning and the largest shift
d, s = W_dense @ x, W_sparse @ x
assert np.allclose(d, [0.30, 6.25, -3.70]) and np.allclose(s, [0.50, 6.00, -4.00])
assert np.isclose(np.max(np.abs(d - s)), 0.30)

# CSR arrays and bytes (float32 values, int32 indices)
values = W_sparse[W_sparse != 0]
cols = np.nonzero(W_sparse)[1]
row_ptr = np.concatenate([[0], np.cumsum(np.count_nonzero(W_sparse, axis=1))])
assert list(values) == [2.0, 1.5, 3.0, 4.0] and list(cols) == [0, 2, 1, 2]
assert list(row_ptr) == [0, 2, 3, 4]
csr_bytes = lambda rows, k: k * 4 + k * 4 + (rows + 1) * 4
assert 9 * 4 == 36 and csr_bytes(3, 4) == 48 and np.isclose(48 / 36 - 1, 1 / 3)

# Concept §2 / AI §2: 4096 x 4096 float32 CSR vs dense
N = 4096; dense_b = N * N * 4
assert dense_b / 1024**2 == 64.0
for sp, mib, ratio in [(0.50, 64.0, 1.00), (0.556, 56.8, 1.13), (0.90, 12.8, 4.99)]:
    cb = csr_bytes(N, int(round(N * N * (1 - sp))))
    assert np.isclose(cb / 1024**2, mib, atol=0.05) and np.isclose(dense_b / cb, ratio, atol=5e-3)
# break-even sparsity: 8 B per nonzero (fp32) -> 50%, 6 B (fp16 + int32) -> 2/3
assert 1 - 4 / 8 == 0.5 and np.isclose(1 - 2 / 6, 0.667, atol=5e-4)

# 2:4 sparsity in FP16: 4 values (64 bit) -> 2 values + 2 x 2-bit indices (36 bit)
assert 4 * 16 == 64 and 2 * 16 + 2 * 2 == 36

print("p44 ok")
