"""Problem 32: (3x2)(2x4) (chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md)."""
import numpy as np

A = np.array([[1, 2], [3, 4], [5, 6]])
B = np.array([[1, 2, 3, 4], [5, 6, 7, 8]])
C = A @ B

# Step 1-2: shapes and operation counts
assert A.shape == (3, 2) and B.shape == (2, 4) and C.shape == (3, 4)
assert 3 * 2 * 4 == 24 and 3 * 4 * (2 - 1) == 12
try:
    B @ A
    raise AssertionError("B @ A should fail")
except ValueError:
    pass

# Step 3-6: rows of C
assert np.array_equal(1 * B[0] + 2 * B[1], [11, 14, 17, 20])
assert np.array_equal(3 * B[0] + 4 * B[1], [23, 30, 37, 44])
assert np.array_equal(5 * B[0] + 6 * B[1], [35, 46, 57, 68])
assert np.array_equal(C, [[11, 14, 17, 20], [23, 30, 37, 44], [35, 46, 57, 68]])
assert np.all(np.diff(C, axis=1) == np.array([[3], [7], [11]]))     # +[3, 7, 11] per column
assert np.all(np.diff(C, axis=0) == np.array([12, 16, 20, 24]))     # +[12, 16, 20, 24] per row

# Step 7: checksums, outer products, rank
assert np.array_equal(A.sum(axis=0), [9, 12]) and np.array_equal(A.sum(axis=0) @ B, [69, 90, 111, 132])
assert np.array_equal(C.sum(axis=0), [69, 90, 111, 132])
assert np.array_equal(B.sum(axis=1), [10, 26]) and np.array_equal(A @ B.sum(axis=1), [62, 134, 206])
assert np.array_equal(C.sum(axis=1), [62, 134, 206])
O1, O2 = np.outer(A[:, 0], B[0]), np.outer(A[:, 1], B[1])
assert np.array_equal(O1, [[1, 2, 3, 4], [3, 6, 9, 12], [5, 10, 15, 20]])
assert np.array_equal(O2, [[10, 12, 14, 16], [20, 24, 28, 32], [30, 36, 42, 48]])
assert np.array_equal(O1 + O2, C)
assert np.array_equal(2 * C[1] - C[0], C[2]) and np.array_equal(2 * A[1] - A[0], A[2])
assert np.linalg.matrix_rank(C) == 2

# Step 8: B^T A^T = C^T
assert np.array_equal(B.T @ A.T, C.T)

# AI section 1: three-layer shape/parameter/MAC table (N=3, widths 2 -> 4 -> 3 -> 1)
N, dims = 3, [2, 4, 3, 1]
params = [dims[l] * dims[l + 1] + dims[l + 1] for l in range(3)]
macs = [N * dims[l] * dims[l + 1] for l in range(3)]
assert params == [12, 15, 4] and sum(params) == 31
assert macs == [24, 36, 9] and sum(macs) == 69 and 2 * sum(macs) == 138

# AI section 3: Transformer FFN example
assert 16 * 512 * 2048 == 16_777_216 and 2 * 512 * 2048 == 2_097_152
X3 = np.stack([A, A * 10])
assert (X3 @ B).shape == (2, 3, 4) and np.array_equal(np.dot(X3, B), X3 @ B)

# Pitfall: np.dot and @ differ only when both operands are >= 3-D
P, Q = np.ones((2, 3, 4)), np.ones((2, 4, 5))
assert (P @ Q).shape == (2, 3, 5) and np.dot(P, Q).shape == (2, 3, 2, 5)

print("p32 ok")
