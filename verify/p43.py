"""Problem 43: block matrix multiplication and the tiling traffic model."""
import numpy as np

A = np.arange(1, 17).reshape(4, 4)
B = np.array([[1, 0, 2, 1], [0, 1, 1, 0], [2, 1, 0, 1], [1, 0, 1, 2]])
A11, A12, A21, A22 = A[:2, :2], A[:2, 2:], A[2:, :2], A[2:, 2:]
B11, B12, B21, B22 = B[:2, :2], B[:2, 2:], B[2:, :2], B[2:, 2:]

# Step 1
assert (A21 == [[9, 10], [13, 14]]).all() and (B12 == [[2, 1], [1, 0]]).all()
# Steps 2-5: partial products and blocks
assert (A12 @ B21 == [[10, 3], [22, 7]]).all()
C11 = A11 @ B11 + A12 @ B21; assert (C11 == [[11, 5], [27, 13]]).all()
assert (A11 @ B12 == [[4, 1], [16, 5]]).all() and (A12 @ B22 == [[4, 11], [8, 23]]).all()
C12 = A11 @ B12 + A12 @ B22; assert (C12 == [[8, 12], [24, 28]]).all()
assert (A22 @ B21 == [[34, 11], [46, 15]]).all()
C21 = A21 @ B11 + A22 @ B21; assert (C21 == [[43, 21], [59, 29]]).all()
assert (A21 @ B12 == [[28, 9], [40, 13]]).all() and (A22 @ B22 == [[12, 35], [16, 47]]).all()
C22 = A21 @ B12 + A22 @ B22; assert (C22 == [[40, 44], [56, 60]]).all()
# Step 6
C = np.block([[C11, C12], [C21, C22]])
assert (C == A @ B).all()
# Step 7: (1+3) x (2+2) times (2+2) x (3+1)
assert (A[:1, :2] @ B[:2, :3] == [[1, 2, 4]]).all()
assert (A[:1, 2:] @ B[2:, :3] == [[10, 3, 4]]).all()
assert (A[:1, :2] @ B[:2, :3] + A[:1, 2:] @ B[2:, :3] == [[11, 5, 8]]).all()
# diagram note: 8 block products of 2x2 = 64 scalar MACs = 4^3
assert 8 * 2**3 == 4**3 == 64

# AI §1: HBM reads, naive 2N^3 vs tiled 2N^3/b
N, b = 4096, 128
naive, tiled = 2 * N**3, 2 * N**3 / b
assert np.isclose(naive, 1.37e11, rtol=5e-3) and np.isclose(tiled, 1.07e9, rtol=5e-3)
assert naive / tiled == 128
# FP16 arithmetic intensity of one level of tiling: b/2 = 64 < A100 ridge ~156
ai_tile = 2 * N**3 / (tiled * 2)
assert ai_tile == 64 and ai_tile < 312 / 2.0 and np.isclose(312 / 2.0, 156)
rect = lambda bm, bn: bm * bn / (bm + bn)
assert rect(128, 128) == 64 and np.isclose(rect(256, 128), 85.33, atol=5e-3)
# upper bound with every element read once: Problem 38's formula, N/3
assert np.isclose(2 * N**3 / (3 * N * N * 2), 1365.33, atol=5e-3)

# AI §2: T x T score matrix for T = 32768
assert np.isclose(32768**2, 1.07e9, rtol=5e-3)

print("p43 ok")
