"""Problem 31: multiply two 2x2 matrices (chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)."""
import numpy as np

A = np.array([[1, 2], [3, 4]])
B = np.array([[5, 6], [7, 8]])
C = A @ B

# Step 1-5: each entry is a row-column dot product
assert A[0] @ B[:, 0] == 1 * 5 + 2 * 7 == 19
assert A[0] @ B[:, 1] == 1 * 6 + 2 * 8 == 22
assert A[1] @ B[:, 0] == 3 * 5 + 4 * 7 == 43
assert A[1] @ B[:, 1] == 3 * 6 + 4 * 8 == 50
assert np.array_equal(C, [[19, 22], [43, 50]])

# Step 6: column view and row view
assert np.array_equal(5 * A[:, 0] + 7 * A[:, 1], [19, 43])
assert np.array_equal(6 * A[:, 0] + 8 * A[:, 1], [22, 50])
assert np.array_equal(1 * B[0] + 2 * B[1], [19, 22])
assert np.array_equal(3 * B[0] + 4 * B[1], [43, 50])

# Step 7: sum of two outer products
O1, O2 = np.outer(A[:, 0], B[0]), np.outer(A[:, 1], B[1])
assert np.array_equal(O1, [[5, 6], [15, 18]]) and np.array_equal(O2, [[14, 16], [28, 32]])
assert np.array_equal(O1 + O2, C)
assert np.linalg.matrix_rank(O1) == np.linalg.matrix_rank(O2) == 1

# Step 8: checksums and determinants
assert np.array_equal(A.sum(axis=0), [4, 6]) and np.array_equal(A.sum(axis=0) @ B, [62, 72])
assert np.array_equal(C.sum(axis=0), [62, 72])
assert np.array_equal(B.sum(axis=1), [11, 15]) and np.array_equal(A @ B.sum(axis=1), [41, 93])
assert np.array_equal(C.sum(axis=1), [41, 93])
assert np.array_equal(C.T.sum(axis=0), [41, 93])  # entries swapped -> column sums change
detA, detB, detC = (round(np.linalg.det(M)) for M in (A, B, C))
assert (detA, detB) == (-2, -2) and detC == 19 * 50 - 22 * 43 == 950 - 946 == 4 == detA * detB

# Step 9: BA != AB, but trace and det agree
BA = B @ A
assert np.array_equal(BA, [[23, 34], [31, 46]])
assert np.trace(C) == np.trace(BA) == 69
assert 23 * 46 - 34 * 31 == 1058 - 1054 == 4

# AI section 1: X W^T = C^T
assert np.array_equal(B.T @ A.T, [[19, 43], [22, 50]]) and np.array_equal(B.T @ A.T, C.T)

# AI section 3: layer order, associativity, ReLU breaks linearity
x = np.array([1, -1])
assert np.array_equal(B @ x, [-1, -1]) and np.array_equal(A @ (B @ x), [-3, -7])
assert np.array_equal(C @ x, [-3, -7])
assert np.array_equal(A @ x, [-1, -1]) and np.array_equal(B @ (A @ x), [-11, -15])
relu = lambda v: np.maximum(v, 0)
f = lambda v: A @ relu(B @ v)
assert np.array_equal(f(x), [0, 0]) and np.array_equal(f(-x), [3, 7])
d = 4096
assert np.isclose(2 * d**2, 3.4e7, rtol=0.02) and np.isclose(d**3, 6.9e10, rtol=0.01)
assert np.isclose(d**3 / (2 * d**2), 2000, rtol=0.03)

# Code and pitfalls
assert np.array_equal(A * B, [[5, 12], [21, 32]])
assert np.array_equal(A @ B.T, [[17, 23], [39, 53]])
assert np.array_equal(A.T @ B.T, [[23, 31], [34, 46]]) and np.array_equal(A.T @ B.T, BA.T)
assert 2 * 2 * 2 == 8  # 8 multiplications, 4 additions

print("p31 ok")
