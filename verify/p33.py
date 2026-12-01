"""Problem 33: valid vs. invalid shapes (chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md)."""
import numpy as np


def matmul_shape(s1, s2):
    try:
        return (np.ones(s1) @ np.ones(s2)).shape
    except ValueError:
        return None


def mul_shape(s1, s2):
    try:
        return (np.ones(s1) * np.ones(s2)).shape
    except ValueError:
        return None


pairs = [((2, 3), (3, 2)), ((4, 1), (1, 5)), ((3, 2), (3, 2)), ((2, 4), (3, 2)), ((1, 6), (6, 1))]

# Step 1-5: A @ B
assert [matmul_shape(a, b) for a, b in pairs] == [(2, 2), (4, 5), None, None, (1, 1)]
# Step 6 table: B @ A and A * B
assert [matmul_shape(b, a) for a, b in pairs] == [(3, 3), None, None, (3, 4), (6, 6)]
assert [mul_shape(a, b) for a, b in pairs] == [None, (4, 5), (3, 2), None, (6, 6)]

# Step 1: 4 dot products of length 3 = 12 MACs; reversed product has rank <= 2
assert 2 * 2 * 3 == 12
M = np.random.default_rng(0).normal(size=(3, 2)) @ np.random.default_rng(1).normal(size=(2, 3))
assert np.linalg.matrix_rank(M) <= 2

# Step 2: outer product example has rank 1, 20 entries
u, v = np.array([1, 2, 3, 4]), np.array([10, 20, 30, 40, 50])
O = np.outer(u, v)
assert O.shape == (4, 5) and O.size == 20 and np.linalg.matrix_rank(O) == 1

# Step 3: fixes with a transpose
assert matmul_shape((3, 2), (2, 3)) == (3, 3) and matmul_shape((2, 3), (3, 2)) == (2, 2)

# Step 5 / AI section 2: three single-number shapes
a, b = np.arange(1, 7), np.ones(6, dtype=int)
assert np.shape(a @ b) == () and a @ b == 21
assert (a.reshape(1, 6) @ b).shape == (1,)
assert (a.reshape(1, 6) @ b.reshape(6, 1)).shape == (1, 1)
v6 = np.ones(6)
assert (np.float64(1.0) + v6).shape == (6,)
assert (np.ones(1) + v6).shape == (6,)
assert (np.ones((1, 1)) + v6).shape == (1, 6)                       # not (6, 6)
assert (np.ones((1, 1)) + v6 + np.ones((6, 1))).shape == (6, 6)     # only with a further (6, 1)
assert (np.ones((1, 1)) + np.ones((6, 1))).shape == (6, 1)
assert np.ones((1, 1)).squeeze().shape == () and np.ones((1, 1)).reshape(()).shape == ()

print("p33 ok")
