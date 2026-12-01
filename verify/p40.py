"""Problem 40: trace output z1 back to inputs; gradients of row 1 vs row 2."""
import numpy as np

W = np.array([[0.5, -0.3, 0.8], [0.2, 0.7, -0.1]])
x = np.array([2.0, -1.0, 3.0])

# Step 5: z = [3.7, -0.6]; rewriting row 2 leaves z1 unchanged
z = W @ x
assert np.allclose(z, [3.7, -0.6])
W_mod = W.copy(); W_mod[1] = [99.0, -50.0, 12.0]
assert np.allclose(W_mod @ x, [3.7, 284.0])

# Step 6: L = 0.5 (z1 - 5)^2 -> delta = [-1.3, 0], grad = outer(delta, x)
delta = np.array([z[0] - 5.0, 0.0])
assert np.allclose(delta, [-1.3, 0.0])
assert np.allclose(np.outer(delta, x), [[-2.6, 1.3, -3.9], [0, 0, 0]])
assert np.allclose(W.T @ delta, [-0.65, 0.39, -1.04])        # x.grad in AI §3
# adding 0.5 (z2 - 0.4)^2 gives delta2 = -1.0 and row-2 gradient [-2, 1, -3]
d2 = z[1] - 0.4
assert np.isclose(d2, -1.0) and np.allclose(d2 * x, [-2.0, 1.0, -3.0])

# AI §2: softmax couples the rows
p = np.exp(z) / np.exp(z).sum()
assert np.allclose(p, [0.9866, 0.0134], atol=5e-5)
delta_sm = p - np.array([1.0, 0.0])                             # d(-log p1)/dz
assert np.allclose(delta_sm, [-0.0134, 0.0134], atol=5e-5)
assert np.allclose(np.outer(delta_sm, x).round(4),
                   [[-0.0268, 0.0134, -0.0402], [0.0268, -0.0134, 0.0402]])

print("p40 ok")
