"""Problem 29: attention scores from Query-Key dot products."""
import numpy as np

close = lambda a, b, tol=1e-9: np.allclose(a, b, atol=tol)


def softmax(t):
    e = np.exp(t - np.max(t))
    return e / e.sum()


# Given values
q = np.array([2.0, 1.0, -1.0])
K = np.array([[1.0, 0.0, 1.0], [2.0, 1.0, 0.0], [-1.0, 1.0, 2.0]])

# Steps 1-4: raw scores
s = K @ q
assert close(s, [1, 5, -3]) and s.argmax() == 1

# Step 5: softmax keeps the order and every weight > 0
assert (np.argsort(softmax(s)) == np.argsort(s)).all() and (softmax(s) > 0).all()

# Step 6.1: norms, cosines, angles
assert close(np.linalg.norm(q), 2.4495, 5e-5)
assert close(np.linalg.norm(K, axis=1), [1.4142, 2.2361, 2.4495], 5e-5)
cos = s / (np.linalg.norm(q) * np.linalg.norm(K, axis=1))
assert close(cos, [0.2887, 0.9129, -0.5], 5e-5)
assert close(cos[1], np.sqrt(5 / 6))
assert close(np.degrees(np.arccos(cos)), [73.22, 24.09, 120.00], 5e-3)

# Step 6.2: unscaled vs scaled softmax
a_raw = softmax(s)
assert close(a_raw, [0.0180, 0.9817, 0.0003], 5e-5)
s_scaled = s / np.sqrt(3)
assert close(s_scaled, [0.5774, 2.8868, -1.7321], 5e-5)
a_scaled = softmax(s_scaled)
assert close(a_scaled, [0.0895, 0.9016, 0.0089], 5e-5)

# Step 6.3: weighted sum of Values
V = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])
o = a_scaled @ V
assert close(o, [0.0984, 0.9105], 5e-5)
assert close(a_scaled[0] + a_scaled[2], 0.0984, 5e-5)  # about 10% weight on v1 and v3
# Step 6 pipeline diagram: rows a_i * v_i, column sums
assert close(a_scaled[:, None] * V, [[0.0895, 0], [0, 0.9016], [0.0089, 0.0089]], 5e-5)
assert np.isclose(np.round(a_scaled, 4).sum(), 1.0) and close(np.round(a_scaled[:, None] * V, 4).sum(axis=0), [0.0984, 0.9105])

# AI section 2: causal mask hides k3
masked = s_scaled.copy()
masked[2] = -np.inf
assert close(softmax(masked), [0.0903, 0.9097, 0], 5e-5)

# AI section 3: logit soft-capping c*tanh(s/c) stays within c and barely changes small s
c = 50.0
cap = lambda t: c * np.tanh(t / c)
assert abs(cap(1e6)) <= c and abs(cap(5.0) - 5.0) / 5.0 < 0.01  # under 1% change at s = 5

print("p29 ok")
