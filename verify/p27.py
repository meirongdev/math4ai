"""Problem 27: weighted voting with 3 inputs and 3 weights."""
import numpy as np

close = lambda a, b, tol=1e-9: np.allclose(a, b, atol=tol)
sigmoid = lambda t: 1.0 / (1.0 + np.exp(-t))

# Given values
x = np.array([2.0, -1.0, 4.0])
w = np.array([0.6, 0.3, 0.1])

# Steps 1-4: weighted ballots and their sum
ballots = x * w
assert close(ballots, [1.2, -0.3, 0.4])
assert close(ballots[2], ballots[0] / 3)  # exactly one third of expert 1's ballot
z = x @ w
assert close(z, 1.3)

# Waterfall diagram: running totals 1.2 -> 0.9 -> 1.3
assert close(np.cumsum(ballots), [1.2, 0.9, 1.3])

# Step 5: convex combination
assert close(w.sum(), 1.0) and (w >= 0).all()
assert x.min() < z < x.max() and x.min() == -1 and x.max() == 4

# Step 6.1: angle and signed distance to the boundary
assert close(np.linalg.norm(x), np.sqrt(21)) and close(np.sqrt(21), 4.583, 5e-4)
assert close(np.linalg.norm(w), np.sqrt(0.46)) and close(np.sqrt(0.46), 0.6782, 5e-5)
assert close(21 * 0.46, 9.66)
cos = z / (np.linalg.norm(x) * np.linalg.norm(w))
assert close(cos, 0.4183, 5e-5)
assert close(np.degrees(np.arccos(cos)), 65.27, 5e-3)
assert close(z / np.linalg.norm(w), 1.917, 5e-4)

# Step 6.2: bias b = -1.5 flips the decision
z_full = z - 1.5
assert close(z_full, -0.2) and close(sigmoid(z_full), 0.4502, 5e-5)

# Step 7: unbounded inputs overturn the high-weight expert
xa = np.array([1.0, -10.0, 4.0])
assert close(xa * w, [0.6, -3.0, 0.4]) and close(xa @ w, -2.0)
xb = np.array([-2.0, -1.0, 20.0])
assert close((xb * w)[:2].sum(), -1.5) and close(xb[2] * w[2], 2.0)
assert close(xb @ w, 0.5)

# AI section 1: logit voting vs probability voting
p = sigmoid(x)
assert close(p, [0.8808, 0.2689, 0.9820], 5e-5)
assert close(sigmoid(z), 0.7858, 5e-5)
assert close(w @ p, 0.7074, 5e-5)
assert 0.07 < sigmoid(z) - w @ p < 0.08  # "nearly 8 percentage points"

# AI section 1: in probability space the 0.1-weight expert moves the result by at most 0.1,
# and can flip a "no" only when the other two average above 4/9
p_close = np.array([0.49, 0.49, 1.0])
assert close(w @ p_close, 0.541)
m = (w[:2] @ p_close[:2]) / w[:2].sum()
assert m < 0.5 and m > 4 / 9 and close(4 / 9, 0.444, 5e-4)
assert close(0.9 * (4 / 9) + 0.1, 0.5)

print("p27 ok")
