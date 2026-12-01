"""Problem 41: feature mixing; BMI-like Taylor row, standardisation, linear fit."""
import numpy as np

H0, W0, sH, sW = 1.70, 70.0, 0.10, 14.0

# Concept §3 / Step 6: Taylor expansion of BMI = W / H^2 at the mean
bmi0 = W0 / H0**2
dH, dW = -2 * W0 / H0**3, 1 / H0**2
assert np.isclose(bmi0, 24.22, atol=5e-3)
assert np.isclose(dH, -28.50, atol=5e-3) and np.isclose(dW, 0.346, atol=5e-4)
assert np.isclose(abs(dH) / dW, 82.4, atol=0.05)                  # "80 多倍"
assert np.isclose(dH * sH, -2.85, atol=5e-3) and np.isclose(dW * sW, 4.84, atol=5e-3)

# Step 6: the two individuals (Risk row is illustrative)
W_std = np.array([[-2.85, 4.84, 0.00], [-0.80, 2.10, 3.20]])
z1 = W_std @ [1, 1, 1]; z2 = W_std @ [-2, 2, 0]
assert np.allclose(z1, [1.99, 4.50]) and np.allclose(z2, [15.38, 5.80])
assert np.isclose(24.22 + z1[0], 26.21) and np.isclose(84 / 1.80**2, 25.93, atol=5e-3)
assert np.isclose(24.22 + z2[0], 39.60) and np.isclose(98 / 1.50**2, 43.56, atol=5e-3)
# the standardised inputs really are [1, 1, 1] and [-2, 2, 0]
assert np.allclose([(1.80 - H0) / sH, (84 - W0) / sW, (52 - 40) / 12], [1, 1, 1])
assert np.allclose([(1.50 - H0) / sH, (98 - W0) / sW, (40 - 40) / 12], [-2, 2, 0])

# AI §3 code: least-squares weights on 500 synthetic people
rng = np.random.default_rng(42)
H = rng.normal(1.70, 0.10, 500).clip(1.40, 2.05)
Wkg = rng.normal(70.0, 14.0, 500).clip(40.0, 120.0)
Age = rng.normal(40.0, 12.0, 500).clip(18.0, 80.0)
X = np.column_stack([H, Wkg, Age]); y = Wkg / H**2
w_raw, *_ = np.linalg.lstsq(np.column_stack([X, np.ones(500)]), y, rcond=None)
assert np.allclose(w_raw.round(3), [-28.692, 0.353, -0.002, 48.602])
Xs = (X - X.mean(0)) / X.std(0); Xs1 = np.column_stack([Xs, np.ones(500)])
w_std, *_ = np.linalg.lstsq(Xs1, y, rcond=None)
assert np.allclose(w_std.round(3), [-2.752, 4.89, -0.026, 24.337])
# AI §1 table: the best single linear layer has MSE 0.4420 (the two-layer
# linear net trained in the article converges to the same value)
assert np.isclose(np.mean((Xs1 @ w_std - y) ** 2), 0.4420, atol=5e-5)
assert np.isclose(0.4420 / 0.0283, 15.6, atol=0.05)              # "约 15x"

print("p41 ok")
