"""Problem 48: bias shifts the decision boundary — offsets, rays, bias-free deep nets, prior init."""
import numpy as np

w = np.array([1.0, -1.0])
z0 = lambda x: w @ x            # without bias
z1 = lambda x: w @ x + 1.0      # with bias b = 1

# Step 1: boundary x2 = x1 through the origin
for t in (-2.0, 0.0, 1.5):
    assert np.isclose(z0(np.array([t, t])), 0)
assert z0(np.zeros(2)) == 0

# Step 2: boundary x2 = x1 + 1 (x1 = x2 - 1); intercepts (0, 1) and (-1, 0)
for t in (-2.0, 0.0, 1.5):
    assert np.isclose(z1(np.array([t, t + 1])), 0)
assert np.isclose(z1(np.array([0.0, 1.0])), 0) and np.isclose(z1(np.array([-1.0, 0.0])), 0)

# Step 3: shift = 1 along each axis, 1/sqrt(2) along the normal; foot of the perpendicular
norm = np.linalg.norm(w)
assert np.isclose(norm, np.sqrt(2)) and np.isclose(1 / norm, 0.7071, atol=5e-5)
foot = -1.0 * w / norm**2
assert np.allclose(foot, [-0.5, 0.5]) and np.isclose(z1(foot), 0)
assert np.isclose(np.linalg.norm(foot), 0.7071, atol=5e-5)
assert np.isclose(z1(np.zeros(2)) / norm, 0.7071, atol=5e-5)   # signed distance of the origin, positive side

# Step 4: classify test points
pts = {"O": [0, 0], "P": [1, 1.5], "Q": [2, 1], "R": [0, 2]}
expect0 = {"O": 0.0, "P": -0.5, "Q": 1.0, "R": -2.0}
expect1 = {"O": 1.0, "P": 0.5, "Q": 2.0, "R": -1.0}
for k, p in pts.items():
    p = np.array(p, float)
    assert np.isclose(z0(p), expect0[k]) and np.isclose(z1(p), expect1[k])

# Step 5: same ray — P and 3P
P = np.array([1.0, 1.5]); P3 = 3 * P
assert np.allclose(P3, [3.0, 4.5])
assert np.isclose(z0(P), -0.5) and np.isclose(z0(P3), -1.5)
assert np.isclose(z1(P), 0.5) and np.isclose(z1(P3), -0.5)
rng = np.random.default_rng(0)
for _ in range(1000):                       # no bias-free w separates P from 3P
    v = rng.standard_normal(2)
    assert np.isclose(v @ P3, 3 * (v @ P))

# AI §1: bias-free deep nets — f(0) = 0 for ReLU / tanh; ReLU nets are positively homogeneous
W1, W2, W3 = rng.standard_normal((8, 2)), rng.standard_normal((8, 8)), rng.standard_normal((1, 8))
net = lambda x, f: W3 @ f(W2 @ f(W1 @ x))
relu = lambda t: np.maximum(t, 0)
sigmoid = lambda t: 1 / (1 + np.exp(-t))
x = np.array([0.7, -1.2])
assert np.allclose(net(np.zeros(2), relu), 0) and np.allclose(net(np.zeros(2), np.tanh), 0)
for a in (0.5, 3.0, 10.0):
    assert np.allclose(net(a * x, relu), a * net(x, relu))
assert not np.allclose(net(3 * x, np.tanh), 3 * net(x, np.tanh))
# a bias-free tanh net can change sign along a ray: F(a) = 2 tanh(a) - 1.5 tanh(2a)
Ft = lambda a: 2 * np.tanh(a) - 1.5 * np.tanh(2 * a)
assert Ft(0.0) == 0 and Ft(0.1) < 0 and Ft(3.0) > 0
assert not np.allclose(net(np.zeros(2), sigmoid), 0)               # sigma(0) = 0.5 acts as a constant input
assert np.isclose(sigmoid(0.0), 0.5)

# AI §2: bias trick — a constant feature 1 restores the bias in a bias-free layer
w_aug = np.array([1.0, -1.0, 1.0])
for p in pts.values():
    p = np.array(p, float)
    assert np.isclose(w_aug @ np.append(p, 1.0), z1(p))

# AI §3: bias initialised to the log-odds of the prior
pi = 0.01
b0 = np.log(pi / (1 - pi))
assert np.isclose(b0, -4.5951, atol=5e-5) and np.isclose(sigmoid(b0), pi)
assert np.isclose(-np.log(0.5), 0.6931, atol=5e-5)                # initial BCE with b = 0
loss_prior = -(pi * np.log(pi) + (1 - pi) * np.log(1 - pi))      # = entropy of Bernoulli(0.01)
assert np.isclose(-np.log(pi), 4.6052, atol=5e-5) and np.isclose(-np.log(1 - pi), 0.01005, atol=5e-6)
assert np.isclose(loss_prior, 0.0560, atol=5e-5)
# the constant that minimises the expected BCE is the prior
grid = np.linspace(0.001, 0.2, 2000)
best = grid[np.argmin(-(pi * np.log(grid) + (1 - pi) * np.log(1 - grid)))]
assert abs(best - pi) < 2e-4

# Pitfall: Z-score turns a constant column into zeros (scale set to 1 when sigma = 0)
col = np.ones(5)
mu, sd = col.mean(), col.std()
assert sd == 0 and np.allclose((col - mu) / (sd if sd > 0 else 1.0), 0)

print("p48 ok")
