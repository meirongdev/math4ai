"""Problem 9: L1 vs. L2 norms (chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)."""
import numpy as np

x = np.array([3.0, -4.0])

# Step 1-2: L1 = 7, L2 = 5
assert np.abs(x).sum() == 7
assert np.linalg.norm(x) == 5

# Step 3: ||x||_1^2 = sum x_i^2 + cross terms >= ||x||_2^2
assert np.abs(x).sum() ** 2 == 25 + 2 * 3 * 4 == 49 >= 25


def proj_l1_ball(v, radius=1.0):
    """Euclidean projection onto {w : ||w||_1 <= radius} (sort-based algorithm)."""
    if np.abs(v).sum() <= radius:
        return v.copy()
    u = np.sort(np.abs(v))[::-1]
    cs = np.cumsum(u)
    k = np.arange(1, len(v) + 1)
    rho = np.nonzero(u * k > cs - radius)[0][-1]
    tau = (cs[rho] - radius) / (rho + 1)
    return np.sign(v) * np.maximum(np.abs(v) - tau, 0)


def soft_threshold(v, t):
    return np.sign(v) * np.maximum(np.abs(v) - t, 0)


# AI 拓展 §1.1: strip example (edge interior) and wedge example (corner)
w_edge = np.array([1.2, 0.9])
shift = (w_edge.sum() - 1) / 2
assert np.isclose(shift, 0.55)
assert np.allclose(w_edge - shift, [0.65, 0.35])
assert np.allclose(proj_l1_ball(w_edge), [0.65, 0.35])

w_corner = np.array([0.3, 2.0])
foot = w_corner - (w_corner.sum() - 1) / 2
assert np.allclose(foot, [-0.35, 1.35])  # outside the segment
assert np.allclose(proj_l1_ball(w_corner), [0.0, 1.0])
assert w_corner[1] - 1 >= abs(w_corner[0])  # inside the corner's 90-degree wedge

# AI 拓展 §1.2: share of the four wedges in [-R, R]^2 outside the diamond = 4(R-1)^2 / (4R^2 - 2)
rng = np.random.default_rng(0)
for R, pct in [(2, 0.29), (5, 0.65), (20, 0.90)]:
    frac = 4 * (R - 1) ** 2 / (4 * R**2 - 2)
    assert round(frac, 2) == pct
    pts = rng.uniform(-R, R, (20000, 2))
    pts = pts[np.abs(pts).sum(1) > 1]
    on_corner = np.array([(np.abs(proj_l1_ball(p)) < 1e-12).any() for p in pts]).mean()
    assert abs(on_corner - frac) < 0.02

# AI 拓展 §1.3: penalized form with L = 0.5||w - w*||^2 is solved by soft thresholding;
# w1 = 0 exactly when |dL/dw1 at w1=0| = |w1*| <= lambda
assert np.allclose(soft_threshold(w_corner, 1.0), [0.0, 1.0])
assert abs(-w_corner[0]) <= 1.0
assert np.allclose(soft_threshold(w_edge, 0.55), [0.65, 0.35])
assert abs(-w_edge[0]) > 0.55
# the penalized solutions coincide with the constrained (ball) solutions above
assert np.allclose(soft_threshold(w_corner, 1.0), proj_l1_ball(w_corner))
assert np.allclose(soft_threshold(w_edge, 0.55), proj_l1_ball(w_edge))

# AI 拓展 §1.4: one proximal step with eta = 1 from any start lands on the exact solution
w0 = np.array([5.0, -3.0])
step = w0 - 1.0 * (w0 - w_corner)  # gradient step on L
assert np.allclose(soft_threshold(step, 1.0 * 1.0), [0.0, 1.0])

# plain subgradient descent hovers around 0 instead of landing on it
w = np.array([0.42])
for _ in range(50):
    w = w - 0.05 * (0.0 + 1.0 * np.sign(w))  # L has no pull on this weight, lambda = 1
assert w[0] != 0 and abs(w[0]) <= 0.05

print("p09 ok")
