"""Problem 10: a 3D RGB input vector (chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)."""
import numpy as np

x = np.array([200.0, 100.0, 50.0])

# Step 1: L2 norm
assert x @ x == 40000 + 10000 + 2500 == 52500
n = np.linalg.norm(x)
assert np.isclose(n, 229.1288, atol=5e-5) and np.isclose(n, 229.13, atol=5e-3)

# Step 2: unit vector
u = x / n
assert np.allclose(u, [0.87287, 0.43644, 0.21822], atol=5e-6)
assert np.allclose(u, [0.873, 0.436, 0.218], atol=5e-4)

# Step 3: norm check with the 3-decimal values, and with the exact values
u3 = np.array([0.873, 0.436, 0.218])
assert np.allclose(u3**2, [0.762129, 0.190096, 0.047524])
assert np.isclose((u3**2).sum(), 0.999749)
assert np.isclose(np.sqrt((u3**2).sum()), 0.99987, atol=5e-6)
assert np.isclose(np.linalg.norm(u), 1.0)

# AI 拓展 §1: ratio 4:2:1 is kept; halving the light gives the same unit vector
assert np.allclose(u / u[2], [4, 2, 1])
dim = x / 2
assert dim @ dim == 13125 and np.isclose(np.linalg.norm(dim), 114.56, atol=5e-3)
assert np.allclose(dim / np.linalg.norm(dim), u)

# Concept §1: a 1920 x 1080 photo has over 2.07 million pixel vectors
assert 1920 * 1080 == 2_073_600

# AI 拓展 §2: a 3x3 window over 3 channels is a 27-dim vector; HWC vs CHW indexing pick the same pixel
assert 3 * 3 * 3 == 27
rng = np.random.default_rng(0)
hwc = rng.integers(0, 256, (4, 5, 3))
chw = hwc.transpose(2, 0, 1)
y_, x_ = 2, 3
assert np.array_equal(hwc[y_, x_, :], chw[:, y_, x_])
patch = hwc[1:4, 2:5, :].reshape(-1)
kernel = rng.standard_normal((3, 3, 3))
assert patch.shape == (27,)
assert np.isclose(kernel.reshape(-1) @ patch, (kernel * hwc[1:4, 2:5, :]).sum())

print("p10 ok")
