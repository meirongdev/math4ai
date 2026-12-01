"""Problem 47: pre-activation output z = Wx + b — row/column views, checksum, Jacobian, BF16."""
import numpy as np

W = np.array([[0.5, -0.2, 0.8], [0.3, 0.7, -0.4]])
x = np.array([3.0, -1.0, 2.0])
b = np.array([0.1, -0.3])

# Step 1-2: z1 = 1.5 + 0.2 + 1.6 + 0.1 = 3.4
prod = W * x
assert np.allclose(prod[0], [1.5, 0.2, 1.6]) and np.isclose(prod[0].sum() + b[0], 3.4)
# Step 3-4: z2 = 0.9 - 0.7 - 0.8 - 0.3 = -0.9
assert np.allclose(prod[1], [0.9, -0.7, -0.8]) and np.isclose(prod[1].sum() + b[1], -0.9)
# Step 5
z = W @ x + b
assert np.allclose(z, [3.4, -0.9]) and (W @ x[:, None] + b[:, None]).shape == (2, 1)

# Step 6: column view 3*W[:,0] - 1*W[:,1] + 2*W[:,2] + b
assert np.allclose(3 * W[:, 0], [1.5, 0.9]) and np.allclose(-1 * W[:, 1], [0.2, -0.7])
assert np.allclose(2 * W[:, 2], [1.6, -0.8])
assert np.allclose(3 * W[:, 0] - W[:, 1] + 2 * W[:, 2] + b, z)

# Step 7: checksum 1^T z = (1^T W) x + 1^T b
colsum = W.sum(axis=0)
assert np.allclose(colsum, [0.8, 0.5, 0.4]) and np.allclose(colsum * x, [2.4, -0.5, 0.8])
assert np.isclose(colsum @ x, 2.7) and np.isclose(b.sum(), -0.2)
assert np.isclose(colsum @ x + b.sum(), 2.5) and np.isclose(z.sum(), 2.5)
assert np.allclose(prod.sum(axis=0), [2.4, -0.5, 0.8])          # diagram's column-sum row
# a sign slip in (-0.2)(-1) would give z1 = 3.0 and the checksum 2.1 instead of 2.5
assert np.isclose(3.0 + z[1], 2.1)

# Step 8: activations
relu = np.maximum(z, 0)
sig = 1 / (1 + np.exp(-z))
assert np.allclose(relu, [3.4, 0.0]) and np.allclose(sig, [0.9677, 0.2891], atol=5e-5)

# AI §1: Jacobian dz/dx = W; x2: -1 -> 0 shifts z by W[:,1]
dx = np.array([0.0, 1.0, 0.0])
assert np.allclose(W @ dx, [-0.2, 0.7])
assert np.allclose(W @ (x + dx) + b, [3.2, -0.2]) and np.allclose(z + W @ dx, [3.2, -0.2])
# finite differences reproduce W exactly (up to rounding) for any step size
for h in (1e-3, 1.0, 10.0):
    J = np.column_stack([(W @ (x + h * e) + b - z) / h for e in np.eye(3)])
    assert np.allclose(J, W)
# with ReLU: local Jacobian diag(1[z>0]) W kills row 2 here
J_relu = np.diag((z > 0).astype(float)) @ W
assert np.allclose(J_relu, [[0.5, -0.2, 0.8], [0, 0, 0]])
assert np.allclose(np.maximum(W @ (x + dx) + b, 0), [3.2, 0.0])   # z2 = -0.2, still 0
x_big = np.array([3.0, 1.0, 2.0])                                   # x2: -1 -> 1
z_big = W @ x_big + b
assert np.allclose(z_big, [3.0, 0.5]) and np.allclose(np.maximum(z_big, 0), [3.0, 0.5])
assert np.allclose(np.maximum(z, 0) + J_relu @ (x_big - x), [3.0, 0.0])  # local prediction misses a2
# weight gradient of z1 w.r.t. row 1 is x
assert np.allclose(x, [3, -1, 2])

# AI §3: float64 / float32 / BF16 (round-to-nearest-even emulation)
def to_bf16(a):
    u = np.asarray(a, dtype=np.float32).view(np.uint32).astype(np.uint64)
    u = ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) << 16
    return u.astype(np.uint32).view(np.float32).astype(np.float64)

assert z[1] != -0.9 and np.isclose(z[1], -0.9)                       # -0.9000000000000001
z32 = W.astype(np.float32) @ x.astype(np.float32) + b.astype(np.float32)
assert z32[0] == np.float32(3.4) and float(z32[0]) != 3.4
assert np.isclose(float(z32[0]), 3.4000000953674316, rtol=0, atol=1e-15)
Wb, bb = to_bf16(W), to_bf16(b)
assert np.allclose(Wb, [[0.5, -0.2001953125, 0.80078125], [0.30078125, 0.69921875, -0.400390625]], rtol=0, atol=0)
assert np.allclose(bb, [0.10009765625, -0.30078125], rtol=0, atol=0)
zb_exact = Wb @ x + bb
assert np.allclose(zb_exact, [3.40185546875, -0.8984375], rtol=0, atol=0)
zb = to_bf16(zb_exact)
assert np.allclose(zb, [3.40625, -0.8984375], rtol=0, atol=0)
assert np.isclose(2.0**-6, 0.015625) and np.isclose(2.0**-8, 0.00390625)   # BF16 spacing in [2,4) and [0.5,1)
assert np.isclose((zb[0] - 3.4) / 3.4 * 100, 0.18, atol=5e-3)
assert np.isclose((zb[1] + 0.9) / 0.9 * 100, 0.17, atol=5e-3)

# Pitfall: adding the bias to every product
assert np.isclose((prod[0] + b[0]).sum(), 3.6)

print("p47 ok")
