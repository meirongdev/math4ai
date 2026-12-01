"""Problem 26: dot product of a pixel row with a 1D filter."""
import numpy as np

close = lambda a, b, tol=1e-9: np.allclose(a, b, atol=tol)

# Given values
x = np.array([120.0, 200.0, 50.0, 180.0, 90.0])
w = np.array([0.3, -0.1, 0.5, 0.2, -0.4])

# Steps 1-5: element products
products = x * w
assert close(products, [36, -20, 25, 36, -36])

# Step 6: the response
r = x @ w
assert close(r, 41)

# Step 7: positive vs negative contributions
assert close(products[[0, 3]].sum(), 72) and close(products[[1, 4]].sum(), -56)

# Step 8.1-8.2: weight sum, patch mean, flat and white patches
assert close(w.sum(), 0.5)
mean = x.mean()
assert close(x.sum(), 640) and close(mean, 128)
assert close(np.full(5, 128.0) @ w, 64) and close(np.full(5, 255.0) @ w, 127.5)

# Step 8.3: DC term + contrast term
xc = x - mean
assert close(xc, [-8, 72, -78, 52, -38])
assert close(xc * w, [-2.4, -7.2, -39.0, 10.4, 15.2])
assert close(xc @ w, -23) and close(mean * w.sum() + xc @ w, 41)

# Step 8.4: cosine, angle, and ZNCC
assert close(x @ x, 97_400) and close(np.linalg.norm(x), 312.090, 5e-4)
assert close(w @ w, 0.55) and close(np.linalg.norm(w), 0.7416, 5e-5)
assert close((x @ x) * (w @ w), 53_570)
cos = r / (np.linalg.norm(x) * np.linalg.norm(w))
assert close(cos, 0.1771, 5e-5)
assert close(np.degrees(np.arccos(cos)), 79.80, 5e-3)
wc = w - w.mean()
assert close(wc, [0.2, -0.2, 0.4, 0.1, -0.5])
assert close(xc @ xc, 15_480) and close(wc @ wc, 0.5)
assert close(xc @ wc, -23)
assert close(np.linalg.norm(xc) * np.linalg.norm(wc), 87.98, 5e-3)
zncc = lambda a, b: (a - a.mean()) @ (b - b.mean()) / (
    np.linalg.norm(a - a.mean()) * np.linalg.norm(b - b.mean()))
assert close(zncc(x, w), -0.2614, 5e-5)

# Step 8.5: sliding the filter over a 7-pixel row
s = np.array([100.0, 120.0, 200.0, 50.0, 180.0, 90.0, 40.0])
windows = np.lib.stride_tricks.sliding_window_view(s, 5)
assert windows.shape == (3, 5) and close(windows[1], x)
assert close(windows * w, [[30, -12, 100, 10, -72],
                           [36, -20, 25, 36, -36],
                           [60, -5, 90, 18, -16]])
feat = windows @ w
assert close(feat, [56, 41, 147])
assert close(np.correlate(s, w, mode="valid"), feat)
# window 3: brightest 200 on 0.3, second-brightest 180 on 0.5, darkest 40 on -0.4
w3 = windows[2]
order = np.argsort(w3)[::-1]
assert w3[order[0]] == 200 and w[order[0]] == 0.3
assert w3[order[1]] == 180 and w[order[1]] == w.max()
assert w3.argmin() == w.argmin()
assert close(w3.sum(), 560) and close(w3.mean(), 112)
assert close(w3.mean() * w.sum(), 56) and close((w3 - w3.mean()) @ w, 91)

# AI section 1: dimensions of a flattened window
assert 3 * 3 == 9 and 3 * 3 * 3 == 27 and 3 * 3 * 256 == 2304

# AI section 3: brightening by 50 changes the cosine but not the ZNCC
cos_of = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
assert close(cos_of(x + 50, w), 0.2134, 5e-5)
assert close(zncc(x + 50, w), zncc(x, w)) and close(zncc(2 * x, w), zncc(x, w))
assert close(cos_of(2 * x, w), cos)  # NCC (cosine) ignores contrast scaling

# AI section 4: cross-correlation vs flipped convolution
assert close(w[::-1], [-0.4, 0.2, 0.5, -0.1, 0.3])
assert close(np.convolve(s, w, mode="valid"), [133, 26, 23])

print("p26 ok")
