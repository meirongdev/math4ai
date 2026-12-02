# 把 4 维输入降到 2 维输出：线性压缩与信息丢失 (Transform 4D Input to 2D Output: Linear Compression and Information Loss)

[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 用没有偏置的 $\mathbf{W}\mathbf{x}$ 把 $3$ 维输入压到 $2$ 维，看到一整条 $1$ 维零空间直线会坍缩成同一个输出；[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 则数过 $3 \to 2$ 线性层的参数。本题把输入维度拉到 $4$ 维，先统计 $4 \to 2$ 线性层的参数量、算完 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，再把压缩的数学结构讲透：多出 $2$ 个维度后，丢掉的不再是一条线而是一整张 $2$ 维平面；在全空间 $\mathbb{R}^4$ 里，只看 $\mathbf{z}$ 永远无法唯一还原出原始输入 $\mathbf{x}$。

更进一步，只用 $\mathbf{W}^T$ 也无法把输出还原成 $\mathbf{x}$ 中真正被保留下来的那一部分：当 $\mathbf{W}$ 的两行既不正交也不是单位长度时，必须用到**右伪逆 (Right Pseudoinverse)** $\mathbf{W}^+$，才能算出 $\mathbf{x}$ 在**行空间 (Row Space)** 里的投影、看清这一层究竟保留了多少比例的信号、又把多少比例扔进了零空间。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 四维到二维：压缩掉一整张二维平面

由**秩-零度定理 (Rank-Nullity Theorem)**（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §2）：

$$\operatorname{rank}(\mathbf{W}) + \dim\ker(\mathbf{W}) = n_{\text{in}}$$

对于 $2 \times 4$ 的矩阵 $\mathbf{W}$，输入维度 $n_{\text{in}} = 4$。只要 $\mathbf{W}$ 的两行线性无关（$\operatorname{rank}(\mathbf{W}) = 2$），零空间 $\ker(\mathbf{W}) = \{\mathbf{n} \in \mathbb{R}^4 : \mathbf{W}\mathbf{n} = \mathbf{0}\}$ 的维数就是 $4 - 2 = 2$。

这意味着从已知的 $\mathbf{z}$ 反解 $\mathbf{W}\mathbf{x} = \mathbf{z} - \mathbf{b}$，只有 $2$ 个线性方程却有 $4$ 个未知数（欠定方程组）：任取零空间中的两个线性无关向量 $\mathbf{n}_1, \mathbf{n}_2$，所有形如

$$\mathbf{x}' = \mathbf{x} + c_1\mathbf{n}_1 + c_2\mathbf{n}_2 \qquad (c_1, c_2 \in \mathbb{R})$$

的向量组成一张 $2$ 维平面，整张平面上的每一个 $4$ 维点都会产生完全相同的输出 $\mathbf{z}$。

### 2. 行空间保留了什么，右伪逆怎样找出最小范数原像

虽然无法唯一恢复整个 $\mathbf{x}$，但我们可以把任意 $\mathbf{x} \in \mathbb{R}^4$ 正交拆成两部分：

$$\mathbf{x} = \mathbf{x}_{\parallel} + \mathbf{x}_{\perp}, \qquad \mathbf{x}_{\parallel} \in \operatorname{row}(\mathbf{W}), \quad \mathbf{x}_{\perp} \in \ker(\mathbf{W})$$

其中 $\operatorname{row}(\mathbf{W}) = \operatorname{span}(\mathbf{W}_{1,:}^T, \mathbf{W}_{2,:}^T)$ 是 $\mathbf{W}$ 各行张成的 $2$ 维**行空间 (Row Space)**，它与零空间 $\ker(\mathbf{W})$ 相互正交（$\mathbf{x}_{\parallel}\cdot\mathbf{x}_{\perp} = 0$）。因为 $\mathbf{W}\mathbf{x}_{\perp} = \mathbf{0}$，输出 $\mathbf{z} = \mathbf{W}\mathbf{x}_{\parallel} + \mathbf{b}$ 只取决于 $\mathbf{x}_{\parallel}$。

在行空间里，由 $\mathbf{x}_{\parallel} = \mathbf{W}^T\boldsymbol{\alpha}$ 与 $\mathbf{W}\mathbf{x}_{\parallel} = \mathbf{z} - \mathbf{b}$ 可解出 $\boldsymbol{\alpha} = (\mathbf{W}\mathbf{W}^T)^{-1}(\mathbf{z} - \mathbf{b})$，从而得到行满秩矩阵的**右伪逆 (Right Pseudoinverse)**：

$$\mathbf{W}^+ = \mathbf{W}^T(\mathbf{W}\mathbf{W}^T)^{-1}, \qquad \mathbf{x}_{\parallel} = \mathbf{W}^+(\mathbf{z} - \mathbf{b})$$

$\mathbf{W}\mathbf{W}^+ = \mathbf{I}_2$，所以 $\mathbf{x}_{\parallel}$ 一定能精确映射回 $\mathbf{z}$；由勾股定理 $\lVert\mathbf{x}'\rVert^2 = \lVert\mathbf{x}_{\parallel}\rVert^2 + \lVert\mathbf{x}'_{\perp}\rVert^2$（[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)），$\mathbf{x}_{\parallel}$ 也是所有能产生同一个 $\mathbf{z}$ 的 $4$ 维输入中 L2 范数最小的那一个。

---

## 数学符号说明 (Notation)

- **输入与输出向量 (Input & Output Vectors)**: $\mathbf{x} \in \mathbb{R}^{4 \times 1}$，$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **权重矩阵与偏置 (Weight Matrix & Bias)**: $\mathbf{W} \in \mathbb{R}^{2 \times 4}$，$\mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **行空间与零空间 (Row Space & Nullspace)**: $\operatorname{row}(\mathbf{W}) \subset \mathbb{R}^4$ 与 $\ker(\mathbf{W}) \subset \mathbb{R}^4$，在 $\mathbf{W}$ 行满秩时维数均为 $2$ 且正交互补（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md)）
- **右伪逆 (Right Pseudoinverse)**: $\mathbf{W}^+ = \mathbf{W}^T(\mathbf{W}\mathbf{W}^T)^{-1} \in \mathbb{R}^{4 \times 2}$，满足 $\mathbf{W}\mathbf{W}^+ = \mathbf{I}_2$
- **正交拆解 (Orthogonal Decomposition)**: $\mathbf{x} = \mathbf{x}_{\parallel} + \mathbf{x}_{\perp}$，其中 $\mathbf{x}_{\parallel} = \mathbf{W}^+(\mathbf{z} - \mathbf{b})$ 为保留分量，$\mathbf{x}_{\perp} \in \ker(\mathbf{W})$ 为丢失分量

---

## 实践练习 (Problem 53)

### 把 4 维输入降到 2 维输出 (Transform 4D Input to 2D Output)

**难度等级**: Intermediate (中等)  
**核心概念**: 把降维看作信息压缩 (Dimension Reduction as Information Compression)

#### 问题描述 (Problem Statement)

一个线性层用 $2 \times 4$ 的权重矩阵 $\mathbf{W}$ 和偏置 $\mathbf{b}$ 把 $4$ 维输入 $\mathbf{x}$ 映射到 $2$ 维输出 $\mathbf{z}$。统计该层的参数个数，计算给定输入下的输出 $\mathbf{z}$，并解释信息丢失的含义。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 1 \\ 0 \\ -1 \\ 2 \end{bmatrix}, \qquad \mathbf{W} = \begin{bmatrix} 0.5 & 0.3 & -0.2 & 0.1 \\ 0.1 & -0.4 & 0.6 & 0.2 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的要求 | 数学上在做什么 | 对应步骤 |
| --- | --- | --- |
| “统计参数个数” | 权重元素数 $n_{\text{out}}n_{\text{in}}$ 加偏置 $n_{\text{out}}$ | Step 1 |
| “计算 $4 \to 2$ 的输出 $\mathbf{z}$” | 两行分别与 $\mathbf{x}$ 做点积再加 $\mathbf{b}$ | Step 2–4 |
| “解释信息丢失” | 找出 $2$ 维零空间 $\ker(\mathbf{W})$ 并做正交拆解 | Step 5，Step 6 |

#### 降维示意图 (Dimension Reduction Diagram)

```text
   x (4 x 1)            W (2 x 4)                     b (2 x 1)        z (2 x 1)
   +------+     +-------------------------+           +-------+        +-------+
   |   1  |     |  0.5   0.3  -0.2   0.1  |           |  0.1  |        |  1.0  |
   |   0  |---->|  0.1  -0.4   0.6   0.2  |   +       | -0.1  |  ===>  | -0.2  |
   |  -1  |     +-------------------------+           +-------+        +-------+
   |   2  |                                                                ^
   +------+     x + c1*n1 + c2*n2  (2D nullspace plane in R^4) ------------+
```

* 输入 $\mathbf{x}$ 有 $4$ 个自由度，经过 $2 \times 4$ 的矩阵乘法只留下 $2$ 个输出坐标；
* 沿零空间平面 $\operatorname{span}(\mathbf{n}_1, \mathbf{n}_2)$ 的任意平移都会落到同一个 $[1.0, -0.2]^T$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 统计参数个数**

按 [Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) Step 5 的参数计数公式（设偏置时）：

$$\text{参数量} = n_{\text{out}} \times n_{\text{in}} + n_{\text{out}} = 2 \times 4 + 2 = 8 + 2 = 10$$

共 $8$ 个权重、$2$ 个偏置，合计 $10$ 个参数（若设为无偏置 `bias=False`，则只有 $8$ 个权重参数）。

**Step 2: 计算第一个输出分量 $z_1$**

$$z_1 = \mathbf{W}_{1,:}\cdot\mathbf{x} + b_1 = (0.5)(1) + (0.3)(0) + (-0.2)(-1) + (0.1)(2) + 0.1$$

$$z_1 = 0.5 + 0 + 0.2 + 0.2 + 0.1 = 1.0$$

**Step 3: 计算第二个输出分量 $z_2$**

$$z_2 = \mathbf{W}_{2,:}\cdot\mathbf{x} + b_2 = (0.1)(1) + (-0.4)(0) + (0.6)(-1) + (0.2)(2) + (-0.1)$$

$$z_2 = 0.1 + 0 - 0.6 + 0.4 - 0.1 = -0.2$$

用 [Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 7 的校验和验算：$\mathbf{W}$ 的列和为 $[0.6, -0.1, 0.4, 0.3]$，与 $\mathbf{x}$ 点积得 $0.6 + 0 - 0.4 + 0.6 = 0.8$，加上 $\mathbf{1}^T\mathbf{b} = 0.1 - 0.1 = 0$ 为 $0.8$，与 $z_1 + z_2 = 1.0 - 0.2 = 0.8$ 一致。

**Step 4: 汇总输出向量**

$$\mathbf{z} = \begin{bmatrix} 1.0 \\ -0.2 \end{bmatrix}$$

$4$ 个输入特征被压缩成了 $2$ 个输出数值。

**Step 5: 用零空间验证“为什么无法恢复原始输入”**

$\mathbf{W}$ 的两行显然不成比例，因此 $\operatorname{rank}(\mathbf{W}) = 2$，零空间 $\ker(\mathbf{W})$ 的维数为 $4 - 2 = 2$。容易直接代回验算下面两个线性无关的向量都满足 $\mathbf{W}\mathbf{n} = \mathbf{0}$：

$$\mathbf{n}_1 = \begin{bmatrix} 0 \\ 1 \\ 1 \\ -1 \end{bmatrix}, \qquad \mathbf{n}_2 = \begin{bmatrix} 1 \\ -0.9 \\ 0 \\ -2.3 \end{bmatrix}$$

* 对 $\mathbf{n}_1$：$0.5(0) + 0.3(1) - 0.2(1) + 0.1(-1) = 0$，$0.1(0) - 0.4(1) + 0.6(1) + 0.2(-1) = 0$；
* 对 $\mathbf{n}_2$：$0.5(1) + 0.3(-0.9) + 0.1(-2.3) = 0.5 - 0.27 - 0.23 = 0$，$0.1(1) - 0.4(-0.9) + 0.2(-2.3) = 0.1 + 0.36 - 0.46 = 0$。

于是把 $\mathbf{x}$ 沿任意 $c_1\mathbf{n}_1 + c_2\mathbf{n}_2$ 平移，输出都不变。取两个具体不同的 $4$ 维输入：

$$\mathbf{x}' = \mathbf{x} + \mathbf{n}_1 = \begin{bmatrix} 1 \\ 1 \\ 0 \\ 1 \end{bmatrix}, \qquad \mathbf{x}'' = \mathbf{x} + \mathbf{n}_2 = \begin{bmatrix} 2 \\ -0.9 \\ -1 \\ -0.3 \end{bmatrix}$$

代入得 $\mathbf{W}\mathbf{x}' + \mathbf{b} = [0.5+0.3+0.1+0.1,\ 0.1-0.4+0.2-0.1]^T = [1.0, -0.2]^T$，同样 $\mathbf{W}\mathbf{x}'' + \mathbf{b} = [1.0, -0.2]^T$。在全空间 $\mathbb{R}^4$ 中，单看 $\mathbf{z} = [1.0, -0.2]^T$ 无法分辨原输入究竟是 $\mathbf{x}$、$\mathbf{x}'$、$\mathbf{x}''$ 还是该平面上的其他无穷多个点。

**补充边界**：这一结论对“在 $\mathbb{R}^4$ 中任意取 $\mathbf{x}$”成立；如果先验已知真实输入落在某个与 $\ker(\mathbf{W})$ 互补的 $2$ 维子空间（例如 $\operatorname{row}(\mathbf{W})$），或者满足强稀疏约束（如压缩感知），才有可能恢复。

**Step 6（补充）: 计算行空间保留分量 $\mathbf{x}_{\parallel}$ 与丢失分量 $\mathbf{x}_{\perp}$**

先算 $\mathbf{W}\mathbf{W}^T$ 与 $\mathbf{z} - \mathbf{b} = [0.9, -0.1]^T$：

$$\mathbf{W}\mathbf{W}^T = \begin{bmatrix} 0.5^2+0.3^2+0.2^2+0.1^2 & 0.05-0.12-0.12+0.02 \\ 0.05-0.12-0.12+0.02 & 0.1^2+0.4^2+0.6^2+0.2^2 \end{bmatrix} = \begin{bmatrix} 0.39 & -0.17 \\ -0.17 & 0.57 \end{bmatrix}$$

行列式为 $0.39 \times 0.57 - (-0.17)^2 = 0.1934$，解 $(\mathbf{W}\mathbf{W}^T)\boldsymbol{\alpha} = [0.9, -0.1]^T$ 得 $\boldsymbol{\alpha} \approx [2.5646, 0.5895]^T$，从而

$$\mathbf{x}_{\parallel} = \mathbf{W}^T\boldsymbol{\alpha} \approx \begin{bmatrix} 1.3413 \\ 0.5336 \\ -0.1593 \\ 0.3744 \end{bmatrix}, \qquad \mathbf{x}_{\perp} = \mathbf{x} - \mathbf{x}_{\parallel} \approx \begin{bmatrix} -0.3413 \\ -0.5336 \\ -0.8407 \\ 1.6256 \end{bmatrix}$$

核对能量拆解：$\lVert\mathbf{x}\rVert^2 = 1^2 + 0^2 + (-1)^2 + 2^2 = 6$，其中行空间保留的 $\lVert\mathbf{x}_{\parallel}\rVert^2 \approx 2.2492$（约占 $37.49\%$），而落入零空间、对输出毫无贡献的 $\lVert\mathbf{x}_{\perp}\rVert^2 \approx 3.7508$（约占 $62.51\%$）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 为什么不能直接用 $\mathbf{W}^T$ 还原，以及“有用组合”从哪里来

新手常把逆变换写成 $\mathbf{W}^T(\mathbf{z} - \mathbf{b})$，但这只在 $\mathbf{W}$ 的两行彼此正交且为单位向量（$\mathbf{W}\mathbf{W}^T = \mathbf{I}_2$）时才成立。本题 $\mathbf{W}\mathbf{W}^T$ 对角线不是 $1$、非对角线为 $-0.17 \ne 0$：

$$\mathbf{W}^T(\mathbf{z} - \mathbf{b}) = \begin{bmatrix} 0.5 & 0.1 \\ 0.3 & -0.4 \\ -0.2 & 0.6 \\ 0.1 & 0.2 \end{bmatrix}\begin{bmatrix} 0.9 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 0.44 \\ 0.31 \\ -0.24 \\ 0.07 \end{bmatrix}$$

把它再送回编码层，得到 $\mathbf{W}\bigl(\mathbf{W}^T(\mathbf{z} - \mathbf{b})\bigr) + \mathbf{b} = [0.468, -0.31]^T \ne [1.0, -0.2]^T$，连输出都对不上；只有右伪逆 $\mathbf{W}^+$ 给出的 $\mathbf{x}_{\parallel}$ 才满足 $\mathbf{W}\mathbf{x}_{\parallel} + \mathbf{b} = \mathbf{z}$。在神经网络自编码器中，解码器通常会单独训练一套权重 $\mathbf{W}_{\text{dec}}$（即使与 $\mathbf{W}_{\text{enc}}^T$ 绑定权重，也要靠反向传播让编码器学会接近半正交或与偏置配合的投影）。

此外，降维层**不会自动“只保留最有用的特征组合”**。一个 $2 \times 4$ 矩阵只是取了 $2$ 个线性组合，究竟保留哪些方向完全取决于训练目标：

* 用均方误差重构自身（线性自编码器）：学到数据方差最大的前 $2$ 个主成分张成的子空间，即 PCA（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3）；
* 接分类或回归损失：保留最能区分标签的方向，哪怕该方向在原始输入里的方差很小；
* 未经训练的随机投影：既不最保方差也不区分标签，但在高维下近似保持样本间的两两距离（Johnson–Lindenstrauss 引理的思路）。

### 2. 真正的压缩架构：自编码器、瓶颈层与 Transformer 的真实结构

$4 \to 2$ 这类降维线性层在深度学习中主要出现在三类位置：

* **自编码器与变分自编码器 (Autoencoder / VAE)**：编码器把高维输入压到低维潜变量 $\mathbf{z}$，解码器再尝试重建。与纯线性投影不同，编码器和解码器层间加入非线性激活后，信息不再被压在平直子空间上，而是映射到一条弯曲的低维流形上（无激活的 $3 \to 2 \to 3$ 瓶颈见 [Problem 49](./49-stack-two-linear-layers.md) AI 拓展 §1）。
* **网络内部瓶颈 (Bottleneck Layers)**：例如 ResNet 残差块先用 $1 \times 1$ 卷积把通道压缩（如 $256 \to 64$）、做空间卷积后再升回 $256$；LoRA 适配器用 $d \to r \to d$ 的窄通道拟合权重增量（[Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。
* **Transformer 中的低秩投影，而非“前几层逐层压缩”**：标准 Transformer 块从第一层到最后一层都保持残差流宽度 $d_{\text{model}}$ 不变，其中 FFN 还是先**升维**（$d_{\text{model}} \to 4d_{\text{model}}$）再降回 $d_{\text{model}}$（[Problem 50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §1），并没有“靠早期 Transformer 层把特征维度逐层压窄”的机制。Transformer 里真正的降维压缩发生在：词嵌入输入或视觉分块嵌入把离散/像素高维信号压进 $d_{\text{model}}$，注意力各头用 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V \in \mathbb{R}^{d_k \times d_{\text{model}}}$ 压到较小的头维度 $d_k$，以及部分架构把 KV 缓存先压缩进低秩潜向量再解压（如 MLA）。

### 3. 代码实现与数值细节

```python
import numpy as np

x = np.array([1.0, 0.0, -1.0, 2.0])
W = np.array([[0.5, 0.3, -0.2, 0.1],
              [0.1, -0.4, 0.6, 0.2]])
b = np.array([0.1, -0.1])

# Step 1-4：参数量与输出
print(W.size + b.size, np.round(W @ x + b, 4))             # 10 [ 1.  -0.2]

# Step 5：两个零空间方向与相同输出的不同输入
n1 = np.array([0.0, 1.0, 1.0, -1.0])
n2 = np.array([1.0, -0.9, 0.0, -2.3])
print(np.round(W @ (x + n1) + b, 4), np.round(W @ (x + n2) + b, 4))   # [ 1.  -0.2] [ 1.  -0.2]

# Step 6：右伪逆求行空间分量与能量占比
z = W @ x + b
x_par = np.linalg.pinv(W) @ (z - b)
x_perp = x - x_par
print(np.round(x_par, 4), np.round(x_perp, 4))             # [ 1.3413  0.5336 -0.1593  0.3744] [-0.3413 -0.5336 -0.8407  1.6256]
print(round(float(x_par @ x_par), 4), round(float(x_perp @ x_perp), 4))  # 2.2492 3.7508

# AI 拓展 §1：直接用 W.T 不能还原，甚至映射不回 z
x_naive = W.T @ (z - b)
print(np.round(x_naive, 4), np.round(W @ x_naive + b, 4))  # [ 0.44  0.31 -0.24  0.07] [ 0.468 -0.31 ]
```

在 PyTorch 中构造同一个 $4 \to 2$ 降维层（注意 `nn.Linear(in_features, out_features)` 的参数顺序）：

```python
import torch
import torch.nn as nn

encoder = nn.Linear(4, 2)
with torch.no_grad():
    encoder.weight.copy_(torch.tensor([[0.5, 0.3, -0.2, 0.1],
                                       [0.1, -0.4, 0.6, 0.2]]))
    encoder.bias.copy_(torch.tensor([0.1, -0.1]))

x_t = torch.tensor([[1.0, 0.0, -1.0, 2.0]])   # 形状 (1, 4)
print(encoder(x_t))                           # tensor([[ 1.0000, -0.2000]], grad_fn=<AddmmBackward0>)
```

### 4. 常见误区 (Common Pitfalls)

* **以为 $\mathbf{W}^T(\mathbf{z} - \mathbf{b})$ 就是编码器的逆或投影**：只有当 $\mathbf{W}\mathbf{W}^T = \mathbf{I}$ 时 $\mathbf{W}^T$ 才等于 $\mathbf{W}^+$；对一般权重矩阵，直接乘 $\mathbf{W}^T$ 连原输出 $\mathbf{z}$ 都映射不回去（AI 拓展 §1）。
* **把标准 Transformer 早期层当成逐层降维的编码器**：Transformer 主干在所有层保持 $d_{\text{model}}$ 恒定，与 CNN 或自编码器“高维 $\to$ 低维”的通道金字塔不同（AI 拓展 §2）。
* **把零空间说成“只有一条直线”**：$3 \to 2$ 时零空间是 $1$ 维直线（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md)），但 $4 \to 2$ 在行满秩时零空间是 $4 - 2 = 2$ 维平面，丢掉的自由度有 $2$ 个而非 $1$ 个（概念入门 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **$4 \to 2$ 线性层在设偏置时有 $2 \times 4 + 2 = 10$ 个参数，将 $\mathbf{x} = [1, 0, -1, 2]^T$ 压缩成 $\mathbf{z} = [1.0, -0.2]^T$；$\mathbf{W}$ 行满秩使 $\ker(\mathbf{W})$ 成为 $2$ 维平面（含 $\mathbf{n}_1 = [0, 1, 1, -1]^T$ 与 $\mathbf{n}_2 = [1, -0.9, 0, -2.3]^T$），本题输入有约 $62.51\%$ 的平方模长落入零空间。**
>
> 在全空间 $\mathbb{R}^4$ 中，无数输入会映射到同一个 $\mathbf{z}$，单靠输出无法唯一反推原输入（除非输入本身受限于低维子空间或稀疏先验）；行满秩时右伪逆 $\mathbf{W}^+ = \mathbf{W}^T(\mathbf{W}\mathbf{W}^T)^{-1}$ 只能还原行空间中模长最小的分量 $\mathbf{x}_{\parallel}$。降维层保留的组合是否有用取决于训练目标，它在自编码器、瓶颈结构以及注意力的低秩投影中发挥压缩作用，而标准 Transformer 主干层本身保持特征维度 $d_{\text{model}}$ 不变。
