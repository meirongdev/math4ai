# 用点积重构输入信号：投影、残差与最佳逼近 (Reconstruct Input Signal Using Dot Product: Projection, Residual and Best Approximation)

[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 用“阳光下的影子”把一个向量拆成了投影与残差；[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 反过来把两个正交向量拼成和向量，验证了勾股定理。本篇换一个在降维和表征学习里更核心的视角：**把投影看成“压缩后再重构 (Reconstruct)”的过程**。

手头有一个二维输入 $\mathbf{x} = [4, 3]$，如果只允许用**一个**数字来概括它沿着参考方向 $\hat{\mathbf{u}} = [1, 0]$ 的信息，再从这个数字把原始向量恢复出来，我们最多能还原出多少、一定会丢掉多少？答案只需要做一次点积。更重要的是，在所有只沿 $\hat{\mathbf{u}}$ 方向的近似里，**由点积给出的重构是误差最小的一个**——这就是 PCA 降维、线性自编码器与低秩矩阵近似共同依赖的几何定理。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 编码与解码：为什么单位方向没有分母，以及“重构”恢复了什么

对任意非零目标方向 $\mathbf{u}$，[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 给出的标量投影与向量投影公式是：

$$\operatorname{comp}_{\mathbf{u}}(\mathbf{x}) = \frac{\mathbf{x}\cdot\mathbf{u}}{\|\mathbf{u}\|}, \qquad \operatorname{proj}_{\mathbf{u}}(\mathbf{x}) = \frac{\mathbf{x}\cdot\mathbf{u}}{\|\mathbf{u}\|^2}\,\mathbf{u}$$

如果事先把方向向量归一化为单位向量 $\hat{\mathbf{u}} = \mathbf{u}/\|\mathbf{u}\|$（满足 $\|\hat{\mathbf{u}}\| = 1$），分母就变成 $1$，公式简化为**编码—解码**两步：

1. **编码 / 压缩 (Encode)**：做一次点积，把 $n$ 维向量 $\mathbf{x}$ 压成 $1$ 个有符号标量 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$；
2. **解码 / 重构 (Decode / Reconstruct)**：把这个标量乘回单位方向 $\hat{\mathbf{u}}$，恢复出 $n$ 维向量 $\hat{\mathbf{x}} = c\,\hat{\mathbf{u}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$。

围绕这个公式，有四点初学者最容易困惑的细节：

* **$\hat{\mathbf{u}}$ 出现了两次，因此必须是单位向量**：一次做点积读出系数，一次作为方向载体把系数还原成向量。若误把长度为 $2$ 的向量代进 $(\mathbf{x}\cdot\mathbf{u})\mathbf{u}$，结果会被放大 $2^2 = 4$ 倍（Step 5）。
* **$c$ 可以为正、为负或为 $0$**：
  * $c > 0$（锐角）：$\hat{\mathbf{x}}$ 与 $\hat{\mathbf{u}}$ 同向；
  * $c < 0$（钝角）：例如 $\mathbf{x} = [-4, 3]$ 在 $\hat{\mathbf{u}} = [1, 0]$ 上有 $c = -4$，重构出的 $\hat{\mathbf{x}} = [-4, 0]$ 指向 $\hat{\mathbf{u}}$ 的**反方向**——投影是在整条直线 $\{c\,\hat{\mathbf{u}} : c \in \mathbb{R}\}$ 上找最近点，而不是只看正半轴；
  * $c = 0$（正交）：重构结果退化为零向量 $\hat{\mathbf{x}} = \mathbf{0}$，沿该方向提取不到任何信息，信号 $100\%$ 落入残差。
* **翻转参考方向 $\hat{\mathbf{u}} \to -\hat{\mathbf{u}}$，重构结果不变**：把 $\hat{\mathbf{u}}$ 换成相反方向的 $-\hat{\mathbf{u}}$，标量投影变为 $-c$，但解码时两个负号恰好抵消：$(-c)(-\hat{\mathbf{u}}) = c\,\hat{\mathbf{u}} = \hat{\mathbf{x}}$。几何上，$\hat{\mathbf{u}}$ 与 $-\hat{\mathbf{u}}$ 张成的是**同一条直线**，点到直线的垂足不会因为给直线换了个箭头方向而改变。
* **解码回 $n$ 维，并没有找回丢掉的信息**：$\mathbf{x} = [4, 3]$ 压成 $c = 4$，再乘回 $\hat{\mathbf{u}} = [1, 0]$ 得到二维向量 $\hat{\mathbf{x}} = [4, 0]$。虽然形状变回了二维，但 $[4, 3]$、$[4, -5]$、$[4, 0]$ 编码后都得到同一个 $c = 4$，解码后全都变成 $[4, 0]$（与 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §3 的等值线一致，是多对一的不可逆映射）。解码回 $\mathbb{R}^n$ 的真正目的，是让近似信号与原始信号回到**同一个空间**，从而能直接相减算出误差 $\mathbf{x} - \hat{\mathbf{x}}$，或送入期望 $n$ 维输入的下游模块。

### 2. 内积与外积：从两次运算到投影矩阵 $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$

把列向量写成矩阵形式时，两个 $n$ 维列向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^{n \times 1}$ 有两种截然不同的乘法——这取决于把转置符号 $^T$ 放在左边还是右边：

| 运算 | 写法与形状 | 结果是什么 | 第 $(i,j)$ 个元素 |
| --- | --- | --- | --- |
| **内积 / 点积 (Inner / Dot Product)** | $\mathbf{a}^T\mathbf{b}$：$(1 \times n)(n \times 1) \to (1 \times 1)$ | **一个标量**（把维度求和消掉） | $\sum_{k=1}^n a_k b_k$ |
| **外积 (Outer Product)** | $\mathbf{a}\mathbf{b}^T$：$(n \times 1)(1 \times n) \to (n \times n)$ | **一张 $n \times n$ 矩阵**（两两配对展开） | $a_i b_j$ |

用二维向量看一眼就能记住外积：

$$\mathbf{a}\mathbf{b}^T = \begin{bmatrix} a_1 \\ a_2 \end{bmatrix}\begin{bmatrix} b_1 & b_2 \end{bmatrix} = \begin{bmatrix} a_1b_1 & a_1b_2 \\ a_2b_1 & a_2b_2 \end{bmatrix} = \begin{bmatrix} b_1\mathbf{a} & b_2\mathbf{a} \end{bmatrix}$$

外积矩阵的第 $j$ 列就是 $b_j\mathbf{a}$，所有列都是同一个向量 $\mathbf{a}$ 的倍数，因此非零向量的外积矩阵**秩恒为 $1$**（列空间只是一条直线，见 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3）。

现在把重构公式 $\hat{\mathbf{x}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$ 写成列向量，把标量 $(\hat{\mathbf{u}}^T\mathbf{x})$ 移到右边，再用矩阵乘法的结合律重新加括号：

$$\hat{\mathbf{x}} = \hat{\mathbf{u}}\,(\hat{\mathbf{u}}^T\mathbf{x}) = (\hat{\mathbf{u}}\hat{\mathbf{u}}^T)\,\mathbf{x} = \mathbf{P}\mathbf{x}, \qquad \mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$$

这里的 $\mathbf{P} \in \mathbb{R}^{n \times n}$ 就是 $\hat{\mathbf{u}}$ 方向上的**投影矩阵 (Projection Matrix)**：

* 取坐标轴方向 $\hat{\mathbf{u}} = [1, 0]^T$：$\mathbf{P} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}\begin{bmatrix} 1 & 0 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$，乘以 $[4, 3]^T$ 直接保留第 $1$ 位、清零第 $2$ 位，得 $[4, 0]^T$；
* 取斜方向 $\hat{\mathbf{u}}' = [0.6, 0.8]^T$：$\mathbf{P}' = \begin{bmatrix} 0.6 \\ 0.8 \end{bmatrix}\begin{bmatrix} 0.6 & 0.8 \end{bmatrix} = \begin{bmatrix} 0.36 & 0.48 \\ 0.48 & 0.64 \end{bmatrix}$，非对角元素不为 $0$，因为斜方向上的投影需要混合 $x, y$ 两个坐标。

与此同时，重构误差 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 也可以写成一个矩阵乘以 $\mathbf{x}$：

$$\mathbf{e} = \mathbf{x} - \mathbf{P}\mathbf{x} = (\mathbf{I} - \mathbf{P})\,\mathbf{x} = \mathbf{P}_\perp\mathbf{x}, \qquad \mathbf{P}_\perp = \mathbf{I} - \mathbf{P}$$

$\mathbf{P}_\perp$ 称为**互补投影矩阵 (Complementary Projection Matrix)**：$\mathbf{P}$ 把信号投到参考方向上，而 $\mathbf{I} - \mathbf{P}$ 把信号投到与它垂直的**正交补 (Orthogonal Complement)** 空间上，两者相加恰好还原恒等变换 $\mathbf{P} + \mathbf{P}_\perp = \mathbf{I}$。

### 3. 最佳逼近：为什么 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 让重构误差最小

只允许沿 $\hat{\mathbf{u}}$ 方向重构（即 $\hat{\mathbf{x}} = c\,\hat{\mathbf{u}}$，其中 $c \in \mathbb{R}$ 可以任选），为什么偏偏取 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$？因为**它让重构误差的平方 $\|\mathbf{x} - c\,\hat{\mathbf{u}}\|^2$ 严格最小**。

利用 $\|\mathbf{v}\|^2 = \mathbf{v}\cdot\mathbf{v}$ 与 $\|\hat{\mathbf{u}}\|^2 = 1$ 展开，再对 $c$ 配方：

$$\begin{aligned}
\|\mathbf{x} - c\,\hat{\mathbf{u}}\|^2 &= (\mathbf{x} - c\,\hat{\mathbf{u}})\cdot(\mathbf{x} - c\,\hat{\mathbf{u}}) \\
&= \|\mathbf{x}\|^2 - 2c\,(\mathbf{x}\cdot\hat{\mathbf{u}}) + c^2\|\hat{\mathbf{u}}\|^2 \\
&= \Big(\|\mathbf{x}\|^2 - (\mathbf{x}\cdot\hat{\mathbf{u}})^2\Big) + \Big(c - \mathbf{x}\cdot\hat{\mathbf{u}}\Big)^2
\end{aligned}$$

* 第一项 $\|\mathbf{x}\|^2 - (\mathbf{x}\cdot\hat{\mathbf{u}})^2$ 与 $c$ 无关；
* 第二项 $(c - \mathbf{x}\cdot\hat{\mathbf{u}})^2 \ge 0$，**当且仅当 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 时等于 $0$**。

这就是一维的**最佳逼近定理 / 投影定理 (Best Approximation / Projection Theorem)**：在直线 $\{c\,\hat{\mathbf{u}} : c \in \mathbb{R}\}$ 上离 $\mathbf{x}$ 最近的点，正是 $\mathbf{x}$ 的正交投影 $\hat{\mathbf{x}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$。几何上很直观：**从点 $\mathbf{x}$ 到一条直线的距离，垂线段最短**。

此时重构误差（残差）$\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 满足：

$$\mathbf{e}\cdot\hat{\mathbf{u}} = (\mathbf{x} - (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}})\cdot\hat{\mathbf{u}} = \mathbf{x}\cdot\hat{\mathbf{u}} - (\mathbf{x}\cdot\hat{\mathbf{u}})(\hat{\mathbf{u}}\cdot\hat{\mathbf{u}}) = 0$$

残差与 $\hat{\mathbf{u}}$ 正交（因而也与 $\hat{\mathbf{x}}$ 正交）。由 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 的勾股定理，总平方模长拆成互相正交的两部分：

$$\|\mathbf{x}\|^2 = \|\hat{\mathbf{x}}\|^2 + \|\mathbf{e}\|^2 = (\mathbf{x}\cdot\hat{\mathbf{u}})^2 + \|\mathbf{e}\|^2$$

所以**保留的能量（$(\mathbf{x}\cdot\hat{\mathbf{u}})^2$）越大，剩下的重构误差（$\|\mathbf{e}\|^2$）就越小**；两者的和恒等于 $\|\mathbf{x}\|^2$。

### 4. 推广到 $k$ 个标准正交方向：$\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$ 与幂等性

如果允许保留 $k$ 个方向而不是 $1$ 个，当且仅当这 $k$ 个方向构成一组**标准正交方向** $\hat{\mathbf{u}}_1, \dots, \hat{\mathbf{u}}_k$（把它们按列排成 $\mathbf{U}_k \in \mathbb{R}^{n \times k}$，满足 $\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$）时，可以**直接把各个方向的一维投影加起来**：

$$\mathbf{z} = \mathbf{U}_k^T\mathbf{x} \in \mathbb{R}^k, \qquad \hat{\mathbf{x}} = \mathbf{U}_k\mathbf{z} = \sum_{j=1}^{k} (\mathbf{x}\cdot\hat{\mathbf{u}}_j)\,\hat{\mathbf{u}}_j = \Big(\sum_{j=1}^{k} \hat{\mathbf{u}}_j\hat{\mathbf{u}}_j^T\Big)\mathbf{x} = (\mathbf{U}_k\mathbf{U}_k^T)\mathbf{x}$$

可以看到，$k$ 维子空间的投影矩阵 $\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$ 正是 **$k$ 个秩 $1$ 外积矩阵之和**（当 $k = n$ 时，$\mathbf{U}_n$ 是完整的正交矩阵，$\mathbf{U}_n\mathbf{U}_n^T = \mathbf{I}_n$，投影还原出 $\mathbf{x}$ 本身，误差为 $0$）。注意区分顺序相反的两个乘积：$\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$ 是 $k \times k$ 的单位矩阵，而 $\mathbf{U}_k\mathbf{U}_k^T = \mathbf{P}$ 在 $k < n$ 时**不是**单位矩阵。

任何正交投影矩阵 $\mathbf{P}$ 都具有两条标志性的代数性质：

1. **对称性 (Symmetry)**：$\mathbf{P}^T = (\mathbf{U}_k\mathbf{U}_k^T)^T = \mathbf{U}_k\mathbf{U}_k^T = \mathbf{P}$；
2. **幂等性 (Idempotence)**：$\mathbf{P}^2 = (\mathbf{U}_k\mathbf{U}_k^T)(\mathbf{U}_k\mathbf{U}_k^T) = \mathbf{U}_k(\mathbf{U}_k^T\mathbf{U}_k)\mathbf{U}_k^T = \mathbf{U}_k\mathbf{I}_k\mathbf{U}_k^T = \mathbf{P}$。几何上，已经落在子空间里的影子 $\hat{\mathbf{x}}$，再往同一个子空间投影一次，结果还是它自己。

同理可验证互补投影 $\mathbf{P}_\perp = \mathbf{I} - \mathbf{P}$ 也满足对称性与幂等性：$\mathbf{P}_\perp^2 = (\mathbf{I} - \mathbf{P})^2 = \mathbf{I} - 2\mathbf{P} + \mathbf{P}^2 = \mathbf{I} - \mathbf{P} = \mathbf{P}_\perp$，并且 $\mathbf{P}\mathbf{P}_\perp = \mathbf{P} - \mathbf{P}^2 = \mathbf{0}$（先投影再取残差必得零向量）。

由 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 的帕塞瓦尔恒等式，这 $k$ 个方向保留了 $\sum_{j=1}^k (\mathbf{x}\cdot\hat{\mathbf{u}}_j)^2$ 的平方长度，重构误差的平方为：

$$\|\mathbf{e}\|^2 = \|\mathbf{x} - \hat{\mathbf{x}}\|^2 = \|\mathbf{x}\|^2 - \sum_{j=1}^{k} (\mathbf{x}\cdot\hat{\mathbf{u}}_j)^2$$

**重要前提**：直接把 $(\mathbf{x}\cdot\hat{\mathbf{u}}_j)\hat{\mathbf{u}}_j$ 相加，**只在标准正交方向上成立**。如果几个方向彼此不正交，直接相加会把重叠的分量重复算进去（AI 拓展 §3）。

---

## 数学符号说明 (Notation)

- **输入信号 (Input Signal)**: $\mathbf{x} \in \mathbb{R}^n$，本题中 $\mathbf{x} = [4, 3]^T \in \mathbb{R}^2$
- **单位方向向量 (Unit Direction Vector)**: $\hat{\mathbf{u}} \in \mathbb{R}^n$，满足 $\|\hat{\mathbf{u}}\| = 1$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)），本题中 $\hat{\mathbf{u}} = [1, 0]^T$
- **标量投影 (Scalar Projection)**: $c = \mathbf{x}\cdot\hat{\mathbf{u}}$，即 $\mathbf{x}$ 沿 $\hat{\mathbf{u}}$ 的有符号投影长度（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **向量投影 / 重构向量 (Vector Projection / Reconstructed Vector)**: $\hat{\mathbf{x}} = \operatorname{proj}_{\hat{\mathbf{u}}}(\mathbf{x}) = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$，仅用 $\hat{\mathbf{u}}$ 方向恢复出的近似信号
- **重构误差 / 残差向量 (Reconstruction Error / Residual Vector)**: $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$，未被投影捕捉的部分；其模长 $\|\mathbf{e}\|$ 衡量偏差大小，平方模长 $\|\mathbf{e}\|^2$ 衡量重构损失
- **外积 (Outer Product)**: $\mathbf{a}\mathbf{b}^T \in \mathbb{R}^{n \times n}$，列乘行得到的矩阵，第 $(i,j)$ 个元素为 $a_i b_j$（概念入门 §2）
- **投影矩阵与互补投影矩阵**: $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$（1D）或 $\mathbf{U}_k\mathbf{U}_k^T$（$k$ 维标准正交子空间），$\mathbf{P}_\perp = \mathbf{I} - \mathbf{P}$；均满足对称性与幂等性 $\mathbf{P}^2 = \mathbf{P}$
- **标准正交基底矩阵 (Orthonormal Basis Matrix)**: $\mathbf{U}_k = [\hat{\mathbf{u}}_1\ \cdots\ \hat{\mathbf{u}}_k] \in \mathbb{R}^{n \times k}$，满足 $\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **数据均值、批量矩阵与 Frobenius 范数（AI 拓展）**: 均值 $\boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i$；批量矩阵 $\mathbf{X} \in \mathbb{R}^{N \times n}$（[Problem 22](./22-batch-dot-product-across-four-inputs.md)）；矩阵 Frobenius 范数 $\|\mathbf{A}\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$

---

## 实践练习 (Problem 23)

### 用点积重构输入信号 (Reconstruct Input Signal Using Dot Product)

**难度等级**: Intermediate (中级)  
**核心概念**: 用点积度量信号在某个方向上有多少分量 (Using dot product to measure how much of a signal lies along a direction)

#### 问题描述 (Problem Statement)

给定 $\mathbf{x} = [4, 3]$ 和一个单位方向向量 $\hat{\mathbf{u}} = [1, 0]$，先用点积计算 $\mathbf{x}$ 在 $\hat{\mathbf{u}}$ 上的标量投影，再计算向量投影与重构误差（及其模长）。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 4 \\ 3 \end{bmatrix}, \qquad \hat{\mathbf{u}} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “单位方向向量 $\hat{\mathbf{u}}$” | 事先已满足 $\lVert\hat{\mathbf{u}}\rVert = 1$ | 标量投影可直接写 $\mathbf{x}\cdot\hat{\mathbf{u}}$，无需再除以 $\lVert\hat{\mathbf{u}}\rVert$（Step 1） |
| “标量投影” | 沿着 $\hat{\mathbf{u}}$ 方向的有符号长度 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ | 对应相乘、再求和（Step 1） |
| “向量投影（重构信号）” | 用这一个数沿 $\hat{\mathbf{u}}$ 恢复出来的向量 $\hat{\mathbf{x}} = c\,\hat{\mathbf{u}}$ | 数乘单位向量 $\hat{\mathbf{u}}$，或左乘外积矩阵 $\mathbf{P}$（Step 2） |
| “重构误差（及其模长）” | 残差向量 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 以及长度 $\lVert\mathbf{e}\rVert$ | 做向量减法并求 L2 范数，再用勾股定理检验能量比例（Step 3–4） |

#### 重构示意图 (Reconstruction Diagram)

```text
    y
    ^
  3 +                    *  x = [4, 3]  (||x|| = 5)
    |                 .  |
    |              .     |
  2 +           .        |  e = x - x_hat = [0, 3]  (||e|| = 3)
    |        .           |  与 u_hat 垂直：丢掉的部分
    |     .              |
  1 +  .                 |
    |.                   | (90 deg)
  0 O----u_hat-----------*--------> x
    0    [1, 0]          x_hat = [4, 0]  (重构信号, ||x_hat|| = 4)
    |<------------------>|  标量投影 c = 4
```

* 原始信号 $\mathbf{x} = [4, 3]$ 的长度为 $5$（平方长度 $25$）。
* 沿着参考方向 $\hat{\mathbf{u}} = [1, 0]$，只保存一个数 $c = 4$，恢复出 $\hat{\mathbf{x}} = [4, 0]$。
* 从 $\hat{\mathbf{x}}$ 垂直向上走 $\mathbf{e} = [0, 3]$ 才回到 $\mathbf{x}$：这正是只保留 $\hat{\mathbf{u}}$ 方向时**不可避免的重构误差**。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算标量投影**

先确认 $\hat{\mathbf{u}}$ 确实是单位向量：$\|\hat{\mathbf{u}}\| = \sqrt{1^2 + 0^2} = 1$。因此标量投影直接等于点积：

$$c = \mathbf{x}\cdot\hat{\mathbf{u}} = 4 \times 1 + 3 \times 0 = 4 + 0 = 4$$

这是用方向 $\hat{\mathbf{u}}$ 编码 $\mathbf{x}$ 得到的唯一数值：$\mathbf{x}$ 在 $\hat{\mathbf{u}}$ 方向上占了 $4$ 个单位长度。

**Step 2: 计算向量投影（一维线性重构）**

用刚算出的标量系数 $c = 4$ 缩放单位方向 $\hat{\mathbf{u}}$：

$$\hat{\mathbf{x}} = \operatorname{proj}_{\hat{\mathbf{u}}}(\mathbf{x}) = (\mathbf{x}\cdot\hat{\mathbf{u}})\,\hat{\mathbf{u}} = 4 \times \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}$$

按概念入门 §2，也可以用外积投影矩阵 $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$ 一次算出：

$$\hat{\mathbf{x}} = \mathbf{P}\mathbf{x} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 4 \\ 3 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}$$

注意 $\mathbf{P}$ 的第二行全为 $0$（秩为 $1$，行列式为 $0$，不可逆）：竖直分量 $x_2 = 3$ 在这一步被彻底抹去，任何形如 $[4, y]$ 的输入重构后都得到同一个 $[4, 0]$。

**Step 3: 计算重构误差（残差向量）**

从原信号 $\mathbf{x}$ 中减去重构向量 $\hat{\mathbf{x}}$（等价于左乘互补投影矩阵 $\mathbf{P}_\perp = \mathbf{I} - \mathbf{P} = \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$）：

$$\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}} = \begin{bmatrix} 4 \\ 3 \end{bmatrix} - \begin{bmatrix} 4 \\ 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}$$

检验正交性：$\mathbf{e}\cdot\hat{\mathbf{u}} = 0 \times 1 + 3 \times 0 = 0$ $\checkmark$。重构误差与参考方向严格垂直，说明沿 $\hat{\mathbf{u}}$ 方向能提取的信息已经**全部**被 $\hat{\mathbf{x}}$ 提走了，残差里没有留下任何沿 $\hat{\mathbf{u}}$ 的成分。

**Step 4: 计算误差模长，并用勾股定理核对能量分配**

重构误差的模长（L2 范数）为：

$$\|\mathbf{e}\| = \|[0, 3]\| = \sqrt{0^2 + 3^2} = 3$$

在降维与信号重构中，更常追踪**平方误差** $\|\mathbf{e}\|^2 = 3^2 = 9$，因为它满足勾股定理的能量守恒（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）：

$$\|\mathbf{x}\|^2 = 4^2 + 3^2 = 25, \qquad \|\hat{\mathbf{x}}\|^2 + \|\mathbf{e}\|^2 = 4^2 + 3^2 = 16 + 9 = 25 \;\checkmark$$

* 沿 $\hat{\mathbf{u}}$ 保留的平方长度占比：$16/25 = 64\%$（恰好等于 $\cos^2\theta = (4/5)^2 = 0.64$）；
* 丢弃的平方误差占比：$9/25 = 36\%$（恰好等于 $\sin^2\theta = (3/5)^2 = 0.36$）。

注意相加的是平方长度（$16 + 9 = 25$），而不是模长本身（$4 + 3 = 7 \ne 5$）。

**Step 5（补充）: 非单位方向、斜方向与负号情形**

* **非单位方向必须除以 $\|\mathbf{u}\|^2$**：假如题目给的参考方向是 $\mathbf{u} = [2, 0]$（长度为 $2$，与 $[1, 0]$ 方向相同），直接套用 $(\mathbf{x}\cdot\mathbf{u})\mathbf{u}$ 会得到 $(4\times 2 + 3\times 0)[2, 0] = [16, 0]$，结果放大了 $2^2 = 4$ 倍！正确公式必须除以 $\|\mathbf{u}\|^2 = 4$（或先归一化 $\hat{\mathbf{u}} = \mathbf{u}/\|\mathbf{u}\| = [1, 0]$）：
  $$\hat{\mathbf{x}} = \frac{\mathbf{x}\cdot\mathbf{u}}{\|\mathbf{u}\|^2}\,\mathbf{u} = \frac{8}{4}\begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix} \;\checkmark$$
* **翻转参考方向或遇到钝角**：
  * 把参考方向翻成 $-\hat{\mathbf{u}} = [-1, 0]$：标量投影变号为 $c = 4\times(-1) + 3\times 0 = -4$，但重构向量 $\hat{\mathbf{x}} = (-4)[-1, 0] = [4, 0]$、外积矩阵 $(-\hat{\mathbf{u}})(-\hat{\mathbf{u}})^T = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$ 与残差 $[0, 3]$ **丝毫不变**；
  * 若输入变成钝角侧的 $\mathbf{x}_{\text{obt}} = [-4, 3]$（参考方向仍为 $\hat{\mathbf{u}} = [1, 0]$）：$c = -4 < 0$，重构结果 $\hat{\mathbf{x}}_{\text{obt}} = (-4)[1, 0] = [-4, 0]$ 落在负半轴上，误差仍是 $[0, 3]$（模长 $3$）。
* **选一个不沿坐标轴的单位方向** $\hat{\mathbf{u}}' = [0.6, 0.8]$（$\|\hat{\mathbf{u}}'\| = \sqrt{0.36 + 0.64} = 1$）：
  * 标量投影：$c' = 4 \times 0.6 + 3 \times 0.8 = 2.4 + 2.4 = 4.8$；
  * 重构信号：$\hat{\mathbf{x}}' = 4.8 \times [0.6, 0.8] = [2.88, 3.84]$（与概念入门 §2 的外积矩阵结果 $\mathbf{P}'\mathbf{x} = [0.36\times 4 + 0.48\times 3,\ 0.48\times 4 + 0.64\times 3]^T = [2.88, 3.84]^T$ 完全一致）；
  * 残差向量：$\mathbf{e}' = [4, 3] - [2.88, 3.84] = [1.12, -0.84]$，误差模长 $\|\mathbf{e}'\| = \sqrt{1.12^2 + (-0.84)^2} = \sqrt{1.96} = 1.4$；
  * 核对：$4.8^2 + 1.4^2 = 23.04 + 1.96 = 25$ $\checkmark$，$\mathbf{e}'\cdot\hat{\mathbf{u}}' = 0.672 - 0.672 = 0$ $\checkmark$。
  这个方向与 $\mathbf{x}$ 更接近，保留了 $92.16\%$ 的能量。若选到与 $\mathbf{x}$ 完全同向的 $\hat{\mathbf{u}}'' = [0.8, 0.6]$，则 $c'' = 5$、$\hat{\mathbf{x}}'' = [4, 3]$，重构误差降为 $0$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md)）。

**Step 6（补充）: 检验“最优性”——别的系数会让误差变大**

回到主问题 $\hat{\mathbf{u}} = [1, 0]$，试着不按点积取值，把 $c$ 改成 $3$ 或 $5$：

| 系数 $c$ | 重构信号 $c\,\hat{\mathbf{u}}$ | 误差向量 $\mathbf{x} - c\,\hat{\mathbf{u}}$ | 平方误差 $\lVert\mathbf{x} - c\,\hat{\mathbf{u}}\rVert^2$ | 误差模长 |
| --- | --- | --- | --- | --- |
| $c = 3$ | $[3, 0]$ | $[1, 3]$ | $1 + 9 = 10$ | $\sqrt{10} \approx 3.162$ |
| **$c = 4$（点积）** | **$[4, 0]$** | **$[0, 3]$** | **$0 + 9 = 9$** | **$3$（最小）** |
| $c = 5$ | $[5, 0]$ | $[-1, 3]$ | $1 + 9 = 10$ | $\sqrt{10} \approx 3.162$ |

数值正好符合概念入门 §3 的配方公式 $(25 - 16) + (c - 4)^2 = 9 + (c - 4)^2$：只要 $c \ne 4$，误差向量在 $x$ 方向上就多出非零分量，平方误差在最小值 $9$ 上白白加上 $(c - 4)^2$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. PCA 的双重视角：方差最大化 $\iff$ 重构误差最小化

把单个输入 $\mathbf{x}$ 换成 $N$ 个中心化后的数据点 $\tilde{\mathbf{x}}_i = \mathbf{x}_i - \boldsymbol{\mu}$（$\boldsymbol{\mu} = \frac{1}{N}\sum_{i=1}^N \mathbf{x}_i$），并一起投影到 $k$ 个标准正交方向 $\mathbf{U}_k = [\hat{\mathbf{u}}_1, \dots, \hat{\mathbf{u}}_k]$ 上。对每个样本套用概念入门 §4 的等式，再对 $N$ 个样本求平均：

$$\underbrace{\frac{1}{N}\sum_{i=1}^{N} \|\tilde{\mathbf{x}}_i\|^2}_{\text{数据的总方差（定值）}} = \underbrace{\frac{1}{N}\sum_{i=1}^{N} \|\mathbf{U}_k^T\tilde{\mathbf{x}}_i\|^2}_{\text{投影保留的方差}} + \underbrace{\frac{1}{N}\sum_{i=1}^{N} \|\tilde{\mathbf{x}}_i - \mathbf{U}_k\mathbf{U}_k^T\tilde{\mathbf{x}}_i\|^2}_{\text{均方重构误差 (MSE)}}$$

这个恒等式把 **PCA (Principal Component Analysis)** 的两个经典定义拧成了一股绳：

* **方差最大化视角**：挑选 $\mathbf{U}_k$ 使投影后的坐标方差最大；
* **重构误差最小化视角**：挑选 $\mathbf{U}_k$ 使重构后的均方误差 (Mean Squared Error, MSE) 最小。

因为右边两项之和恒等于左边的总方差，**最大化投影方差与最小化重构 MSE 是完全等价的优化问题**。数值计算中，通常直接调用**奇异值分解 (Singular Value Decomposition, SVD)**（如 `np.linalg.svd`，其完整原理将在后续矩阵分解章节展开，这里只需把它看作为一批数据直接算出最优标准正交方向 $\{\hat{\mathbf{u}}_j\}$ 的标准工具）。例如在中心化数据集 $\mathbf{X} = [[2.6, 3.2],\ [3.8, 1.6],\ [-3.8, -1.6],\ [-2.6, -3.2]]$ 上（均值为 $[0, 0]$），总方差为 $17.0$；沿第一主成分 $\hat{\mathbf{u}}_1 = [0.8, 0.6]$（`svd` 可能返回相反方向的 $[-0.8, -0.6]$，由概念入门 §1，符号反转完全不影响投影矩阵与重构结果）投影时，保留方差为 $16.0$（占 $94.1\%$），重构 MSE 恰好为 $17.0 - 16.0 = 1.0$。

* **为什么不能瞎选方向，而必须从数据中学习主方向**：在高维空间 $\mathbb{R}^d$ 中随机盲选一个与信号无关的单位方向 $\hat{\mathbf{u}}$，由 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5，$\mathbb{E}[(\mathbf{x}\cdot\hat{\mathbf{u}})^2] = \|\mathbf{x}\|^2/d$。当 $d = 768$ 时，随机一维方向平均只能保留 $1/768 \approx 0.13\%$ 的能量，误差模长约为 $\sqrt{767/768}\,\|\mathbf{x}\| \approx 0.9993\|\mathbf{x}\|$，几乎等于什么都没留住。只有数据本身集中在低维结构上、且方向对准了主轴，少数几个方向才能捕捉大部分能量。

**工程上必须注意的两个边界条件**：

1. **必须先做中心化（减均值 $\boldsymbol{\mu}$）**：完整的 PCA 编码与重构公式是
   $$\mathbf{z} = \mathbf{U}_k^T(\mathbf{x} - \boldsymbol{\mu}), \qquad \hat{\mathbf{x}} = \boldsymbol{\mu} + \mathbf{U}_k\mathbf{z} = \boldsymbol{\mu} + \mathbf{U}_k\mathbf{U}_k^T(\mathbf{x} - \boldsymbol{\mu})$$
   如果不减均值而直接对原始数据矩阵求最优过原点方向，第一方向会被整体偏移 $\boldsymbol{\mu}$ 拉走。例如四个样本 $[-3, 10],\ [-1, 10],\ [1, 10],\ [3, 10]$：所有变化都在横轴上（$\operatorname{Var}_x = 5$），纵轴恒为 $10$（$\operatorname{Var}_y = 0$）。不中心化时，最优一维过原点方向会选中 $[0, 1]$（均值方向），把四个点全都重构为 $[0, 10]$，丢失全部个体差异，MSE 高达 $5.0$；先减去均值 $\boldsymbol{\mu} = [0, 10]$ 后，第一主成分准确选中 $[1, 0]$，重构 MSE 降为 $0$。只有对高维极稀疏矩阵（如文本检索中的词袋或 TF-IDF 矩阵，减均值会把海量零元素变成非零数、撑爆内存）时，工程上才会改用不中心化的 `TruncatedSVD`。
2. **“信息量最大”仅指无监督的方差，不等于对下游任务最重要**：设两类样本为 $(-2, -0.5),\ (2, -0.5)$（类别 $0$）和 $(-2, 0.5),\ (2, 0.5)$（类别 $1$）。横轴方差为 $4.0$，纵轴方差只有 $0.25$。如果用一维 PCA 压缩，它会保留横轴、丢掉纵轴——重构 MSE 最小，但两类样本在横轴上完全重合，分类判别信息被彻底抹掉了。

### 2. 同一枚硬币的两面：留 $\mathbf{P}\mathbf{x}$ 做提取，留 $(\mathbf{I} - \mathbf{P})\mathbf{x}$ 做擦除与消融

把原信号拆成 $\mathbf{x} = \mathbf{P}\mathbf{x} + (\mathbf{I} - \mathbf{P})\mathbf{x}$ 之后，保留哪一半、丢掉哪一半，对应着两类相反但同样常见的 AI 操作：

| 目标 | 保留的部分 | 矩阵算子 | 典型场景 |
| --- | --- | --- | --- |
| **提取主干 / 压缩降维** | 投影 $\hat{\mathbf{x}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$ | $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$（或 $\mathbf{U}_k\mathbf{U}_k^T$） | PCA 降维、特征去噪、低秩缓存压缩 |
| **抹除特定属性 / 消除冲突** | 残差 $\mathbf{e} = \mathbf{x} - (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$ | $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}\hat{\mathbf{u}}^T$ | 概念擦除（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）、梯度去冲突 PCGrad（[Problem 21](./21-dot-product-with-negative-weights.md)）、大模型方向消融 |

在大语言模型的可解释性与表示工程中，用 $\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T$ 干预隐藏层向量称为**方向消融 (Directional Ablation)**。例如 Arditi 等人 (2024) 发现，许多聊天模型的“拒绝回答”行为主要由 residual stream 中的单一单位方向 $\hat{\mathbf{r}}$ 介导：在推理或权重中对每层输出做一次 $\mathbf{x} \leftarrow \mathbf{x} - (\mathbf{x}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}}$，就精确移除了沿 $\hat{\mathbf{r}}$ 的分量（由 $\mathbf{P}_\perp^2 = \mathbf{P}_\perp$，消融后再测沿 $\hat{\mathbf{r}}$ 的点积恒为 $0$），而与之正交的其他能力几乎不受影响。当然，和 [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 强调的一样，这只能擦除该方向上的**线性**分量。

### 3. 从线性自编码器到非正交字典与 SAE

**线性自编码器 (Linear Autoencoder)** 由编码器 $\mathbf{z} = \mathbf{W}_{\text{enc}}\mathbf{x} \in \mathbb{R}^k$ 和解码器 $\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}}\mathbf{z} \in \mathbb{R}^n$ 组成，最小化重构损失 $\frac{1}{N}\sum_i \|\mathbf{x}_i - \hat{\mathbf{x}}_i\|^2$（假设输入已中心化）。

* 如果把权重绑成 $\mathbf{W}_{\text{dec}} = \mathbf{W}_{\text{enc}}^T = \mathbf{U}_k$ 且约束 $\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$，这就完全回到了概念入门 §4 的矩阵形式，最优解就是前 $k$ 个主成分。
* 即使不绑定权重、不加正交约束，Baldi & Hornik (1989) 证明线性自编码器的全局最优解仍然张成与前 $k$ 个主成分**完全相同的 $k$ 维子空间**，达到同样的最小重构 MSE；只是学到的编码/解码矩阵列向量通常**不是正交的**，也不会自动对齐到单一的主成分轴上。

当特征方向**不再标准正交**时，不能再用点积直接相加来重构。例如取两个非正交的单位向量 $\mathbf{d}_1 = [1, 0]$、$\mathbf{d}_2 = [0.6, 0.8]$（它们的点积为 $0.6 \ne 0$），组成字典 $\mathbf{D} = [\mathbf{d}_1\ \ \mathbf{d}_2]$：

* 若天真地沿用公式 $(\mathbf{x}\cdot\mathbf{d}_1)\mathbf{d}_1 + (\mathbf{x}\cdot\mathbf{d}_2)\mathbf{d}_2$ 重构 $\mathbf{x} = [4, 3]$，得到 $4\,[1, 0] + 4.8\,[0.6, 0.8] = [6.88, 3.84]$，远大于 $[4, 3]$，因为重叠部分被算了两次；
* 真正能还原 $[4, 3]$ 的系数是解线性方程组 $\mathbf{D}\mathbf{z} = \mathbf{x}$ 得到的 $\mathbf{z} = [1.75, 3.75]$（$1.75\,[1, 0] + 3.75\,[0.6, 0.8] = [4, 3]$）。

在现代大模型可解释性研究常用的 **稀疏自编码器 (Sparse Autoencoder, SAE)** 中，字典里的特征方向个数 $m$ 远大于模型隐藏维度 $d$（$m \gg d$，用于拆解 superposition 叠置特征，见 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)），不可能两两正交。因此 SAE 既不会直接累加所有点积，还会在编码端加上 ReLU 或 Top-$k$ 非线性门控，只允许少数非负激活系数通过：$\mathbf{z} = \operatorname{TopK}(\operatorname{ReLU}(\mathbf{W}_{\text{enc}}(\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}}))$，再由解码矩阵重构 $\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}}\mathbf{z} + \mathbf{b}_{\text{dec}}$。注意这里与线性投影还有一个重要区别：线性投影允许 $c < 0$（正负半轴共用一个方向），而 ReLU 门控强制 $z_j \ge 0$（单侧射线激活），如果数据存在相反的语义极性，模型往往需要学出两个独立的方向。

### 4. 保留与丢弃：截断 SVD、LoRA 与 KV Cache 压缩的边界

把“投影 + 残差”从单个向量推广到整个矩阵，就是**低秩近似 (Low-Rank Approximation)**。衡量两个同形状矩阵 $\mathbf{W}$ 与 $\mathbf{W}_k$ 相差多少，最常用的是 **Frobenius 范数 (Frobenius Norm)**：

$$\|\mathbf{W} - \mathbf{W}_k\|_F = \sqrt{\sum_{i,j} (W_{ij} - (W_k)_{ij})^2}$$

它其实就是把矩阵所有元素拉平成一个长向量后算的 L2 范数，其平方 $\|\mathbf{W} - \mathbf{W}_k\|_F^2$ 等于矩阵**每一行重构平方误差的总和**。

* **截断奇异值分解 (Truncated SVD)**：对矩阵 $\mathbf{W}$ 保留前 $k$ 个主方向得到秩为 $k$ 的矩阵 $\mathbf{W}_k$，等价于把 $\mathbf{W}$ 的每一行同时正交投影到同一个最优 $k$ 维子空间上，在所有秩不超过 $k$ 的矩阵中使 $\|\mathbf{W} - \mathbf{W}_k\|_F$ 最小（Eckart–Young–Mirsky 定理）。
* **LoRA (Low-Rank Adaptation)**：微调大模型时，权重更新矩阵 $\Delta\mathbf{W} \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$ 分解为两个瘦长矩阵的乘积 $\mathbf{B}\mathbf{A}$（中间秩 $r \ll \min(d_{\text{in}}, d_{\text{out}})$），相当于把微调增量限制在一个 $r$ 维低秩子空间里，可训练参数量从 $d_{\text{out}}d_{\text{in}}$ 降到 $r(d_{\text{in}} + d_{\text{out}})$。
* **特征与 KV Cache 压缩**：一些大模型推理优化方法会把高维 Key/Value 向量投影到低维共享子空间（如 DeepSeek-V2 的多头潜在注意力 MLA 低秩联合压缩），只缓存压缩后的低维向量，参与注意力计算时再重构升维，大幅节省显存占用。

**工程权衡与局限**：低秩重构只有在“被丢弃的残差确实是噪声或冗余”时才接近无损。在高维嵌入或大语言模型权重中，高频语法与常见模式往往集中在高能量主方向里，但**长尾知识、罕见事实或细粒度推理信号**有时偏偏分布在能量很小的残差方向上。压缩率过高时，整体重构 MSE 依然很低，模型在长尾与推理任务上的表现却可能显著退化。

### 5. “点积度量信号沿某方向的分量”什么时候成立

在读到“点积度量输入与参考方向对齐了多少”这类表述时，必须分清两个前提：

* **只有 $\hat{\mathbf{u}}$ 是单位向量时，点积才是投影长度**：$\mathbf{x}\cdot\hat{\mathbf{u}} = \|\mathbf{x}\|\cos\theta$ 是 $\mathbf{x}$ 落在 $\hat{\mathbf{u}}$ 方向上的**有符号长度**，它同时取决于方向一致程度（$\cos\theta$）与信号本身的强弱（$\|\mathbf{x}\|$）。
* **比较方向一致程度要归一化 $\mathbf{x}$**：把 $[4, 3]$（长度 $5$，与 $\hat{\mathbf{u}} = [1, 0]$ 夹角约 $36.87^\circ$）和 $[2, 0]$（长度 $2$，完全同向 $0^\circ$）放在一起，前者的点积是 $4$，大于后者的 $2$；但后者 $100\%$ 的能量都在 $\hat{\mathbf{u}}$ 上，前者只有 $64\%$。衡量**方向对齐比例**要看余弦相似度 $\cos\theta = (\mathbf{x}\cdot\hat{\mathbf{u}})/\|\mathbf{x}\|$（[Problem 17](./17-interpret-dot-product-as-similarity.md)）或能量保留比 $\cos^2\theta = (\mathbf{x}\cdot\hat{\mathbf{u}})^2/\|\mathbf{x}\|^2$。

### 6. 代码实现与数值细节

```python
import numpy as np

x = np.array([4.0, 3.0])
u_hat = np.array([1.0, 0.0])

# 1. 一维投影重构、误差与符号无关性
c = x @ u_hat                             # 4.0（标量投影）
x_hat = c * u_hat                         # [4. 0.]（向量投影 / 重构）
e = x - x_hat                             # [0. 3.]（重构误差）
print(c, x_hat, e, np.linalg.norm(e))     # 4.0 [4. 0.] [0. 3.] 3.0
print((x @ (-u_hat)) * (-u_hat))          # [4. 0.]：翻转参考方向，重构不变

# 2. 外积投影矩阵 P 与互补投影矩阵 I - P：一维数组别写 u_hat @ u_hat.T！
print(u_hat @ u_hat.T)                    # 1.0：一维数组的 .T 是它自己，@ 得到标量内积！
P = np.outer(u_hat, u_hat)                # 正确的外积投影矩阵 [[1., 0.], [0., 0.]]
P_perp = np.eye(2) - P                    # 互补投影矩阵 [[0., 0.], [0., 1.]]
print(P @ x, P_perp @ x)                  # [4. 0.] [0. 3.]
print(np.allclose(P @ P, P) and np.allclose(P @ P_perp, 0.0))  # True

# 3. 批量样本先中心化再做 k=1 PCA 重构，核对总方差 = 保留方差 + MSE
X = np.array([[2.6, 3.2], [3.8, 1.6], [-3.8, -1.6], [-2.6, -3.2]])
mu = X.mean(axis=0)
Xc = X - mu
_, _, Vt = np.linalg.svd(Xc, full_matrices=False)
U_k = Vt[:1].T                            # 形状 (2, 1)：[-0.8, -0.6]^T，符号不影响重构
Z = Xc @ U_k                              # 编码：(4, 1)
X_hat = mu + Z @ U_k.T                    # 解码重构：(4, 2)

total_var = np.mean(np.sum(Xc**2, axis=1))
retained_var = np.mean(np.sum(Z**2, axis=1))
mse = np.mean(np.sum((X - X_hat)**2, axis=1))
print(f"total={total_var:.2f}, retained={retained_var:.2f}, mse={mse:.2f}")
# total=17.00, retained=16.00, mse=1.00
print(np.allclose((X - X_hat) @ U_k, 0.0))  # True：所有残差都与主轴正交
```

* **NumPy 中一维数组的外积陷阱**：`u_hat` 的形状是 `(2,)` 时，`u_hat.T` 的形状仍然是 `(2,)`，因此 `u_hat @ u_hat.T` 算出来是标量内积 `1.0`，而不是 $2 \times 2$ 投影矩阵！构造外积矩阵必须用 `np.outer(u_hat, u_hat)` 或先把向量变成列向量 `u_col = u_hat[:, None]` 再写 `u_col @ u_col.T`。
* **高维时算 `U_k @ (U_k.T @ x)`，不要显式拼出大矩阵 $\mathbf{P}$**：若隐藏维度 $n = 4096$、子空间维数 $k = 64$，显式构造 $n \times n$ 的 $\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$ 需要 $4096^2 \approx 1678$ 万个浮点数；而按编码—解码两步计算 `U_k @ (U_k.T @ x)`（或方向消融 `x - U_k @ (U_k.T @ x)`）只需 $2nk \approx 52$ 万次乘加，省去约 $32$ 倍内存与计算量。
* **核对方向矩阵的标准正交性**：如果方向向量来自手写或多次迭代后的近似结果，先检查 `np.allclose(U_k.T @ U_k, np.eye(k))`；若不再标准正交，需先用 `np.linalg.qr` 正交化，或直接解最小二乘 `np.linalg.lstsq(U_k, x, rcond=None)`。

### 7. 常见误区 (Common Pitfalls)

* **把非单位向量直接代进 $(\mathbf{x}\cdot\mathbf{u})\mathbf{u}$**：若 $\|\mathbf{u}\| \ne 1$，结果会被放大 $\|\mathbf{u}\|^2$ 倍，必须除以 $\|\mathbf{u}\|^2$ 或先归一化（Step 5）。
* **看到 `PCA` / `svd` 主成分正负号相反就以为算错了**：$\hat{\mathbf{u}}$ 变号只会让编码系数 $c$ 变号，重构向量 $\hat{\mathbf{x}}$、投影矩阵 $\mathbf{P}$ 和误差 $\mathbf{e}$ 完全不变（概念入门 §1，Step 5）。
* **以为解码回 $n$ 维就找回了原向量的全部信息**：$\hat{\mathbf{x}}$ 始终被困在低维子空间里，垂直方向的残差已在编码时永久丢失（概念入门 §1，Step 2）。
* **以为“误差模长 + 投影模长 = 原向量模长”**：本例中 $\|\hat{\mathbf{x}}\| = 4$、$\|\mathbf{e}\| = 3$，而 $\|\mathbf{x}\| = 5 \ne 7$；守恒的是**平方长度** $16 + 9 = 25$（Step 4）。
* **混淆 $\mathbf{U}_k^T\mathbf{U}_k$ 与 $\mathbf{U}_k\mathbf{U}_k^T$**：前者是 $k \times k$ 单位矩阵 $\mathbf{I}_k$，后者是 $n \times n$ 投影矩阵 $\mathbf{P}$（当 $k < n$ 时不可逆，不是单位矩阵）；NumPy 一维数组中误写 `u @ u.T` 还会把外积算成内积（概念入门 §2、§4，AI 拓展 §6）。
* **做 PCA 时忘了先减均值 $\boldsymbol{\mu}$，或把非正交方向的投影直接相加**：未中心化会让第一主轴追逐均值偏移（§1）；非正交方向直接相加会重复计算重叠部分（§3）。
* **以为 PCA 丢弃的残差一定没有用**：PCA 只按无监督方差排序，分类判别信息或长尾事实有时恰恰落在低方差残差方向中（§1、§4）。

### 8. 术语加油站 (Terminology Glossary)

* **外积 (Outer Product)**：列向量乘行向量 $\mathbf{a}\mathbf{b}^T$，得到第 $(i,j)$ 个元素为 $a_i b_j$ 的 $n \times n$ 矩阵；非零向量的外积秩恒为 $1$。
* **投影矩阵 (Projection Matrix)**：把向量正交投影到子空间的矩阵 $\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$，满足对称性 $\mathbf{P}^T = \mathbf{P}$ 与幂等性 $\mathbf{P}^2 = \mathbf{P}$。
* **幂等性 (Idempotence)**：操作连续执行两次与执行一次结果相同（$\mathbf{P}^2 = \mathbf{P}$），再投影一次不会改变已投影的向量。
* **正交补与互补投影 (Orthogonal Complement & Complementary Projection)**：与子空间中所有向量都正交的向量集合构成正交补；$\mathbf{P}_\perp = \mathbf{I} - \mathbf{P}$ 把向量投向正交补，恰取出残差 $\mathbf{e}$。
* **最佳逼近 / 投影定理 (Best Approximation / Projection Theorem)**：子空间中离 $\mathbf{x}$ 最近的点正是它的正交投影 $\hat{\mathbf{x}}$，此时残差 $\mathbf{x} - \hat{\mathbf{x}}$ 与子空间正交。
* **重构误差 (Reconstruction Error)**：原始信号与重构结果之差 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$（或其模长 $\|\mathbf{e}\|$、平方误差 $\|\mathbf{e}\|^2$）。
* **方向消融 (Directional Ablation)**：在模型隐藏表示上作用 $\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T$，精确抹除沿特定方向 $\hat{\mathbf{r}}$ 的线性分量而保留正交残差。
* **线性自编码器 (Linear Autoencoder)**：不带非线性激活的编码器–解码器 $\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}}\mathbf{W}_{\text{enc}}\mathbf{x}$，最小化均方误差时学到与前 $k$ 个主成分相同的子空间。
* **Frobenius 范数 (Frobenius Norm)**：$\|\mathbf{A}\|_F = \sqrt{\sum_{i,j} A_{ij}^2}$，把矩阵所有元素拉平计算的 L2 范数，平方等于各行平方模长之和。
* **低秩近似 (Low-Rank Approximation)**：用秩不超过 $k$ 的矩阵（如截断 SVD $\mathbf{W}_k$）逼近原矩阵，以更少参数或存储保留主要结构。
* **SAE (Sparse Autoencoder)**：稀疏自编码器，把激活映射到更宽的稀疏表示再线性重构，常用于可解释性研究中拆解特征。
* **LoRA (Low-Rank Adaptation)**：用低秩乘积 $\mathbf{B}\mathbf{A}$ 表示权重增量 $\Delta\mathbf{W}$，以极少可训练参数微调大模型。

---

> **核心要点 (Key Takeaway)**:  
> **对单位方向 $\hat{\mathbf{u}} = [1, 0]$，输入 $\mathbf{x} = [4, 3]$ 的标量投影为 $\mathbf{x}\cdot\hat{\mathbf{u}} = 4$，向量投影（一维线性重构）为 $\hat{\mathbf{x}} = 4\,[1, 0] = [4, 0]$，重构误差为 $\mathbf{e} = [4, 3] - [4, 0] = [0, 3]$，误差模长为 $\|\mathbf{e}\| = 3$。因为投影与误差正交，总平方长度严格满足勾股定理：$25 = 16 + 9$，且 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 是所有沿 $\hat{\mathbf{u}}$ 方向的重构中误差最小的一个；翻转参考方向 $\hat{\mathbf{u}} \to -\hat{\mathbf{u}}$ 只改变 $c$ 的符号，不改变重构向量与误差。**
>
> 在机器学习与深度学习中，这一拆解给出了一对互补的矩阵算子：留外积投影 $\mathbf{P}\mathbf{x} = \mathbf{U}_k\mathbf{U}_k^T\mathbf{x}$ 是 PCA 降维、线性自编码器与低秩压缩（保留最大方差等价于最小化重构 MSE）；留互补投影 $(\mathbf{I} - \mathbf{P})\mathbf{x}$ 则是概念擦除、PCGrad 与大模型方向消融。工程使用时需守住三个前提：方向向量必须单位化（多个方向直接相加还须两两正交）、PCA 投影前必须先减均值中心化，以及方差最大只代表线性重构能量最多，并不自动保证保留下游任务所需的全部判别或长尾信息。
