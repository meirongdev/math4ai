# 用点积重构输入信号：投影、残差与最佳逼近 (Reconstruct Input Signal Using Dot Product: Projection, Residual and Best Approximation)

[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 用“阳光下的影子”把一个向量拆成了投影与残差；[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 反过来把两个正交向量拼成和向量，验证了勾股定理。本篇换一个在降维和表征学习里更核心的视角：**把投影看成“压缩后再重构 (Reconstruct)”的过程**。

如果只允许用**一个**数字概括 $\mathbf{x} = [4, 3]$ 沿参考方向 $\hat{\mathbf{u}} = [1, 0]$ 的信息，再从这个数字恢复原向量，能还原多少、一定丢掉多少？答案只需要一次点积；而且在所有只沿 $\hat{\mathbf{u}}$ 的近似里，**由点积给出的重构误差最小**。PCA 降维、线性自编码器与低秩矩阵近似都依赖这个几何事实。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 编码与解码：为什么单位方向没有分母，以及“重构”恢复了什么

对任意非零目标方向 $\mathbf{u}$，[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 给出的标量投影与向量投影公式是：

$$\operatorname{comp}_{\mathbf{u}}(\mathbf{x}) = \frac{\mathbf{x}\cdot\mathbf{u}}{\|\mathbf{u}\|}, \qquad \operatorname{proj}_{\mathbf{u}}(\mathbf{x}) = \frac{\mathbf{x}\cdot\mathbf{u}}{\|\mathbf{u}\|^2}\,\mathbf{u}$$

如果事先把方向向量归一化为单位向量 $\hat{\mathbf{u}} = \mathbf{u}/\|\mathbf{u}\|$（满足 $\|\hat{\mathbf{u}}\| = 1$），分母就变成 $1$，公式简化为**编码—解码**两步：

1. **编码 / 压缩 (Encode)**：做一次点积，把 $n$ 维向量 $\mathbf{x}$ 压成 $1$ 个有符号标量 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$；
2. **解码 / 重构 (Decode / Reconstruct)**：把这个标量乘回单位方向 $\hat{\mathbf{u}}$，恢复出 $n$ 维向量 $\hat{\mathbf{x}} = c\,\hat{\mathbf{u}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$。

围绕这个公式，有四点容易困惑的细节：

* **$\hat{\mathbf{u}}$ 出现了两次，所以必须是单位向量**：一次做点积读出系数，一次把系数还原成向量。把长度为 $2$ 的向量代进 $(\mathbf{x}\cdot\mathbf{u})\mathbf{u}$，结果会放大 $2^2 = 4$ 倍（Step 5）。
* **$c$ 可正可负可为 $0$**：投影是在整条直线 $\{c\,\hat{\mathbf{u}} : c \in \mathbb{R}\}$ 上找最近点。$c < 0$（钝角）时 $\hat{\mathbf{x}}$ 指向 $\hat{\mathbf{u}}$ 的反方向，如 $[-4, 3]$ 重构为 $[-4, 0]$；$c = 0$（正交）时 $\hat{\mathbf{x}} = \mathbf{0}$，信号全部落入残差。
* **翻转 $\hat{\mathbf{u}} \to -\hat{\mathbf{u}}$，重构不变**：系数变为 $-c$，解码时两个负号抵消，$(-c)(-\hat{\mathbf{u}}) = c\,\hat{\mathbf{u}}$。$\pm\hat{\mathbf{u}}$ 张成同一条直线，垂足不变。
* **解码回 $n$ 维，并没有找回丢掉的信息**：$[4, 3]$、$[4, -5]$、$[4, 0]$ 编码后都是 $c = 4$，解码后都是 $[4, 0]$，这是多对一的映射（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §3 的等值线）。解码只是让近似信号回到原来的空间，以便与 $\mathbf{x}$ 相减得到误差，或送入需要 $n$ 维输入的下游模块。

### 2. 内积与外积：从两次运算到投影矩阵 $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$

本节和 §4 要用到几条矩阵乘法的规则（第 3 章系统讲解）：

* **向量也是矩阵**：$n$ 维列向量是 $n \times 1$ 的矩阵，它的转置是 $1 \times n$ 的行向量；$1 \times 1$ 的矩阵就是一个数，可以移到乘积中的任何位置。
* **矩阵乘矩阵**：$(m \times n)$ 乘 $(n \times p)$ 得到 $(m \times p)$，第 $(i,j)$ 个元素是左边第 $i$ 行与右边第 $j$ 列的点积（[Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) 概念入门 §2–§3）；矩阵乘向量是 $p = 1$ 的特例（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）。
* **结合律 (Associativity)**：$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，先乘哪两个结果都一样（[Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) AI 拓展 §3）；顺序却不能交换，一般 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$。
* **单位矩阵 (Identity Matrix)**：$\mathbf{I}_k$ 是主对角线为 $1$、其余为 $0$ 的 $k \times k$ 方阵，与形状相容的矩阵相乘结果不变：$\mathbf{I}_k\mathbf{B} = \mathbf{B}$，$\mathbf{A}\mathbf{I}_k = \mathbf{A}$（[Problem 36](../chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md) 概念入门 §2）。
* **乘积的转置要反序**：$(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$（[Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) 概念入门 §1）。

两个 $n$ 维列向量 $\mathbf{a}, \mathbf{b}$ 有两种乘法，取决于转置放在左边还是右边：

| 运算 | 写法与形状 | 结果是什么 | 第 $(i,j)$ 个元素 |
| --- | --- | --- | --- |
| **内积 / 点积 (Inner / Dot Product)** | $\mathbf{a}^T\mathbf{b}$：$(1 \times n)(n \times 1) \to (1 \times 1)$ | **一个标量**（把维度求和消掉） | $\sum_{k=1}^n a_k b_k$ |
| **外积 (Outer Product)** | $\mathbf{a}\mathbf{b}^T$：$(n \times 1)(1 \times n) \to (n \times n)$ | **一张 $n \times n$ 矩阵**（两两配对展开） | $a_i b_j$ |

二维的外积：

$$\mathbf{a}\mathbf{b}^T = \begin{bmatrix} a_1 \\ a_2 \end{bmatrix}\begin{bmatrix} b_1 & b_2 \end{bmatrix} = \begin{bmatrix} a_1b_1 & a_1b_2 \\ a_2b_1 & a_2b_2 \end{bmatrix} = \begin{bmatrix} b_1\mathbf{a} & b_2\mathbf{a} \end{bmatrix}$$

第 $j$ 列是 $b_j\mathbf{a}$，各列都是 $\mathbf{a}$ 的倍数，所以非零向量的外积**秩为 $1$**（列空间只是一条直线，见 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3）。

现在把重构公式 $\hat{\mathbf{x}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$ 写成列向量，把标量 $(\hat{\mathbf{u}}^T\mathbf{x})$ 移到右边，再用矩阵乘法的结合律重新加括号：

$$\hat{\mathbf{x}} = \hat{\mathbf{u}}\,(\hat{\mathbf{u}}^T\mathbf{x}) = (\hat{\mathbf{u}}\hat{\mathbf{u}}^T)\,\mathbf{x} = \mathbf{P}\mathbf{x}, \qquad \mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$$

这里的 $\mathbf{P} \in \mathbb{R}^{n \times n}$ 就是 $\hat{\mathbf{u}}$ 方向上的**投影矩阵 (Projection Matrix)**：

* 坐标轴方向 $\hat{\mathbf{u}} = [1, 0]^T$ 给出 $\mathbf{P} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}$：保留第 $1$ 位、清零第 $2$ 位（Step 2）；
* 斜方向 $\hat{\mathbf{u}}' = [0.6, 0.8]^T$ 给出 $\mathbf{P}' = \begin{bmatrix} 0.36 & 0.48 \\ 0.48 & 0.64 \end{bmatrix}$，非对角元素不为 $0$：斜方向上的投影要混合两个坐标。

与此同时，重构误差 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 也可以写成一个矩阵乘以 $\mathbf{x}$：

$$\mathbf{e} = \mathbf{x} - \mathbf{P}\mathbf{x} = (\mathbf{I} - \mathbf{P})\,\mathbf{x} = \mathbf{P}_\perp\mathbf{x}, \qquad \mathbf{P}_\perp = \mathbf{I} - \mathbf{P}$$

$\mathbf{P}_\perp$ 称为**互补投影矩阵 (Complementary Projection Matrix)**，它把信号投到与参考方向垂直的**正交补 (Orthogonal Complement)** 上，$\mathbf{P} + \mathbf{P}_\perp = \mathbf{I}$。

### 3. 最佳逼近：为什么 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 让重构误差最小

只允许沿 $\hat{\mathbf{u}}$ 重构（$\hat{\mathbf{x}} = c\,\hat{\mathbf{u}}$，$c$ 任选）时，$c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 让平方误差 $\|\mathbf{x} - c\,\hat{\mathbf{u}}\|^2$ **严格最小**。

利用 $\|\mathbf{v}\|^2 = \mathbf{v}\cdot\mathbf{v}$ 与 $\|\hat{\mathbf{u}}\|^2 = 1$ 展开，再对 $c$ 配方：

$$\begin{aligned}
\|\mathbf{x} - c\,\hat{\mathbf{u}}\|^2 &= (\mathbf{x} - c\,\hat{\mathbf{u}})\cdot(\mathbf{x} - c\,\hat{\mathbf{u}}) \\
&= \|\mathbf{x}\|^2 - 2c\,(\mathbf{x}\cdot\hat{\mathbf{u}}) + c^2\|\hat{\mathbf{u}}\|^2 \\
&= \Big(\|\mathbf{x}\|^2 - (\mathbf{x}\cdot\hat{\mathbf{u}})^2\Big) + \Big(c - \mathbf{x}\cdot\hat{\mathbf{u}}\Big)^2
\end{aligned}$$

* 第一项 $\|\mathbf{x}\|^2 - (\mathbf{x}\cdot\hat{\mathbf{u}})^2$ 与 $c$ 无关；
* 第二项 $(c - \mathbf{x}\cdot\hat{\mathbf{u}})^2 \ge 0$，**当且仅当 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 时等于 $0$**。

这就是一维的**最佳逼近定理 / 投影定理 (Best Approximation / Projection Theorem)**：直线 $\{c\,\hat{\mathbf{u}} : c \in \mathbb{R}\}$ 上离 $\mathbf{x}$ 最近的点是它的正交投影，即**垂线段最短**。

此时重构误差（残差）$\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 满足：

$$\mathbf{e}\cdot\hat{\mathbf{u}} = (\mathbf{x} - (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}})\cdot\hat{\mathbf{u}} = \mathbf{x}\cdot\hat{\mathbf{u}} - (\mathbf{x}\cdot\hat{\mathbf{u}})(\hat{\mathbf{u}}\cdot\hat{\mathbf{u}}) = 0$$

残差与 $\hat{\mathbf{u}}$（因而与 $\hat{\mathbf{x}}$）正交，由 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 的勾股定理：

$$\|\mathbf{x}\|^2 = \|\hat{\mathbf{x}}\|^2 + \|\mathbf{e}\|^2 = (\mathbf{x}\cdot\hat{\mathbf{u}})^2 + \|\mathbf{e}\|^2$$

两者之和恒为 $\|\mathbf{x}\|^2$：**保留的能量越大，重构误差越小**。

### 4. 推广到 $k$ 个标准正交方向：$\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$ 与幂等性

保留 $k$ 个方向时，若它们**标准正交**（按列排成 $\mathbf{U}_k \in \mathbb{R}^{n \times k}$，$\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$），就可以**直接把各方向的一维投影加起来**：

$$\mathbf{z} = \mathbf{U}_k^T\mathbf{x} \in \mathbb{R}^k, \qquad \hat{\mathbf{x}} = \mathbf{U}_k\mathbf{z} = \sum_{j=1}^{k} (\mathbf{x}\cdot\hat{\mathbf{u}}_j)\,\hat{\mathbf{u}}_j = \Big(\sum_{j=1}^{k} \hat{\mathbf{u}}_j\hat{\mathbf{u}}_j^T\Big)\mathbf{x} = (\mathbf{U}_k\mathbf{U}_k^T)\mathbf{x}$$

$k$ 维子空间的投影矩阵 $\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$ 正是 **$k$ 个秩 $1$ 外积矩阵之和**：矩阵乘积可以按“左边第 $j$ 列乘右边第 $j$ 行”拆成外积之和（[Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) Step 7），这里第 $j$ 项就是 $\hat{\mathbf{u}}_j\hat{\mathbf{u}}_j^T$。$k = n$ 时 $\mathbf{U}_n\mathbf{U}_n^T = \mathbf{I}_n$，误差为 $0$；$k < n$ 时，$\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$ 是单位矩阵，顺序相反的 $\mathbf{U}_k\mathbf{U}_k^T = \mathbf{P}$ **不是**。

正交投影矩阵有两条标志性质：

1. **对称性 (Symmetry)**：$\mathbf{P}^T = (\mathbf{U}_k\mathbf{U}_k^T)^T = \mathbf{U}_k\mathbf{U}_k^T = \mathbf{P}$；
2. **幂等性 (Idempotence)**：$\mathbf{P}^2 = (\mathbf{U}_k\mathbf{U}_k^T)(\mathbf{U}_k\mathbf{U}_k^T) = \mathbf{U}_k(\mathbf{U}_k^T\mathbf{U}_k)\mathbf{U}_k^T = \mathbf{U}_k\mathbf{I}_k\mathbf{U}_k^T = \mathbf{P}$。已经落在子空间里的影子，再投影一次还是它自己。

互补投影同样对称、幂等：$\mathbf{P}_\perp^2 = \mathbf{I} - 2\mathbf{P} + \mathbf{P}^2 = \mathbf{I} - \mathbf{P} = \mathbf{P}_\perp$；并且 $\mathbf{P}\mathbf{P}_\perp = \mathbf{P} - \mathbf{P}^2 = \mathbf{0}$，残差再投影得零向量。

由 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 的帕塞瓦尔恒等式，重构误差的平方为：

$$\|\mathbf{e}\|^2 = \|\mathbf{x} - \hat{\mathbf{x}}\|^2 = \|\mathbf{x}\|^2 - \sum_{j=1}^{k} (\mathbf{x}\cdot\hat{\mathbf{u}}_j)^2$$

**前提**：直接相加只对标准正交方向成立；方向彼此不正交时，重叠的分量会被重复计算（AI 拓展 §3）。

---

## 数学符号说明 (Notation)

- **输入信号 (Input Signal)**: $\mathbf{x} \in \mathbb{R}^n$，本题中 $\mathbf{x} = [4, 3]^T \in \mathbb{R}^2$
- **单位方向向量 (Unit Direction Vector)**: $\hat{\mathbf{u}} \in \mathbb{R}^n$，满足 $\|\hat{\mathbf{u}}\| = 1$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)），本题中 $\hat{\mathbf{u}} = [1, 0]^T$
- **标量投影 (Scalar Projection)**: $c = \mathbf{x}\cdot\hat{\mathbf{u}}$，有符号投影长度（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **向量投影 / 重构向量 (Vector Projection / Reconstructed Vector)**: $\hat{\mathbf{x}} = \operatorname{proj}_{\hat{\mathbf{u}}}(\mathbf{x}) = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$
- **重构误差 / 残差向量 (Reconstruction Error / Residual Vector)**: $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$
- **外积 (Outer Product)**: $\mathbf{a}\mathbf{b}^T \in \mathbb{R}^{n \times n}$，第 $(i,j)$ 个元素为 $a_i b_j$（概念入门 §2）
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
| “重构误差（及其模长）” | 残差向量 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ 以及长度 $\lVert\mathbf{e}\rVert$ | 做向量减法并求 L2 范数，再用勾股定理检验能量比例（Step 3–4） |

#### 重构示意图 (Reconstruction Diagram)

```text
    y
    ^
  3 +                       *  x = [4, 3]  (||x|| = 5)
    |                    .  |
    |                  .    |
  2 +               .       |  e = x - x_hat = [0, 3]  (||e|| = 3)
    |            .          |
    |          .            |
  1 +       .               |
    |    .                  |
    |  .                    | (90 deg)
    O=====>-----------------*--------> x
    0     1     2     3     4
        u_hat               x_hat = [4, 0]  (||x_hat|| = 4)
    |<--------------------->|  c = 4
```

* `=====>` 是单位方向 $\hat{\mathbf{u}}$。沿它只保存一个数 $c = 4$，恢复出 $\hat{\mathbf{x}} = [4, 0]$；从 $\hat{\mathbf{x}}$ 垂直向上走 $\mathbf{e} = [0, 3]$ 才回到 $\mathbf{x}$，这是只保留 $\hat{\mathbf{u}}$ 方向时**不可避免的重构误差**。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算标量投影**

先确认 $\hat{\mathbf{u}}$ 确实是单位向量：$\|\hat{\mathbf{u}}\| = \sqrt{1^2 + 0^2} = 1$。因此标量投影直接等于点积：

$$c = \mathbf{x}\cdot\hat{\mathbf{u}} = 4 \times 1 + 3 \times 0 = 4 + 0 = 4$$

这是编码得到的唯一数值：$\mathbf{x}$ 在 $\hat{\mathbf{u}}$ 方向上占 $4$ 个单位长度。

**Step 2: 计算向量投影（一维线性重构）**

用 $c = 4$ 缩放单位方向 $\hat{\mathbf{u}}$：

$$\hat{\mathbf{x}} = \operatorname{proj}_{\hat{\mathbf{u}}}(\mathbf{x}) = (\mathbf{x}\cdot\hat{\mathbf{u}})\,\hat{\mathbf{u}} = 4 \times \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}$$

按概念入门 §2，也可以用外积投影矩阵 $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$ 一次算出：

$$\hat{\mathbf{x}} = \mathbf{P}\mathbf{x} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}\begin{bmatrix} 4 \\ 3 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}$$

$\mathbf{P}$ 的第二行全为 $0$（秩为 $1$，不可逆）：竖直分量 $x_2 = 3$ 被抹去（概念入门 §1 的多对一）。

**Step 3: 计算重构误差（残差向量）**

从原信号 $\mathbf{x}$ 中减去重构向量 $\hat{\mathbf{x}}$（等价于左乘互补投影矩阵 $\mathbf{P}_\perp = \mathbf{I} - \mathbf{P} = \begin{bmatrix} 0 & 0 \\ 0 & 1 \end{bmatrix}$）：

$$\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}} = \begin{bmatrix} 4 \\ 3 \end{bmatrix} - \begin{bmatrix} 4 \\ 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}$$

检验正交性：$\mathbf{e}\cdot\hat{\mathbf{u}} = 0 \times 1 + 3 \times 0 = 0$ $\checkmark$。残差里没有任何沿 $\hat{\mathbf{u}}$ 的成分，这个方向上的信息已经全部被 $\hat{\mathbf{x}}$ 取走。

**Step 4: 计算误差模长，并用勾股定理核对能量分配**

重构误差的模长（L2 范数）为：

$$\|\mathbf{e}\| = \|[0, 3]\| = \sqrt{0^2 + 3^2} = 3$$

降维中更常追踪**平方误差** $\|\mathbf{e}\|^2 = 9$，因为它满足勾股定理（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）：

$$\|\mathbf{x}\|^2 = 4^2 + 3^2 = 25, \qquad \|\hat{\mathbf{x}}\|^2 + \|\mathbf{e}\|^2 = 4^2 + 3^2 = 16 + 9 = 25 \;\checkmark$$

* 沿 $\hat{\mathbf{u}}$ 保留的平方长度占比：$16/25 = 64\%$（恰好等于 $\cos^2\theta = (4/5)^2 = 0.64$）；
* 丢弃的平方误差占比：$9/25 = 36\%$（恰好等于 $\sin^2\theta = (3/5)^2 = 0.36$）。

注意相加的是平方长度（$16 + 9 = 25$），而不是模长本身（$4 + 3 = 7 \ne 5$）。

**Step 5（补充）: 非单位方向、斜方向与负号情形**

* **非单位方向必须除以 $\|\mathbf{u}\|^2$**：若参考方向是 $\mathbf{u} = [2, 0]$（与 $[1, 0]$ 同向，长度为 $2$），直接套用 $(\mathbf{x}\cdot\mathbf{u})\mathbf{u} = 8\,[2, 0] = [16, 0]$，放大了 $2^2 = 4$ 倍。正确做法是除以 $\|\mathbf{u}\|^2 = 4$：$\hat{\mathbf{x}} = \tfrac{8}{4}[2, 0] = [4, 0]$ $\checkmark$，或先归一化。
* **翻转参考方向或遇到钝角**（概念入门 §1）：换成 $-\hat{\mathbf{u}}$ 时 $c = -4$，$\hat{\mathbf{x}} = (-4)[-1, 0] = [4, 0]$ 不变；输入换成 $[-4, 3]$ 时 $c = -4$，重构为 $[-4, 0]$，误差仍是 $[0, 3]$。
* **不沿坐标轴的单位方向** $\hat{\mathbf{u}}' = [0.6, 0.8]$（$\sqrt{0.36 + 0.64} = 1$）：
  * $c' = 4 \times 0.6 + 3 \times 0.8 = 4.8$，$\hat{\mathbf{x}}' = 4.8\,[0.6, 0.8] = [2.88, 3.84]$，与概念入门 §2 的 $\mathbf{P}'\mathbf{x}$ 一致；
  * $\mathbf{e}' = [4, 3] - [2.88, 3.84] = [1.12, -0.84]$，$\|\mathbf{e}'\| = \sqrt{1.96} = 1.4$；
  * 核对：$4.8^2 + 1.4^2 = 23.04 + 1.96 = 25$ $\checkmark$，$\mathbf{e}'\cdot\hat{\mathbf{u}}' = 0.672 - 0.672 = 0$ $\checkmark$。

  这个方向更接近 $\mathbf{x}$，保留了 $92.16\%$ 的能量；与 $\mathbf{x}$ 同向的 $[0.8, 0.6]$ 给出 $c'' = 5$，误差为 $0$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md)）。

**Step 6（补充）: 检验“最优性”——别的系数会让误差变大**

回到主问题 $\hat{\mathbf{u}} = [1, 0]$，试着不按点积取值，把 $c$ 改成 $3$ 或 $5$：

| 系数 $c$ | 重构信号 $c\,\hat{\mathbf{u}}$ | 误差向量 $\mathbf{x} - c\,\hat{\mathbf{u}}$ | 平方误差 $\lVert\mathbf{x} - c\,\hat{\mathbf{u}}\rVert^2$ | 误差模长 |
| --- | --- | --- | --- | --- |
| $c = 3$ | $[3, 0]$ | $[1, 3]$ | $1 + 9 = 10$ | $\sqrt{10} \approx 3.162$ |
| **$c = 4$（点积）** | **$[4, 0]$** | **$[0, 3]$** | **$0 + 9 = 9$** | **$3$（最小）** |
| $c = 5$ | $[5, 0]$ | $[-1, 3]$ | $1 + 9 = 10$ | $\sqrt{10} \approx 3.162$ |

数值符合概念入门 §3 的配方公式 $(25 - 16) + (c - 4)^2 = 9 + (c - 4)^2$：只要 $c \ne 4$，误差向量在 $x$ 方向上就多出非零分量，平方误差在 $9$ 上再加 $(c - 4)^2$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. PCA 的双重视角：方差最大化 $\iff$ 重构误差最小化

把 $N$ 个中心化的数据点 $\tilde{\mathbf{x}}_i = \mathbf{x}_i - \boldsymbol{\mu}$ 都投影到 $\mathbf{U}_k$ 上，对每个样本套用概念入门 §4 的等式再求平均：

$$\underbrace{\frac{1}{N}\sum_{i=1}^{N} \|\tilde{\mathbf{x}}_i\|^2}_{\text{数据的总方差（定值）}} = \underbrace{\frac{1}{N}\sum_{i=1}^{N} \|\mathbf{U}_k^T\tilde{\mathbf{x}}_i\|^2}_{\text{投影保留的方差}} + \underbrace{\frac{1}{N}\sum_{i=1}^{N} \|\tilde{\mathbf{x}}_i - \mathbf{U}_k\mathbf{U}_k^T\tilde{\mathbf{x}}_i\|^2}_{\text{均方重构误差 (MSE)}}$$

**PCA (Principal Component Analysis)** 有两个经典定义：选 $\mathbf{U}_k$ 使投影方差最大，或使重构的均方误差 (Mean Squared Error, MSE) 最小。两项之和恒等于总方差，所以**两者是同一个优化问题**。数值上通常用**奇异值分解 (Singular Value Decomposition, SVD)**（`np.linalg.svd`）求最优方向，SVD 本身见 [Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1。例如中心化数据 $\mathbf{X} = [[2.6, 3.2],\ [3.8, 1.6],\ [-3.8, -1.6],\ [-2.6, -3.2]]$ 的总方差为 $17.0$；沿第一主成分 $\hat{\mathbf{u}}_1 = [0.8, 0.6]$（`svd` 可能返回 $[-0.8, -0.6]$，由概念入门 §1，重构不受影响）投影，保留方差 $16.0$（占 $94.1\%$），重构 MSE 为 $17.0 - 16.0 = 1.0$。

* **方向要从数据中学**：在 $\mathbb{R}^d$ 中随机选一个单位方向，$\mathbb{E}[(\mathbf{x}\cdot\hat{\mathbf{u}})^2] = \|\mathbf{x}\|^2/d$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5），$d = 768$ 时平均只保留约 $0.13\%$ 的能量。只有数据集中在低维结构上、方向又对准了主轴，少数几个方向才能捕捉大部分能量。

**工程上的两个边界条件**：

1. **必须先做中心化（减均值 $\boldsymbol{\mu}$）**：完整的 PCA 编码与重构公式是
   $$\mathbf{z} = \mathbf{U}_k^T(\mathbf{x} - \boldsymbol{\mu}), \qquad \hat{\mathbf{x}} = \boldsymbol{\mu} + \mathbf{U}_k\mathbf{z} = \boldsymbol{\mu} + \mathbf{U}_k\mathbf{U}_k^T(\mathbf{x} - \boldsymbol{\mu})$$
   不减均值，最优的过原点方向会被均值拉走。例如 $[-3, 10],\ [-1, 10],\ [1, 10],\ [3, 10]$ 的变化全在横轴（$\operatorname{Var}_x = 5$，$\operatorname{Var}_y = 0$），不中心化时一维方向选中均值方向 $[0, 1]$，四个点都重构为 $[0, 10]$，MSE 为 $5.0$；减去 $\boldsymbol{\mu} = [0, 10]$ 后选中 $[1, 0]$，MSE 为 $0$。（极稀疏的矩阵如 TF-IDF，减均值会破坏稀疏存储，才改用不中心化的 `TruncatedSVD`。）
2. **方差最大不等于对下游任务最重要**：两类样本 $(\pm 2, -0.5)$（类别 $0$）与 $(\pm 2, 0.5)$（类别 $1$），横轴方差 $4.0$，纵轴只有 $0.25$。一维 PCA 保留横轴、丢掉纵轴，重构 MSE 最小，两类却完全重合，判别信息全部丢失。

### 2. 同一枚硬币的两面：留 $\mathbf{P}\mathbf{x}$ 做提取，留 $(\mathbf{I} - \mathbf{P})\mathbf{x}$ 做擦除与消融

$\mathbf{x} = \mathbf{P}\mathbf{x} + (\mathbf{I} - \mathbf{P})\mathbf{x}$，保留哪一半对应两类相反的操作：

| 目标 | 保留的部分 | 矩阵算子 | 典型场景 |
| --- | --- | --- | --- |
| **提取主干 / 压缩降维** | 投影 $\hat{\mathbf{x}}$ | $\mathbf{P} = \hat{\mathbf{u}}\hat{\mathbf{u}}^T$（或 $\mathbf{U}_k\mathbf{U}_k^T$） | PCA 降维、特征去噪、低秩缓存压缩 |
| **抹除特定属性 / 消除冲突** | 残差 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$ | $\mathbf{P}_\perp = \mathbf{I} - \hat{\mathbf{u}}\hat{\mathbf{u}}^T$ | 概念擦除（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）、梯度去冲突 PCGrad（[Problem 21](./21-dot-product-with-negative-weights.md)）、大模型方向消融 |

在大语言模型的可解释性研究中，用 $\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T$ 干预隐藏向量称为**方向消融 (Directional Ablation)**。例如 Arditi 等人 (2024) 发现，他们测试的多个开源聊天模型中，“拒绝回答”行为主要由 residual stream 中的单一单位方向 $\hat{\mathbf{r}}$ 介导：在每一层、每个位置做 $\mathbf{x} \leftarrow \mathbf{x} - (\mathbf{x}\cdot\hat{\mathbf{r}})\hat{\mathbf{r}}$（或等价地修改权重），模型基本不再拒绝，而在他们评测的通用能力基准上性能大多只有很小的下降。

* **消融后沿 $\hat{\mathbf{r}}$ 的点积恒为 $0$**：这是概念入门 §4 的 $\mathbf{P}\mathbf{P}_\perp = \mathbf{0}$；幂等性 $\mathbf{P}_\perp^2 = \mathbf{P}_\perp$ 说的是另一件事：重复消融不会再改变结果。
* **只擦除线性分量**：非线性地编码在其他方向上的信息不受影响（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）。

### 3. 从线性自编码器到非正交字典与 SAE

**线性自编码器 (Linear Autoencoder)** 由编码器 $\mathbf{z} = \mathbf{W}_{\text{enc}}\mathbf{x} \in \mathbb{R}^k$ 和解码器 $\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}}\mathbf{z}$ 组成，最小化重构 MSE（假设输入已中心化）。

* **绑定权重并约束正交**：取 $\mathbf{W}_{\text{dec}} = \mathbf{W}_{\text{enc}}^T = \mathbf{U}_k$ 且 $\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$，就回到概念入门 §4 的矩阵形式。最优的 $\mathbf{U}_k$ 张成前 $k$ 个主成分的子空间，但只确定到相差一个 $k \times k$ 的正交矩阵 $\mathbf{Q}$：$\mathbf{U}_k\mathbf{Q}\mathbf{Q}^T\mathbf{U}_k^T = \mathbf{U}_k\mathbf{U}_k^T$。所以学到的列是该子空间的一组标准正交基，不一定是主成分轴本身。
* **不绑定、不加约束**：Baldi & Hornik (1989) 证明，全局最优解仍然张成同一个子空间；对任意可逆的 $k \times k$ 矩阵 $\mathbf{C}$，$\mathbf{W}_{\text{dec}} = \mathbf{U}_k\mathbf{C}$、$\mathbf{W}_{\text{enc}} = \mathbf{C}^{-1}\mathbf{U}_k^T$ 都是最优解，所以解码矩阵的列通常连正交都不是。要得到主成分轴本身，需要在子空间里再做一次 $k$ 维 PCA。

当特征方向**不再标准正交**时，不能再用点积直接相加来重构。例如取两个非正交的单位向量 $\mathbf{d}_1 = [1, 0]$、$\mathbf{d}_2 = [0.6, 0.8]$（它们的点积为 $0.6 \ne 0$），组成字典 $\mathbf{D} = [\mathbf{d}_1\ \ \mathbf{d}_2]$：

* 若天真地沿用公式 $(\mathbf{x}\cdot\mathbf{d}_1)\mathbf{d}_1 + (\mathbf{x}\cdot\mathbf{d}_2)\mathbf{d}_2$ 重构 $\mathbf{x} = [4, 3]$，得到 $4\,[1, 0] + 4.8\,[0.6, 0.8] = [6.88, 3.84]$，远大于 $[4, 3]$，因为重叠部分被算了两次；
* 真正能还原 $[4, 3]$ 的系数是解线性方程组 $\mathbf{D}\mathbf{z} = \mathbf{x}$ 得到的 $\mathbf{z} = [1.75, 3.75]$（$1.75\,[1, 0] + 3.75\,[0.6, 0.8] = [4, 3]$）。

可解释性研究常用的**稀疏自编码器 (Sparse Autoencoder, SAE)** 中，字典方向数 $m$ 远大于隐藏维度 $d$（用于拆解叠加 (superposition) 的特征，见 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)），不可能两两正交。所以 SAE 不直接累加点积，而是在编码端用 ReLU 或 Top-$k$ 只让少数非负系数通过：$\mathbf{z} = \operatorname{TopK}(\operatorname{ReLU}(\mathbf{W}_{\text{enc}}(\mathbf{x} - \mathbf{b}_{\text{dec}}) + \mathbf{b}_{\text{enc}}))$，再重构 $\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}}\mathbf{z} + \mathbf{b}_{\text{dec}}$。与线性投影不同，$z_j \ge 0$：一个方向只能表示一侧，语义相反的两极往往要学成两个方向。

### 4. 保留与丢弃：截断 SVD、LoRA 与 KV Cache 压缩的边界

把“投影 + 残差”从单个向量推广到整个矩阵，就是**低秩近似 (Low-Rank Approximation)**。两个同形状矩阵 $\mathbf{W}$ 与 $\mathbf{W}_k$ 相差多少，常用 **Frobenius 范数 (Frobenius Norm)** 衡量：$\|\mathbf{W} - \mathbf{W}_k\|_F = \sqrt{\sum_{i,j} (W_{ij} - (W_k)_{ij})^2}$，即把矩阵拉平成一个长向量后的 L2 范数，其平方等于**每一行重构平方误差的总和**。

* **截断 SVD (Truncated SVD) 就是对所有行做同一个投影**：保留前 $k$ 个奇异方向得到的秩 $k$ 矩阵 $\mathbf{W}_k$，等于把 $\mathbf{W}$ 的每一行正交投影到同一个最优 $k$ 维子空间上；在所有秩不超过 $k$ 的矩阵中，它使 $\|\mathbf{W} - \mathbf{W}_k\|_F$ 最小（Eckart–Young–Mirsky 定理）。
* **LoRA (Low-Rank Adaptation)**：把微调的权重增量限制为两个瘦长矩阵的乘积 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$。SVD 的外积写法、LoRA 等低秩方法见 [Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1。
* **KV Cache 压缩**：DeepSeek-V2 的**多头潜在注意力 (Multi-head Latent Attention, MLA)** 用训练出来的下投影矩阵把隐藏状态直接映射成低维潜向量，只缓存它（外加一个携带位置编码的小 Key 分量），用时再经上投影得到各头的 Key/Value。这是训练出来的低秩结构，不是对已有向量做 PCA。

低秩重构只在被丢弃的残差确实是噪声或冗余时才接近无损；重构 MSE 低不保证下游任务不受影响（§1 的分类例子），压缩之后要在目标任务上评估。

### 5. “点积度量信号沿某方向的分量”什么时候成立

* **只有 $\hat{\mathbf{u}}$ 是单位向量时，点积才是投影长度**：$\mathbf{x}\cdot\hat{\mathbf{u}} = \|\mathbf{x}\|\cos\theta$ 是有符号长度，同时取决于方向（$\cos\theta$）与信号强弱（$\|\mathbf{x}\|$）。
* **比较方向一致程度要归一化 $\mathbf{x}$**：$[4, 3]$ 的点积 $4$ 大于 $[2, 0]$ 的 $2$，但 $[2, 0]$ 的能量 $100\%$ 在 $\hat{\mathbf{u}}$ 上，$[4, 3]$ 只有 $64\%$（夹角约 $36.87^\circ$）。方向对齐要看余弦 $(\mathbf{x}\cdot\hat{\mathbf{u}})/\|\mathbf{x}\|$（[Problem 17](./17-interpret-dot-product-as-similarity.md)）或能量比 $\cos^2\theta$。

### 6. 代码实现与数值细节

```python
import numpy as np

x = np.array([4.0, 3.0])
u_hat = np.array([1.0, 0.0])

# 1. 外积投影矩阵 P 与互补投影矩阵 I - P：一维数组不要写 u_hat @ u_hat.T
print(u_hat @ u_hat.T)                    # 1.0：一维数组的 .T 是它自己，@ 得到标量内积
P = np.outer(u_hat, u_hat)                # 正确的外积投影矩阵 [[1., 0.], [0., 0.]]
P_perp = np.eye(2) - P                    # 互补投影矩阵 [[0., 0.], [0., 1.]]
print(P @ x, P_perp @ x)                  # [4. 0.] [0. 3.]
print(np.allclose(P @ P, P) and np.allclose(P @ P_perp, 0.0))  # True

# 2. 批量样本先中心化再做 k=1 PCA 重构，核对总方差 = 保留方差 + MSE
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
print(round(total_var, 2), round(retained_var, 2), round(mse, 2))  # 17.0 16.0 1.0：总方差 = 保留方差 + MSE
print(np.allclose((X - X_hat) @ U_k, 0.0))  # True：所有残差都与主轴正交
```

* **一维数组的外积陷阱**：形状为 `(2,)` 的 `u_hat` 转置后仍是 `(2,)`，`u_hat @ u_hat.T` 得到标量内积 `1.0`。外积要用 `np.outer(u_hat, u_hat)`，或先变成列向量 `u_col = u_hat[:, None]` 再写 `u_col @ u_col.T`。
* **高维时算 `U_k @ (U_k.T @ x)`，不要拼出 $\mathbf{P}$**：设 $n = 4096$、$k = 64$，$\mathbf{P}$ 有 $n^2 \approx 1678$ 万个数，是 $\mathbf{U}_k$（$nk \approx 26.2$ 万）的 $64$ 倍；每个向量做一次 $\mathbf{P}\mathbf{x}$ 要 $n^2$ 次乘加，按编码—解码两步算（或方向消融 `x - U_k @ (U_k.T @ x)`）只要 $2nk \approx 52.4$ 万次，相差 $32$ 倍。
* **先核对标准正交性**：方向来自手写或迭代近似时，先检查 `np.allclose(U_k.T @ U_k, np.eye(k))`；不满足就用 `np.linalg.qr` 正交化，或解最小二乘 `np.linalg.lstsq(U_k, x, rcond=None)`。

### 7. 常见误区 (Common Pitfalls)

* **把非单位向量直接代进 $(\mathbf{x}\cdot\mathbf{u})\mathbf{u}$**：结果放大 $\|\mathbf{u}\|^2$ 倍（Step 5）。
* **看到 `svd` 主成分的符号相反就以为算错了**：重构不受影响（概念入门 §1）。
* **以为“误差模长 + 投影模长 = 原向量模长”**：守恒的是平方长度（Step 4）。
* **混淆 $\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$ 与 $\mathbf{U}_k\mathbf{U}_k^T = \mathbf{P}$**：见概念入门 §4 与 AI 拓展 §6。
* **PCA 前忘了减均值、把非正交方向的投影直接相加，或以为丢弃的残差一定没用**：见 AI 拓展 §1、§3、§4。

---

> **核心要点 (Key Takeaway)**:  
> **对单位方向 $\hat{\mathbf{u}} = [1, 0]$，输入 $\mathbf{x} = [4, 3]$ 的标量投影为 $\mathbf{x}\cdot\hat{\mathbf{u}} = 4$，重构信号为 $\hat{\mathbf{x}} = 4\,[1, 0] = [4, 0]$，重构误差为 $\mathbf{e} = [0, 3]$，误差模长 $\|\mathbf{e}\| = 3$。投影与误差正交，平方长度满足勾股定理 $25 = 16 + 9$；在所有沿 $\hat{\mathbf{u}}$ 的重构 $c\,\hat{\mathbf{u}}$ 中，$c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 的误差最小。**
>
> 保留投影 $\mathbf{P}\mathbf{x} = \mathbf{U}_k\mathbf{U}_k^T\mathbf{x}$ 对应 PCA 降维、线性自编码器与低秩压缩，保留互补投影 $(\mathbf{I} - \mathbf{P})\mathbf{x}$ 对应概念擦除、PCGrad 与方向消融。使用时要守住三个前提：方向向量单位化（多个方向还须两两正交），PCA 投影前先减均值，以及方差最大只代表线性重构保留的能量最多，不保证保留下游任务需要的判别信息。
