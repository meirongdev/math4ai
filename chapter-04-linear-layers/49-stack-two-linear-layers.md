# 叠加两个线性层：没有激活函数时坍塌为一层 (Stack Two Linear Layers: Collapsing into One Without Activation)

[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) 算了一个线性层的前向。本题把两个线性层接起来：第 $1$ 层把 $3$ 维压到 $2$ 维，第 $2$ 层再把 $2$ 维展开回 $3$ 维。中间不加激活函数时，两层的复合可以写成单个线性层 $\mathbf{W}'\mathbf{x} + \mathbf{b}'$，即线性坍塌 (Linear Collapse)。

线性坍塌本身、合并两层的计算量与推理时的权重合并，[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 已经讲过。本题的新问题是：坍塌后的那一层是什么样的层？$3 \to 2 \to 3$ 的两层合并成 $3 \times 3$ 的 $\mathbf{W}'$，但它不是任意的 $3 \times 3$ 矩阵：秩至多为 $2$，有效自由度比一个普通的 $3 \times 3$ 层还少。由此可以看清“没有激活的叠加”什么时候没用、什么时候是有意的设计，以及它和一层的区别还剩下什么。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 坍塌靠的是分配律与结合律

把第 $1$ 层代入第 $2$ 层，用矩阵乘法对加法的分配律与结合律（结合律见 [Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) AI 拓展 §3）：

$$\mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$$

两层之间只要插入一个非线性函数 $f$，$\mathbf{W}_2 f(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1)$ 就不能这样拆开。坍塌对任意层数都成立，见 [Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2。

### 2. 合并后的矩阵受中间维度限制：零空间与输出平面

中间维度为 $k$ 时，$\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le k$（[Problem 32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3）。本题 $k = 2$，$\mathbf{W}'$ 是 $3 \times 3$ 矩阵，秩却至多为 $2$。这在输入和输出两侧各留下一个限制：

* **输入侧：零空间**。存在非零向量 $\mathbf{n}$ 使 $\mathbf{W}'\mathbf{n} = \mathbf{0}$，输入沿 $\mathbf{n}$ 的变化完全不影响输出（零空间见 [Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §2）。
* **输出侧：输出只能落在一个平面上**。$\mathbf{W}'$ 的列空间至多 $2$ 维，所以存在非零向量 $\mathbf{u}$ 使 $\mathbf{u}^T\mathbf{W}' = \mathbf{0}$。对任意输入，
  $$\mathbf{u}\cdot\mathbf{z}_2 = \mathbf{u}^T\mathbf{W}'\mathbf{x} + \mathbf{u}\cdot\mathbf{b}' = \mathbf{u}\cdot\mathbf{b}'$$
  是一个常数：$3$ 维的输出全部落在一个固定的平面上，平面外的点一个也输出不了。

### 3. 秩不超过 r 的矩阵有多少自由度

一个 $m \times n$ 矩阵若能写成 $\mathbf{A}\mathbf{B}$（$\mathbf{A}$ 为 $m \times r$，$\mathbf{B}$ 为 $r \times n$），看上去有 $r(m + n)$ 个数可调。但对任意可逆的 $r \times r$ 矩阵 $\mathbf{G}$，

$$(\mathbf{A}\mathbf{G}^{-1})(\mathbf{G}\mathbf{B}) = \mathbf{A}\mathbf{B}$$

$\mathbf{G}$ 有 $r^2$ 个数，这些改动不改变乘积（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3 在线性自编码器的最优解中遇到过同样的可逆矩阵）。所以秩不超过 $r$ 的 $m \times n$ 矩阵只有

$$r(m + n) - r^2 = r(m + n - r)$$

个自由度（有效自由度的含义见 [Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §4）。$r = \min(m, n)$ 时它等于 $mn$，即一般矩阵；本题 $m = n = 3$、$r = 2$ 时为 $2 \times 4 = 8$，比一般 $3 \times 3$ 矩阵的 $9$ 少 $1$，少掉的正是 $\det\mathbf{W}' = 0$ 这一个约束。

---

## 数学符号说明 (Notation)

- **第 1 层 (Layer 1)**: $\mathbf{W}_1 \in \mathbb{R}^{2 \times 3}$，$\mathbf{b}_1 \in \mathbb{R}^{2 \times 1}$，输出 $\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1$（$3\text{D} \to 2\text{D}$）
- **第 2 层 (Layer 2)**: $\mathbf{W}_2 \in \mathbb{R}^{3 \times 2}$，$\mathbf{b}_2 \in \mathbb{R}^{3 \times 1}$，输出 $\mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1 + \mathbf{b}_2$（$2\text{D} \to 3\text{D}$）
- **合并后的单层 (Merged Layer)**: $\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1 \in \mathbb{R}^{3 \times 3}$，$\mathbf{b}' = \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2 \in \mathbb{R}^{3 \times 1}$
- **中间维度 (Bottleneck Width)**: $k$，本题 $k = 2$
- **秩与零空间 (Rank & Nullspace)**: $\operatorname{rank}(\mathbf{W}')$；$\mathbf{n}$ 满足 $\mathbf{W}'\mathbf{n} = \mathbf{0}$（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md)）
- **左零向量 (Left Null Vector)**: $\mathbf{u}$ 满足 $\mathbf{u}^T\mathbf{W}' = \mathbf{0}^T$，给出输出平面 $\mathbf{u}\cdot\mathbf{z}_2 = \mathbf{u}\cdot\mathbf{b}'$（概念入门 §2）
- **秩不超过 $r$ 的 $m \times n$ 矩阵的自由度**: $r(m + n - r)$（概念入门 §3）

---

## 实践练习 (Problem 49)

### 叠加两个线性层 (Stack Two Linear Layers)

**难度等级**: Intermediate (中级)  
**核心概念**: 没有激活函数时，叠加的线性层等价于一层 (Why Stacking Linear Layers without Activation Is Equivalent to a Single Layer)

#### 问题描述 (Problem Statement)

把两个线性层叠在一起：第 $1$ 层用 $\mathbf{W}_1$（$2 \times 3$）把 $3$ 维映射到 $2$ 维，第 $2$ 层用 $\mathbf{W}_2$（$3 \times 2$）把 $2$ 维映射回 $3$ 维。说明层间没有非线性激活时，两层的复合等于单个线性层（一个矩阵加一个偏置）。

#### 给定数值 (Given Values)

$$\mathbf{W}_1\ (2 \times 3), \quad \mathbf{b}_1\ (2 \times 1), \quad \mathbf{W}_2\ (3 \times 2), \quad \mathbf{b}_2\ (3 \times 1)$$

数值验证（Step 6–8）取

$$\mathbf{W}_1 = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & -1 \end{bmatrix}, \quad \mathbf{b}_1 = \begin{bmatrix} 1 \\ -1 \end{bmatrix}, \quad \mathbf{W}_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}, \quad \mathbf{b}_2 = \begin{bmatrix} 0 \\ 2 \\ 1 \end{bmatrix}, \quad \mathbf{x} = \begin{bmatrix} 2 \\ 1 \\ -1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “叠加两个线性层” | 复合函数 $\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ | Step 1–2 |
| “等于单个线性层” | 展开后写成 $\mathbf{W}'\mathbf{x} + \mathbf{b}'$，求 $\mathbf{W}'$、$\mathbf{b}'$ 及其形状 | Step 3–5，用数值验证（Step 6） |
| “$3\text{D} \to 2\text{D} \to 3\text{D}$” | 中间只有 $2$ 维，合并后的 $3 \times 3$ 矩阵受什么限制 | Step 7–8 |

#### 数据流示意图 (Data Flow Diagram)

```text
  two layers:

     x  ---[ W1 (2x3), b1 ]--->  z1  ---[ W2 (3x2), b2 ]--->  z2
   (3x1)                       (2x1)                        (3x1)

  one merged layer (no activation in between):

     x  ---[ W' = W2 W1 (3x3),  b' = W2 b1 + b2 (3x1) ]--->  z2
   (3x1)                                                    (3x1)
```

* 上半部分是原来的两层，中间的 $\mathbf{z}_1$ 只有 $2$ 维；
* 下半部分是合并后的单层：形状是 $3 \times 3$，但信息仍然要经过那 $2$ 维（Step 7）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 第 1 层（$3\text{D} \to 2\text{D}$）**

$$\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1, \qquad (2 \times 3)(3 \times 1) + (2 \times 1) = (2 \times 1)$$

**Step 2: 第 2 层（$2\text{D} \to 3\text{D}$），代入 $\mathbf{z}_1$**

$$\mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1 + \mathbf{b}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$$

**Step 3: 展开**

由分配律与结合律（概念入门 §1）：

$$\mathbf{z}_2 = \mathbf{W}_2\mathbf{W}_1\mathbf{x} + \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2$$

**Step 4: 定义合并后的权重与偏置**

$$\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1, \quad (3 \times 2)(2 \times 3) = (3 \times 3); \qquad \mathbf{b}' = \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2, \quad (3 \times 2)(2 \times 1) + (3 \times 1) = (3 \times 1)$$

**Step 5: 写成单个线性层**

$$\mathbf{z}_2 = \mathbf{W}'\mathbf{x} + \mathbf{b}'$$

这正是一个 $3$ 输入、$3$ 输出的线性层。注意第 $2$ 层的偏置 $\mathbf{b}_2$ 挡不住坍塌：第 $1$ 层的偏置经过 $\mathbf{W}_2$ 后与 $\mathbf{b}_2$ 合成一个新偏置。（用齐次增广矩阵写成单次矩阵乘法见 [Problem 59](./59-layer-composition-l2-after-l1.md) 概念入门 §1）

**Step 6（补充）: 代入数值，两种算法结果相同**

*逐层计算*：

$$\mathbf{W}_1\mathbf{x} = \begin{bmatrix} 2 + 0 - 1 \\ 0 + 1 + 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}, \qquad \mathbf{z}_1 = \begin{bmatrix} 1 \\ 2 \end{bmatrix} + \begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}$$

$$\mathbf{W}_2\mathbf{z}_1 = \begin{bmatrix} 2 \\ 1 \\ 2 + 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix}, \qquad \mathbf{z}_2 = \begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix} + \begin{bmatrix} 0 \\ 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 3 \\ 4 \end{bmatrix}$$

*先合并再计算*：$\mathbf{W}_2$ 的第 $3$ 行是 $[1, 1]$，所以 $\mathbf{W}'$ 的第 $3$ 行是 $\mathbf{W}_1$ 两行之和：

$$\mathbf{W}' = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & -1 \\ 1 & 1 & 0 \end{bmatrix}, \qquad \mathbf{b}' = \underbrace{\begin{bmatrix} 1 \\ -1 \\ 0 \end{bmatrix}}_{\mathbf{W}_2\mathbf{b}_1} + \begin{bmatrix} 0 \\ 2 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 \\ 1 \\ 1 \end{bmatrix}$$

$$\mathbf{W}'\mathbf{x} + \mathbf{b}' = \begin{bmatrix} 2 + 0 - 1 \\ 0 + 1 + 1 \\ 2 + 1 + 0 \end{bmatrix} + \begin{bmatrix} 1 \\ 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 3 \\ 4 \end{bmatrix} \;\checkmark$$

**Step 7（补充）: 合并后的层不是任意的 3×3 层**

$\mathbf{W}'$ 的第 $3$ 行等于前两行之和，按第 $1$ 行展开行列式：

$$\det\mathbf{W}' = 1 \times (1 \times 0 - (-1) \times 1) - 0 + 1 \times (0 \times 1 - 1 \times 1) = 1 - 1 = 0$$

所以 $\operatorname{rank}(\mathbf{W}') = 2$，概念入门 §2 的两个限制都能具体写出来：

* **零空间**：$\mathbf{n} = [-1, 1, 1]^T$ 满足 $\mathbf{W}_1\mathbf{n} = [-1 + 0 + 1,\ 0 + 1 - 1]^T = \mathbf{0}$，因此 $\mathbf{W}'\mathbf{n} = \mathbf{0}$。输入 $\mathbf{x} + \mathbf{n} = [1, 2, 0]^T$ 的输出 $[1, 2, 3]^T + [1, 1, 1]^T = [2, 3, 4]^T$，与 $\mathbf{x}$ 完全相同：在第 $1$ 层就被压掉的方向，第 $2$ 层再也找不回来。
* **输出平面**：$\mathbf{u} = [1, 1, -1]^T$ 满足 $\mathbf{u}^T\mathbf{W}_2 = [1 + 0 - 1,\ 0 + 1 - 1] = \mathbf{0}^T$，因此 $\mathbf{u}^T\mathbf{W}' = \mathbf{0}^T$，且 $\mathbf{u}\cdot\mathbf{b}' = 1 + 1 - 1 = 1$。无论输入是什么，输出的第 $1$、$2$ 个分量之和减去第 $3$ 个分量恒等于 $1$（本例 $2 + 3 - 4 = 1$）。这两层输出不了 $[0, 0, 0]^T$，也表达不了恒等映射 $\mathbf{z}_2 = \mathbf{x}$（它需要秩为 $3$）。

两个限制画在一起（$\mathbf{n} = [-1, 1, 1]^T$，最后一列是 $\mathbf{u}\cdot\mathbf{z}_2$）：

```text
input x (3D)               z1 (2D)      z2 (3D)        u . z2
x - n = [3, 0, -2] --+
x     = [2, 1, -1] --+-->  [2,  1] -->  [2, 3, 4]      1
x + n = [1, 2,  0] --+
[0, 0, 0] -------------->  [1, -1] -->  [1, 1, 1]      1
[1, 0, 0] -------------->  [2, -1] -->  [2, 1, 2]      1
(none)                                  [0, 0, 0]      0
```

* 前三行：沿 $\mathbf{n}$ 方向的整条直线 $\mathbf{x} + t\mathbf{n}$ 在第 $1$ 层就被压成同一个 $\mathbf{z}_1$，之后的输出也完全相同；
* 最后一列：不论输入是什么，$\mathbf{u}\cdot\mathbf{z}_2$ 都等于 $1$，输出都在同一个平面上；$[0, 0, 0]^T$ 给出 $0$，不在平面上，没有任何输入能得到它。

**Step 8（补充）: 参数更多，有效自由度反而更少**

| 结构 | 参数量 | 能表达的映射 | 有效自由度 |
| --- | --- | --- | --- |
| 两层 $3 \to 2 \to 3$（无激活） | $6 + 2 + 6 + 3 = 17$ | 秩 $\le 2$ 的 $\mathbf{W}'$，任意 $\mathbf{b}'$ | $2 \times (3 + 3 - 2) + 3 = 11$ |
| 单层 $3 \to 3$ | $9 + 3 = 12$ | 任意 $\mathbf{W}'$，任意 $\mathbf{b}'$ | $12$ |

$17 - 11 = 6$ 个参数是冗余的：概念入门 §3 的 $\mathbf{G}$ 占 $2^2 = 4$ 个（把 $\mathbf{W}_2$、$\mathbf{W}_1$、$\mathbf{b}_1$ 换成 $\mathbf{W}_2\mathbf{G}^{-1}$、$\mathbf{G}\mathbf{W}_1$、$\mathbf{G}\mathbf{b}_1$，结果不变），另外 $2$ 个来自 $\mathbf{b}_1$：把 $\mathbf{b}_1$ 加上 $\boldsymbol{\delta}$、$\mathbf{b}_2$ 减去 $\mathbf{W}_2\boldsymbol{\delta}$，$\mathbf{b}'$ 也不变。参数比单层多 $5$ 个，能表达的映射却是单层的一个真子集。（两层参数多于或少于单层的临界阈值见 [Problem 59](./59-layer-composition-l2-after-l1.md) 概念入门 §2）

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 有意不加激活的两层：低秩分解

Step 7–8 的限制在需要时正是想要的效果：中间维度 $k$ 远小于两端时，两个不加激活的线性层就是对一个大矩阵的低秩分解，用更少的参数和计算表达它。

* **LoRA**：权重增量 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ 就是 $d \to r \to d$ 的两层无激活线性映射（[Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。
* **注意力分数**：Query、Key 来自同一类输入的两次投影，打分时 $s_{ij} = (\mathbf{W}_Q\mathbf{x}_i)\cdot(\mathbf{W}_K\mathbf{x}_j) = \mathbf{x}_i^T(\mathbf{W}_Q^T\mathbf{W}_K)\,\mathbf{x}_j$（列向量写法，不考虑 RoPE 等位置编码）。每个头的 $\mathbf{W}_Q^T\mathbf{W}_K$ 是 $d \times d$ 矩阵，秩不超过每头维度 $d_k$。$d = 4096$、$d_k = 128$ 时，两个投影共 $2 \times 4096 \times 128 = 1{,}048{,}576$ 个参数，而一个满秩的 $4096 \times 4096$ 矩阵有 $16{,}777{,}216$ 个，相差 $16$ 倍。加了 RoPE 后，两者之间夹着一个随相对位置变化的旋转，不能预先合并成一个固定矩阵。
* **线性自编码器**：$3 \to 2 \to 3$ 正是线性自编码器的形状。训练它最小化重构误差时，全局最优解把数据投影到前 $2$ 个主成分张成的平面上（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3 假设输入已中心化），偏置 $\mathbf{b}'$ 让这个平面不必经过原点。

要不要在推理时把两层合并成 $\mathbf{W}'$，按 [Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2 的条件 $mn < k(m + n)$ 判断：本题 $9 < 2 \times 6 = 12$，合并后每个样本从 $12$ 次乘加降到 $9$ 次；注意力那样 $d_k \ll d$ 的瓶颈则相反，合并后更贵。

### 2. 函数相同，训练动力学不同

两层无激活网络与单层表达同一类函数，但用梯度下降训练时表现不同。最简单的例子是标量：单层 $f(x) = wx$ 与两层 $f(x) = w_2w_1x$，目标都是让系数等于 $1$，损失分别为

$$L_1(w) = \tfrac{1}{2}(w - 1)^2, \qquad L_2(w_1, w_2) = \tfrac{1}{2}(w_1w_2 - 1)^2$$

* $L_1$ 是开口向上的抛物线，只有一个最小值；
* $L_2$ 在原点处梯度为零，Hessian 为 $\begin{bmatrix} 0 & -1 \\ -1 & 0 \end{bmatrix}$，特征值为 $\pm 1$，是一个**鞍点 (Saddle Point)**；最小值也不唯一，满足 $w_1w_2 = 1$ 的整条双曲线都是。

学习率取 $0.1$、初始系数都是 $10^{-4}$（两层取 $w_1 = w_2 = 0.01$）时，单层 $44$ 步就让系数与 $1$ 相差不到 $0.01$；两层需要 $69$ 步，而且前期几乎不动：损失从 $0.4999$ 开始，第 $30$ 步仍有 $0.4708$，之后才快速下降（第 $40$ 步 $0.3414$，第 $60$ 步 $0.0024$）。小初始化让参数从鞍点附近出发，先要经过一段平台期。所以“没有激活的叠加没有意义”只对能表达的函数成立；参数怎样被训练出来，层数会改变。

### 3. 什么能打断坍塌，什么不能

坍塌只需要中间的运算对输入是线性（仿射）的。按这个标准检查常见的层：

| 夹在两层之间的运算 | 对输入是否线性 | 能否打断坍塌 |
| --- | --- | --- |
| ReLU、GELU、tanh 等激活函数 | 否 | 能（ReLU 层是分段线性的，见 [Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1） |
| LayerNorm、RMSNorm | 否：要除以随输入变化的标准差 | 能 |
| 门控（如 SwiGLU 中两路线性输出的逐元素乘积） | 否：对 $\mathbf{x}$ 是二次的 | 能 |
| Dropout | 对固定的掩码是线性的：相当于乘一个对角 $0/1$ 矩阵；推理时是恒等映射 | 不能 |
| 推理模式的 BatchNorm | 是：用固定的均值和方差，是逐通道的缩放加平移 | 不能，可以并入前后的权重（[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §2） |
| 残差连接 $\mathbf{x} + \mathbf{W}_2\mathbf{W}_1\mathbf{x}$ | 是：等于 $(\mathbf{I} + \mathbf{W}_2\mathbf{W}_1)\mathbf{x}$ | 不能 |

所以让深度带来新的表达能力的，是层间的非线性，而不只是“激活函数”这一种；Transformer 中注意力的 Softmax 与归一化层也都提供非线性。

### 4. 代码实现与数值细节

```python
import numpy as np

W1 = np.array([[1.0, 0.0, 1.0], [0.0, 1.0, -1.0]])   # (2, 3)
b1 = np.array([1.0, -1.0])
W2 = np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]])  # (3, 2)
b2 = np.array([0.0, 2.0, 1.0])
x = np.array([2.0, 1.0, -1.0])

# Step 6：逐层计算与合并后计算
z1 = W1 @ x + b1
z2 = W2 @ z1 + b2
Wp, bp = W2 @ W1, W2 @ b1 + b2
print(z1, z2, Wp @ x + bp)                  # [2. 1.] [2. 3. 4.] [2. 3. 4.]

# Step 7：秩、零空间与输出平面
n, u = np.array([-1.0, 1.0, 1.0]), np.array([1.0, 1.0, -1.0])
print(np.linalg.matrix_rank(Wp), Wp @ n, u @ Wp, u @ bp)   # 2 [0. 0. 0.] [0. 0. 0.] 1.0
rng = np.random.default_rng(0)
outs = np.array([Wp @ v + bp for v in rng.standard_normal((5, 3))])
print(np.allclose(outs @ u, 1))             # True：任意输入的输出都在平面上

# Step 8：可加性检验，判断一个模型是否在整体上是仿射的
L = lambda v: W2 @ (W1 @ v + b1) + b2                 # 无激活
F = lambda v: W2 @ np.maximum(W1 @ v + b1, 0) + b2    # 中间加 ReLU
y = np.array([-3.0, 0.5, 2.0])
zero = np.zeros(3)
print(np.allclose(L(x + y), L(x) + L(y) - L(zero)),
      np.allclose(F(x + y), F(x) + F(y) - F(zero)))   # True False
```

最后一段的检验来自仿射函数的性质：$g(\mathbf{x}) = \mathbf{A}\mathbf{x} + \mathbf{c}$ 满足 $g(\mathbf{x} + \mathbf{y}) = g(\mathbf{x}) + g(\mathbf{y}) - g(\mathbf{0})$。随机取几组输入检验，不等就说明模型不是仿射的；处处相等则说明它坍塌成了一层。

### 5. 常见误区 (Common Pitfalls)

* **在 `nn.Sequential` 中忘记插入激活函数**：写成 `nn.Sequential(nn.Linear(3, 2), nn.Linear(2, 3))` 不会报错，训练也能进行，但模型只是一个秩不超过 $2$ 的线性层，在需要非线性的任务上损失会停在较高的水平。用 AI 拓展 §4 的可加性检验可以快速发现。

---

> **核心要点 (Key Takeaway)**:  
> **两层 $\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ 展开为 $\mathbf{W}_2\mathbf{W}_1\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$，即单个线性层 $\mathbf{W}'\mathbf{x} + \mathbf{b}'$，$\mathbf{W}'$ 为 $3 \times 3$、$\mathbf{b}'$ 为 $3 \times 1$；数值例子中两种算法都得到 $[2, 3, 4]^T$。但 $\mathbf{W}'$ 的秩不超过中间维度 $2$：输入沿 $[-1, 1, 1]^T$ 的变化被丢弃，输出总落在平面 $\mathbf{u}\cdot\mathbf{z}_2 = 1$ 上。**
>
> 所以这两层（$17$ 个参数）只等价于一个受限的 $3 \times 3$ 层（有效自由度 $11$，少于普通 $3 \times 3$ 层的 $12$）：没有激活的叠加不增加表达能力，但可以有意用来做低秩分解（LoRA、注意力的 $\mathbf{W}_Q^T\mathbf{W}_K$），训练动力学也与单层不同。要让深度带来新的表达能力，层间必须有非线性，可以是激活函数、归一化或门控；Dropout 与推理模式的 BatchNorm 是线性的，挡不住坍塌。
