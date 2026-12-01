# 单位矩阵：不改变向量的恒等变换 (Identity Matrix — No Transformation)

[Problem 31](./31-multiply-2x2-matrices.md)–[Problem 35](./35-transpose-a-weight-matrix.md) 中的矩阵乘法都在“改变”输入：批量打分、降维压缩、行列对调。标量运算里有**单位元 (Identity Element)**：加法的 $0$（$x + 0 = x$）和乘法的 $1$（$1 \times x = x$）。矩阵乘法里的“$1$”是什么？是否存在一个矩阵，乘上任何相容的向量或矩阵都分毫不变？

这就是**单位矩阵 (Identity Matrix)** $\mathbf{I}$。它在 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 中作为标准正交基的格拉姆矩阵出现过，[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) 的残差连接也用到了它。本篇说明 $\mathbf{I}$ 为什么能“什么都不做”，以及它在深度学习中出现在哪里。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么偏偏是“主对角线为 $1$，其余为 $0$”？

要让矩阵 $\mathbf{M}$ 对**任意** $\mathbf{x} \in \mathbb{R}^n$ 都满足 $\mathbf{M}\mathbf{x} = \mathbf{x}$，需要两条约束：

1. **它必须是 $n \times n$ 方阵**：输入是 $n \times 1$，输出也要是 $n \times 1$，由形状规则 $(m \times n)(n \times 1) = (m \times 1)$（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）得 $m = n$。
2. **第 $i$ 行只在第 $i$ 列（主对角线）放 $1$，其余全为 $0$**：即用**克罗内克 δ (Kronecker Delta)** $\delta_{ij}$ 定义：
   $$I_{ij} = \delta_{ij} = \begin{cases} 1, & i = j \\ 0, & i \ne j \end{cases}$$

“每行只有一个 $1$、其余都是 $0$”并不足以让向量不变：下面两个矩阵每行也只有一个 $1$，却都会改变 $\mathbf{x} = [3, -1, 7]^T$：

$$\underbrace{\begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}}_{\text{置换矩阵 }\mathbf{P}}\begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix} = \begin{bmatrix} -1 \\ 7 \\ 3 \end{bmatrix}, \qquad \underbrace{\begin{bmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 0 & 0 \end{bmatrix}}_{\text{全部抄第 }1\text{ 维}}\begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \\ 3 \end{bmatrix}$$

只有当每一行的 $1$ 精确落在**主对角线 (Main Diagonal)** 上（第 $i$ 行的 $1$ 恰好在第 $i$ 列），第 $i$ 个输出才会只挑中第 $i$ 个输入并原位写回。从矩阵乘向量的双重视角看（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1），这意味着：

* **行视角（对位直通的选择器）**：$\mathbf{I}_n$ 的第 $i$ 行是 $\hat{\mathbf{e}}_i^T$，第 $i$ 个“神经元”只给第 $i$ 个输入分量权重 $1$、其余为 $0$，所以 $(\mathbf{I}_n\mathbf{x})_i = \hat{\mathbf{e}}_i \cdot \mathbf{x} = x_i$。
* **列视角（按标准基原样重建）**：$\mathbf{I}_n$ 的第 $j$ 列是标准基向量 $\hat{\mathbf{e}}_j$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)），所以 $\mathbf{I}\mathbf{x}$ 把 $\mathbf{x}$ 在原坐标系里重新展开一遍：
  $$\mathbf{I}_3\mathbf{x} = x_1\hat{\mathbf{e}}_1 + x_2\hat{\mathbf{e}}_2 + x_3\hat{\mathbf{e}}_3 = 3\begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix} + (-1)\begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} + 7\begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix}$$

### 2. 单位矩阵的三条核心代数性质

1. **左乘与右乘都不变（注意矩形矩阵两侧的尺寸不同）**：
   对任意 $\mathbf{A} \in \mathbb{R}^{m \times n}$：
   $$\mathbf{I}_m \mathbf{A} = \mathbf{A}, \qquad \mathbf{A} \mathbf{I}_n = \mathbf{A}$$
   当 $\mathbf{A}$ 是 $n \times n$ 方阵时，$\mathbf{I}_n \mathbf{A} = \mathbf{A} \mathbf{I}_n = \mathbf{A}$，所以 $\mathbf{I}_n$ 是 $n$ 阶方阵乘法的**单位元**，而且唯一：若 $\mathbf{E}\mathbf{A} = \mathbf{A}$ 对所有 $\mathbf{A}$ 成立，取 $\mathbf{A} = \mathbf{I}_n$ 就得 $\mathbf{E} = \mathbf{I}_n$。但“与所有同阶方阵可交换”不是 $\mathbf{I}_n$ 独有的，每个标量矩阵 $c\mathbf{I}_n$ 都满足（[Problem 31](./31-multiply-2x2-matrices.md) Step 9）。
2. **自对称、自互逆、体积缩放为 $1$**：
   $\mathbf{I}_n^T = \mathbf{I}_n$（对称），$\mathbf{I}_n^2 = \mathbf{I}_n$，$\mathbf{I}_n^{-1} = \mathbf{I}_n$；$\det(\mathbf{I}_n) = 1$（既不放大也不翻转体积），$\operatorname{tr}(\mathbf{I}_n) = n$。
3. **缩放与对角矩阵的基准**：
   **标量矩阵** $c\mathbf{I}_n$ 把所有分量统一缩放 $c$ 倍；主对角线换成各不相同的 $d_1, \dots, d_n$，就是按轴独立缩放的**对角矩阵** $\operatorname{diag}(d_1, \dots, d_n)$（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) 概念入门 §2）。

### 3. 工程里的“恒等映射”：概念上的 $\mathbf{I}\mathbf{x}$ vs. 代码里的 `+ x`

推导中常把**恒等映射 (Identity Mapping)** $\mathbf{x} \mapsto \mathbf{x}$ 写成 $\mathbf{I}\mathbf{x}$：分析残差连接 $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$ 时，写成 $F(\mathbf{x}) + \mathbf{I}\mathbf{x}$ 就能看出雅可比矩阵为 $\mathbf{J}_F + \mathbf{I}$。但数学写法与代码实现不同：

* **残差连接不会真的构造 $\mathbf{I}$**：$d = 4096$ 时显式的 $\mathbf{I}$ 有 $1600$ 多万个元素、乘一次要 $O(d^2)$ 次乘加；框架里只做零参数、$O(d)$ 的加法 `y = f(x) + x`。
* **显式用到 $\mathbf{I}$ 的地方**：恒等初始化、岭回归阻尼 $\lambda\mathbf{I}$、正交惩罚与方向消融等（AI 拓展 §2）。

---

## 数学符号说明 (Notation)

- **单位矩阵 (Identity Matrix)**: $\mathbf{I}_n \in \mathbb{R}^{n \times n}$，主对角线元素全为 $1$、非对角线元素全为 $0$ 的方阵；维度明确时简记为 $\mathbf{I}$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **克罗内克 δ (Kronecker Delta)**: $\delta_{ij}$，$i = j$ 时取 $1$，$i \ne j$ 时取 $0$，即 $(\mathbf{I}_n)_{ij} = \delta_{ij}$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **标准基向量 (Standard Basis Vectors)**: $\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2, \hat{\mathbf{e}}_3$，即 $\mathbf{I}_3$ 的三列（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **输入列向量**: $\mathbf{x} = [3, -1, 7]^T \in \mathbb{R}^{3 \times 1}$
- **残差函数与雅可比矩阵**: $F(\mathbf{x})$ 与 $\mathbf{J}_F = \partial F / \partial\mathbf{x}$（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)）

---

## 实践练习 (Problem 36)

### 单位矩阵与恒等变换 (Identity Matrix — No Transformation)

**难度等级**: Beginner (初学者)  
**核心概念**: 单位矩阵保持它所乘的任何向量不变 (The identity matrix preserves any vector it multiplies)

#### 问题描述 (Problem Statement)

将 $3 \times 3$ 单位矩阵 $\mathbf{I}_3$ 乘以三维列向量 $\mathbf{x} = [3, -1, 7]^T$。验证 $\mathbf{I}_3\mathbf{x} = \mathbf{x}$，并解释为什么单位矩阵在效果上是一个“什么都不做”的恒等变换。

#### 给定数值 (Given Values)

$$\mathbf{I}_3 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 3}, \qquad \mathbf{x} = \begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix} \in \mathbb{R}^{3 \times 1}$$

代码列表形式为 `I_3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]]`，`x = [3, -1, 7]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “$\mathbf{I}_3$ 乘以 $\mathbf{x}$” | $(3 \times 3)(3 \times 1) = (3 \times 1)$ 矩阵乘向量 | 用 $\mathbf{I}_3$ 的三行依次与 $\mathbf{x}$ 做点积（Step 1–4） |
| “验证 $\mathbf{I}_3\mathbf{x} = \mathbf{x}$” | 检查结果向量的每个分量是否与原输入完全一致 | 逐分量对比，并用行/列视角解释通用机理（Step 4–5） |

#### 计算示意图 (Computation Diagram)

```text
                               x (3 x 1)
                              [  3 ]
                              [ -1 ]
                              [  7 ]
                                 |
  I3 (3 x 3)                     v      I3 x (3 x 1)
[  1   0   0 ]    ----->      [  3 ]   (1)(3) + (0)(-1) + (0)(7) =  3
[  0   1   0 ]    ----->      [ -1 ]   (0)(3) + (1)(-1) + (0)(7) = -1
[  0   0   1 ]    ----->      [  7 ]   (0)(3) + (0)(-1) + (1)(7) =  7
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算输出的第 $1$ 个分量（第 $1$ 行点积）**

用 $\mathbf{I}_3$ 的第 $1$ 行 $[1, 0, 0]$ 与 $\mathbf{x}$ 做点积：

$$(\mathbf{I}_3\mathbf{x})_1 = (1)(3) + (0)(-1) + (0)(7) = 3 + 0 + 0 = 3$$

**Step 2: 计算输出的第 $2$ 个分量（第 $2$ 行点积）**

用 $\mathbf{I}_3$ 的第 $2$ 行 $[0, 1, 0]$ 与 $\mathbf{x}$ 做点积：

$$(\mathbf{I}_3\mathbf{x})_2 = (0)(3) + (1)(-1) + (0)(7) = 0 + (-1) + 0 = -1$$

**Step 3: 计算输出的第 $3$ 个分量（第 $3$ 行点积）**

用 $\mathbf{I}_3$ 的第 $3$ 行 $[0, 0, 1]$ 与 $\mathbf{x}$ 做点积：

$$(\mathbf{I}_3\mathbf{x})_3 = (0)(3) + (0)(-1) + (1)(7) = 0 + 0 + 7 = 7$$

**Step 4: 拼出乘积并验证 $\mathbf{I}_3\mathbf{x} = \mathbf{x}$**

$$\mathbf{I}_3\mathbf{x} = \begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix} = \mathbf{x} \;\checkmark$$

**Step 5: 解释为什么单位矩阵是一个“不做任何变换”的恒等算子**

对于任意维度 $n$ 的任意向量 $\mathbf{x} = [x_1, x_2, \dots, x_n]^T$，其第 $i$ 个输出分量为：

$$(\mathbf{I}_n\mathbf{x})_i = \sum_{j=1}^n \delta_{ij} x_j = 0\cdot x_1 + \cdots + 1\cdot x_i + \cdots + 0\cdot x_n = x_i$$

* **从行视角看**：第 $i$ 行的 $1$ 严格位于**第 $i$ 列（主对角线上）**，其余位置的分量全被清零，只有 $x_i$ 原样放到输出的第 $i$ 位（只要求“每行一个 $1$”不够，见概念入门 §1 的置换矩阵）。
* **从列视角看**：各列就是标准基向量，$\mathbf{I}_n\mathbf{x} = \sum_{j=1}^n x_j \hat{\mathbf{e}}_j = \mathbf{x}$：没有旋转、拉伸、剪切，也没有降维。

**Step 6（补充）: 行向量右乘与非方阵的左右单位矩阵**

在按行存样本的框架中（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2），单个样本是行向量 $\mathbf{x}^T = [3, -1, 7]$，单位矩阵从右侧相乘同样不变：

$$\mathbf{x}^T \mathbf{I}_3 = \begin{bmatrix} 3 & -1 & 7 \end{bmatrix}\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 3 & -1 & 7 \end{bmatrix} = \mathbf{x}^T \;\checkmark$$

对矩形矩阵 $\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$（[Problem 35](./35-transpose-a-weight-matrix.md)），左乘与右乘要用**不同阶数**的单位矩阵：

$$\mathbf{I}_2 \mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} = \mathbf{A}, \qquad \mathbf{A} \mathbf{I}_3 = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \mathbf{A}$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 残差连接 $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$：单位矩阵视角与工程边界

残差连接的结构与雅可比矩阵 $\mathbf{I} + \mathbf{J}_F$ 中不经过 $F$ 的梯度直通路径，见 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1。从单位矩阵的角度再补充两点：

* **前向的默认基线**：残差分支输出 $F(\mathbf{x}) \approx \mathbf{0}$ 时整层退化为恒等映射 $\mathbf{y} \approx \mathbf{I}\mathbf{x}$。比起让自由参数 $\mathbf{W}$ 恰好学成 $\mathbf{I}$，把恒等路径建在网络拓扑里容易得多，这是 ResNet 缓解深层网络“退化问题”的直觉。
* **$\mathbf{I}$ 只是分析工具**：代码里跳连是零参数的 `y = F(x) + x`（概念入门 §3），而且只有输入输出同形时才对应方阵 $\mathbf{I}$：

```text
Same shape (identity skip):
  x (d) --+----------------------------+--> (+) --> y = F(x) + x   (Jacobian: J_F + I)
          |                            ^
          +--> [ block F ] --> F(x) ---+

Shape mismatch (projection shortcut):
  x (d_in) --+--> [ W_s (d_out x d_in) ] --+--> (+) --> y = F(x) + W_s x
             |                             ^
             +--> [  block F (d_out)   ] --+
```

“跳连 = 乘以 $\mathbf{I}$”用到真实架构上，有三个边界：

1. **形状改变时不再是 $\mathbf{I}$**：改变通道数（如 $64 \to 128$）或空间下采样（stride $= 2$）时，$F(\mathbf{x})$ 与 $\mathbf{x}$ 形状不同。ResNet 此时改用**投影捷径 (Projection Shortcut)** $\mathbf{W}_s \mathbf{x}$（通常是步幅为 $2$ 的 $1 \times 1$ 卷积，或零填充对齐），即 $\mathbf{y} = F(\mathbf{x}) + \mathbf{W}_s\mathbf{x}$。
2. **相加之后还有没有非线性**：原始 ResNet (v1) 在相加之后还有一次 ReLU，即 $\mathbf{y} = \operatorname{ReLU}(F(\mathbf{x}) + \mathbf{x})$，负半轴会被截断；Pre-activation ResNet (v2) 与 Transformer 的 Pre-LN 残差流（$\mathbf{x} + \operatorname{Attn}(\operatorname{LN}(\mathbf{x}))$）才保留了纯恒等的主干。
3. **仅靠残差连接不足以稳定训练数百层**：分支输入不做归一化时，$F(\mathbf{x})$ 的尺度随 $\mathbf{x}$ 增长，每层大致把残差流的方差乘以一个大于 $1$ 的因子，方差随层数**指数增长**。Pre-LN 先把分支输入归一化，各分支输出方差大致恒定，残差流方差才变成随层数**线性累积**（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §4）。深层网络靠的是**残差连接 + 归一化层（BatchNorm / LayerNorm / RMSNorm）+ 合适的初始化或残差分支缩放**，例如 GPT-2 把残差分支末端线性层的初始权重按 $1/\sqrt{2L}$ 缩小，ReZero 把每个残差分支乘以初始为 $0$ 的可学习系数。

### 2. 深度学习中真正显式用到 $\mathbf{I}$ 的四大场景

| 工程场景 | 数学形式 | 为什么用单位矩阵 $\mathbf{I}$ |
| --- | --- | --- |
| **恒等初始化与增量微调** | $\mathbf{W}_{\text{init}} = \mathbf{I}$；<br>LoRA：$\mathbf{W}_0 + \mathbf{B}\mathbf{A}$（初始 $\mathbf{B}=\mathbf{0}$）；<br>Norm 增益 $\boldsymbol{\gamma}=\mathbf{1}$ | 让新层或微调旁路在第 $0$ 步不改变输入，不破坏预训练特征（如 `torch.nn.init.eye_`、RNN 恒等初始化、Dirac 卷积初始化）；Norm 的增益 $\operatorname{diag}(\boldsymbol{\gamma})$ 初始为 $\mathbf{I}_d$，先不改各通道尺度 |
| **岭回归与数值阻尼** | $(\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$；<br>牛顿法 $(\mathbf{H} + \lambda\mathbf{I})^{-1}\mathbf{g}$ | 特征共线时 $\mathbf{X}^T\mathbf{X}$ 不可逆；沿主对角线加上 $\lambda\mathbf{I}$ 把所有特征值抬高 $\lambda > 0$，保证矩阵可逆、解稳定（[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)）。$\lambda > 0$ 时得到的是向原点收缩的解，并不是最小范数解；只有 $\lambda \to 0^+$ 的极限才趋于最小范数最小二乘解 |
| **正交约束与方向消融** | $\lVert\mathbf{W}\mathbf{W}^T - \mathbf{I}\rVert_F^2$；<br>方向消融 $(\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T)\mathbf{x}$ | 惩罚权重矩阵偏离标准正交（[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §4）；或用 $\mathbf{I}$ 减去投影矩阵 $\hat{\mathbf{r}}\hat{\mathbf{r}}^T$，精确抹除某一线性概念分量（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)） |
| **损失掩码与对比学习** | 标签/对角目标为 $\mathbf{I}_N$ | CLIP 等对比学习中，$N \times N$ 图文相似度矩阵的理想配对目标恰好落在主对角线上（第 $i$ 张图配第 $i$ 段文本），交叉熵的目标分布正是 $\mathbf{I}_N$（经温度缩放的 Softmax 对齐） |

### 3. 代码实现与数值细节

```python
import numpy as np
import torch
import torch.nn as nn

# 1. NumPy 中的单位矩阵与验证 I_3 @ x == x
I3 = np.eye(3)                        # 3x3 单位矩阵 (float64)
x = np.array([3.0, -1.0, 7.0])
assert np.array_equal(I3 @ x, x)      # 列视角/矩阵乘向量
assert np.array_equal(x @ I3, x)      # 行向量右乘

# 2. 反例：每行只有一个 1 的置换矩阵 != 单位矩阵
P = np.array([[0, 1, 0],
              [0, 0, 1],
              [1, 0, 0]], dtype=float)
print("置换矩阵 P @ x:", P @ x)       # [-1., 7., 3.] != x

# 3. 反例：全 1 矩阵 np.ones != np.eye
O = np.ones((3, 3))
print("全 1 矩阵 O @ x:", O @ x)      # [9., 9., 9.]（求和而非恒等）

# 4. 非方阵左右乘不同阶数的单位矩阵
A = np.array([[1, 2, 3], [4, 5, 6]], dtype=float)  # (2, 3)
assert np.array_equal(np.eye(2) @ A, A)
assert np.array_equal(A @ np.eye(3), A)

# 5. PyTorch 恒等初始化 nn.init.eye_ 与残差块写法
linear = nn.Linear(3, 3, bias=False)
nn.init.eye_(linear.weight)           # 将 3x3 权重初始化为单位矩阵
xt = torch.tensor(x, dtype=torch.float32)
assert torch.allclose(linear(xt), xt) # 训练第 0 步为精确恒等映射

# 真实残差块：用加法 x + f(x)，而不是显式算 I @ x + f(x)
class ResidualBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        nn.init.zeros_(self.net[-1].weight)  # 末层零初始化 -> 初始 F(x)=0, y=x
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)
```

`np.eye(3, 4)` 能生成主对角线为 $1$ 的非方阵，但它**不是**单位矩阵：它把 $4$ 维输入截断成 $3$ 维，或把 $3$ 维输入补零到 $4$ 维。矩形矩阵左乘要用 $\mathbf{I}_m$、右乘要用 $\mathbf{I}_n$（Step 6）。

### 4. 常见误区 (Common Pitfalls)

* **以为“每行只有一个 $1$”就是单位矩阵**：置换矩阵也是如此，但会打乱分量顺序；$1$ 必须落在主对角线上（概念入门 §1）。
* **把 `np.ones((n, n))` 当成单位矩阵**：全 $1$ 矩阵乘 $\mathbf{x}$ 得到“分量总和重复 $n$ 次”（本题 $[9, 9, 9]^T$）；单位矩阵是 `np.eye(n)` / `torch.eye(n)`。
* **以为代码里的残差连接存储并乘了 $d \times d$ 的 $\mathbf{I}$，或以为加上残差就能训深层网络**：代码只做 `x + F(x)`，形状改变时换成投影捷径；深层训练还需要归一化与初始化（AI 拓展 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{I}_3$ 乘以 $\mathbf{x} = [3, -1, 7]^T$，三行依次与 $\mathbf{x}$ 做点积得 $3$、$-1$、$7$，即 $\mathbf{I}_3\mathbf{x} = \mathbf{x}$：$\mathbf{I}_n$ 主对角线为 $1$、其余为 $0$（$I_{ij} = \delta_{ij}$），每一行只原位挑出对应的分量，所以它是矩阵乘法的单位元，对任何相容的向量或矩阵都不做改变。**
>
> 在深度学习中，$\mathbf{I}$ 主要是分析工具：残差连接写成 $F(\mathbf{x}) + \mathbf{I}\mathbf{x}$ 后，雅可比矩阵 $\mathbf{J}_F + \mathbf{I}$ 显示出梯度的直通路径，但代码里只做零参数的 `x + F(x)`，形状改变时换成投影捷径 $\mathbf{W}_s\mathbf{x}$，深层训练还离不开归一化与初始化。显式的 $\mathbf{I}$ 出现在恒等初始化、岭回归阻尼 $\lambda\mathbf{I}$ 与正交正则化等场景。
