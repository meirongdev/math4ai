# 单位矩阵：不改变向量的恒等变换 (Identity Matrix — No Transformation)

在前面几篇中，我们见到的矩阵乘法都在“改变”输入：把多个神经元对整批样本的打分排成矩阵（[Problem 31](./31-multiply-2x2-matrices.md)–[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）、把 $3$ 维向量压缩成 $2$ 维表示（[Problem 34](./34-layer-wise-matrix-transform-of-input.md)），或是用转置把行与列对调（[Problem 35](./35-transpose-a-weight-matrix.md)）。

标量运算里有“零变元”：加法中的 $0$（$x + 0 = x$）和乘法中的 $1$（$1 \times x = x$）。矩阵乘法里的“$1$”是什么？是否存在一个矩阵，无论乘上哪一个向量（或形状相容的矩阵），结果都与原来分毫不差？

这就是**单位矩阵 (Identity Matrix)** $\mathbf{I}$。我们在 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 验证标准正交基的格拉姆矩阵时已经见过它的身影，在 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) 的残差连接中也用过它的雅可比矩阵。本篇从矩阵乘法的定义出发，系统拆解 $\mathbf{I}$ 为什么能“什么都不做”，以及这个“什么都不做”的矩阵为什么是深度神经网络中最关键的构件之一。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么偏偏是“主对角线为 $1$，其余为 $0$”？

要让矩阵 $\mathbf{M}$ 对**任意**输入向量 $\mathbf{x} \in \mathbb{R}^n$ 都满足 $\mathbf{M}\mathbf{x} = \mathbf{x}$，至少需要两条硬性约束：

1. **它必须是 $n \times n$ 方阵**：输入是 $n \times 1$，输出也要是 $n \times 1$，由形状规则 $(m \times n)(n \times 1) = (m \times 1)$（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）得 $m = n$。
2. **第 $i$ 行只在第 $i$ 列（主对角线）放 $1$，其余全为 $0$**：即用**克罗内克 δ (Kronecker Delta)** $\delta_{ij}$ 定义：
   $$I_{ij} = \delta_{ij} = \begin{cases} 1, & i = j \\ 0, & i \ne j \end{cases}$$

注意，“每行只有一个 $1$、其余都是 $0$”并不足以让向量不变——下面两个矩阵每行也都只有一个 $1$，却都会改变 $\mathbf{x} = [3, -1, 7]^T$：

$$\underbrace{\begin{bmatrix} 0 & 1 & 0 \\ 0 & 0 & 1 \\ 1 & 0 & 0 \end{bmatrix}}_{\text{置换矩阵 }\mathbf{P}}\begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix} = \begin{bmatrix} -1 \\ 7 \\ 3 \end{bmatrix}, \qquad \underbrace{\begin{bmatrix} 1 & 0 & 0 \\ 1 & 0 & 0 \\ 1 & 0 & 0 \end{bmatrix}}_{\text{全部抄第 }1\text{ 维}}\begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix} = \begin{bmatrix} 3 \\ 3 \\ 3 \end{bmatrix}$$

只有当每一行的 $1$ 精确落在**主对角线 (Main Diagonal)** 上（第 $i$ 行的 $1$ 恰好在第 $i$ 列），第 $i$ 个输出才会只挑中第 $i$ 个输入并原位写回。从矩阵乘向量的双重视角看（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1），这意味着：

* **行视角（精确对位的直通选择器）**：$\mathbf{I}_n$ 的第 $i$ 行就是标准基向量的转置 $\hat{\mathbf{e}}_i^T$，第 $i$ 个“神经元”只给自己的第 $i$ 个输入分量打权重 $1$、给其余所有分量打权重 $0$，所以 $(\mathbf{I}_n\mathbf{x})_i = \hat{\mathbf{e}}_i \cdot \mathbf{x} = x_i$。
* **列视角（按标准基原样重建）**：$\mathbf{I}_n$ 的第 $j$ 列恰好是第 $j$ 个标准基向量 $\hat{\mathbf{e}}_j$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)），因此矩阵乘向量把 $\mathbf{x}$ 用原坐标系重新展开一遍：
  $$\mathbf{I}_3\mathbf{x} = x_1\hat{\mathbf{e}}_1 + x_2\hat{\mathbf{e}}_2 + x_3\hat{\mathbf{e}}_3 = 3\begin{bmatrix} 1 \\ 0 \\ 0 \end{bmatrix} + (-1)\begin{bmatrix} 0 \\ 1 \\ 0 \end{bmatrix} + 7\begin{bmatrix} 0 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 3 \\ -1 \\ 7 \end{bmatrix}$$

### 2. 单位矩阵的三条核心代数性质

把“乘向量不变”推广到矩阵乘法与几何性质，$\mathbf{I}_n$ 具有三个非常干净的结论：

1. **左乘与右乘都不变（注意矩形矩阵两侧的尺寸不同）**：
   对任意矩阵 $\mathbf{A} \in \mathbb{R}^{m \times n}$，只要形状相容，左右两端乘单位矩阵都原封不动：
   $$\mathbf{I}_m \mathbf{A} = \mathbf{A}, \qquad \mathbf{A} \mathbf{I}_n = \mathbf{A}$$
   当 $\mathbf{A}$ 是 $n \times n$ 方阵时，**单位矩阵是唯一与所有同阶方阵都可交换的“通用中性元”**：$\mathbf{I}_n \mathbf{A} = \mathbf{A} \mathbf{I}_n = \mathbf{A}$（[Problem 31](./31-multiply-2x2-matrices.md) Step 9）。
2. **自对称、自互逆、体积缩放为 $1$**：
   把 $\mathbf{I}_n$ 行列互换仍是自己（$\mathbf{I}_n^T = \mathbf{I}_n$，是最基本的对称矩阵）；做一次“不变”再做一次还是“不变”（$\mathbf{I}_n^2 = \mathbf{I}_n$），且它是自己的逆矩阵（$\mathbf{I}_n^{-1} = \mathbf{I}_n$）；行列式 $\det(\mathbf{I}_n) = 1$（既不放大也不翻转空间体积），迹 $\operatorname{tr}(\mathbf{I}_n) = n$。
3. **缩放与对角矩阵的基准**：
   把 $\mathbf{I}_n$ 整体乘以标量 $c$，得到**标量矩阵** $c\mathbf{I}_n$，作用是将所有分量统一缩放 $c$ 倍（$c\mathbf{I}_n\mathbf{x} = c\mathbf{x}$）；若主对角线上换成各自不同的数 $d_1, \dots, d_n$，则变成按轴独立缩放的**对角矩阵** $\operatorname{diag}(d_1, \dots, d_n)$（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) 概念入门 §2）。

### 3. 工程里的“恒等映射”：概念上的 $\mathbf{I}\mathbf{x}$ vs. 代码里的 `+ x`

在深度学习论文与推导中，**恒等映射 (Identity Mapping)** $\mathbf{x} \mapsto \mathbf{x}$ 经常被写成线性算子 $\mathbf{I}\mathbf{x}$——尤其在分析残差连接 $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$ 的导数时，写清 $\mathbf{x} = \mathbf{I}\mathbf{x}$ 能立刻看出输出对输入的雅可比矩阵为 $\mathbf{J}_F + \mathbf{I}$。

但阅读和编写工程代码时，务必分清**数学等价**与**物理实现**：

* **残差连接并不会真的构造矩阵 $\mathbf{I}$**：对特征维 $d = 4096$ 的大模型隐藏向量，存储和乘以一个显式 $4096 \times 4096$ 的 $\mathbf{I}$ 需要 $1600$ 多万个元素和 $O(d^2)$ 次乘加；真实框架里只做零参数、$O(d)$ 的逐元素加法 `y = f(x) + x`。
* **真正需要显式生成或逼近 $\mathbf{I}$ 的地方**：权重初始化（如 `torch.nn.init.eye_` 让线性层初始即恒等）、Ridge 正则化阻尼项 $\lambda\mathbf{I}$、正交惩罚项 $\lVert\mathbf{W}\mathbf{W}^T - \mathbf{I}\rVert_F^2$，以及反向消除方向的投影算子 $\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T$。详见 AI 拓展 §1–§2。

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

* **从行视角看**：$\mathbf{I}_n$ 的第 $i$ 行不仅“只有一个 $1$”，而且这个 $1$ 严格位于**第 $i$ 列（主对角线上）**，其余列全为 $0$。它把其他所有位置的分量全部清零，只原封不动地把 $x_i$ 挑出来放到输出的第 $i$ 位。
* **从列视角看**：$\mathbf{I}_n$ 的各列就是原空间的标准基向量 $\hat{\mathbf{e}}_1, \dots, \hat{\mathbf{e}}_n$，所以 $\mathbf{I}_n\mathbf{x} = \sum_{j=1}^n x_j \hat{\mathbf{e}}_j = \mathbf{x}$——没有旋转、没有拉伸、没有剪切，也没有降维，坐标系和数值都毫无变化。

**Step 6（补充）: 行向量右乘与非方阵的左右单位矩阵**

在 PyTorch 等按行存样本的框架中（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2），单个样本写成行向量 $\mathbf{x}^T = [3, -1, 7]$，此时单位矩阵从右侧相乘同样保持不变：

$$\mathbf{x}^T \mathbf{I}_3 = \begin{bmatrix} 3 & -1 & 7 \end{bmatrix}\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 3 & -1 & 7 \end{bmatrix} = \mathbf{x}^T \;\checkmark$$

而如果把整层权重写成矩形矩阵 $\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$（[Problem 35](./35-transpose-a-weight-matrix.md)），左乘与右乘必须使用**不同阶数**的单位矩阵才能形状相容：

$$\mathbf{I}_2 \mathbf{A} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} = \mathbf{A}, \qquad \mathbf{A} \mathbf{I}_3 = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}\begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \\ 0 & 0 & 1 \end{bmatrix} = \mathbf{A}$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 残差连接 $\mathbf{y} = F(\mathbf{x}) + \mathbf{x}$：单位矩阵视角与四大工程边界

在数学上，残差网络（ResNet）和 Transformer 中最核心的**残差连接 / 跳跃连接 (Residual / Skip Connection)** 可以写成：

$$\mathbf{y} = F(\mathbf{x}) + \mathbf{x} = F(\mathbf{x}) + \mathbf{I}\mathbf{x}$$

把 $\mathbf{x}$ 看作隐含着一个固定的单位矩阵 $\mathbf{I}$，就能一下子看穿残差连接为什么管用（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1，[反向传播入门](../ai-primers/backpropagation.md) §4.3）：

* **前向的“默认安全基线”**：当某一层暂时学不到有用变换（即残差分支输出 $F(\mathbf{x}) \approx \mathbf{0}$）时，整层退化为 $\mathbf{y} \approx \mathbf{I}\mathbf{x} = \mathbf{x}$。比起让一层自由参数 $\mathbf{W}\mathbf{x}$ 在几十层之后恰好凑出恒等映射，直接把恒等路径显式建在网络拓扑里要容易得多（这正是 ResNet 解决深度网络“退化问题”的直觉）。
* **反向的“梯度高速公路”**：对 $\mathbf{y} = F(\mathbf{x}) + \mathbf{I}\mathbf{x}$ 求雅可比矩阵，得到 $\frac{\partial\mathbf{y}}{\partial\mathbf{x}} = \mathbf{J}_F + \mathbf{I}$。无论主干分支 $\mathbf{J}_F$ 多小，那个常数的 $\mathbf{I}$ 就像一条不经变换的直通线，把上游梯度 $\frac{\partial\mathcal{L}}{\partial\mathbf{y}}$ 原封不动地传回浅层。

```text
Same shape (identity skip):
  x (d) --+----------------------------+--> (+) --> y = F(x) + x   (Jacobian: J_F + I)
          |                            ^
          +--> [ block F ] --> F(x) ---+

Shape mismatch (projection shortcut):
  x (d_in) --+--> [ W_s (d_out x d_in) ] --+--> (+) --> y = F(x) + W_s x
             |                             ^
             +--> [   block F (d_out)   ] -+
```

不过在真实架构中，不能把“跳跃连接 = 乘以单位矩阵 $\mathbf{I}$”直接画上绝对等号，必须看清四个工程边界：

1. **代码里是 `+ x`，绝不做 `I @ x`**：写代码时跳连支路是零参数的张量直接相加（$O(d)$ 计算量、零额外权重存储），而不是真的开辟一个 $d \times d$ 单位矩阵做矩阵乘法（否则会把计算复杂度推高到 $O(d^2)$）。
2. **只有输入输出同形时才是 $\mathbf{I}$**：当某个 stage 需要改变通道数（如 $64 \to 128$）或空间下采样（stride $= 2$）时，$F(\mathbf{x})$ 与 $\mathbf{x}$ 形状不再相同，**不可能**用方阵 $\mathbf{I}$ 对齐。此时 ResNet 会用**投影捷径 (Projection Shortcut)** $\mathbf{W}_s \mathbf{x}$（通常是步幅为 $2$ 的 $1 \times 1$ 卷积，或零填充对齐），把跳连变成 $\mathbf{y} = F(\mathbf{x}) + \mathbf{W}_s\mathbf{x}$。
3. **ResNet v1 vs. v2 / Transformer**：原始 ResNet v1 在相加之后还有一次 ReLU，即 $\mathbf{y} = \operatorname{ReLU}(F(\mathbf{x}) + \mathbf{x})$，对负半轴会有截断；后来的 Pre-activation ResNet (v2) 与现代 Transformer 的 Pre-LN 残差流（$\mathbf{x} + \operatorname{Attn}(\operatorname{LN}(\mathbf{x}))$）才保持了真正无阻塞的纯恒等主干。
4. **仅靠残差连接不足以稳训数百层**：如果只堆叠 `y = F(x) + x` 而不加归一化或缩放，残差流的方差会随层数线性累积（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §4），深层网络依然会梯度爆炸或失稳。实际上百层网络能稳定训练，是**残差连接 + 归一化层（BatchNorm / LayerNorm / RMSNorm）+ 合适的初始化或残差分支缩放**（如 GPT-2 对残差末端线性层按 $1/\sqrt{2L}$ 缩放、Zero-Gamma / ReZero 将残差分支初始缩放到近零）共同协作的结果。

### 2. 深度学习中真正显式用到 $\mathbf{I}$ 的四大场景

除了在残差连接中充当概念框架，单位矩阵 $\mathbf{I}$ 本身也直接出现在许多核心工程设计里：

| 工程场景 | 数学形式 | 为什么用单位矩阵 $\mathbf{I}$ |
| --- | --- | --- |
| **恒等初始化与增量微调** | $\mathbf{W}_{\text{init}} = \mathbf{I}$；<br>LoRA：$\mathbf{W}_0 + \mathbf{B}\mathbf{A}$（初始 $\mathbf{B}=\mathbf{0}$）；<br>Norm 增益 $\boldsymbol{\gamma}=\mathbf{1}$ | 让新层或新增微调旁路在训练第 $0$ 步表现得像“无害直通车”，不破坏预训练特征或长序列记忆（如 `torch.nn.init.eye_`、RNN 恒等初始化、Dirac 卷积初始化） |
| **脊回归与数值阻尼** | $(\mathbf{X}^T\mathbf{X} + \lambda\mathbf{I})^{-1}\mathbf{X}^T\mathbf{y}$；<br>牛顿法 $(\mathbf{H} + \lambda\mathbf{I})^{-1}\mathbf{g}$ | 特征共线时 $\mathbf{X}^T\mathbf{X}$ 不可逆；沿主对角线加上 $\lambda\mathbf{I}$ 把所有特征值抬高 $\lambda > 0$，保证矩阵可逆并给出稳定的最小范数方向（[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)） |
| **正交约束与方向消融** | $\lVert\mathbf{W}\mathbf{W}^T - \mathbf{I}\rVert_F^2$；<br>方向消融 $(\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T)\mathbf{x}$ | 惩罚权重矩阵偏离标准正交（[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §4）；或用 $\mathbf{I}$ 减去投影矩阵 $\hat{\mathbf{r}}\hat{\mathbf{r}}^T$，精确抹除某一线性概念分量（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)） |
| **损失掩码与对比学习** | 标签/对角目标为 $\mathbf{I}_N$ | CLIP 等对比学习中，$N \times N$ 图文相似度矩阵的理想配对目标恰好落在主对角线上（第 $i$ 张图配第 $i$ 段文本），交叉熵的目标分布正是 $\mathbf{I}_N$（经温度缩放的 Softmax 对齐） |

补充对比一个有趣的现象：LayerNorm 和 RMSNorm 在执行标准化后，都会乘一个可学习的逐通道缩放参数 $\boldsymbol{\gamma}$，等同于乘以对角矩阵 $\operatorname{diag}(\boldsymbol{\gamma})$（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）；而在训练开始时，$\boldsymbol{\gamma}$ 默认全初始化为 $1$——此时 $\operatorname{diag}(\mathbf{1}) = \mathbf{I}_d$，即默认“先不改变各通道尺度，再按需微调”。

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

注意一个常见编码小细节：`np.eye(3, 4)` 虽然能传两个参数生成非方阵（主对角线为 $1$，右边补了一列 $0$），但它**不是**单位矩阵——它把 $4$ 维输入截断丢弃第 $4$ 维，或把 $3$ 维输入零填充升到 $4$ 维，无法保持任意矩阵不变。

### 4. 常见误区 (Common Pitfalls)

* **以为“每行只有一个 $1$、其余为 $0$”就一定是单位矩阵**：置换矩阵 $\mathbf{P}$ 每行每列也只有一个 $1$，但它会打乱分量顺序；只有当 $1$ 严格落在**主对角线**（$I_{ij} = \delta_{ij}$）时才原位不变。
* **把 `np.ones((n, n))` 当成单位矩阵**：全 $1$ 矩阵每个元素都是 $1$，乘以 $\mathbf{x}$ 会算出“所有分量的总和重复 $n$ 次”（本题得 $[9, 9, 9]^T$），单位矩阵是 `np.eye(n)` / `torch.eye(n)`。
* **忽视矩形矩阵左右乘的单位矩阵阶数不同**：对 $m \times n$ 矩阵 $\mathbf{A}$，左乘必须用 $\mathbf{I}_m$、右乘必须用 $\mathbf{I}_n$；若对非方阵生成 `np.eye(m, n)`，它是截断或补零矩阵，不再是恒等变换。
* **以为残差连接在代码里真的存储并乘以了一个 $d \times d$ 单位矩阵**：代码里是零参数的直接张量相加 `y = x + F(x)`，只在数学求导与理论分析中把它写作 $\mathbf{I}\mathbf{x}$；当维度改变时，跳连必须换成投影矩阵 $\mathbf{W}_s\mathbf{x}$。
* **以为只要加上残差连接 `y = f(x) + x` 就一定能训深层网络**：若缺少 BatchNorm/LayerNorm 与恰当的权重初始化或分支缩放，数百层残差网络仍可能因方差累积和梯度爆炸而发散。

### 5. 术语加油站 (Terminology Glossary)

* **单位矩阵 (Identity Matrix)**：$\mathbf{I}_n$，主对角线为 $1$、其余元素为 $0$ 的 $n \times n$ 方阵，对任意相容向量或矩阵满足 $\mathbf{I}_n\mathbf{x} = \mathbf{x}$、$\mathbf{I}_m\mathbf{A} = \mathbf{A} = \mathbf{A}\mathbf{I}_n$。
* **主对角线 (Main Diagonal)**：矩阵中行号等于列号（$i = j$）的元素位置 $A_{11}, A_{22}, \dots, A_{nn}$。
* **克罗内克 δ (Kronecker Delta)**：记号 $\delta_{ij}$，当 $i = j$ 时为 $1$、$i \ne j$ 时为 $0$，用来紧凑写出 $(\mathbf{I}_n)_{ij} = \delta_{ij}$。
* **恒等映射 (Identity Mapping)**：输出严格等于输入的变换 $x \mapsto x$，残差连接中同形跳连支路所执行的映射。
* **置换矩阵 (Permutation Matrix)**：每行和每列都恰有一个 $1$、其余为 $0$ 的方阵，作用是重排向量分量的顺序而非保持原位不变；单位矩阵是“不移动任何位置”的特殊置换矩阵。
* **投影捷径 (Projection Shortcut)**：残差块在输入与输出维度或步幅不匹配时，将跳连支路上的恒等映射替换为线性投影 $\mathbf{W}_s\mathbf{x}$（如 $1\times 1$ 卷积）以对齐形状的设计。

---

> **核心要点 (Key Takeaway)**:  
> **将 $3 \times 3$ 单位矩阵 $\mathbf{I}_3$ 乘以 $\mathbf{x} = [3, -1, 7]^T$，结果为 $\mathbf{I}_3\mathbf{x} = [3, -1, 7]^T = \mathbf{x}$：$\mathbf{I}_n$ 的主对角线全为 $1$、其余全为 $0$（$I_{ij} = \delta_{ij}$），因此行视角中每一行精确选通对应的第 $i$ 个分量、列视角中各列恰是标准基向量，从而完整保留任何输入向量或相容矩阵。**
>
> 在深度学习中，单位矩阵是残差连接 $\mathbf{y} = F(\mathbf{x}) + \mathbf{x} = F(\mathbf{x}) + \mathbf{I}\mathbf{x}$ 的数学原型——其雅可比矩阵 $\mathbf{J}_F + \mathbf{I}$ 提供了直通深层的梯度通道。工程上，同形跳连实现为零参数的 `x + F(x)`（维度变化时须改用投影捷径 $\mathbf{W}_s\mathbf{x}$，且深层训练还需搭配归一化与初始化或分支缩放）；而显式的 $\mathbf{I}$ 则直接用于 `eye_` 恒等初始化、脊回归阻尼 $\lambda\mathbf{I}$、正交正则化与方向消融等场景。
