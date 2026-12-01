# 从外积重构矩阵：秩 1 结构、低秩分解与注意力中的外积之和 (Reconstruct Matrix from Outer Product: Rank-1 Structure, Low-Rank Decomposition, and Attention Outer Sums)

[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 首次把内积 $\mathbf{a}^T\mathbf{b}$ 与外积 $\mathbf{a}\mathbf{b}^T$ 放到一起对比，[Problem 31](./31-multiply-2x2-matrices.md) Step 7 展示了如何把任意矩阵乘积拆成几个外积之和，[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md) 从形状规则看出了 $(m \times 1)(1 \times p)$ 为什么合法。本篇把视角切到**逆向重构与最简结构**：用 $\mathbf{a} = [2, 3, 1]^T$ 与 $\mathbf{b}^T = [4, -1, 5]$ 的外积构造 $3 \times 3$ 矩阵 $\mathbf{M} = \mathbf{a}\mathbf{b}^T$，并验证它的核心性质：**所有行（与所有列）互成比例，矩阵的秩为 $1$**。

任何秩为 $r$ 的矩阵都可以写成 $r$ 个秩 $1$ 外积之和。这支撑着 **SVD 低秩压缩与 LoRA 低秩微调**，也是理解梯度矩阵 $\boldsymbol{\delta}\mathbf{x}^T$（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)）和注意力输出 $\mathbf{P}\mathbf{V}$ 的视角；其中单个查询的注意力输出只是 Value 向量的加权平均，整段输出矩阵 $\mathbf{P}\mathbf{V}$ 才是外积之和（AI 拓展 §2）。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 外积的定义与记号：$\mathbf{a}\mathbf{b}^T$ vs. $\mathbf{a}\otimes\mathbf{b}$

列向量 $\mathbf{a} \in \mathbb{R}^{m \times 1}$、$\mathbf{b} \in \mathbb{R}^{p \times 1}$ 的**外积 (Outer Product)** 是内侧维度为 $1$ 的矩阵乘法（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md) 概念入门 §2）：

$$\mathbf{M} = \mathbf{a}\mathbf{b}^T = \begin{bmatrix} a_1 \\ a_2 \\ \vdots \\ a_m \end{bmatrix}\begin{bmatrix} b_1 & b_2 & \cdots & b_p \end{bmatrix} = \begin{bmatrix} a_1 b_1 & a_1 b_2 & \cdots & a_1 b_p \\ a_2 b_1 & a_2 b_2 & \cdots & a_2 b_p \\ \vdots & \vdots & \ddots & \vdots \\ a_m b_1 & a_m b_2 & \cdots & a_m b_p \end{bmatrix} \in \mathbb{R}^{m \times p}$$

每个元素 $M_{ij} = a_i b_j$。记号上有两点细节：
* **规范记号**：矩阵形式写为 $\mathbf{a}\mathbf{b}^T$，张量记号写为 $\mathbf{a} \otimes \mathbf{b}$（不再给 $\mathbf{b}$ 加转置；$\mathbf{a} \otimes \mathbf{b}^T$ 把两种记号混在了一起）。
* **反序是内积，等于方阵外积的迹**：$\mathbf{b}^T\mathbf{a}$ 是 $(1 \times 3)(3 \times 1) = (1 \times 1)$ 的标量点积；$m = p$ 时外积矩阵的**迹** (Trace) 恰好等于它：$\operatorname{tr}(\mathbf{a}\mathbf{b}^T) = \sum_i a_i b_i = \mathbf{b}^T\mathbf{a}$。

### 2. 为什么非零向量的外积一定是“秩 1 矩阵”？

* **行视角**：第 $i$ 行等于 $a_i \mathbf{b}^T$，全部非零行都落在 $\mathbf{b}^T$ 张成的同一条直线上，**行秩等于 $1$**。
* **列视角**：第 $j$ 列等于 $b_j \mathbf{a}$，全部非零列都落在 $\mathbf{a}$ 张成的同一条直线上，**列秩等于 $1$**。

两条边界：
1. **零向量退化**：$\mathbf{a} = \mathbf{0}$ 或 $\mathbf{b} = \mathbf{0}$ 时外积是全零矩阵，秩为 **$0$** 而非 $1$。
2. **分解只在相差一个非零常数的意义下唯一**：对任何 $\alpha \ne 0$，$(\alpha\mathbf{a})\left(\tfrac{1}{\alpha}\mathbf{b}^T\right) = \mathbf{a}\mathbf{b}^T$（Step 7 给出实例）。

### 3. 极简存储与 $2$ 维零空间：外积如何实现压缩？

用 $m + n$ 个数（实际自由度 $m + n - 1$）就能存一张 $m \times n$ 的表：$1000 \times 1000$ 矩阵只需 $2{,}000$ 个数而不是 $1{,}000{,}000$ 个，压缩 $500\times$。代价是（以本题 $3 \times 3$ 为例）整个 $\mathbb{R}^3$ 被压进 $\mathbf{a}$ 所在的直线：$\mathbf{M}\mathbf{x} = \mathbf{a}(\mathbf{b}^T\mathbf{x})$，正交于 $\mathbf{b}$ 的平面（$2$ 维零空间）全部映射成 $\mathbf{0}$。

---

## 数学符号说明 (Notation)

- **列向量与行向量**: $\mathbf{a} = [2, 3, 1]^T \in \mathbb{R}^{3 \times 1}$，$\mathbf{b}^T = [4, -1, 5] \in \mathbb{R}^{1 \times 3}$
- **外积矩阵 (Outer Product Matrix)**: $\mathbf{M} = \mathbf{a}\mathbf{b}^T \in \mathbb{R}^{3 \times 3}$，元素 $M_{ij} = a_i b_j$（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2）
- **矩阵的秩与迹**: $\operatorname{rank}(\mathbf{M}) = 1$；$\operatorname{tr}(\mathbf{M}) = \sum_i M_{ii} = \mathbf{a}\cdot\mathbf{b}$（[Problem 31](./31-multiply-2x2-matrices.md) Step 9）
- **奇异值分解 (SVD)**: $\mathbf{W} = \sum_{k=1}^{r} \sigma_k \mathbf{u}_k \mathbf{v}_k^T$，按奇异值 $\sigma_k$ 加权的正交外积之和（AI 拓展 §1）

---

## 实践练习 (Problem 45)

### 从外积重构矩阵 (Reconstruct Matrix from Outer Product)

**难度等级**: Expert (高阶)  
**核心概念**: 通过外积由两个向量构造秩 1 矩阵 (Building a rank-1 matrix from two vectors via the outer product)

#### 问题描述 (Problem Statement)

给定列向量 $\mathbf{a} = [2, 3, 1]^T$ 与行向量 $\mathbf{b}^T = [4, -1, 5]$，计算它们的外积矩阵 $\mathbf{M} = \mathbf{a}\mathbf{b}^T$，并通过检验各行是否互成比例来验证 $\mathbf{M}$ 是一个秩 $1$ 矩阵。

#### 给定数值 (Given Values)

$$\mathbf{a} = \begin{bmatrix} 2 \\ 3 \\ 1 \end{bmatrix} \in \mathbb{R}^{3 \times 1}, \qquad \mathbf{b}^T = \begin{bmatrix} 4 & -1 & 5 \end{bmatrix} \in \mathbb{R}^{1 \times 3}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “计算外积 $\mathbf{M} = \mathbf{a}\mathbf{b}^T$” | 做 $(3\times 1)(1\times 3)$ 矩阵乘法，令 $M_{ij} = a_i b_j$ | 逐行把 $\mathbf{b}^T$ 乘以 $a_1, a_2, a_3$ 填入矩阵（Step 1–5） |
| “检验各行成比例以确认秩 $1$” | 证明所有行落在同一条 $1$ 维直线上 | 计算第 $2$、$3$ 行与第 $1$ 行的比例系数（Step 6），再用列比例与迹交叉验证（Step 7） |

#### 外积生成示意图 (Outer Product Construction Diagram)

```text
                     b^T (1 x 3)
                   [  4   -1   5 ]
                      |    |   |
       a (3 x 1)      v    v   v        M = a b^T (3 x 3)
       [ 2 ]  -->  [  8   -2  10 ]   <- Row 1 = 2 * b^T
       [ 3 ]  -->  [ 12   -3  15 ]   <- Row 2 = 3 * b^T  (= 1.5 * Row 1)
       [ 1 ]  -->  [  4   -1   5 ]   <- Row 3 = 1 * b^T  (= 0.5 * Row 1)
                      ^    ^   ^
                      |    |   |
                     4a   -a  5a
```

横向看，每一行是 $\mathbf{b}^T$ 乘上 $a_i$；纵向看，每一列是 $\mathbf{a}$ 乘上 $b_j$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出逐元素生成规则**

由外积定义：

$$M_{ij} = a_i \, b_j \qquad (i, j \in \{1, 2, 3\})$$

形状上为 $(3 \times \mathbf{1})(\mathbf{1} \times 3) = (3 \times 3)$。

**Step 2: 计算第 $1$ 行（$a_1 = 2$ 缩放 $\mathbf{b}^T$）**

$$\mathbf{M}_{1,:} = 2 \cdot [4,\ -1,\ 5] = [2 \times 4,\; 2 \times (-1),\; 2 \times 5] = [8,\ -2,\ 10]$$

**Step 3: 计算第 $2$ 行（$a_2 = 3$ 缩放 $\mathbf{b}^T$）**

$$\mathbf{M}_{2,:} = 3 \cdot [4,\ -1,\ 5] = [3 \times 4,\; 3 \times (-1),\; 3 \times 5] = [12,\ -3,\ 15]$$

**Step 4: 计算第 $3$ 行（$a_3 = 1$ 缩放 $\mathbf{b}^T$）**

$$\mathbf{M}_{3,:} = 1 \cdot [4,\ -1,\ 5] = [1 \times 4,\; 1 \times (-1),\; 1 \times 5] = [4,\ -1,\ 5]$$

**Step 5: 汇总外积矩阵 $\mathbf{M}$**

$$\mathbf{M} = \mathbf{a}\mathbf{b}^T = \begin{bmatrix} 8 & -2 & 10 \\ 12 & -3 & 15 \\ 4 & -1 & 5 \end{bmatrix} \in \mathbb{R}^{3 \times 3}$$

列表形式为 `[[8, -2, 10], [12, -3, 15], [4, -1, 5]]`。

**Step 6: 验证各行互成比例，确认 $\operatorname{rank}(\mathbf{M}) = 1$**

比较第 $2$ 行、第 $3$ 行与第 $1$ 行的倍数关系：

$$\frac{a_2}{a_1} = \frac{3}{2} = 1.5 \quad\Longrightarrow\quad 1.5 \cdot [8, -2, 10] = [12, -3, 15] = \mathbf{M}_{2,:} \;\checkmark$$

$$\frac{a_3}{a_1} = \frac{1}{2} = 0.5 \quad\Longrightarrow\quad 0.5 \cdot [8, -2, 10] = [4, -1, 5] = \mathbf{M}_{3,:} \;\checkmark$$

三行都落在 $[4, -1, 5]$ 这条直线上，没有第 $2$ 个线性无关的方向，且矩阵非零，因此 $\operatorname{rank}(\mathbf{M}) = 1$。

**Step 7（补充）: 列比例、迹与逆向重构唯一性检查**

* **列比例检查**：第 $1$ 列 $[8, 12, 4]^T = 4\mathbf{a}$，第 $2$ 列 $[-2, -3, -1]^T = -\mathbf{a}$，第 $3$ 列 $[10, 15, 5]^T = 5\mathbf{a}$，三列均与 $\mathbf{a}$ 共线 $\checkmark$。
* **迹与内积恒等式**：$\operatorname{tr}(\mathbf{M}) = 8 + (-3) + 5 = 10$；而两向量的内积 $\mathbf{b}^T\mathbf{a} = 2\times 4 + 3\times(-1) + 1\times 5 = 8 - 3 + 5 = 10$，两者相等 $\checkmark$。
* **逆向重构只能唯一到缩放系数**：从 $\mathbf{M}$ 能读出 $\mathbf{a}$ 与 $\mathbf{b}$ 的方向（任取一非零列、一非零行），但 $\mathbf{a}' = [4, 6, 2]^T$ 与 $\mathbf{b}'^T = [2, -0.5, 2.5]$ 乘出的仍是同一张 $\mathbf{M}$。要固定分解，可写成 $\mathbf{M} = s\,\hat{\mathbf{u}}\hat{\mathbf{v}}^T$ 并要求 $\lVert\hat{\mathbf{u}}\rVert = \lVert\hat{\mathbf{v}}\rVert = 1$、$s > 0$，这正是秩 $1$ 矩阵的 SVD：$\hat{\mathbf{u}} = \mathbf{a}/\lVert\mathbf{a}\rVert$、$\hat{\mathbf{v}} = \mathbf{b}/\lVert\mathbf{b}\rVert$、$s = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert = \sqrt{14}\cdot\sqrt{42} \approx 24.2487$；$(-\hat{\mathbf{u}}, -\hat{\mathbf{v}})$ 仍给出同一个 $\mathbf{M}$，符号需另行约定。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 外积是构成任意矩阵的基本单元：从 SVD 到 LoRA 低秩压缩

正如 [Problem 31](./31-multiply-2x2-matrices.md) Step 7 所示，任何矩阵乘积 $\mathbf{B}\mathbf{A}$（内侧维度为 $r$）都可以拆成 **$r$ 个秩 $1$ 外积之和**：

$$\mathbf{B}\mathbf{A} = \sum_{k=1}^{r} \mathbf{B}_{:,k}\,\mathbf{A}_{k,:}$$

因此 $\operatorname{rank}(\mathbf{B}\mathbf{A}) \le r$，内侧维度就是秩的上限（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3）。这撑起了两类低秩技术，也解释了批量梯度的结构：

1. **奇异值分解 (SVD) 与最佳低秩近似**：任意矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 都能写成按奇异值 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ **加权的外积之和**：
   $$\mathbf{W} = \sum_{k=1}^{\min(m, n)} \sigma_k \, \mathbf{u}_k \mathbf{v}_k^T$$
   其中 $\mathbf{u}_k$、$\mathbf{v}_k$ 都是单位向量，各组内两两正交。保留最大的前 $r$ 项得到 $\mathbf{W}_r$，它是所有秩不超过 $r$ 的矩阵中 Frobenius 误差最小的（Eckart–Young–Mirsky 定理），误差是丢掉的奇异值的平方和开方：$\lVert\mathbf{W} - \mathbf{W}_r\rVert_F = \sqrt{\sigma_{r+1}^2 + \sigma_{r+2}^2 + \cdots}$（Frobenius 范数及几何解释见 [Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §4）。

   例如把本题矩阵最后一行略加扰动，得到 $\mathbf{W} = \begin{bmatrix} 8 & -2 & 10 \\ 12 & -3 & 15 \\ 4.2 & -0.8 & 5.1 \end{bmatrix}$。第 $2$ 行仍是第 $1$ 行的 $1.5$ 倍，所以它是秩 $2$ 矩阵，奇异值为 $[24.2947,\ 0.2379,\ 0.0000]$（$\sigma_3$ 只是约 $10^{-15}$ 的舍入噪声）。仅用第 $1$ 个外积 $\sigma_1 \mathbf{u}_1\mathbf{v}_1^T$ 重构，误差就是 $\sigma_2 \approx 0.2379$，存储从 $9$ 个数降到 $3 + 3 = 6$ 个（把 $\sigma_1$ 并进其中一个向量）。$4096 \times 4096$ 矩阵取秩 $r = 64$，参数从约 $1678$ 万降至 $2 \times 64 \times 4096 = 524{,}288$（压缩 $32\times$）。截断 SVD 压缩的是已训练好的矩阵，丢掉的方向是否真的不重要，要用下游任务验证。
2. **LoRA（Low-Rank Adaptation，低秩微调）**：冻结原权重 $\mathbf{W}_0 \in \mathbb{R}^{d_{\text{out}} \times d_{\text{in}}}$，只学习一个低秩增量，即 $r$ 个可训练的秩 $1$ 外积之和：
   $$\mathbf{W} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}, \qquad \mathbf{B}\mathbf{A} = \sum_{k=1}^{r} \mathbf{B}_{:,k}\mathbf{A}_{k,:}, \qquad \mathbf{B} \in \mathbb{R}^{d_{\text{out}} \times r},\ \mathbf{A} \in \mathbb{R}^{r \times d_{\text{in}}}$$
   * **减少的是可训练参数**：从 $d_{\text{out}}d_{\text{in}}$ 降到 $r(d_{\text{in}} + d_{\text{out}})$，$4096 \times 4096$、$r = 8$ 时从 $16{,}777{,}216$ 降到 $65{,}536$（$256\times$），梯度与优化器状态随之变小；$\mathbf{W}_0$ 仍参与前向，模型总参数量没有减少。
   * **按“先 $\mathbf{A}$ 后 $\mathbf{B}$”的顺序计算**：训练时算 $\mathbf{W}_0\mathbf{x} + \mathbf{B}(\mathbf{A}\mathbf{x})$，旁路每个样本只需 $r(d_{\text{in}} + d_{\text{out}})$ 次乘加，从不显式构造 $d_{\text{out}} \times d_{\text{in}}$ 的增量；单独把 $\mathbf{B}\mathbf{A}$ 乘出来反而更贵（一般条件见 [Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2）。
   * **初始化 $\mathbf{B} = \mathbf{0}$、$\mathbf{A}$ 随机**：第 $0$ 步增量为 $\mathbf{0}$，模型从预训练权重出发；因为 $\mathbf{A}\mathbf{x} \ne \mathbf{0}$，$\mathbf{B}$ 第一步就有非零梯度（[Problem 37](./37-matrix-times-a-zero-vector.md) AI 拓展 §1）。
   * **部署时可以并入原权重**：$\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$ 只算一次，之后推理与原模型同价（[Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §2）；在同一个底座模型上切换多个适配器时，也可以不合并，按请求选用不同的旁路。
3. **批量反向传播的权重梯度**：$\nabla_{\mathbf{W}}L = \mathbf{G}_{\mathbf{Z}}^T\mathbf{X} = \sum_{n=1}^{N} \boldsymbol{\delta}^{(n)}(\mathbf{x}^{(n)})^T$（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §2）是批内 $N$ 个样本各贡献一个秩 $1$ 外积之和。

### 2. 注意力机制的输出 $\mathbf{P}\mathbf{V}$ 究竟是怎么用到外积的？

理解自注意力输出 $\mathbf{O} = \mathbf{P}\mathbf{V}$（$\mathbf{P} \in \mathbb{R}^{T \times T}$ 为注意力权重矩阵、$\mathbf{V} \in \mathbb{R}^{T \times d_v}$ 为 Value 矩阵）时，要区分**单行**与**整张矩阵**两种视角（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) 概念入门 §2、[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §2）：

1. **单个 Query 词元 $i$（一行）**：$\mathbf{o}_i^T = \sum_{j=1}^{T} \alpha_{ij}\mathbf{v}_j^T$ 是所有 Value **向量**的凸组合（加权平均），结果是 $1 \times d_v$ 向量，没有用到外积。
2. **整段序列的输出矩阵 $\mathbf{O} = \mathbf{P}\mathbf{V}$**：沿内侧维度 $j = 1, \dots, T$ 按**外积展开**：
   $$\mathbf{O} = \mathbf{P}\mathbf{V} = \sum_{j=1}^{T} \mathbf{P}_{:,j}\,\mathbf{V}_{j,:} = \sum_{j=1}^{T} \boldsymbol{\alpha}_{\cdot, j}\,\mathbf{v}_j^T$$
   第 $j$ 项 $\boldsymbol{\alpha}_{\cdot, j}\,\mathbf{v}_j^T \in \mathbb{R}^{T \times d_v}$ 是一个**秩 $1$ 外积矩阵**：列向量 $\boldsymbol{\alpha}_{\cdot, j}$ 是每个 Query 给第 $j$ 个 Key 的注意力权重，行向量 $\mathbf{v}_j^T$ 是第 $j$ 个位置的内容，外积把第 $j$ 个 Value 一次性分发给所有位置。这是 $T$ 个外积的直接相加，不是外面再套权重的“加权外积和”；按奇异值加权的外积和是 AI 拓展 §1 的 SVD。
3. **线性注意力 (Linear Attention) 的关联记忆矩阵**：把 Softmax 中的 $e^{\mathbf{q}\cdot\mathbf{k}}$ 换成核特征映射的内积 $\phi(\mathbf{q})^T\phi(\mathbf{k})$ 后，第 $i$ 个输出可以写成
   $$\mathbf{o}_i^T = \frac{\phi(\mathbf{q}_i)^T \sum_{j} \phi(\mathbf{k}_j)\mathbf{v}_j^T}{\phi(\mathbf{q}_i)^T \sum_{j} \phi(\mathbf{k}_j)}$$
   分子里的 $\mathbf{S} = \sum_j \phi(\mathbf{k}_j)\mathbf{v}_j^T$ 是字面意义上的**外积之和**（关联记忆矩阵），分母 $\mathbf{z} = \sum_j \phi(\mathbf{k}_j)$ 代替 Softmax 的分母做归一化。因果（自回归）情形下，每来一个新 token 只需把 $\phi(\mathbf{k}_t)\mathbf{v}_t^T$ 加进 $\mathbf{S}$、把 $\phi(\mathbf{k}_t)$ 加进 $\mathbf{z}$，推理状态的大小与序列长度 $T$ 无关。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch

# 1. NumPy：构造外积并检查秩与迹
a = np.array([2, 3, 1], dtype=float)
b = np.array([4, -1, 5], dtype=float)

M = np.outer(a, b)                         # 或 a[:, None] @ b[None, :]
print("rank(M):", np.linalg.matrix_rank(M))           # 1
print("trace(M) == a·b:", np.trace(M), a @ b)         # 10.0, 10.0

# 2. 注意力 P @ V 等于逐 token 外积之和
P = np.array([[0.7, 0.2, 0.1],
              [0.1, 0.6, 0.3],
              [0.2, 0.3, 0.5]])
V = np.array([[ 1.0, 0.0],
              [ 0.0, 2.0],
              [-1.0, 1.0]])
O_outer = sum(np.outer(P[:, j], V[j, :]) for j in range(3))
assert np.allclose(P @ V, O_outer)

# 3. 奇异值分解 SVD：取第 1 个外积近似略加扰动的 3x3 矩阵
W = np.array([[ 8.0, -2.0, 10.0],
              [12.0, -3.0, 15.0],
              [ 4.2, -0.8,  5.1]])
U, S, Vt = np.linalg.svd(W, full_matrices=False)
W_rank1 = S[0] * np.outer(U[:, 0], Vt[0, :])
print("奇异值:", np.round(S, 4))                      # [24.2947, 0.2379, 0.0]
print("秩 1 近似误差:", np.linalg.norm(W - W_rank1))   # 0.2379

# 4. PyTorch：一维向量 a @ b.T 的隐蔽陷阱 vs torch.outer
a_t = torch.tensor([2.0, 3.0, 1.0])
b_t = torch.tensor([4.0, -1.0, 5.0])
print("一维 a_t @ b_t.T 实际算出内积:", (a_t @ b_t.T).item())  # 10.0 (且触发警告)
print("正确的 torch.outer:\n", torch.outer(a_t, b_t))
```

### 4. 常见误区 (Common Pitfalls)

* **对一维数组写 `a @ b.T` 求外积**：NumPy 与 PyTorch 中一维数组 `(3,)` 转置后仍是 `(3,)`，`a @ b.T` 会算出标量内积 `10.0`（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §6）；要用 `np.outer(a, b)` / `torch.outer(a, b)` 或 `(3, 1) @ (1, 3)`。
* **以为任何外积的秩都是 $1$，或能从 $\mathbf{M}$ 唯一还原 $\mathbf{a}$、$\mathbf{b}$**：含零向量时秩为 $0$；分解只唯一到缩放系数（概念入门 §2，Step 7）。
* **把单个 Query 的注意力输出说成外积**：它是 Value 向量的加权和，只有整段 $\mathbf{P}\mathbf{V}$ 才展开为 $T$ 个外积之和（AI 拓展 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **列向量 $\mathbf{a} = [2, 3, 1]^T$ 与行向量 $\mathbf{b}^T = [4, -1, 5]$ 的外积 $\mathbf{M} = \mathbf{a}\mathbf{b}^T = \begin{bmatrix} 8 & -2 & 10 \\ 12 & -3 & 15 \\ 4 & -1 & 5 \end{bmatrix}$ 按 $M_{ij} = a_i b_j$ 构造出 $3 \times 3$ 矩阵；其所有行（第 $2$ 行 $= 1.5\times$ 第 $1$ 行、第 $3$ 行 $= 0.5\times$ 第 $1$ 行）和所有列皆成比例，是非零外积必有的秩 $1$ 结构（含零向量时退化为秩 $0$）。**
>
> 任何秩 $r$ 矩阵都是 $r$ 个外积之和：按奇异值截断得到 **SVD 最佳低秩近似**（本文的扰动矩阵只用 $1$ 个外积重构，误差 $0.2379$）；**LoRA** 用 $r$ 个可训练外积 $\mathbf{B}\mathbf{A}$ 表示权重增量（只减少可训练参数，不减少总参数）；批量权重梯度是每个样本一个外积之和。注意力输出矩阵 $\mathbf{P}\mathbf{V}$ 能展开成 $\sum_j \mathbf{P}_{:,j}\mathbf{v}_j^T$，但单个 Query 的输出只是 Value 向量的加权平均。写代码时用 `np.outer` / `torch.outer`，不要对一维数组写 `a @ b.T`。
