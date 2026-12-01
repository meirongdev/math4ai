# 从外积重构矩阵：秩 1 结构、低秩分解与注意力中的外积之和 (Reconstruct Matrix from Outer Product: Rank-1 Structure, Low-Rank Decomposition, and Attention Outer Sums)

[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 首次把内积 $\mathbf{a}^T\mathbf{b}$ 与外积 $\mathbf{a}\mathbf{b}^T$ 放到一起对比，[Problem 31](./31-multiply-2x2-matrices.md) Step 7 展示了如何把任意矩阵乘积拆成几个外积之和，[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md) 从形状规则看出了 $(m \times 1)(1 \times p)$ 为什么合法。本篇专门把视角切到**逆向重构与最简结构**：给定两个一维向量 $\mathbf{a} = [2, 3, 1]^T$ 与 $\mathbf{b}^T = [4, -1, 5]$，用外积构造出整个 $3 \times 3$ 矩阵 $\mathbf{M} = \mathbf{a}\mathbf{b}^T$，并验证它最核心的性质——**所有行（与所有列）互成比例，矩阵的秩为 $1$**。

秩 $1$ 外积矩阵是构成所有复杂矩阵的“原子积木”：任何秩为 $r$ 的大矩阵，都可以写成 $r$ 个秩 $1$ 外积之和。在深度学习里，它直接支撑着 **SVD / LoRA 低秩权重压缩**，也是理解梯度矩阵 $\boldsymbol{\delta}\mathbf{x}^T$（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)）和注意力出力 $\mathbf{P}\mathbf{V}$ 的核心视角——同时我们也会精确厘清：**单个查询的注意力输出是 Value 向量的加权平均，整段序列输出矩阵 $\mathbf{P}\mathbf{V}$ 才是各列权重与 Value 行向量的外积之和**，不要把两者说混。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 外积的定义与记号：$\mathbf{a}\mathbf{b}^T$ vs. $\mathbf{a}\otimes\mathbf{b}$

把长度分别为 $m$ 和 $p$ 的两个列向量 $\mathbf{a} \in \mathbb{R}^{m \times 1}$、$\mathbf{b} \in \mathbb{R}^{p \times 1}$ 做**外积 (Outer Product)**，实质上是内侧维度为 $1$ 的矩阵乘法（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md) 概念入门 §2）：

$$\mathbf{M} = \mathbf{a}\mathbf{b}^T = \begin{bmatrix} a_1 \\ a_2 \\ \vdots \\ a_m \end{bmatrix}\begin{bmatrix} b_1 & b_2 & \cdots & b_p \end{bmatrix} = \begin{bmatrix} a_1 b_1 & a_1 b_2 & \cdots & a_1 b_p \\ a_2 b_1 & a_2 b_2 & \cdots & a_2 b_p \\ \vdots & \vdots & \ddots & \vdots \\ a_m b_1 & a_m b_2 & \cdots & a_m b_p \end{bmatrix} \in \mathbb{R}^{m \times p}$$

每个位置的元素极其简单：$M_{ij} = a_i b_j$。记号上有两点细节值得注意：
* **规范记号**：矩阵形式写为 $\mathbf{a}\mathbf{b}^T$，张量/泛函记号写为 $\mathbf{a} \otimes \mathbf{b}$（直接作用在两个向量上，不再额外给 $\mathbf{b}$ 加转置；若写成 $\mathbf{a} \otimes \mathbf{b}^T$ 属于把两种记号混在了一起）。
* **反序是内积（且恰好等于方阵外积的迹）**：调换顺序算 $\mathbf{b}^T\mathbf{a}$ 是 $(1 \times 3)(3 \times 1) = (1 \times 1)$ 的标量点积 $\sum_i a_i b_i$；当 $m = p$ 时，外积矩阵主对角线元素之和（**迹**, Trace）恰好等于内积：$\operatorname{tr}(\mathbf{a}\mathbf{b}^T) = \sum_i a_i b_i = \mathbf{b}^T\mathbf{a}$！

### 2. 为什么非零向量的外积一定是“秩 1 矩阵”？

从行与列两个角度都能一眼看穿：

* **行视角**：第 $i$ 行等于 $a_i \mathbf{b}^T$——每一行都是同一个行向量 $\mathbf{b}^T$ 的标量倍数！只要 $\mathbf{a}$ 和 $\mathbf{b}$ 都不为零向量，全部非零行都落在 $\mathbf{b}^T$ 张成的同一条 $1$ 维直线上，所以**行秩等于 $1$**。
* **列视角**：第 $j$ 列等于 $b_j \mathbf{a}$——每一列都是同一个列向量 $\mathbf{a}$ 的标量倍数！全部非零列都落在 $\mathbf{a}$ 张成的同一条 $1$ 维直线上，所以**列秩等于 $1$**。

注意两条边界：
1. **零向量退化情形**：如果 $\mathbf{a} = \mathbf{0}$ 或 $\mathbf{b} = \mathbf{0}$，外积结果为全零矩阵 $\mathbf{0}$，此时秩为 **$0$** 而非 $1$。
2. **分解只在相差一个非零常数意义下唯一**：对任何 $\alpha \ne 0$，都有 $(\alpha\mathbf{a})\left(\tfrac{1}{\alpha}\mathbf{b}^T\right) = \mathbf{a}\mathbf{b}^T$。例如把 $\mathbf{a}$ 放大 $2$ 倍、$\mathbf{b}$ 缩小一半，重构出来的矩阵 $\mathbf{M}$ 完全不变。

### 3. 极简存储与 $2$ 维零空间：外积如何实现压缩？

用 $m + n$ 个数字（$\mathbf{a}$ 与 $\mathbf{b}$）就能生成并存储一张 $m \times n$ 的表（实际自由度为 $m + n - 1$）：对于 $1000 \times 1000$ 矩阵，只需要 $2{,}000$ 个数而不是 $1{,}000{,}000$ 个数，压缩比达 $500\times$。代偿则是它只能把整个输入空间 $\mathbb{R}^3$ 压进 $\mathbf{a}$ 所在的 $1$ 维直线：$\mathbf{M}\mathbf{x} = \mathbf{a}(\mathbf{b}^T\mathbf{x})$，任何正交于 $\mathbf{b}$ 的平面（$2$ 维零空间）全部被映射成零向量 $\mathbf{0}$。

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
| “检验各行成比例以确认秩 $1$” | 证明所有行落在同一条 $1$ 维直线上 | 计算第 $2$、$3$ 行与第 $1$ 行的比例系数（Step 6） |
| “重构矩阵与列/迹检验” | 从列比例、迹和零空间交叉验证秩 $1$ 结构 | 核对各列成比例、$\operatorname{tr}(\mathbf{M})=\mathbf{a}\cdot\mathbf{b}$ 与标量缩放置换（Step 7） |

#### 外积生成示意图 (Outer Product Construction Diagram)

```text
                    b^T (1 x 3)
                [  4   -1   5  ]
                   |    |   |
       a (3 x 1)   v    v   v        M = a b^T (3 x 3)
       [ 2 ]  -->  [  8   -2  10 ]   <- Row 1 = 2 * b^T
       [ 3 ]  -->  [ 12   -3  15 ]   <- Row 2 = 3 * b^T  (= 1.5 * Row 1)
       [ 1 ]  -->  [  4   -1   5 ]   <- Row 3 = 1 * b^T  (= 0.5 * Row 1)
                      ^    ^   ^
                      |    |   |
                     4a   -a  5a
```

* **横向看行**：每一行都是行向量 $\mathbf{b}^T$ 各自乘上 $a_i$。
* **纵向看列**：每一列都是列向量 $\mathbf{a}$ 各自乘上 $b_j$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出逐元素生成规则**

由外积定义，矩阵 $\mathbf{M}$ 的第 $i$ 行第 $j$ 列元素为：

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

三行全部落在 $[4, -1, 5]$ 这一条 $1$ 维直线上，没有第 $2$ 个线性无关的方向，同时矩阵非零，因此 $\operatorname{rank}(\mathbf{M}) = 1$。

**Step 7（补充）: 列比例、迹与逆向重构唯一性检查**

* **列比例检查**：第 $1$ 列 $[8, 12, 4]^T = 4\mathbf{a}$，第 $2$ 列 $[-2, -3, -1]^T = -\mathbf{a}$，第 $3$ 列 $[10, 15, 5]^T = 5\mathbf{a}$，三列均与 $\mathbf{a}$ 共线 $\checkmark$。
* **迹与内积恒等式**：$\operatorname{tr}(\mathbf{M}) = 8 + (-3) + 5 = 10$；而两向量的内积 $\mathbf{b}^T\mathbf{a} = 2\times 4 + 3\times(-1) + 1\times 5 = 8 - 3 + 5 = 10$，两者相等 $\checkmark$。
* **逆向重构只能唯一到缩放系数**：若只看结果矩阵 $\mathbf{M}$，虽然立刻能读出 $\mathbf{a}$ 的方向与 $\mathbf{b}$ 的方向（随便取一非零列、一非零行即可），但例如 $\mathbf{a}' = [4, 6, 2]^T$ 与 $\mathbf{b}'^T = [2, -0.5, 2.5]$ 乘出的外积依然是同一张 $\mathbf{M}$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 外积是所有复杂矩阵的“原子积木”：从 SVD 到 LoRA 低秩压缩

正如 [Problem 31](./31-multiply-2x2-matrices.md) Step 7 所示，任何矩阵乘积 $\mathbf{B}\mathbf{A}$（内侧维度为 $r$）都可以拆成 **$r$ 个秩 $1$ 外积之和**：

$$\mathbf{B}\mathbf{A} = \sum_{k=1}^{r} \mathbf{B}_{:,k}\,\mathbf{A}_{k,:}$$

这一事实撑起了深度学习中最核心的两类低秩分解技术：

1. **奇异值分解 (SVD) 与最佳低秩近似**：任意矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 都能精准写成按奇异值 $\sigma_1 \ge \sigma_2 \ge \cdots \ge 0$ **加权的外积之和**：
   $$\mathbf{W} = \sum_{k=1}^{\min(m, n)} \sigma_k \, \mathbf{u}_k \mathbf{v}_k^T$$
   只保留最大的前 $r$ 项外积，就得到 Frobenius 误差意义下**最佳秩 $r$ 近似**。例如把本题矩阵最后一行略加扰动变成满秩矩阵 $\mathbf{W} = \begin{bmatrix} 8 & -2 & 10 \\ 12 & -3 & 15 \\ 4.2 & -0.8 & 5.1 \end{bmatrix}$，算出奇异值为 $[24.2947,\ 0.2379,\ 0.0]$——仅靠第 $1$ 个外积 $\sigma_1 \mathbf{u}_1\mathbf{v}_1^T$ 重构，误差（Frobenius 范数）就只有 **$0.2379$**，却把存储从 $3\times 3 = 9$ 个数压成了 $3 + 3 = 6$ 个数！若在 $4096 \times 4096$ 矩阵上取秩 $r = 64$，参数从 $1678$ 万降至 $2 \times 64 \times 4096 \approx 52.4$ 万（压缩 $32\times$）。
2. **LoRA（低秩微调）**：大模型微调更新量 $\Delta\mathbf{W} = \mathbf{B}\mathbf{A} = \sum_{k=1}^{r} \mathbf{B}_{:,k}\mathbf{A}_{k,:}$ 本质就是学习 $r$ 个可训练秩 $1$ 外积之和（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §4，[Problem 37](./37-matrix-times-a-zero-vector.md)）。
3. **批量反向传播的权重梯度**：前几篇中的 $\nabla_{\mathbf{W}}L = \mathbf{G}_{\mathbf{Z}}^T\mathbf{X} = \sum_{n=1}^{N} \boldsymbol{\delta}^{(n)}(\mathbf{x}^{(n)})^T$（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §2）同样是批内 $N$ 个样本各贡献一个秩 $1$ 外积，汇总成整批的权重梯度。

### 2. 注意力机制的输出 $\mathbf{P}\mathbf{V}$ 究竟是怎么用到外积的？

在理解自注意力输出 $\mathbf{O} = \mathbf{P}\mathbf{V}$（$\mathbf{P} \in \mathbb{R}^{T \times T}$ 为注意力权重矩阵、$\mathbf{V} \in \mathbb{R}^{T \times d_v}$ 为 Value 矩阵）时，必须严格区分**单行**与**整张矩阵**两种视角（衔接 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1、[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §2）：

1. **看单个 Query 词元 $i$（一行）**：输出向量 $\mathbf{o}_i^T = \sum_{j=1}^{T} \alpha_{ij}\mathbf{v}_j^T$ 是所有 Value **向量**的凸组合（加权平均），结果是一个 $1 \times d_v$ 向量，这里还没有用到外积。
2. **看整段序列的输出矩阵 $\mathbf{O} = \mathbf{P}\mathbf{V}$（整张 $T \times d_v$ 矩阵）**：把矩阵乘积沿内侧维度 $j = 1, \dots, T$ 按**外积展开**：
   $$\mathbf{O} = \mathbf{P}\mathbf{V} = \sum_{j=1}^{T} \mathbf{P}_{:,j}\,\mathbf{V}_{j,:} = \sum_{j=1}^{T} \boldsymbol{\alpha}_{\cdot, j}\,\mathbf{v}_j^T$$
   第 $j$ 项 $\boldsymbol{\alpha}_{\cdot, j}\,\mathbf{v}_j^T \in \mathbb{R}^{T \times d_v}$ 正是一个**秩 $1$ 外积矩阵**：列向量 $\boldsymbol{\alpha}_{\cdot, j}$ 表示“序列里每一个 Query 各自给了第 $j$ 个 Key 多少注意力权重”，行向量 $\mathbf{v}_j^T$ 是第 $j$ 个位置携带的内容，两者外积一次性把第 $j$ 个 Value 分发给整段序列的所有位置！注意这本身就是 $T$ 个外积的直接相加，并非外面再套权重的“加权外积和”；真正按标量奇异值“加权”的外积和是上面的 SVD。
3. **线性注意力 (Linear Attention) 的关联记忆矩阵**：将标准注意力改写成核特征映射 $\phi(\mathbf{q}_i)^T \sum_{j} \phi(\mathbf{k}_j)\mathbf{v}_j^T$ 时，中间累积的 $\mathbf{S} = \sum_j \phi(\mathbf{k}_j)\mathbf{v}_j^T \in \mathbb{R}^{d_k \times d_v}$ 更是字面意义上的**外积关联记忆矩阵**之和，使推理显存不再随序列长度 $T$ 增长。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch

# 1. NumPy：构造外积与验证秩 1、比例关系及迹恒等式
a = np.array([2, 3, 1], dtype=float)
b = np.array([4, -1, 5], dtype=float)

M = np.outer(a, b)                         # 或 a[:, None] @ b[None, :]
print("M:\n", M.astype(int))
# [[ 8, -2, 10],
#  [12, -3, 15],
#  [ 4, -1,  5]]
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

* **在代码里对一维数组直接写 `a @ b.T` 求外积**：在 NumPy 与 PyTorch 中，一维数组 `(3,)` 转置后依然是 `(3,)`，因此 `a @ b.T` 会算出标量内积 `10.0` 而非 $3\times 3$ 矩阵（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §6）；必须使用 `np.outer(a, b)` / `torch.outer(a, b)` 或先扩成 `(3, 1) @ (1, 3)`。
* **以为“任何外积矩阵的秩都一定是 $1$”**：只有当 $\mathbf{a} \ne \mathbf{0}$ 且 $\mathbf{b} \ne \mathbf{0}$ 时秩才等于 $1$；只要有一个是零向量，外积就是全零矩阵，秩为 $0$。
* **以为从 $\mathbf{M}$ 可以唯一还原出原来的 $\mathbf{a}$ 和 $\mathbf{b}$**：因为 $(\alpha\mathbf{a})(\alpha^{-1}\mathbf{b}^T) = \mathbf{a}\mathbf{b}^T$，向量的长度比例无法唯一确定，一般通过要求 $\|\mathbf{u}\| = \|\mathbf{v}\| = 1$ 再单独提取奇异值 $\sigma$（即 SVD）来消除歧义。
* **把“单个 Query 的注意力输出”与“整段矩阵的外积展开”混为一谈**：单个 Query 的输出是 Value 向量的加权和；只有整个序列矩阵 $\mathbf{P}\mathbf{V}$ 才能按列 $\times$ 行展开为 $T$ 个秩 $1$ 外积 $\mathbf{P}_{:,j}\mathbf{v}_j^T$ 之和。

### 5. 术语加油站 (Terminology Glossary)

* **秩 1 矩阵 (Rank-1 Matrix)**：所有非零行（或所有非零列）彼此成比例的矩阵，总能写成单个外积 $\mathbf{a}\mathbf{b}^T$，储存 $m \times n$ 矩阵仅需 $m + n$ 个数。
* **外积展开 (Outer-Product Expansion)**：将矩阵乘法 $\mathbf{A}\mathbf{B}$ 写成内侧维度 $n$ 个秩 $1$ 外积之和 $\sum_{k=1}^n \mathbf{A}_{:,k}\mathbf{B}_{k,:}$，是理解注意力分发、反向传播权重梯度与低秩分解的统一视角。
* **奇异值分解 (Singular Value Decomposition, SVD)**：把任意矩阵分解为按奇异值 $\sigma_k$ 加权的正交外积之和 $\sum_k \sigma_k \mathbf{u}_k \mathbf{v}_k^T$，截断保留前 $r$ 项即得最佳秩 $r$ 低秩近似。

---

> **核心要点 (Key Takeaway)**:  
> **列向量 $\mathbf{a} = [2, 3, 1]^T$ 与行向量 $\mathbf{b}^T = [4, -1, 5]$ 的外积 $\mathbf{M} = \mathbf{a}\mathbf{b}^T = \begin{bmatrix} 8 & -2 & 10 \\ 12 & -3 & 15 \\ 4 & -1 & 5 \end{bmatrix}$ 按 $M_{ij} = a_i b_j$ 构造出 $3 \times 3$ 矩阵；其所有行（第 $2$ 行 $= 1.5\times$ 第 $1$ 行、第 $3$ 行 $= 0.5\times$ 第 $1$ 行）和所有列皆成比例，是非零外积必有的秩 $1$ 结构（含零向量时退化为秩 $0$）。**
>
> 秩 $1$ 外积是所有高秩矩阵的基础积木：把多个外积按奇异值加权或直接求和，便构成了 **SVD 最佳低秩近似**、**LoRA 低秩微调** $\mathbf{B}\mathbf{A}$ 以及批量反向传播梯度 $\sum_n \boldsymbol{\delta}^{(n)}(\mathbf{x}^{(n)})^T$；而在自注意力 $\mathbf{O} = \mathbf{P}\mathbf{V}$ 中，按外积展开写为 $\sum_j \mathbf{P}_{:,j}\mathbf{v}_j^T$（各列注意力权重外积对应 Value 行之和，有别于单个 Query 的 Value 向量加权和）。工程编码时务必用 `np.outer` / `torch.outer` 或 `(m, 1) @ (1, p)`，切勿对一维数组误写 `a @ b.T`。
