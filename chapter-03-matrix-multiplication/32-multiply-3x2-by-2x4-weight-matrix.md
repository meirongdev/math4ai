# 3×2 矩阵乘以 2×4 权重矩阵：维度规则与网络形状 (Multiply 3×2 by 2×4 Weight Matrix: Dimension Rules and Layer Shapes)

[Problem 31](./31-multiply-2x2-matrices.md) 用两个 $2 \times 2$ 方阵演练了矩阵乘法 $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$。但真实网络里的矩阵**几乎从来不是方阵**：输入批的行数是批大小、列数是特征维数，权重矩阵的形状由这一层“吃进多少维、输出多少个神经元”决定。本篇用 $3 \times 2$ 的 $\mathbf{A}$ 乘以 $2 \times 4$ 的 $\mathbf{B}$，把方法推广到**矩形矩阵 (Rectangular Matrix)**。

形状不再对称后，方阵上被遮住的规律就显出来了：$\mathbf{B}\mathbf{A}$ 根本无法相乘；内侧维度 $n = 2$ 与外侧维度 $m = 3$、$p = 4$ 在网络中分工不同；内侧维度小于两侧时，还会限制输出矩阵的秩。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 非方阵乘法：内侧消去，外侧留下，顺序不能随便换

沿用 [Problem 31](./31-multiply-2x2-matrices.md) 概念入门 §3 的形状规则：

```text
A: (3 x 2)   @   B: (2 x 4)   ->   C: (3 x 4)
        ^            ^
        +-----+------+             inner: 2 == 2 (must match, summed out)
    ^                    ^
    3                    4         outer: kept as output shape (3 x 4)
```

* **内侧 $n = 2$ 必须相等**：$\mathbf{A}$ 每行 $2$ 个数要与 $\mathbf{B}$ 每列的 $2$ 个数一一配对；下标 $k$ 在 $\sum_{k=1}^{2} A_{ik}B_{kj}$ 中被加掉，所以 $2$ 在结果中**消失**。
* **外侧 $3 \times 4$ 留下**：$3$ 行与 $4$ 列共有 $12$ 种“行配列”的组合，按行号、列号排好就是 $3 \times 4$ 的 $\mathbf{C}$。
* **方阵 vs. 矩形矩阵的三点差异**：
  1. **交换顺序可能直接报错**：$\mathbf{B}\mathbf{A}$ 是 $(2 \times 4)(3 \times 2)$，内侧 $4 \ne 3$，**没有定义**（Step 8）。只有 $m = p$ 时反过来才能乘，形状也从 $m \times m$ 变成 $n \times n$（除非 $m = n$）。
  2. **混用行列立刻出错**：$2 \times 2$ 方阵的行和列都长 $2$，误取 $\mathbf{B}$ 的行不会触发长度不匹配；本题 $\mathbf{A}$ 每行长 $2$、$\mathbf{B}$ 每行长 $4$，误把行配行马上就对不上。
  3. **没有行列式与迹**：二者只对方阵定义（[Problem 31](./31-multiply-2x2-matrices.md) 概念入门 §1）。矩形矩阵的手算校验靠列和、行和与外积展开（Step 7）。

### 2. “输入 × 权重”的批处理约定：三个维度的不同分工

[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1 采用的是数学教材常见的**列样本约定**：权重矩阵 $\mathbf{W}$ 在左，输入批 $\mathbf{X}_{\text{col}}$ 每列放一个样本，算 $\mathbf{W}\mathbf{X}_{\text{col}}$。而在深度学习框架（NumPy、TensorFlow/Keras 以及转置之后的 PyTorch）中，最常用的是**行样本（批优先）约定**：把一批输入放在左边、权重矩阵放在右边，计算 $\mathbf{C} = \mathbf{X}\mathbf{W}_{\text{row}}$。

把 $\mathbf{A}$ ($3 \times 2$) 看作一批输入 $\mathbf{X}$、$\mathbf{B}$ ($2 \times 4$) 看作权重矩阵 $\mathbf{W}_{\text{row}}$，三个维度的分工如下：

| 维度 | 位置 | 本题取值 | 在 $\mathbf{X}\mathbf{W}_{\text{row}}$ 中的含义 | 层间传递时会怎样 |
| --- | --- | --- | --- | --- |
| $m$ | 左侧外维度 | $3$ | **批大小 (Batch Size)** $N$：$\mathbf{A}$ 的每行是一个 $2$ 维输入样本 | 原样传给下一层，不变 |
| $n$ | 内侧维度 | $2$ | **输入特征数** $d_{\text{in}}$：每个样本有 $2$ 个特征，每个神经元也有 $2$ 个权重 | 在点积求和中消去，必须与上一层输出一致 |
| $p$ | 右侧外维度 | $4$ | **输出神经元数** $d_{\text{out}}$：$\mathbf{B}$ 的每列是一个神经元的权重向量 | 成为输出 $\mathbf{C}$ 的列数，也是下一层的 $d_{\text{in}}$ |

于是输出 $\mathbf{C} \in \mathbb{R}^{3 \times 4}$ 中：

* **第 $i$ 行 $\mathbf{C}_{i,:}$**：第 $i$ 个样本经过这 $4$ 个神经元后的 $4$ 维预激活向量；
* **第 $j$ 列 $\mathbf{C}_{:,j}$**：第 $j$ 个神经元对这 $3$ 个样本分别打出的分数，这正是 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §1 讲的 $\mathbf{X}\mathbf{w}_j$；
* **元素 $C_{ij}$**：第 $i$ 个样本与第 $j$ 个神经元的权重向量 $\mathbf{B}_{:,j}$ 的点积。

两种约定只是同一张表转了个身。由转置规则（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1），

$$\big(\mathbf{X}\mathbf{W}_{\text{row}}\big)^T = \mathbf{W}_{\text{row}}^T\mathbf{X}^T = \mathbf{W}_{\text{col}}\mathbf{X}_{\text{col}}$$

两种约定算出的 $12$ 个数相同，只是行列互换（Step 8）。

### 3. 内侧维度也是“秩的瓶颈”：为什么 (3 × 2)(2 × 4) 的秩不超过 2

由 [Problem 31](./31-multiply-2x2-matrices.md) Step 7 的外积展开，$\mathbf{A}\mathbf{B}$ 可以写成内侧维度 $n = 2$ 个外积之和：

$$\mathbf{A}\mathbf{B} = \mathbf{A}_{:,1}\mathbf{B}_{1,:} + \mathbf{A}_{:,2}\mathbf{B}_{2,:}$$

每个外积都是秩不超过 $1$ 的矩阵，而秩对加法满足 $\operatorname{rank}(\mathbf{P} + \mathbf{Q}) \le \operatorname{rank}(\mathbf{P}) + \operatorname{rank}(\mathbf{Q})$，所以 $n$ 个外积之和的秩**至多是 $n$**：

$$\operatorname{rank}(\mathbf{A}\mathbf{B}) \le n$$

一般 $3 \times 4$ 矩阵的秩最高是 $3$，但由 $(3 \times 2)(2 \times 4)$ 得到的矩阵秩**至多是 $2$**。行视角与列视角还给出更紧的上界 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min\big(\operatorname{rank}(\mathbf{A}),\,\operatorname{rank}(\mathbf{B})\big) \le \min(m, n, p)$：

* **按行看**（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §2 的行视角）：$\mathbf{C}$ 的 $3$ 行都是 $\mathbf{B}$ 的**那 $2$ 行**的线性组合，所以 $3$ 个 $4$ 维输出向量全部落在 $\mathbf{B}$ 的行空间里，这是 $\mathbb{R}^4$ 中至多 $\operatorname{rank}(\mathbf{B})$ 维的子空间，故 $\operatorname{rank}(\mathbf{C}) \le \operatorname{rank}(\mathbf{B})$；
* **按列看**：$\mathbf{C}$ 的 $4$ 列都是 $\mathbf{A}$ 的**那 $2$ 列**的线性组合，所以 $4$ 个 $3$ 维列向量全部落在 $\mathbf{A}$ 的列空间里，故 $\operatorname{rank}(\mathbf{C}) \le \operatorname{rank}(\mathbf{A})$。本题 $\mathbf{A}$ 的两列线性无关，这个列空间就是 $\mathbb{R}^3$ 里的一个 $2$ 维平面。

在神经网络中这意味着：把 $2$ 维输入线性升维到 $4$ 维，在加上**非线性激活函数**之前，$4$ 个输出通道只有 $2$ 个独立自由度；多层线性扩维也无法增加自由度。反过来，$D \to r \to D$ 的瓶颈层或 LoRA 正是主动用内侧维度 $r$ 控制秩与参数量（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。

---

## 数学符号说明 (Notation)

- **矩形矩阵 (Rectangular Matrix)**: $\mathbf{A} \in \mathbb{R}^{m \times n}$、$\mathbf{B} \in \mathbb{R}^{n \times p}$；本题 $m = 3,\ n = 2,\ p = 4$（[Problem 31](./31-multiply-2x2-matrices.md)）
- **形状规则 (Dimension Rule)**: $(m \times n)(n \times p) = (m \times p)$，内侧 $n$ 相等才可乘，外侧 $m \times p$ 为输出形状
- **矩阵元素与行列切片**: $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j} = \sum_{k=1}^{n} A_{ik}B_{kj}$；$\mathbf{A}_{i,:}$ 为第 $i$ 行，$\mathbf{B}_{:,j}$ 为第 $j$ 列（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **行样本批输入与行视角权重**: $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{in}}}$（每行一个样本），$\mathbf{W}_{\text{row}} \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}$（每列一个神经元的权重）（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6，[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)）
- **全 1 向量 (All-Ones Vector)**: $\mathbf{1}_m \in \mathbb{R}^m$、$\mathbf{1}_p \in \mathbb{R}^p$；$\mathbf{1}_3^T\mathbf{C}$ 为各列之和，$\mathbf{C}\mathbf{1}_4$ 为各行之和（[Problem 31](./31-multiply-2x2-matrices.md) Step 8）
- **秩 (Rank)**: $\operatorname{rank}(\mathbf{C})$，矩阵线性无关的行数或列数，满足 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le n$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）

---

## 实践练习 (Problem 32)

### 3×2 矩阵乘以 2×4 权重矩阵 (Multiply 3×2 by 2×4 Weight Matrix)

**难度等级**: Intermediate (中级)  
**核心概念**: 理解矩阵维度如何决定输出形状 (Understanding how matrix dimensions determine the shape of the output)

#### 问题描述 (Problem Statement)

将矩阵 $\mathbf{A}$（形状 $3 \times 2$）乘以矩阵 $\mathbf{B}$（形状 $2 \times 4$）。利用维度规则 $(m \times n)(n \times p) = (m \times p)$ 核对输出形状，并逐元素算出乘积矩阵 $\mathbf{C} = \mathbf{A}\mathbf{B}$。

#### 给定数值 (Given Values)

$$\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \\ 5 & 6 \end{bmatrix} \in \mathbb{R}^{3 \times 2}, \qquad \mathbf{B} = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \end{bmatrix} \in \mathbb{R}^{2 \times 4}$$

按行写成代码为 `A = [[1, 2], [3, 4], [5, 6]]` 与 `B = [[1, 2, 3, 4], [5, 6, 7, 8]]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “用 $(m \times n)(n \times p) = (m \times p)$ 核对输出形状” | $m=3,\ n=2,\ p=4$：内侧 $2=2$ 消去，外侧 $3 \times 4$ 保留 | 检查形状、确定 $12$ 个元素（Step 1–2），逐行算出（Step 3–6） |
| “权重矩阵（$2 \times 4$）” | 行样本约定 $\mathbf{X}\mathbf{W}_{\text{row}}$：$3$ 个样本、$2$ 个输入特征、$4$ 个输出神经元（概念入门 §2） | 用校验和、外积展开与秩验算，再看交换顺序（Step 7–8） |

#### 形状与计算示意图 (Shape & Computation Diagram)

```text
                            col 1   col 2   col 3   col 4
                              |       |       |       |
                              v       v       v       v
                      B = [   1       2       3       4   ]  (2 x 4)
                          [   5       6       7       8   ]

              A               C = A B
row 1 -> [  1   2  ]      [  11      14      17      20   ]
row 2 -> [  3   4  ]      [  23      30      37      44   ]  (3 x 4)
row 3 -> [  5   6  ]      [  35      46      57      68   ]
           (3 x 2)
```

$\mathbf{C}$ 放在 $\mathbf{A}$ 的右边、$\mathbf{B}$ 的下方，所以行数跟 $\mathbf{A}$、列数跟 $\mathbf{B}$；每个 $C_{ij}$ 位于 $\mathbf{A}$ 第 $i$ 行与 $\mathbf{B}$ 第 $j$ 列的交叉点，例如 $C_{34} = [5, 6]\cdot[4, 8] = 68$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 检查形状是否相容**

$$\mathbf{A}\text{ 的形状为 } 3 \times \mathbf{2}, \qquad \mathbf{B}\text{ 的形状为 } \mathbf{2} \times 4$$

$\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数（内侧维度 $2 = 2$ $\checkmark$），每组点积都是 $2$ 维向量配 $2$ 维向量，因此 $\mathbf{A}\mathbf{B}$ 有定义（反过来的 $\mathbf{B}\mathbf{A}$ 见 Step 8）。

**Step 2: 确定输出形状与计算量**

消去内侧维度 $n = 2$，留下外侧维度 $m = 3$ 与 $p = 4$：

$$(3 \times 2)\,(2 \times 4) = (3 \times 4)$$

结果矩阵 $\mathbf{C}$ 共有 $3 \times 4 = 12$ 个元素，需要做 $12$ 次 $2$ 维点积，总计 $3 \times 2 \times 4 = 24$ 次乘法与 $3 \times 4 \times (2 - 1) = 12$ 次加法（即 $24$ 次乘加，约 $48$ FLOPs，见 [Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。

**Step 3: 计算第 1 行（$\mathbf{A}_{1,:} = [1, 2]$ 分别与 $\mathbf{B}$ 的 $4$ 列做点积）**

$$\begin{aligned}
C_{11} &= [1, 2]\cdot[1, 5] = (1)(1) + (2)(5) = 1 + 10 = 11 \\
C_{12} &= [1, 2]\cdot[2, 6] = (1)(2) + (2)(6) = 2 + 12 = 14 \\
C_{13} &= [1, 2]\cdot[3, 7] = (1)(3) + (2)(7) = 3 + 14 = 17 \\
C_{14} &= [1, 2]\cdot[4, 8] = (1)(4) + (2)(8) = 4 + 16 = 20
\end{aligned}$$

用行视角心算（[Problem 31](./31-multiply-2x2-matrices.md) Step 6）：第 1 行就是 $1 \cdot [1, 2, 3, 4] + 2 \cdot [5, 6, 7, 8] = [11, 14, 17, 20]$。

**Step 4: 计算第 2 行（$\mathbf{A}_{2,:} = [3, 4]$ 分别与 $\mathbf{B}$ 的 $4$ 列做点积）**

$$\begin{aligned}
C_{21} &= [3, 4]\cdot[1, 5] = (3)(1) + (4)(5) = 3 + 20 = 23 \\
C_{22} &= [3, 4]\cdot[2, 6] = (3)(2) + (4)(6) = 6 + 24 = 30 \\
C_{23} &= [3, 4]\cdot[3, 7] = (3)(3) + (4)(7) = 9 + 28 = 37 \\
C_{24} &= [3, 4]\cdot[4, 8] = (3)(4) + (4)(8) = 12 + 32 = 44
\end{aligned}$$

第 2 行的行视角验证：$3 \cdot [1, 2, 3, 4] + 4 \cdot [5, 6, 7, 8] = [3 + 20,\ 6 + 24,\ 9 + 28,\ 12 + 32] = [23, 30, 37, 44]$ $\checkmark$。

**Step 5: 计算第 3 行（$\mathbf{A}_{3,:} = [5, 6]$ 分别与 $\mathbf{B}$ 的 $4$ 列做点积）**

$$\begin{aligned}
C_{31} &= [5, 6]\cdot[1, 5] = (5)(1) + (6)(5) = 5 + 30 = 35 \\
C_{32} &= [5, 6]\cdot[2, 6] = (5)(2) + (6)(6) = 10 + 36 = 46 \\
C_{33} &= [5, 6]\cdot[3, 7] = (5)(3) + (6)(7) = 15 + 42 = 57 \\
C_{34} &= [5, 6]\cdot[4, 8] = (5)(4) + (6)(8) = 20 + 48 = 68
\end{aligned}$$

**Step 6: 汇总结果矩阵 $\mathbf{C}$**

$$\mathbf{C} = \mathbf{A}\mathbf{B} = \begin{bmatrix} 11 & 14 & 17 & 20 \\ 23 & 30 & 37 & 44 \\ 35 & 46 & 57 & 68 \end{bmatrix} \in \mathbb{R}^{3 \times 4}$$

代码列表形式为 `[[11, 14, 17, 20], [23, 30, 37, 44], [35, 46, 57, 68]]`。

每行和每列都是等差的：每往右一列，固定加 $[1 + 2,\ 3 + 4,\ 5 + 6]^T = [3, 7, 11]^T$（因为 $\mathbf{B}$ 的每一列比前一列多 $[1, 1]^T$）；每往下一行，固定加 $[2(1)+2(5),\ 2(2)+2(6),\ 2(3)+2(7),\ 2(4)+2(8)] = [12, 16, 20, 24]$（因为 $\mathbf{A}$ 的每一行比前一行多 $[2, 2]$）。

**Step 7（补充）: 校验和、外积展开与秩的验证**

用 [Problem 31](./31-multiply-2x2-matrices.md) Step 7–8 的**校验和**与**外积展开**交叉核对：

* **列和校验**：$\mathbf{1}_3^T\mathbf{A} = [1+3+5,\ 2+4+6] = [9, 12]$，乘以 $\mathbf{B}$：
  $$[9, 12]\begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \end{bmatrix} = [9 + 60,\ 18 + 72,\ 27 + 84,\ 36 + 96] = [69, 90, 111, 132]$$
  核对 $\mathbf{C}$ 的四列之和：$11+23+35 = 69$、$14+30+46 = 90$、$17+37+57 = 111$、$20+44+68 = 132$ $\checkmark$。
* **行和校验**：$\mathbf{B}\mathbf{1}_4 = \begin{bmatrix} 1+2+3+4 \\ 5+6+7+8 \end{bmatrix} = \begin{bmatrix} 10 \\ 26 \end{bmatrix}$，再左乘 $\mathbf{A}$：
  $$\mathbf{A}\begin{bmatrix} 10 \\ 26 \end{bmatrix} = \begin{bmatrix} 10 + 52 \\ 30 + 104 \\ 50 + 156 \end{bmatrix} = \begin{bmatrix} 62 \\ 134 \\ 206 \end{bmatrix}$$
  核对 $\mathbf{C}$ 的三行之和：$11+14+17+20 = 62$、$23+30+37+44 = 134$、$35+46+57+68 = 206$ $\checkmark$。
* **外积展开与秩**：按内侧维度 $k = 1, 2$ 拆成两个 $3 \times 4$ 的秩 $1$ 矩阵相加：
  $$\mathbf{A}\mathbf{B} = \begin{bmatrix} 1 \\ 3 \\ 5 \end{bmatrix}\begin{bmatrix} 1 & 2 & 3 & 4 \end{bmatrix} + \begin{bmatrix} 2 \\ 4 \\ 6 \end{bmatrix}\begin{bmatrix} 5 & 6 & 7 & 8 \end{bmatrix} = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 3 & 6 & 9 & 12 \\ 5 & 10 & 15 & 20 \end{bmatrix} + \begin{bmatrix} 10 & 12 & 14 & 16 \\ 20 & 24 & 28 & 32 \\ 30 & 36 & 42 & 48 \end{bmatrix} = \begin{bmatrix} 11 & 14 & 17 & 20 \\ 23 & 30 & 37 & 44 \\ 35 & 46 & 57 & 68 \end{bmatrix} \;\checkmark$$
  看 $\mathbf{C}$ 的三行：$2\,\mathbf{C}_{2,:} - \mathbf{C}_{1,:} = 2[23, 30, 37, 44] - [11, 14, 17, 20] = [35, 46, 57, 68] = \mathbf{C}_{3,:}$（根源在于 $\mathbf{A}$ 只有 $2$ 列，$2\,\mathbf{A}_{2,:} - \mathbf{A}_{1,:} = \mathbf{A}_{3,:}$）。而前两行线性无关，所以 $\operatorname{rank}(\mathbf{C}) = 2 < 3$，印证了概念入门 §3 的上界 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le 2$。

**Step 8（补充）: 交换顺序会怎样？$\mathbf{B}\mathbf{A}$ 不存在，但 $\mathbf{B}^T\mathbf{A}^T = \mathbf{C}^T$**

* 直接调换写成 $\mathbf{B}\mathbf{A}$，形状是 $(2 \times \mathbf{4})(\mathbf{3} \times 2)$：内侧 $4 \ne 3$，**不能相乘**。
* **既调换顺序、又各自转置**，形状变成 $(4 \times \mathbf{2})(\mathbf{2} \times 3) = (4 \times 3)$：

$$\mathbf{B}^T\mathbf{A}^T = \begin{bmatrix} 1 & 5 \\ 2 & 6 \\ 3 & 7 \\ 4 & 8 \end{bmatrix}\begin{bmatrix} 1 & 3 & 5 \\ 2 & 4 & 6 \end{bmatrix} = \begin{bmatrix} 11 & 23 & 35 \\ 14 & 30 & 46 \\ 17 & 37 & 57 \\ 20 & 44 & 68 \end{bmatrix} = \mathbf{C}^T$$

这就是转置法则 $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$：列样本约定 $\mathbf{W}_{\text{col}}\mathbf{X}_{\text{col}}$ 算出的正是这个 $4 \times 3$ 的 $\mathbf{C}^T$（概念入门 §2）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 在神经网络中追踪多层形状：维度规则真正约束了什么？

初学者常以为“外侧维度决定了每层能有多少个神经元”，这把**批维度**和**网络宽度**混在了一起。把本题放进一个三层全连接网络（MLP）追踪一次形状、参数量与计算量：批大小 $N = 3$、输入特征 $d_0 = 2$，各层输出宽度选为 $d_1 = 4$、$d_2 = 3$、$d_3 = 1$（激活函数不改变形状）：

| 层 | 输入形状 | 权重形状 $\mathbf{W}_l$ | 偏置形状 $\mathbf{b}_l$ | 输出形状 | 权重 + 偏置参数量 | 本层乘加数 (MACs) |
| --- | --- | --- | --- | --- | --- | --- |
| 第 1 层（本题） | $(3, 2)$ | $(2, 4)$ | $(4,)$ | $(3, 4)$ | $2 \times 4 + 4 = 12$ | $3 \times 2 \times 4 = 24$ |
| 第 2 层 | $(3, 4)$ | $(4, 3)$ | $(3,)$ | $(3, 3)$ | $4 \times 3 + 3 = 15$ | $3 \times 4 \times 3 = 36$ |
| 第 3 层 | $(3, 3)$ | $(3, 1)$ | $(1,)$ | $(3, 1)$ | $3 \times 1 + 1 = 4$ | $3 \times 3 \times 1 = 9$ |
| 合计 | — | — | — | $(3, 1)$ | $31$ | $69$（约 $138$ FLOPs） |

这张表说明了维度规则约束什么、不约束什么：

1. **左外侧维度 $m = 3$ 是批大小，不是神经元数**：每一层输出的第一维都是 $3$，即 $3$ 个样本各自独立向前传播（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §2）。批大小从 $3$ 改成 $64$，网络结构与参数量都不变。
2. **每层的神经元数 $d_l$ 可以自由选择**：$4$、$3$、$1$ 都只受任务、算力与显存限制，维度规则不会把 $d_l$ 卡死。
3. **维度规则真正约束的是相邻两层的接口**：第 1 层输出宽度定成 $4$，第 2 层权重的第一维就**必须**是 $4$。即**前一层的右侧外维度必须等于下一层的内侧维度**。
4. **偏置靠广播加上，不改变形状**：$\mathbf{b}_1 \in \mathbb{R}^4$ 广播（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）到 $(3, 4)$ 的每一行。参数量 $d_{\text{in}}d_{\text{out}} + d_{\text{out}}$ 与批大小 $N$ 无关，计算量 $N d_{\text{in}} d_{\text{out}}$ 则与 $N$ 成正比。

若第 1 层与第 2 层之间**不放非线性激活函数**，两层会坍塌成一个 $(2 \times 3)$ 矩阵 $\mathbf{W}_1\mathbf{W}_2$（[Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2），其秩不超过 $2$（概念入门 §3）。

### 2. PyTorch vs. TensorFlow/Keras：为什么 `nn.Linear(2, 4)` 的权重形状是 `(4, 2)`？

在 PyTorch 里写 `layer = nn.Linear(in_features=2, out_features=4)`，`layer.weight.shape` 是 **`(4, 2)`** 而不是本题的 `(2, 4)`：PyTorch 按 `(out_features, in_features)` 存权重，前向计算 `X @ weight.T + bias`；Keras `Dense(4)` 的 `kernel` 则按 `(in, out)` 存成 `(2, 4)`，与本题的 $\mathbf{B}$ 相同。两种写法算出的输出都是 `(3, 4)`。PyTorch 为什么这样存、`weight.T` 为什么不复制内存，以及两种框架的完整对照，见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1。

### 3. 高维张量的批量矩阵乘法：Transformer 中的 `(B, T, d_model)`

Transformer 中一个批次有 $B$ 条文本、每条 $T$ 个 token、每个 token 是 $d_{\text{model}}$ 维向量，激活张量形状是 `(B, T, d_model)`。乘以二维权重 $\mathbf{W}_{\text{up}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 时，`@`（`matmul`）只看**最后两个维度**：

```text
X: (B, T, d_model)   @   W_up: (d_model, d_ff)   ->   H: (B, T, d_ff)
          ^                     ^
          +----------+----------+   inner: d_model == d_model
    ^  ^                                 ^
    B, T (batch dims, m = B * T)         d_ff (new width p)
```

* 逻辑上，批次维 `(B, T)` 可以并成 $m = B \times T$ 行，变成和本题一样的 $(m \times d_{\text{model}})(d_{\text{model}} \times d_{\text{ff}}) = (m \times d_{\text{ff}})$，再把 $m$ 还原回 `(B, T)`。
* **示例**：$B = 2,\ T = 8,\ d_{\text{model}} = 512$，FFN 先升维到 $d_{\text{ff}} = 2048$ 再降回 $512$（与本题 $2 \to 4$ 同为“窄到宽”）。上投影 `(2, 8, 512) @ (512, 2048) -> (2, 8, 2048)` 与下投影各 $16 \times 512 \times 2048 = 16{,}777{,}216$ 次乘加；两块权重共 $2{,}097{,}152$ 个参数，**与 $B$、$T$ 无关**，句子是 $8$ 个还是 $8192$ 个 token 都一样。
* **两侧都是高维张量**：多头注意力中 $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{B \times H \times T \times d_k}$，`Q @ K.transpose(-2, -1)` 保留批维度 `(B, H)`，只对最后两维做 `(T, d_k) @ (d_k, T) -> (T, T)`（[Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1）。

### 4. 代码实现与数值细节

```python
import numpy as np

A = np.array([[1, 2],
              [3, 4],
              [5, 6]])           # 形状 (3, 2)
B = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8]])     # 形状 (2, 4)

C = A @ B                        # 形状 (3, 4)
# [[11, 14, 17, 20],
#  [23, 30, 37, 44],
#  [35, 46, 57, 68]]

# 1. 交换顺序直接报维度不匹配错误（4 != 3）
try:
    _ = B @ A
except ValueError as err:
    print("B @ A 报错:", err)

# 2. 校验和与外积展开
assert np.array_equal(A.sum(axis=0) @ B, C.sum(axis=0))        # 列和校验: [69, 90, 111, 132]
assert np.array_equal(A @ B.sum(axis=1), C.sum(axis=1))        # 行和校验: [62, 134, 206]
assert np.array_equal(np.outer(A[:, 0], B[0, :]) + np.outer(A[:, 1], B[1, :]), C)

# 3. 秩不超过内侧维度 2
print("rank(C):", np.linalg.matrix_rank(C))                    # 输出 2（而不是 3）

# 4. 模拟高维批次 (B=2, T=3, d_in=2) @ (2, 4) -> (2, 3, 4)
X_3d = np.stack([A, A * 10], axis=0)
print("3D 批量乘法形状:", (X_3d @ B).shape)                    # (2, 3, 4)
print("np.dot 结果相同:", np.array_equal(np.dot(X_3d, B), X_3d @ B))  # True

# 5. 两边都是三维时 np.dot 与 @ 才不同
P, Q = np.ones((2, 3, 4)), np.ones((2, 4, 5))
print("@ 形状:", (P @ Q).shape, " np.dot 形状:", np.dot(P, Q).shape)  # (2, 3, 5)  (2, 3, 2, 5)
```

**硬件视角下的形状**：$(m \times n)(n \times p)$ 做 $mnp$ 次乘加、读写约 $mn + np + mp$ 个元素。$m$ 越大，权重 $\mathbf{B}$ 被复用的次数越多；$m = 1$（逐 token 生成）时退化为矩阵乘向量，速度受显存带宽限制（定量分析见 [Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。

### 5. 常见误区 (Common Pitfalls)

* **把批大小 $m$ 当作神经元数，或以为维度规则限制了每层的神经元数**：$(3, 4)$ 里的 $3$ 是样本数、$4$ 才是神经元数；维度规则只要求相邻两层的接口对齐（AI 拓展 §1）。
* **按 `(in_features, out_features)` 读 `nn.Linear.weight`**：它的形状是 `(4, 2)`，手写 `x @ layer.weight` 会因内侧 `2 != 4` 报错，应写 `x @ layer.weight.T` 或直接调用 `layer(x)`（AI 拓展 §2）。
* **在三维张量上混用 `np.dot` 与 `@`**：二维矩阵以及 `(B, T, d_in)` 乘二维 `(d_in, d_out)` 时二者相同；两边都是三维时，`@` 逐批相乘得 `(2, 3, 5)`，`np.dot` 却让左边每一行与右边所有批次的矩阵相乘，得到 `(2, 3, 2, 5)`（代码第 5 部分）。`torch.mm` 只接受二维矩阵。工程代码统一用 `@` 或 `matmul`。

---

> **核心要点 (Key Takeaway)**:  
> **矩阵乘法的形状规则 $(m \times n)(n \times p) = (m \times p)$ 让内侧相等的维度 $n$ 在点积求和中消去，外侧维度 $m$ 与 $p$ 保留为结果形状；$(3 \times 2)$ 的 $\mathbf{A}$ 乘以 $(2 \times 4)$ 的 $\mathbf{B}$ 得到 $(3 \times 4)$ 的 $\mathbf{C} = \begin{bmatrix} 11 & 14 & 17 & 20 \\ 23 & 30 & 37 & 44 \\ 35 & 46 & 57 & 68 \end{bmatrix}$，而反过来的 $\mathbf{B}\mathbf{A}$ 因 $4 \ne 3$ 没有定义。**
>
> 在“输入在左、权重在右”的批处理约定 $\mathbf{X}\mathbf{W}_{\text{row}}$ 中，左外侧 $m$ 是批大小（沿网络原样传递），右外侧 $p$ 才是这一层的神经元数（由架构自由指定），内侧 $n$ 是相邻两层必须对齐的接口维度，也把纯线性输出的秩限制在 $n$ 以内。PyTorch 的 `nn.Linear(in, out)` 把权重存为 `(out, in)`，前向执行 `X @ weight.T`。
