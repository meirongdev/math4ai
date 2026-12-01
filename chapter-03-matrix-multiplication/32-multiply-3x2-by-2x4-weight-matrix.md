# 3×2 矩阵乘以 2×4 权重矩阵：维度规则与网络形状 (Multiply 3×2 by 2×4 Weight Matrix: Dimension Rules and Layer Shapes)

[Problem 31](./31-multiply-2x2-matrices.md) 用两个 $2 \times 2$ 方阵演练了矩阵乘法 $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$。但在真实的神经网络里，参与相乘的矩阵**几乎从来不是方阵**：输入是一批样本（行数等于批大小，列数等于输入特征维数），权重矩阵的行列数则由这一层“吃进多少维、输出多少个神经元”决定。本篇把方法直接推广到两个大小不同的**矩形矩阵 (Rectangular Matrix)**：用 $3 \times 2$ 的矩阵 $\mathbf{A}$ 乘以 $2 \times 4$ 的矩阵 $\mathbf{B}$。

形状一旦不再对称，很多在方阵上容易被遮住的规律就会立刻显出来：交换顺序后 $\mathbf{B}\mathbf{A}$ 根本无法相乘；内侧维度 $n = 2$ 与左右外侧维度 $m = 3$、$p = 4$ 在神经网络中各自扮演完全不同的角色；甚至当内侧维度小于两侧时，它还会把输出矩阵的秩限制在一个更低维的子空间里。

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

把 $(m \times n)$ 乘以 $(n \times p)$ 拆成两步来读：

* **为什么内侧必须相等（$n = 2$）**：$C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$ 是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列做点积。$\mathbf{A}$ 每行有 $2$ 个数，$\mathbf{B}$ 每列也必须有 $2$ 个数，才能一一配对相乘再相加。在求和 $\sum_{k=1}^{2} A_{ik}B_{kj}$ 中，下标 $k$ 被加掉了，所以内侧维度 $2$ 在结果中**消失**。
* **为什么外侧留下来（$3 \times 4$）**：$\mathbf{A}$ 有 $m = 3$ 行可选，$\mathbf{B}$ 有 $p = 4$ 列可选，一共有 $3 \times 4 = 12$ 种“行配列”的组合，按原先行号、列号排好，就得到 $3 \times 4$ 的矩阵 $\mathbf{C}$。
* **方阵 vs. 矩形矩阵的三点差异**：
  1. **交换顺序可能直接报错**：$\mathbf{A}\mathbf{B}$ 是 $(3 \times 2)(2 \times 4)$，内侧 $2 = 2$ 可以乘；反过来 $\mathbf{B}\mathbf{A}$ 是 $(2 \times 4)(3 \times 2)$，内侧 $4 \ne 3$，**根本没有定义**。只有当 $m = p$ 时，反过来才能乘，但形状也会变成 $n \times n$ 而不再是 $m \times m$（除非 $m = n = p$）。
  2. **行长与列长不同，混用行列立刻出错**：$2 \times 2$ 方阵的行和列长度都是 $2$，手算时不小心取了 $\mathbf{B}$ 的第 $1$ 行也不会触发长度不匹配；但在本题中， $\mathbf{A}$ 每行长 $2$、$\mathbf{B}$ 每行长 $4$，误把行配行就会马上发现长度对不上。
  3. **没有行列式与迹**：行列式和迹只对方阵定义（[Problem 31](./31-multiply-2x2-matrices.md) 概念入门 §1、Problem 31 Step 8–9）。对矩形矩阵做手算校验，依靠的是列和校验、行和校验与外积展开（Step 7）。

### 2. “输入 × 权重”的批处理约定：三个维度的不同分工

[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1 采用的是数学教材常见的**列样本约定**：权重矩阵 $\mathbf{W}$ 在左，输入批 $\mathbf{X}_{\text{col}}$ 每列放一个样本，算 $\mathbf{W}\mathbf{X}_{\text{col}}$。而在深度学习框架（NumPy、TensorFlow/Keras 以及转置之后的 PyTorch）中，最常用的是**行样本（批优先）约定**：把一批输入放在左边、权重矩阵放在右边，计算 $\mathbf{C} = \mathbf{X}\mathbf{W}_{\text{row}}$。

把本题的 $\mathbf{A}$ ($3 \times 2$) 看作一批输入 $\mathbf{X}$、$\mathbf{B}$ ($2 \times 4$) 看作权重矩阵 $\mathbf{W}_{\text{row}}$，三个维度 $(m, n, p) = (3, 2, 4)$ 的分工如下：

| 维度 | 位置 | 本题取值 | 在 $\mathbf{X}\mathbf{W}_{\text{row}}$ 中的含义 | 层间传递时会怎样 |
| --- | --- | --- | --- | --- |
| $m$ | 左侧外维度 | $3$ | **批大小 (Batch Size)** $N$：$\mathbf{A}$ 的每行是一个 $2$ 维输入样本 | 原样传给下一层，不变 |
| $n$ | 内侧维度 | $2$ | **输入特征数** $d_{\text{in}}$：每个样本有 $2$ 个特征，每个神经元也有 $2$ 个权重 | 在点积求和中消去，必须与上一层输出一致 |
| $p$ | 右侧外维度 | $4$ | **输出神经元数** $d_{\text{out}}$：$\mathbf{B}$ 的每列是一个神经元的权重向量 | 成为输出 $\mathbf{C}$ 的列数，也是下一层的 $d_{\text{in}}$ |

这样排开后，输出矩阵 $\mathbf{C} \in \mathbb{R}^{3 \times 4}$ 的含义非常直观：

* **第 $i$ 行 $\mathbf{C}_{i,:}$**：第 $i$ 个样本经过这 $4$ 个神经元后的 $4$ 维预激活向量；
* **第 $j$ 列 $\mathbf{C}_{:,j}$**：第 $j$ 个神经元对这 $3$ 个样本分别打出的分数，这正是 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §1 讲的 $\mathbf{X}\mathbf{w}_j$；
* **元素 $C_{ij}$**：第 $i$ 个样本与第 $j$ 个神经元的权重向量 $\mathbf{B}_{:,j}$ 的点积。

两种约定只是同一张表转了个身：由乘积的转置规则（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1），

$$\big(\mathbf{X}\mathbf{W}_{\text{row}}\big)^T = \mathbf{W}_{\text{row}}^T\mathbf{X}^T = \mathbf{W}_{\text{col}}\mathbf{X}_{\text{col}}$$

左乘（列样本）与右乘（行样本）算出的 $12$ 个数完全相同，只是行列互换（Step 8）。

### 3. 内侧维度也是“秩的瓶颈”：为什么 (3 × 2)(2 × 4) 的秩不超过 2

由 [Problem 31](./31-multiply-2x2-matrices.md) Step 7 的外积展开，$\mathbf{A}\mathbf{B}$ 可以写成内侧维度 $n = 2$ 个外积之和：

$$\mathbf{A}\mathbf{B} = \mathbf{A}_{:,1}\mathbf{B}_{1,:} + \mathbf{A}_{:,2}\mathbf{B}_{2,:}$$

每个外积都是秩不超过 $1$ 的矩阵，因此相加之后**矩阵的秩满足上界**：

$$\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min\big(\operatorname{rank}(\mathbf{A}),\,\operatorname{rank}(\mathbf{B})\big) \le \min(m, n, p)$$

一般一个 $3 \times 4$ 的矩阵秩最高可以是 $3$；但只要它是由 $(3 \times 2)$ 乘以 $(2 \times 4)$ 得到的，它的秩就**至多是 $2$**。几何上看：

* **按行看**（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §2 的行视角）：$\mathbf{C}$ 的 $3$ 行都是 $\mathbf{B}$ 的**那 $2$ 行**的线性组合，所以 $3$ 个 $4$ 维输出向量全部落在 $\mathbb{R}^4$ 里的同一个 $2$ 维平面内；
* **按列看**：$\mathbf{C}$ 的 $4$ 列都是 $\mathbf{A}$ 的**那 $2$ 列**的线性组合，所以 $4$ 个 $3$ 维列向量也全部落在 $\mathbb{R}^3$ 里的同一个 $2$ 维平面内。

在神经网络中这意味着：把 $2$ 维输入线性升维到 $4$ 维（$2 \to 4$），在加上偏置和**非线性激活函数**之前，这 $4$ 个输出通道其实只有 $2$ 个独立自由度；反过来，若把高维空间先压到小维度再展开（如 $D \to r \to D$ 的瓶颈层或 LoRA，见 [Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §4），正是主动利用内侧维度 $r$ 来控制秩与参数量。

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

按行写成代码列表为 `A = [[1, 2], [3, 4], [5, 6]]` 与 `B = [[1, 2, 3, 4], [5, 6, 7, 8]]`。若把 $\mathbf{A}$ 视作 $3$ 个 $2$ 维输入样本、$\mathbf{B}$ 视作 $2 \to 4$ 的权重矩阵，则 $m=3,\ n=2,\ p=4$。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “将 $\mathbf{A}$（$3 \times 2$）乘以 $\mathbf{B}$（$2 \times 4$）” | 计算 $\mathbf{C} = \mathbf{A}\mathbf{B}$，注意顺序不能写成 $\mathbf{B}\mathbf{A}$ | 先检查内侧维度是否匹配，再按行配列逐项求点积（Step 1–5） |
| “用 $(m \times n)(n \times p) = (m \times p)$ 核对输出形状” | $m=3,\ n=2,\ p=4$，内侧 $2=2$ 消去，外侧 $3 \times 4$ 保留 | 确定结果共有 $3$ 行 $4$ 列（$12$ 个元素），再逐行填满（Step 2–6） |
| “权重矩阵（$2 \times 4$）” | 对应行样本约定 $\mathbf{X}\mathbf{W}_{\text{row}}$：$2$ 个输入特征映射到 $4$ 个输出神经元 | 算完后用校验和、外积展开与秩检查验算（Step 7–8） |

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

* **把 $\mathbf{C}$ 放在 $\mathbf{A}$ 的右边、$\mathbf{B}$ 的下方**：$\mathbf{A}$ 有几行（$3$ 行），$\mathbf{C}$ 就有几行；$\mathbf{B}$ 有几列（$4$ 列），$\mathbf{C}$ 就有几列。
* **每个 $C_{ij}$ 都在“$\mathbf{A}$ 的第 $i$ 行”与“$\mathbf{B}$ 的第 $j$ 列”的交叉点**：例如最右下角的 $C_{34} = 68$，向左看是 $\mathbf{A}_{3,:} = [5, 6]$，向上看是 $\mathbf{B}_{:,4} = [4, 8]$，$5 \times 4 + 6 \times 8 = 20 + 48 = 68$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 检查形状是否相容**

$$\mathbf{A}\text{ 的形状为 } 3 \times \mathbf{2}, \qquad \mathbf{B}\text{ 的形状为 } \mathbf{2} \times 4$$

$\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数（内侧维度 $2 = 2$ $\checkmark$），每组点积都是 $2$ 维向量配 $2$ 维向量，因此 $\mathbf{A}\mathbf{B}$ 有定义。注意如果反过来算 $\mathbf{B}\mathbf{A}$，内侧维度分别是 $4$ 和 $3$（$4 \ne 3$），无法相乘。

**Step 2: 确定输出形状与计算量**

消去内侧维度 $n = 2$，留下外侧维度 $m = 3$ 与 $p = 4$：

$$(3 \times 2)\,(2 \times 4) = (3 \times 4)$$

结果矩阵 $\mathbf{C}$ 共有 $3 \times 4 = 12$ 个元素，需要做 $12$ 次 $2$ 维点积，总计 $3 \times 2 \times 4 = 24$ 次乘法与 $3 \times 4 \times (2 - 1) = 12$ 次加法（即 $24$ 次乘加，约 $48$ FLOPs，见 [Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2）。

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

观察每行和每列都有清晰的等差规律：每往右一列，固定加 $[1 + 2,\ 3 + 4,\ 5 + 6]^T = [3, 7, 11]^T$（因为 $\mathbf{B}$ 的每一列比前一列多 $[1, 1]^T$）；每往下一行，固定加 $[2(1)+2(5),\ 2(2)+2(6),\ 2(3)+2(7),\ 2(4)+2(8)] = [12, 16, 20, 24]$（因为 $\mathbf{A}$ 的每一行比前一行多 $[2, 2]$）。

**Step 7（补充）: 校验和、外积展开与秩的验证**

矩形矩阵没有行列式，可以用 [Problem 31](./31-multiply-2x2-matrices.md) Step 7–8 中的**校验和**与**外积展开**交叉核对：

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

* 直接把 $\mathbf{A}$ 和 $\mathbf{B}$ 调换，写成 $\mathbf{B}\mathbf{A}$，形状变成 $(2 \times \mathbf{4})(\mathbf{3} \times 2)$：内侧 $4 \ne 3$，**不能相乘**。
* 如果把两个矩阵**既调换顺序、又各自转置**，形状就变成 $(4 \times \mathbf{2})(\mathbf{2} \times 3) = (4 \times 3)$：

$$\mathbf{B}^T\mathbf{A}^T = \begin{bmatrix} 1 & 5 \\ 2 & 6 \\ 3 & 7 \\ 4 & 8 \end{bmatrix}\begin{bmatrix} 1 & 3 & 5 \\ 2 & 4 & 6 \end{bmatrix} = \begin{bmatrix} 11 & 23 & 35 \\ 14 & 30 & 46 \\ 17 & 37 & 57 \\ 20 & 44 & 68 \end{bmatrix} = \mathbf{C}^T$$

这正是矩阵乘积的转置法则 $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$：当 $\mathbf{A}$ 是 $(N \times d_{\text{in}})$ 的行样本批、$\mathbf{B}$ 是 $(d_{\text{in}} \times d_{\text{out}})$ 的权重矩阵时，列样本约定 $\mathbf{W}_{\text{col}}\mathbf{X}_{\text{col}}$ 算出的正好就是这个 $4 \times 3$ 的 $\mathbf{C}^T$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 在神经网络中追踪多层形状：维度规则真正约束了什么？

很多人初学维度规则时，会以为“外侧维度决定了每层能有多少个神经元”。这其实把**批维度**和**网络宽度**混在了一起。让我们把本题的 $(3 \times 2)(2 \times 4) = (3 \times 4)$ 放进一个三层全连接网络（MLP），实际追踪一次张量形状、参数量与计算量：

设批大小 $N = 3$、输入特征 $d_0 = 2$，各层输出宽度依次选为 $d_1 = 4$、$d_2 = 3$、$d_3 = 1$（忽略激活函数与偏置对形状的影响）：

| 层 | 输入形状 | 权重形状 $\mathbf{W}_l$ | 偏置形状 $\mathbf{b}_l$ | 输出形状 | 权重 + 偏置参数量 | 本层乘加数 (MACs) |
| --- | --- | --- | --- | --- | --- | --- |
| 第 1 层（本题） | $(3, 2)$ | $(2, 4)$ | $(4,)$ | $(3, 4)$ | $2 \times 4 + 4 = 12$ | $3 \times 2 \times 4 = 24$ |
| 第 2 层 | $(3, 4)$ | $(4, 3)$ | $(3,)$ | $(3, 3)$ | $4 \times 3 + 3 = 15$ | $3 \times 4 \times 3 = 36$ |
| 第 3 层 | $(3, 3)$ | $(3, 1)$ | $(1,)$ | $(3, 1)$ | $3 \times 1 + 1 = 4$ | $3 \times 3 \times 1 = 9$ |
| 合计 | — | — | — | $(3, 1)$ | $31$ | $69$（约 $138$ FLOPs） |

这张表清楚地说明了维度规则到底约束了什么、又没有约束什么：

1. **左外侧维度 $m = 3$ 是批大小，不是神经元数**：从头到尾每一层的输出第一维都是 $3$，表示 $3$ 个样本各自独立向前传播（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §2）。网络设计者并不靠它决定神经元数量。
2. **每层的神经元数 $d_l$ 可以自由选择**：第 1 层选 $4$、第 2 层选 $3$、第 3 层选 $1$——每一层想放多少个神经元都可以（仅受任务需要、算力与显存限制），维度规则不会把 $d_l$ 卡死。
3. **维度规则真正约束的是“相邻两层的接口必须对齐”**：一旦第 1 层把输出宽度定成 $4$，第 2 层的权重矩阵第一维就**必须**是 $4$；一旦第 2 层输出 $3$，第 3 层输入就**必须**是 $3$。换句话说，**前一层的右侧外维度，必须等于下一层的内侧维度**。
4. **偏置靠广播加上，不改变形状**：$\mathbf{b}_1 \in \mathbb{R}^4$ 与神经元数相同，通过广播（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）加到 $(3, 4)$ 的每一行上，输出仍是 $(3, 4)$。参数量只由 $d_{\text{in}}$ 与 $d_{\text{out}}$ 决定（$d_{\text{in}}d_{\text{out}} + d_{\text{out}}$），与批大小 $N$ 无关；计算量 $N d_{\text{in}} d_{\text{out}}$ 则与批大小 $N$ 成正比。

另外不要忘记：如果在第 1 层（$2 \to 4$）和第 2 层（$4 \to 3$）之间**不放非线性激活函数**（如 ReLU、GELU），由结合律 $(\mathbf{X}\mathbf{W}_1)\mathbf{W}_2 = \mathbf{X}(\mathbf{W}_1\mathbf{W}_2)$（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3），两层会坍塌成一个等效的 $(2 \times 3)$ 矩阵（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §2），而且中间虽然先扩到 $4$ 维，它的秩依然被外侧较小的 $2$ 卡住。只有在中间加上非线性激活函数，升到 $4$ 维才有实际意义。

### 2. PyTorch vs. TensorFlow/Keras：为什么 `nn.Linear(2, 4)` 的权重形状是 `(4, 2)`？

如果读者对照本题在 PyTorch 里写 `layer = nn.Linear(in_features=2, out_features=4)`，打印 `layer.weight.shape` 时往往会惊讶地发现：它不是 `(2, 4)`，而是 **`(4, 2)`**！

两大主流框架在“数学怎么算”上完全一致，但在“权重矩阵怎么存”上正好互为转置：

| 框架与层 | 权重参数的名字与存储形状 | 前向传播时的运算 | 输入 `(3, 2)` 时的输出形状 |
| --- | --- | --- | --- |
| 本题（行样本直接右乘） | $\mathbf{B}$：`(2, 4)` | `A @ B` | `(3, 4)` |
| TensorFlow / Keras `Dense(4)` | `kernel`：`(2, 4)` | `X @ kernel + bias` | `(3, 4)` |
| PyTorch `nn.Linear(2, 4)` | `weight`：`(4, 2)` | `X @ weight.T + bias` | `(3, 4)` |

PyTorch 之所以把 `weight` 存成 `(out_features, in_features) = (4, 2)`，有两个工程与数学原因：

* **每个神经元的权重在内存里连续**：在行优先存储下，`(4, 2)` 的第 $j$ 行就是第 $j$ 个神经元的完整权重向量，相邻存放；而 `(2, 4)` 里第 $j$ 个神经元的权重分布在每行的第 $j$ 列，内存不连续。
* **与列向量数学公式统一**：在数学书的列向量约定 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 中，$\mathbf{W}$ 本身就是 `(out_features, in_features)`（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。前向时算 `X @ weight.T`（等价于 $(\mathbf{W}\mathbf{X}^T)^T$），底层 BLAS / cuBLAS 库支持直接传 `transb=True` 标志完成转置乘法，不需要真的在显存里复制一份转置后的矩阵。

### 3. 高维张量的批量矩阵乘法：Transformer 中的 `(B, T, d_model)`

真实的深度学习输入常常不止两个维度。例如 Transformer 中，一个批次有 $B$ 条文本、每条有 $T$ 个 token、每个 token 是 $d_{\text{model}}$ 维向量，激活张量 $\mathbf{X}$ 的形状是三维的 `(B, T, d_model)`。

用三维张量乘以二维权重矩阵 $\mathbf{W}_{\text{up}} \in \mathbb{R}^{d_{\text{model}} \times d_{\text{ff}}}$ 时，`@`（`matmul`）仍然只看**最后两个维度**：

```text
X: (B, T, d_model)   @   W_up: (d_model, d_ff)   ->   H: (B, T, d_ff)
          ^                     ^
          +----------+----------+   inner: d_model == d_model
    ^  ^                                  ^
    B, T (batch dims, m = B * T)          d_ff (new width p)
```

* 在逻辑上，前面所有批次维 `(B, T)` 可以并成一行长 $m = B \times T$ 的大矩阵，变成和本题一模一样的 $(m \times d_{\text{model}})(d_{\text{model}} \times d_{\text{ff}}) = (m \times d_{\text{ff}})$，再把 $m$ 还原回 `(B, T)`。
* **示例**：设 $B = 2,\ T = 8,\ d_{\text{model}} = 512$，Transformer FFN 层先把特征从 $512$ 升维到 $d_{\text{ff}} = 2048$，再降回 $512$（与本题 $2 \to 4$ 的“窄到宽”映射如出一辙）：
  * 上投影：`(2, 8, 512) @ (512, 2048) -> (2, 8, 2048)`，计算量 $16 \times 512 \times 2048 = 16{,}777{,}216$ 次乘加；
  * 激活后下投影：`(2, 8, 2048) @ (2048, 512) -> (2, 8, 512)`，同样 $16{,}777{,}216$ 次乘加。
  * 两块权重共 $2 \times 512 \times 2048 = 2{,}097{,}152$ 个参数，**与 $B$ 和 $T$ 无关**：不管输入句子是 $8$ 个 token 还是 $8192$ 个 token，权重形状始终只看特征维度 $(d_{\text{in}}, d_{\text{out}})$。
* **对照注意力分数 $\mathbf{Q}\mathbf{K}^T$**：当左、右两侧都是高维张量时（如多头注意力中 $\mathbf{Q}, \mathbf{K} \in \mathbb{R}^{B \times H \times T \times d_k}$），`Q @ K.transpose(-2, -1)` 保留相同的批维度 `(B, H)`，只对最后两维做 `(T, d_k) @ (d_k, T) -> (T, T)`（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1）。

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
```

在 PyTorch 中对照验证 `nn.Linear(2, 4)` 的转置存储：

```python
import torch
import torch.nn as nn

layer = nn.Linear(2, 4, bias=False)
print("nn.Linear weight shape:", layer.weight.shape)  # torch.Size([4, 2])
with torch.no_grad():
    layer.weight.copy_(torch.tensor(B, dtype=torch.float32).T)
x = torch.tensor(A, dtype=torch.float32)
print(layer(x).shape)  # torch.Size([3, 4])，数值与 C 完全相同
```

**数值与硬件视角下的形状**：计算一次 $(m \times n)(n \times p)$ 需要做 $mnp$ 次乘加，需要读写的元素总量约为 $mn + np + mp$。算术强度（每字节读取对应的计算次数，见 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §1）随 $m$ 增大而快速上升：当 $m = 1$（逐 token 自回归生成）时，$(1 \times n)(n \times p)$ 退化为矩阵乘向量，几乎每读一次权重只用一次，受限于显存带宽；当 $m$ 足够大（预填充或大批量训练）时，权重矩阵 $\mathbf{B}$ 在片上高速缓存中被复用 $m$ 次，GPU Tensor Core 才能跑满算力。

### 5. 常见误区 (Common Pitfalls)

* **误把批大小 $m$ 当作神经元数**：在 $\mathbf{X}\mathbf{W}$ 中，输出形状 $(3, 4)$ 里的 $3$ 是样本数、$4$ 才是本层神经元数。哪怕把批大小从 $3$ 改成 $64$，网络结构与参数量也一点没变。
* **以为“维度规则限制了每层能有多少个神经元”**：维度规则从不限制单层能放几个神经元；它只要求“第 $l$ 层的输出宽度 $=$ 第 $l+1$ 层的输入宽度”。
* **以为 $\mathbf{A}\mathbf{B}$ 能乘，反过来 $\mathbf{B}\mathbf{A}$ 也能乘**：只有当 $m = p$ 时反过来才合法；本题 $3 \ne 4$，`B @ A` 直接触发 `ValueError`。
* **直接按 `(in_features, out_features)` 去读 PyTorch 的 `nn.Linear.weight`**：PyTorch 把权重存成 `(out_features, in_features)`，即 `(4, 2)` 而非 `(2, 4)`；手写 `x @ layer.weight` 会因为内侧 `2 != 4` 报错，必须写成 `x @ layer.weight.T` 或直接调用 `layer(x)`。
* **忽略内侧维度造成的信息瓶颈**：只要线性相乘经过一个更窄的内侧维度 $n < \min(m, p)$，不管外侧宽度 $p$ 设得多大，输出的秩都不会超过 $n$；没有非线性激活函数的多层线性扩维无法真正增加自由度。
* **在 `np.dot` 与 `@` 上踩三维张量的坑**：对二维矩阵 `np.dot(A, B)` 等价于 `A @ B`；但对于三维张量 `(B, T, d_in)` 与 `(d_in, d_out)`，`A @ B` 逐批相乘，而早期的 `np.dot` 和 `torch.mm` 行为不同，工程代码应统一使用 `@` 或 `matmul`。

### 6. 术语加油站 (Terminology Glossary)

* **矩形矩阵 / 非方阵 (Rectangular Matrix)**：行数与列数可以不等的 $m \times n$ 矩阵；非方阵没有迹与行列式，交换乘法顺序时可能连形状都不相容。
* **形状相容 (Shape Compatibility)**：$\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数时 $\mathbf{A}\mathbf{B}$ 才有定义，$(m \times n)(n \times p)$ 得到 $m \times p$。
* **批维度 (Batch Dimension)**：高维张量中位于最后两维之前的维度（如 `(B, T)`）；在 `matmul` / `@` 中这些维度按批并行保留，不参与内侧点积求和。
* **秩的上界 / 信息瓶颈 (Rank Bottleneck)**：$\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min(m, n, p)$；当内侧维度 $n$ 较小时，输出矩阵的所有行或列都会被限制在一个至多 $n$ 维的子空间中。
* **行样本约定 vs. 列样本约定**：行样本约定把输入按行排在左边（$\mathbf{X}\mathbf{W}_{\text{row}}$，如本题与 Keras），列样本约定把输入按列排在右边（$\mathbf{W}_{\text{col}}\mathbf{X}_{\text{col}}$），两者互为转置。

---

> **核心要点 (Key Takeaway)**:  
> **矩阵乘法的形状规则 $(m \times n)(n \times p) = (m \times p)$ 让内侧相等的维度 $n$ 在点积求和中消去，外侧维度 $m$ 与 $p$ 保留为结果形状；$(3 \times 2)$ 的 $\mathbf{A}$ 乘以 $(2 \times 4)$ 的 $\mathbf{B}$ 得到 $(3 \times 4)$ 的 $\mathbf{C} = \begin{bmatrix} 11 & 14 & 17 & 20 \\ 23 & 30 & 37 & 44 \\ 35 & 46 & 57 & 68 \end{bmatrix}$，而反过来的 $\mathbf{B}\mathbf{A}$ 因 $4 \ne 3$ 没有定义。**
>
> 在“输入在左、权重在右”的批处理约定 $\mathbf{X}\mathbf{W}_{\text{row}}$ 中，三个维度分工明确：左外侧 $m$ 是批大小（沿网络原样传递），右外侧 $p$ 才是这一层的神经元数（由架构自由指定），内侧 $n$ 则是相邻两层必须严格对齐的接口维度——同时也会把纯线性输出矩阵的秩限制在不超过 $n$。编写 PyTorch 代码时还须留意：`nn.Linear(in, out)` 在内存中把权重存为转置后的 `(out, in)`，前向时等价于执行 `X @ weight.T`。
