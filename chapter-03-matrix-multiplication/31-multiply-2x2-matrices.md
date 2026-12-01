# 2×2 矩阵相乘：行乘列的点积 (Multiply 2×2 Matrices: Row-by-Column Dot Products)

第 2 章以点积为主角：一个神经元的加权求和是一次点积（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)），同一个权重扫过一批输入是 $\mathbf{z} = \mathbf{X}\mathbf{w}$（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)），一个输入同时送进多个神经元是 $\mathbf{z} = \mathbf{W}\mathbf{x}$（[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)）。从本章开始，矩阵乘法 (Matrix Multiplication) 成为主角（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 已提前给出它的规则）。

如果说点积是一个神经元内部的运算，矩阵乘法就是一整层神经元的运算：把一层的权重叠成矩阵，把一批输入也叠成矩阵，两者相乘，就一次写出了这一层对整批输入的全部点积。全连接层、注意力中的 $\mathbf{Q}\mathbf{K}^T$、经 `im2col` 展开后的卷积（[Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md)），在 GPU 上都归结为这一种运算。

本章的核心规则：

$$(m \times n)\,(n \times p) = (m \times p), \qquad C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$$

即**结果中的每个元素都是一次点积**。本篇用 $2 \times 2$ 的例子把这条规则算熟，并说明矩阵乘法为什么要这样定义。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 矩阵：按行和列排好的一张数表

* **形状 (Shape)**：$m$ 行 $n$ 列的矩阵 (Matrix) 记作 $\mathbf{A} \in \mathbb{R}^{m \times n}$，读作“$m$ 乘 $n$ 的矩阵”，**先说行数，再说列数**。行数与列数相等的矩阵叫**方阵 (Square Matrix)**，本题的 $\mathbf{A}$、$\mathbf{B}$ 都是 $2 \times 2$ 的方阵。迹与行列式只对方阵定义（Step 8–9 用到）。
* **元素 (Entry)**：$A_{ij}$ 是第 $i$ 行、第 $j$ 列的那个数，下标同样先行后列。对 $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$，$A_{12} = 2$（第 1 行第 2 列），$A_{21} = 3$（第 2 行第 1 列）。
* **行与列**：沿用 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 的记号，$\mathbf{A}_{i,:}$ 表示第 $i$ 行，$\mathbf{A}_{:,j}$ 表示第 $j$ 列，冒号表示“这一维全取”。本题 $\mathbf{A}_{1,:} = [1, 2]$，$\mathbf{A}_{:,1} = [1, 3]$。
* **代码里的写法**：嵌套列表 `[[1, 2], [3, 4]]` **按行**书写，每个小列表是一行；NumPy 与 PyTorch 默认也按行连续存放，称为**行优先 (Row-Major)** 存储。
* **向量是特殊的矩阵**：本仓库默认向量是列向量，即 $n \times 1$ 的矩阵；它的转置 $\mathbf{x}^T$ 是 $1 \times n$ 的行向量（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）。所以点积 $\mathbf{a}^T\mathbf{b}$ 就是 $(1 \times n)(n \times 1) = (1 \times 1)$ 的矩阵乘法，结果是一个数。

### 2. 从矩阵乘向量到矩阵乘矩阵：定义从哪里来

[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3 已经讲过矩阵乘向量：$\mathbf{A}\mathbf{x}$ 的第 $i$ 个分量，是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{x}$ 的点积。矩阵乘矩阵只多走一步：**把 $\mathbf{B}$ 看成并排放着的 $p$ 个列向量，让 $\mathbf{A}$ 分别乘每一列，再把结果按原来的顺序并排放好**：

$$\mathbf{A}\mathbf{B} = \mathbf{A}\begin{bmatrix} \mathbf{B}_{:,1} & \mathbf{B}_{:,2} & \cdots & \mathbf{B}_{:,p} \end{bmatrix} = \begin{bmatrix} \mathbf{A}\mathbf{B}_{:,1} & \mathbf{A}\mathbf{B}_{:,2} & \cdots & \mathbf{A}\mathbf{B}_{:,p} \end{bmatrix}$$

结果的第 $j$ 列是 $\mathbf{A}\mathbf{B}_{:,j}$，它的第 $i$ 个分量又是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}_{:,j}$ 的点积。合起来就是逐元素的公式：

$$C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j} = \sum_{k=1}^{n} A_{ik}B_{kj}$$

**为什么偏偏这样定义？** 因为这样定义，“连续做两次矩阵乘向量”就能合并成“乘一个矩阵”。设先算 $\mathbf{y} = \mathbf{B}\mathbf{x}$，再算 $\mathbf{z} = \mathbf{A}\mathbf{y}$：

* 由 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3 的列视角，$\mathbf{B}\mathbf{x} = x_1\mathbf{B}_{:,1} + x_2\mathbf{B}_{:,2} + \cdots + x_p\mathbf{B}_{:,p}$；
* $\mathbf{A}\mathbf{y}$ 的每个分量都是点积，点积对加法满足分配律、数乘可以提出（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5），所以 $\mathbf{A}$ 可以逐项作用：

$$\mathbf{A}(\mathbf{B}\mathbf{x}) = x_1\,\mathbf{A}\mathbf{B}_{:,1} + \cdots + x_p\,\mathbf{A}\mathbf{B}_{:,p} = \begin{bmatrix} \mathbf{A}\mathbf{B}_{:,1} & \cdots & \mathbf{A}\mathbf{B}_{:,p} \end{bmatrix}\mathbf{x} = (\mathbf{A}\mathbf{B})\mathbf{x}$$

第二个等号再次用到列视角：以 $x_j$ 为系数组合各列，就是矩阵乘向量。也就是说，**$\mathbf{A}\mathbf{B}$ 正是“先做 $\mathbf{B}$、再做 $\mathbf{A}$”这两步合成的那一个矩阵**。所以 $\mathbf{A}\mathbf{B}\mathbf{x}$ 要从右往左读：离 $\mathbf{x}$ 最近的 $\mathbf{B}$ 先作用。神经网络中两个线性层叠在一起，就是这种合成（AI 拓展 §3）。

### 3. 形状规则：内侧相等，外侧留下

由 $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$，做点积的两个向量必须一样长：$\mathbf{A}$ 的一行有 $n$ 个数（$\mathbf{A}$ 的列数），$\mathbf{B}$ 的一列也必须有 $n$ 个数（$\mathbf{B}$ 的行数）。

```text
  (m x n) @ (n x p)  ->  (m x p)
       ^     ^
       +-----+                 <- 内侧：必须相等，在求和中被消掉
   ^             ^
   m             p             <- 外侧：留下来，成为结果的形状
```

* **能不能乘**：看内侧的两个数是否相等。$(2 \times 3)(3 \times 4)$ 可以乘，结果是 $2 \times 4$；$(2 \times 3)(2 \times 3)$ 不能乘，因为 $\mathbf{A}$ 的一行有 $3$ 个数，$\mathbf{B}$ 的一列只有 $2$ 个数，无法逐一配对。
* **结果多大**：$\mathbf{A}$ 有几行，$\mathbf{C}$ 就有几行；$\mathbf{B}$ 有几列，$\mathbf{C}$ 就有几列。内侧的 $n$ 在求和 $\sum_k$ 中被消掉了。
* **要算多少**：$\mathbf{C}$ 有 $m \cdot p$ 个元素，每个元素是一次长度为 $n$ 的点积，共 $mnp$ 次乘法、$mp(n - 1)$ 次加法，通常记作 $mnp$ 次乘加、约 $2mnp$ FLOPs（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。本题 $m = n = p = 2$：$4$ 次点积、$8$ 次乘法。$d \times d$ 方阵相乘的计算量随 $d^3$ 增长，$d$ 翻倍就变为 $8$ 倍。
* **交换顺序可能连形状都变**：$(2 \times 3)(3 \times 2)$ 得 $2 \times 2$，$(3 \times 2)(2 \times 3)$ 却得 $3 \times 3$；$(2 \times 3)(3 \times 4)$ 能乘，反过来的 $(3 \times 4)(2 \times 3)$ 根本不能乘。即使两个都是同样大小的方阵、形状不变，结果一般也不同（Step 9）。

---

## 数学符号说明 (Notation)

- **矩阵 (Matrix)**: $\mathbf{A} \in \mathbb{R}^{m \times n}$，$m$ 行 $n$ 列；本题 $\mathbf{A}, \mathbf{B}, \mathbf{C} \in \mathbb{R}^{2 \times 2}$
- **矩阵元素 (Matrix Entry)**: $A_{ij}$，第 $i$ 行第 $j$ 列的数（先行后列）
- **行与列 (Row / Column)**: $\mathbf{A}_{i,:}$ 为第 $i$ 行，$\mathbf{A}_{:,j}$ 为第 $j$ 列（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **矩阵乘法 (Matrix Multiplication)**: $\mathbf{C} = \mathbf{A}\mathbf{B}$，$C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj}$；代码中写作 `A @ B`
- **转置 (Transpose)**: $(\mathbf{A}^T)_{ij} = A_{ji}$，行列互换（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）
- **外积 (Outer Product)**: $\mathbf{a}\mathbf{b}^T$，第 $(i,j)$ 个元素为 $a_ib_j$ 的矩阵（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)）
- **全 1 向量 (All-Ones Vector)**: $\mathbf{1}$；$\mathbf{1}^T\mathbf{A}$ 是各列之和，$\mathbf{A}\mathbf{1}$ 是各行之和（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)）
- **单位矩阵 (Identity Matrix)**: $\mathbf{I}$，主对角线为 $1$、其余为 $0$ 的方阵，$\mathbf{A}\mathbf{I} = \mathbf{I}\mathbf{A} = \mathbf{A}$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **行列式 (Determinant)**: $\det\begin{bmatrix} a & b \\ c & d \end{bmatrix} = ad - bc$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **迹 (Trace)**: $\operatorname{tr}(\mathbf{A}) = \sum_i A_{ii}$，方阵主对角线元素之和

---

## 实践练习 (Problem 31)

### 2×2 矩阵相乘 (Multiply 2×2 Matrices)

**难度等级**: Beginner (初学者)  
**核心概念**: 行乘列的点积 (Row-by-column dot products)

#### 问题描述 (Problem Statement)

手算矩阵 $\mathbf{A}$ 与 $\mathbf{B}$ 的乘积 $\mathbf{C} = \mathbf{A}\mathbf{B}$：对每个元素 $C_{ij}$，取 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列做点积。

#### 给定数值 (Given Values)

$$\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}, \qquad \mathbf{B} = \begin{bmatrix} 5 & 6 \\ 7 & 8 \end{bmatrix}$$

在代码中按行写作 `A = [[1, 2], [3, 4]]`、`B = [[5, 6], [7, 8]]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “乘积 $\mathbf{C} = \mathbf{A}\mathbf{B}$，对每个 $C_{ij}$ 做点积” | $(2 \times 2)(2 \times 2)$ 内侧相等，结果 $2 \times 2$；$C_{ij} = \sum_k A_{ik}B_{kj}$，共 $4$ 次二维点积 | 逐个元素计算（Step 1–4），按位置填回矩阵（Step 5） |
| “手算” | 手算容易出错（如误取 $\mathbf{B}$ 的行），最好有独立的核对方法 | 用列视角、行视角、外积之和与校验和验算（Step 6–8） |

#### 计算示意图 (Computation Diagram)

```text
                        col 1   col 2
                          |       |
                          v       v
                  B = [   5       6   ]
                      [   7       8   ]

             A              C = A B
row 1 -> [ 1   2 ]    [  19      22   ]
row 2 -> [ 3   4 ]    [  43      50   ]
```

* $\mathbf{C}$ 画在 $\mathbf{A}$ 的右边、$\mathbf{B}$ 的下方：每个 $C_{ij}$ 恰好位于“$\mathbf{A}$ 的第 $i$ 行向右延伸”与“$\mathbf{B}$ 的第 $j$ 列向下延伸”的交叉点。
* 例如 $C_{21} = 43$：向左看是 $\mathbf{A}$ 的第 2 行 $[3, 4]$，向上看是 $\mathbf{B}$ 的第 1 列 $[5, 7]$，$3 \times 5 + 4 \times 7 = 43$（Step 3）。
* 行与列在交叉点逐一配对，所以二者必须一样长，这就是“内侧相等”。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: $C_{11}$ = 第 1 行 · 第 1 列**

$$C_{11} = \mathbf{A}_{1,:}\cdot\mathbf{B}_{:,1} = [1, 2]\cdot[5, 7] = 1 \times 5 + 2 \times 7 = 5 + 14 = 19$$

**Step 2: $C_{12}$ = 第 1 行 · 第 2 列**

$$C_{12} = \mathbf{A}_{1,:}\cdot\mathbf{B}_{:,2} = [1, 2]\cdot[6, 8] = 1 \times 6 + 2 \times 8 = 6 + 16 = 22$$

**Step 3: $C_{21}$ = 第 2 行 · 第 1 列**

$$C_{21} = \mathbf{A}_{2,:}\cdot\mathbf{B}_{:,1} = [3, 4]\cdot[5, 7] = 3 \times 5 + 4 \times 7 = 15 + 28 = 43$$

**Step 4: $C_{22}$ = 第 2 行 · 第 2 列**

$$C_{22} = \mathbf{A}_{2,:}\cdot\mathbf{B}_{:,2} = [3, 4]\cdot[6, 8] = 3 \times 6 + 4 \times 8 = 18 + 32 = 50$$

**Step 5: 按位置填回矩阵**

$$\mathbf{C} = \mathbf{A}\mathbf{B} = \begin{bmatrix} C_{11} & C_{12} \\ C_{21} & C_{22} \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$$

一共做了 $4$ 次二维点积：$8$ 次乘法、$4$ 次加法 $\checkmark$。注意填写的位置：$C_{12} = 22$ 在第 1 行第 2 列，$C_{21} = 43$ 在第 2 行第 1 列，不要填反。

**Step 6（补充）: 列视角与行视角：换一种分组重算**

同样的 $8$ 次乘法，可以按不同的方式分组。

*列视角*：$\mathbf{C}$ 的第 $j$ 列是 $\mathbf{A}\mathbf{B}_{:,j}$（概念入门 §2），即以 $\mathbf{B}_{:,j}$ 的分量为系数，对 $\mathbf{A}$ 的各列做线性组合：

$$\mathbf{C}_{:,1} = 5\begin{bmatrix} 1 \\ 3 \end{bmatrix} + 7\begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 5 + 14 \\ 15 + 28 \end{bmatrix} = \begin{bmatrix} 19 \\ 43 \end{bmatrix}, \qquad \mathbf{C}_{:,2} = 6\begin{bmatrix} 1 \\ 3 \end{bmatrix} + 8\begin{bmatrix} 2 \\ 4 \end{bmatrix} = \begin{bmatrix} 6 + 16 \\ 18 + 32 \end{bmatrix} = \begin{bmatrix} 22 \\ 50 \end{bmatrix} \;\checkmark$$

*行视角*：$\mathbf{C}$ 的第 $i$ 行是 $\mathbf{A}_{i,:}\mathbf{B}$，即以 $\mathbf{A}$ 第 $i$ 行的分量为系数，对 $\mathbf{B}$ 的各行做线性组合：

$$\mathbf{C}_{1,:} = 1 \cdot [5, 6] + 2 \cdot [7, 8] = [5 + 14,\ 6 + 16] = [19, 22], \qquad \mathbf{C}_{2,:} = 3 \cdot [5, 6] + 4 \cdot [7, 8] = [15 + 28,\ 18 + 32] = [43, 50] \;\checkmark$$

两种视角得到的是同一张表。列视角说明 $\mathbf{C}$ 的每一列都落在 $\mathbf{A}$ 的列空间 (Column Space) 里（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)），行视角说明 $\mathbf{C}$ 的每一行都是 $\mathbf{B}$ 各行的线性组合。

**Step 7（补充）: 外积视角：拆成两个秩 1 矩阵之和**

还可以按求和下标 $k$ 分组：$k = 1$ 只用 $\mathbf{A}$ 的第 1 列与 $\mathbf{B}$ 的第 1 行，$k = 2$ 只用第 2 列与第 2 行。每一组都是一个外积（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2），这里 $\mathbf{B}_{k,:}$ 作为 $1 \times 2$ 的行向量使用：

$$\mathbf{A}\mathbf{B} = \mathbf{A}_{:,1}\mathbf{B}_{1,:} + \mathbf{A}_{:,2}\mathbf{B}_{2,:} = \begin{bmatrix} 1 \\ 3 \end{bmatrix}\begin{bmatrix} 5 & 6 \end{bmatrix} + \begin{bmatrix} 2 \\ 4 \end{bmatrix}\begin{bmatrix} 7 & 8 \end{bmatrix} = \begin{bmatrix} 5 & 6 \\ 15 & 18 \end{bmatrix} + \begin{bmatrix} 14 & 16 \\ 28 & 32 \end{bmatrix} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix} \;\checkmark$$

第一个矩阵装的是四个点积各自的第一项（$1 \times 5$、$1 \times 6$、$3 \times 5$、$3 \times 6$），第二个矩阵装的是第二项。逐元素、按列、按行、按外积四种算法做的是同样的 $8$ 次乘法，只是加法的分组不同，所以结果完全相同。一般地：

$$\mathbf{A}\mathbf{B} = \sum_{k=1}^{n} \mathbf{A}_{:,k}\mathbf{B}_{k,:}$$

每个外积 $\mathbf{A}_{:,k}\mathbf{B}_{k,:}$ 的秩不超过 $1$（两个因子都非零时恰为 $1$，有一个是零向量时就是零矩阵），所以 $\mathbf{A}\mathbf{B}$ 是 $n$ 个秩不超过 $1$ 的矩阵之和，$\operatorname{rank}(\mathbf{A}\mathbf{B}) \le n$（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3）。

**Step 8（补充）: 用校验和与行列式验算**

不必重算全部元素，也能快速检查结果。

*列和校验*（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 中的 ABFT 思路）：由结合律，$\mathbf{1}^T(\mathbf{A}\mathbf{B}) = (\mathbf{1}^T\mathbf{A})\mathbf{B}$。先把 $\mathbf{A}$ 的每一列加起来，再乘 $\mathbf{B}$：

$$\mathbf{1}^T\mathbf{A} = [1 + 3,\ 2 + 4] = [4, 6], \qquad [4, 6]\,\mathbf{B} = [4 \times 5 + 6 \times 7,\ 4 \times 6 + 6 \times 8] = [62, 72]$$

而 $\mathbf{C}$ 的列和是 $[19 + 43,\ 22 + 50] = [62, 72]$ $\checkmark$。

*行和校验*：同理 $(\mathbf{A}\mathbf{B})\mathbf{1} = \mathbf{A}(\mathbf{B}\mathbf{1})$：

$$\mathbf{B}\mathbf{1} = \begin{bmatrix} 5 + 6 \\ 7 + 8 \end{bmatrix} = \begin{bmatrix} 11 \\ 15 \end{bmatrix}, \qquad \mathbf{A}\begin{bmatrix} 11 \\ 15 \end{bmatrix} = \begin{bmatrix} 11 + 30 \\ 33 + 60 \end{bmatrix} = \begin{bmatrix} 41 \\ 93 \end{bmatrix}$$

与 $\mathbf{C}$ 的行和 $[19 + 22,\ 43 + 50] = [41, 93]$ 一致 $\checkmark$。若把 $C_{12}$ 与 $C_{21}$ 填反，列和会变成 $[41, 93]$，立刻露馅；但同一列里两个恰好抵消的错误会被漏掉。

*行列式校验*：$\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$。

$$\det(\mathbf{A}) = 1 \times 4 - 2 \times 3 = -2, \qquad \det(\mathbf{B}) = 5 \times 8 - 6 \times 7 = -2, \qquad \det(\mathbf{C}) = 19 \times 50 - 22 \times 43 = 950 - 946 = 4 = (-2) \times (-2) \;\checkmark$$

直观理解：单位正方形被矩阵映射成它两列张成的平行四边形，所以 $|\det|$ 是面积的放大倍数（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）。先 $\mathbf{B}$ 后 $\mathbf{A}$，面积放大 $2 \times 2 = 4$ 倍；负号表示翻转（像照镜子），翻转两次又翻回来，所以 $\det(\mathbf{C}) > 0$。行列式抓不住“填反”：$C_{12}$ 与 $C_{21}$ 互换得到 $\mathbf{C}^T$，而 $\det(\mathbf{C}^T) = \det(\mathbf{C})$。

**Step 9（补充）: 交换顺序：$\mathbf{B}\mathbf{A} \ne \mathbf{A}\mathbf{B}$**

$$\mathbf{B}\mathbf{A} = \begin{bmatrix} 5 \times 1 + 6 \times 3 & 5 \times 2 + 6 \times 4 \\ 7 \times 1 + 8 \times 3 & 7 \times 2 + 8 \times 4 \end{bmatrix} = \begin{bmatrix} 23 & 34 \\ 31 & 46 \end{bmatrix} \ne \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix} = \mathbf{A}\mathbf{B}$$

四个元素没有一个相同。矩阵乘法**不满足交换律**：$\mathbf{B}\mathbf{A}$ 用 $\mathbf{B}$ 的行去配 $\mathbf{A}$ 的列，配对的是完全不同的两组向量。不过有两个整体量不随顺序改变：

* **迹**：$\operatorname{tr}(\mathbf{A}\mathbf{B}) = 19 + 50 = 69$，$\operatorname{tr}(\mathbf{B}\mathbf{A}) = 23 + 46 = 69$。一般地，$\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_i\sum_k A_{ik}B_{ki}$，把 $\mathbf{A}$、$\mathbf{B}$ 的角色对调，求和的各项完全相同；
* **行列式**：$\det(\mathbf{B}\mathbf{A}) = 23 \times 46 - 34 \times 31 = 1058 - 1054 = 4$，因为 $\det(\mathbf{B})\det(\mathbf{A}) = \det(\mathbf{A})\det(\mathbf{B})$。

交换律只在特殊情形下成立，例如其中一个是单位矩阵（$\mathbf{A}\mathbf{I} = \mathbf{I}\mathbf{A} = \mathbf{A}$）或标量矩阵 $c\mathbf{I}$，或者两个都是对角矩阵。顺序在神经网络中意味着什么，见 AI 拓展 §3。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 矩阵乘矩阵：一层神经元处理一批输入

把本题放进神经网络：$\mathbf{A}$ 的每一行是一个神经元的权重，$\mathbf{B}$ 的每一列是一个输入样本（暂不加偏置）。

| | 样本 1：$\mathbf{B}_{:,1} = [5, 7]$ | 样本 2：$\mathbf{B}_{:,2} = [6, 8]$ |
| --- | --- | --- |
| 神经元 1：$\mathbf{A}_{1,:} = [1, 2]$ | $19$ | $22$ |
| 神经元 2：$\mathbf{A}_{2,:} = [3, 4]$ | $43$ | $50$ |

* **$C_{ij}$ 是神经元 $i$ 对样本 $j$ 的预激活值**。$\mathbf{C}$ 的一列是一个样本经过这一层后的输出向量，$\mathbf{C}$ 的一行是一个神经元在整批样本上的输出。
* **单个输入是矩阵乘向量，一批输入才是矩阵乘矩阵**：一层神经元处理一个输入 $\mathbf{x}$ 算的是 $\mathbf{W}\mathbf{x}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3，[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)），对应 $\mathbf{C}$ 的一列；$p$ 个输入并排，$p$ 次矩阵乘向量 (GEMV) 就合成一次矩阵乘矩阵 (GEMM)（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)）。
* **“同时计算”指的是互不依赖**：$4$ 个点积谁也不等谁，所以可以并行。GPU 把 $\mathbf{C}$ 切成小块分给不同的计算单元，每块内部仍是一串乘加；批量计算快，主要是因为同一份权重被整批样本复用（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。
* **偏置与激活**：偏置 $b_i$ 加到 $\mathbf{C}$ 第 $i$ 行的每个元素上（同一神经元对所有样本共用一个偏置，即广播），再逐元素经过激活函数。

**PyTorch 的写法是转置过来的**：框架习惯让每一**行**是一个样本，即 $\mathbf{X} = \mathbf{B}^T$，而 `nn.Linear` 计算的是 $\mathbf{X}\mathbf{W}^T$（各框架的权重布局见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）。取 $\mathbf{W} = \mathbf{A}$：

$$\mathbf{X}\mathbf{W}^T = \begin{bmatrix} 5 & 7 \\ 6 & 8 \end{bmatrix}\begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix} = \begin{bmatrix} 5 + 14 & 15 + 28 \\ 6 + 16 & 18 + 32 \end{bmatrix} = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix} = \mathbf{C}^T$$

同样的四个数，只是行列互换：现在第 1 行是样本 1 的两个输出。这背后是**转置规则** $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$：$\mathbf{C}^T = (\mathbf{W}\mathbf{B})^T = \mathbf{B}^T\mathbf{W}^T = \mathbf{X}\mathbf{W}^T$。证明只需一行：$\big((\mathbf{A}\mathbf{B})^T\big)_{ij} = (\mathbf{A}\mathbf{B})_{ji} = \mathbf{A}_{j,:}\cdot\mathbf{B}_{:,i}$，正是 $\mathbf{B}^T$ 的第 $i$ 行与 $\mathbf{A}^T$ 的第 $j$ 列的点积，所以顺序必须反过来。

### 2. 四种视角，对应网络中的四种计算

Step 1–7 的四种算法在数学上等价，在神经网络中各自对应一类常见的计算：

| 视角 | 公式 | 本题中的例子 | 网络中的对应 |
| --- | --- | --- | --- |
| 逐元素：行 · 列 | $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$ | $C_{21} = [3, 4]\cdot[5, 7] = 43$（Step 3） | 注意力分数矩阵 $\mathbf{Q}\mathbf{K}^T$：第 $i$ 个 Query 与第 $j$ 个 Key 的点积 |
| 列视角 | $\mathbf{C}_{:,j} = \mathbf{A}\mathbf{B}_{:,j}$ | $\mathbf{C}_{:,1} = 5\,\mathbf{A}_{:,1} + 7\,\mathbf{A}_{:,2}$（Step 6） | 每个样本各自经过同一层，输出不受同批其他样本影响（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §2） |
| 行视角 | $\mathbf{C}_{i,:} = \sum_k A_{ik}\mathbf{B}_{k,:}$ | $\mathbf{C}_{1,:} = 1 \cdot [5, 6] + 2 \cdot [7, 8]$（Step 6） | 注意力输出：用注意力权重对 Value 矩阵的各行加权平均 |
| 外积之和 | $\mathbf{C} = \sum_k \mathbf{A}_{:,k}\mathbf{B}_{k,:}$ | 两个秩 $1$ 矩阵相加（Step 7） | 线性层的权重梯度：整批样本的外积之和 |

* **逐元素视角与 $\mathbf{Q}\mathbf{K}^T$**：$\mathbf{Q}$、$\mathbf{K}$ 都是每行一个词，$\mathbf{K}^T$ 把 Key 变成列，所以 $(\mathbf{Q}\mathbf{K}^T)_{ij} = \mathbf{Q}_{i,:}\cdot\mathbf{K}_{j,:}$：表面上是“行乘行”，实际上是转置先把行变成了列（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1）。
* **行视角与注意力输出**：Softmax 后的注意力权重 $\boldsymbol{\alpha}$ 每行之和为 $1$，$\mathbf{O} = \boldsymbol{\alpha}\mathbf{V}$ 的第 $i$ 行 $\sum_j \alpha_{ij}\mathbf{V}_{j,:}$ 就是 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) 概念入门 §2 的 $\mathbf{o} = \sum_i \alpha_i\mathbf{v}_i$，只是所有 Query 一次算完。
* **外积视角与梯度**：对 $\mathbf{z} = \mathbf{W}\mathbf{x}$，若损失对输出的梯度为 $\boldsymbol{\delta}$，则 $\partial L/\partial W_{kj} = \delta_k x_j$，即单样本的权重梯度是外积 $\boldsymbol{\delta}\mathbf{x}^T$，整批梯度是这些外积之和，也就是一次矩阵乘法。它的第 $k$ 行 $\sum_i \delta_{ik}\mathbf{x}_i^T$ 正是 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §3 中单个神经元的梯度（那里对整批取平均，$\delta_{ik}$ 对应 $e_i/N$）。$r$ 个外积之和的秩不超过 $r$，这是低秩结构的来源（LoRA 见 [Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。

### 3. 顺序与结合律：矩阵乘法就是层的先后

概念入门 §2 说明，$\mathbf{A}\mathbf{B}$ 是“先 $\mathbf{B}$、后 $\mathbf{A}$”的合成。取 $\mathbf{x} = [1, -1]$，把 $\mathbf{A}$、$\mathbf{B}$ 看成先后两层（不加偏置）：

| 计算方式 | 第一层的输出 | 最终输出 |
| --- | --- | --- |
| 先 $\mathbf{B}$ 后 $\mathbf{A}$：$\mathbf{A}(\mathbf{B}\mathbf{x})$ | $\mathbf{B}\mathbf{x} = [5 - 6,\ 7 - 8] = [-1, -1]$ | $\mathbf{A}[-1, -1] = [-1 - 2,\ -3 - 4] = [-3, -7]$ |
| 合并成一层：$(\mathbf{A}\mathbf{B})\mathbf{x}$ | — | $\mathbf{C}\mathbf{x} = [19 - 22,\ 43 - 50] = [-3, -7]$ |
| 先 $\mathbf{A}$ 后 $\mathbf{B}$：$\mathbf{B}(\mathbf{A}\mathbf{x})$ | $\mathbf{A}\mathbf{x} = [1 - 2,\ 3 - 4] = [-1, -1]$ | $\mathbf{B}[-1, -1] = [-5 - 6,\ -7 - 8] = [-11, -15]$ |
| 中间插入 ReLU：$\mathbf{A}\,\operatorname{ReLU}(\mathbf{B}\mathbf{x})$ | $\operatorname{ReLU}([-1, -1]) = [0, 0]$ | $[0, 0]$ |

* **结合律与线性坍塌**：前两行结果相同，所以没有激活函数时两个线性层等价于一个线性层 $\mathbf{C} = \mathbf{A}\mathbf{B}$。插入 ReLU 后（第四行），$f(\mathbf{x}) = \mathbf{A}\,\operatorname{ReLU}(\mathbf{B}\mathbf{x})$ 不再是任何矩阵乘 $\mathbf{x}$：$f([1, -1]) = [0, 0]$，而 $f([-1, 1]) = \mathbf{A}\,\operatorname{ReLU}([1, 1]) = [3, 7] \ne -f([1, -1])$。多层、带偏置的情形与推理时的权重合并见 [Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2 与 Problem 42 AI 拓展 §2。
* **层的顺序不能换**：第一行与第三行的第一层输出恰好都是 $[-1, -1]$，但第二层不同，最终输出 $[-3, -7]$ 与 $[-11, -15]$ 相差很大，因为 $\mathbf{B}\mathbf{A} \ne \mathbf{A}\mathbf{B}$（Step 9）。
* **结合律还决定计算量**：结果相同，计算顺序的代价却可能相差很大。对 $d \times d$ 的矩阵与 $d$ 维向量，$\mathbf{A}(\mathbf{B}\mathbf{x})$ 是两次矩阵乘向量，共 $2d^2$ 次乘加；$(\mathbf{A}\mathbf{B})\mathbf{x}$ 要先做 $d^3$ 次乘加的矩阵乘法。$d = 4096$ 时前者约 $3.4 \times 10^7$ 次，后者约 $6.9 \times 10^{10}$ 次，相差约 $2000$ 倍。LoRA 的增量 $\mathbf{B}\mathbf{A}$（$d \times r$ 乘 $r \times d$）也按 $\mathbf{B}(\mathbf{A}\mathbf{x})$ 计算，每个输入只需 $2dr$ 次乘加（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。

### 4. 代码实现与数值细节

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])   # 按行书写：[1, 2] 是第 1 行
B = np.array([[5, 6], [7, 8]])

A @ B              # [[19, 22], [43, 50]]  矩阵乘法；二维时 np.matmul、np.dot 相同
B @ A              # [[23, 34], [31, 46]]  换了顺序，结果不同
A * B              # [[ 5, 12], [21, 32]]  逐元素乘法（Hadamard 积），不是矩阵乘法
A @ B.T            # [[17, 23], [39, 53]]  A 的行与 B 的行做点积，是另一个乘积

# 按定义写成三重循环：C[i, j] = sum_k A[i, k] * B[k, j]
C = np.zeros((2, 2), dtype=int)
for i in range(2):
    for j in range(2):
        for k in range(2):
            C[i, j] += A[i, k] * B[k, j]
print(C)           # [[19 22]
                   #  [43 50]]
```

* **循环顺序影响速度**：在行优先存储的数组里，上面 i-j-k 顺序的最内层循环沿 $\mathbf{B}$ 的一列跳着读内存；改成 i-k-j 顺序，最内层就连续读 $\mathbf{B}$ 的一行、连续写 $\mathbf{C}$ 的一行，在 C 等编译型语言的朴素实现中会快不少。实际工程中不手写循环，BLAS / cuBLAS 会做分块、向量化与并行。
* **整数精确，浮点不一定逐位相同**：换成浮点数后，不同的库与矩阵形状会选择不同的分块与求和顺序，结果可能在最后几位不同，比较时用 `np.allclose`（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5 的批量不变性）。

### 5. 常见误区 (Common Pitfalls)

* **把 `A * B` 当成矩阵乘法**：NumPy 与 PyTorch 中 `*` 是**逐元素乘法（Hadamard 积）**，得到 $\begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}$；矩阵乘法运算符是 `@`（`matmul`）。
* **行乘行**：用 $\mathbf{A}$ 的第 1 行去配 $\mathbf{B}$ 的第 1 **行**，会得到 $[1, 2]\cdot[5, 6] = 17$ 而不是 $19$，算出的是另一个乘积 $\mathbf{A}\mathbf{B}^T = \begin{bmatrix} 17 & 23 \\ 39 & 53 \end{bmatrix}$。它本身有正当用途（$\mathbf{Q}\mathbf{K}^T$、$\mathbf{X}\mathbf{W}^T$），但那时转置是明确写出来的。
* **转置不反序**：$(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix}$，而 $\mathbf{A}^T\mathbf{B}^T = \begin{bmatrix} 23 & 31 \\ 34 & 46 \end{bmatrix}$，它等于 $(\mathbf{B}\mathbf{A})^T$。

---

> **核心要点 (Key Takeaway)**:  
> **矩阵乘法就是一组点积：$\mathbf{C} = \mathbf{A}\mathbf{B}$ 的每个元素 $C_{ij}$ 是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列的点积，例如 $C_{11} = 1 \times 5 + 2 \times 7 = 19$。$2 \times 2$ 乘 $2 \times 2$ 共做 $4$ 次二维点积，得到 $\mathbf{C} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$。**
>
> 把 $\mathbf{A}$ 的行看作一层神经元的权重、$\mathbf{B}$ 的列看作一批输入，$\mathbf{C}$ 就是这一层对整批输入的全部预激活值（单个输入时退化为矩阵乘向量 $\mathbf{W}\mathbf{x}$）。这些点积互不依赖，可以并行计算。矩阵乘法不满足交换律（$\mathbf{B}\mathbf{A} \ne \mathbf{A}\mathbf{B}$），乘法的顺序就是层的先后。
