# 2×2 矩阵相乘：行乘列的点积 (Multiply 2×2 Matrices: Row-by-Column Dot Products)

第 2 章以点积为主角：一个神经元的加权求和是一次点积（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)），同一个权重扫过一批输入是 $\mathbf{z} = \mathbf{X}\mathbf{w}$（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)），一个输入同时送进多个神经元是 $\mathbf{z} = \mathbf{W}\mathbf{x}$（[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)）。[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 还提前给出了矩阵乘矩阵的规则：$\mathbf{C} = \mathbf{A}\mathbf{B}$ 的每个元素是 $\mathbf{A}$ 的一行与 $\mathbf{B}$ 的一列的点积。从本章开始，矩阵乘法 (Matrix Multiplication) 成为主角。

如果说点积是一个神经元内部的运算，矩阵乘法就是一整层神经元的运算：把一层的权重叠成矩阵，把一批输入也叠成矩阵，两者相乘，就一次写出了这一层对整批输入的全部点积。全连接层、注意力中的 $\mathbf{Q}\mathbf{K}^T$、经 `im2col` 展开后的卷积（[Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md)），在 GPU 上都归结为这一种运算。本章会手算矩阵乘法、在多层网络中追踪形状，并看它如何支撑批处理与特征混合。

本章的核心规则：

$$(m \times n)\,(n \times p) = (m \times p), \qquad C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$$

即**结果中的每个元素都是一次点积**。本篇用最小的 $2 \times 2$ 例子把这条规则算熟，并说明矩阵乘法为什么要这样定义。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 矩阵：按行和列排好的一张数表

* **形状 (Shape)**：$m$ 行 $n$ 列的矩阵 (Matrix) 记作 $\mathbf{A} \in \mathbb{R}^{m \times n}$，读作“$m$ 乘 $n$ 的矩阵”，**先说行数，再说列数**。行数与列数相等的矩阵叫**方阵 (Square Matrix)**，本题的 $\mathbf{A}$、$\mathbf{B}$ 都是 $2 \times 2$ 的方阵。
* **元素 (Entry)**：$A_{ij}$ 是第 $i$ 行、第 $j$ 列的那个数，下标同样先行后列。对 $\mathbf{A} = \begin{bmatrix} 1 & 2 \\ 3 & 4 \end{bmatrix}$，$A_{12} = 2$（第 1 行第 2 列），$A_{21} = 3$（第 2 行第 1 列）。
* **行与列**：沿用 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 的记号，$\mathbf{A}_{i,:}$ 表示第 $i$ 行，$\mathbf{A}_{:,j}$ 表示第 $j$ 列，冒号表示“这一维全取”。本题 $\mathbf{A}_{1,:} = [1, 2]$，$\mathbf{A}_{:,1} = [1, 3]$。
* **代码里的写法**：`[[1, 2], [3, 4]]` 这样的嵌套列表是**按行**书写的，里面的每个小列表是一行。NumPy 与 PyTorch 默认也按行在内存中连续存放，称为**行优先 (Row-Major)** 存储。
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
* **要算多少**：$\mathbf{C}$ 有 $m \cdot p$ 个元素，每个元素是一次长度为 $n$ 的点积，共 $m \cdot n \cdot p$ 次乘法（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2）。本题 $m = n = p = 2$：$4$ 次点积、$8$ 次乘法。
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
| “乘积 $\mathbf{C} = \mathbf{A}\mathbf{B}$” | $(2 \times 2)(2 \times 2)$：内侧 $2 = 2$，可以乘，结果是 $2 \times 2$，共 $4$ 个元素 | 先核对形状（概念入门 §3） |
| “对每个元素 $C_{ij}$，取 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列做点积” | $C_{ij} = \sum_k A_{ik}B_{kj}$，$i, j \in \{1, 2\}$，共 $4$ 次二维点积 | 逐个元素计算（Step 1–4），按位置填回矩阵（Step 5） |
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
* 这样排列时，$\mathbf{A}$ 的一行要与 $\mathbf{B}$ 的一列逐一配对，所以二者必须一样长，这就是形状规则中的“内侧相等”。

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

每个非零外积的秩都是 $1$，所以 $\mathbf{A}\mathbf{B}$ 是 $n$ 个秩 $1$ 矩阵之和。

**Step 8（补充）: 用校验和与行列式验算**

不必重算全部元素，也能快速检查结果。

*列和校验*（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 中的 ABFT 思路）：由结合律，$\mathbf{1}^T(\mathbf{A}\mathbf{B}) = (\mathbf{1}^T\mathbf{A})\mathbf{B}$。先把 $\mathbf{A}$ 的每一列加起来，再乘 $\mathbf{B}$：

$$\mathbf{1}^T\mathbf{A} = [1 + 3,\ 2 + 4] = [4, 6], \qquad [4, 6]\,\mathbf{B} = [4 \times 5 + 6 \times 7,\ 4 \times 6 + 6 \times 8] = [62, 72]$$

而 $\mathbf{C}$ 的列和是 $[19 + 43,\ 22 + 50] = [62, 72]$ $\checkmark$。

*行和校验*：同理 $(\mathbf{A}\mathbf{B})\mathbf{1} = \mathbf{A}(\mathbf{B}\mathbf{1})$：

$$\mathbf{B}\mathbf{1} = \begin{bmatrix} 5 + 6 \\ 7 + 8 \end{bmatrix} = \begin{bmatrix} 11 \\ 15 \end{bmatrix}, \qquad \mathbf{A}\begin{bmatrix} 11 \\ 15 \end{bmatrix} = \begin{bmatrix} 11 + 30 \\ 33 + 60 \end{bmatrix} = \begin{bmatrix} 41 \\ 93 \end{bmatrix}$$

与 $\mathbf{C}$ 的行和 $[19 + 22,\ 43 + 50] = [41, 93]$ 一致 $\checkmark$。如果把 $C_{12}$ 与 $C_{21}$ 填反，列和会变成 $[41, 93]$，立刻就能发现。校验和能查出单个元素的错误，但同一列里两个恰好抵消的错误会被漏掉。

*行列式校验*：$\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$。

$$\det(\mathbf{A}) = 1 \times 4 - 2 \times 3 = -2, \qquad \det(\mathbf{B}) = 5 \times 8 - 6 \times 7 = -2, \qquad \det(\mathbf{C}) = 19 \times 50 - 22 \times 43 = 950 - 946 = 4 = (-2) \times (-2) \;\checkmark$$

直观理解：[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 中 $|\det|$ 是矩阵两列张成的平行四边形面积，而由 $\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2$ 张成的单位正方形被矩阵映射成的正是这个平行四边形，所以 $|\det|$ 是矩阵对面积的放大倍数。先做 $\mathbf{B}$、再做 $\mathbf{A}$，面积先放大 $2$ 倍、再放大 $2$ 倍，共 $4$ 倍；负号表示图形被翻转（像照镜子），翻转两次又翻了回来，所以 $\det(\mathbf{C})$ 为正。注意行列式抓不住“填反”的错误：$C_{12}$ 与 $C_{21}$ 互换得到的是 $\mathbf{C}^T$，而 $\det(\mathbf{C}^T) = \det(\mathbf{C})$。

**Step 9（补充）: 交换顺序：$\mathbf{B}\mathbf{A} \ne \mathbf{A}\mathbf{B}$**

$$\mathbf{B}\mathbf{A} = \begin{bmatrix} 5 \times 1 + 6 \times 3 & 5 \times 2 + 6 \times 4 \\ 7 \times 1 + 8 \times 3 & 7 \times 2 + 8 \times 4 \end{bmatrix} = \begin{bmatrix} 23 & 34 \\ 31 & 46 \end{bmatrix} \ne \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix} = \mathbf{A}\mathbf{B}$$

四个元素没有一个相同。矩阵乘法**不满足交换律**：$\mathbf{B}\mathbf{A}$ 用 $\mathbf{B}$ 的行去配 $\mathbf{A}$ 的列，配对的是与 $\mathbf{A}\mathbf{B}$ 完全不同的两组向量。不过有两个整体量不随顺序改变：

* **迹**：$\operatorname{tr}(\mathbf{A}\mathbf{B}) = 19 + 50 = 69$，$\operatorname{tr}(\mathbf{B}\mathbf{A}) = 23 + 46 = 69$。一般地，$\operatorname{tr}(\mathbf{A}\mathbf{B}) = \sum_i\sum_k A_{ik}B_{ki}$，把 $\mathbf{A}$、$\mathbf{B}$ 的角色对调，求和的各项完全相同；
* **行列式**：$\det(\mathbf{B}\mathbf{A}) = 23 \times 46 - 34 \times 31 = 1058 - 1054 = 4$，因为 $\det(\mathbf{B})\det(\mathbf{A}) = \det(\mathbf{A})\det(\mathbf{B})$。

交换律只在特殊情形下成立，例如其中一个是单位矩阵（$\mathbf{A}\mathbf{I} = \mathbf{I}\mathbf{A} = \mathbf{A}$），或者两个都是对角矩阵。顺序在神经网络中意味着什么，见 AI 拓展 §3。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 矩阵乘矩阵：一层神经元处理一批输入

把本题放进神经网络：$\mathbf{A}$ 的每一行是一个神经元的权重，$\mathbf{B}$ 的每一列是一个输入样本（暂不加偏置）。

| | 样本 1：$\mathbf{B}_{:,1} = [5, 7]$ | 样本 2：$\mathbf{B}_{:,2} = [6, 8]$ |
| --- | --- | --- |
| 神经元 1：$\mathbf{A}_{1,:} = [1, 2]$ | $19$ | $22$ |
| 神经元 2：$\mathbf{A}_{2,:} = [3, 4]$ | $43$ | $50$ |

* **$C_{ij}$ 是神经元 $i$ 对样本 $j$ 的预激活值**。$\mathbf{C}$ 的一列是一个样本经过这一层后的输出向量，$\mathbf{C}$ 的一行是一个神经元在整批样本上的输出。
* **单个输入是矩阵乘向量，一批输入才是矩阵乘矩阵**：一层神经元处理一个输入 $\mathbf{x}$，算的是 $\mathbf{W}\mathbf{x}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3，[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)），对应本题 $\mathbf{C}$ 的一列。把一批输入并排放成矩阵，$p$ 次矩阵乘向量就合成了一次矩阵乘矩阵，也就是 GEMV 凑成了 GEMM（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)）。
* **“同时计算”指的是互不依赖**：$4$ 个点积谁也不需要等谁的结果，所以可以并行。GPU 实际上把 $\mathbf{C}$ 切成许多小块分给不同的计算单元，每块内部仍是一串乘加；批量计算之所以快，主要是因为同一份权重被整批样本复用（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §1）。
* **偏置与激活**：加偏置 $\mathbf{b} = [b_1, b_2]$ 时，$b_i$ 加到 $\mathbf{C}$ 第 $i$ 行的每个元素上（同一个神经元对所有样本使用同一个偏置，这是广播），然后再逐元素经过激活函数。

**PyTorch 的写法是转置过来的**：框架习惯让每一**行**是一个样本，即 $\mathbf{X} = \mathbf{B}^T$，而 `nn.Linear` 计算的是 $\mathbf{X}\mathbf{W}^T$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。取 $\mathbf{W} = \mathbf{A}$：

$$\mathbf{X}\mathbf{W}^T = \begin{bmatrix} 5 & 7 \\ 6 & 8 \end{bmatrix}\begin{bmatrix} 1 & 3 \\ 2 & 4 \end{bmatrix} = \begin{bmatrix} 5 + 14 & 15 + 28 \\ 6 + 16 & 18 + 32 \end{bmatrix} = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix} = \mathbf{C}^T$$

同样的四个数，只是行列互换：现在第 1 行是样本 1 的两个输出。这背后是**转置规则** $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$：$\mathbf{C}^T = (\mathbf{W}\mathbf{B})^T = \mathbf{B}^T\mathbf{W}^T = \mathbf{X}\mathbf{W}^T$。证明只需一行：$\big((\mathbf{A}\mathbf{B})^T\big)_{ij} = (\mathbf{A}\mathbf{B})_{ji} = \mathbf{A}_{j,:}\cdot\mathbf{B}_{:,i}$，而这正是 $\mathbf{B}^T$ 的第 $i$ 行与 $\mathbf{A}^T$ 的第 $j$ 列的点积。注意顺序必须反过来。

### 2. 四种视角，对应网络中的四种计算

Step 1–7 用四种方式算出了同一个 $\mathbf{C}$。它们在数学上等价，在神经网络中却各自对应一类常见的计算：

| 视角 | 公式 | 本题中的例子 | 网络中的对应 |
| --- | --- | --- | --- |
| 逐元素：行 · 列 | $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$ | $C_{21} = [3, 4]\cdot[5, 7] = 43$（Step 3） | 注意力分数矩阵 $\mathbf{Q}\mathbf{K}^T$：第 $i$ 个 Query 与第 $j$ 个 Key 的点积 |
| 列视角 | $\mathbf{C}_{:,j} = \mathbf{A}\mathbf{B}_{:,j}$ | $\mathbf{C}_{:,1} = 5\,\mathbf{A}_{:,1} + 7\,\mathbf{A}_{:,2}$（Step 6） | 每个样本各自经过同一层，结果只取决于它自己 |
| 行视角 | $\mathbf{C}_{i,:} = \sum_k A_{ik}\mathbf{B}_{k,:}$ | $\mathbf{C}_{1,:} = 1 \cdot [5, 6] + 2 \cdot [7, 8]$（Step 6） | 注意力输出：用注意力权重对 Value 矩阵的各行加权平均 |
| 外积之和 | $\mathbf{C} = \sum_k \mathbf{A}_{:,k}\mathbf{B}_{k,:}$ | 两个秩 $1$ 矩阵相加（Step 7） | 线性层的权重梯度：整批样本的外积之和 |

* **逐元素视角与 $\mathbf{Q}\mathbf{K}^T$**：$\mathbf{Q}$ 与 $\mathbf{K}$ 都是每行一个词，$\mathbf{K}^T$ 把 Key 变成了列，所以 $(\mathbf{Q}\mathbf{K}^T)_{ij} = \mathbf{Q}_{i,:}\cdot\mathbf{K}_{j,:}$。表面上是“行乘行”，实际上是转置先把行变成了列（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1；“行乘行”误区见 AI 拓展 §5）。
* **列视角与样本独立**：$\mathbf{C}$ 的第 $j$ 列只用到 $\mathbf{B}$ 的第 $j$ 列，所以一个样本的输出不受同批其他样本影响（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §2）。
* **行视角与注意力输出**：Softmax 之后的注意力权重矩阵 $\boldsymbol{\alpha}$ 每行之和为 $1$，输出 $\mathbf{O} = \boldsymbol{\alpha}\mathbf{V}$ 的第 $i$ 行是 $\sum_j \alpha_{ij}\mathbf{V}_{j,:}$，即对 Value 各行的加权平均。这正是 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) 概念入门 §2 中的 $\mathbf{o} = \sum_i \alpha_i\mathbf{v}_i$，只是所有 Query 一次算完。
* **外积视角与梯度**：对一层 $\mathbf{z} = \mathbf{W}\mathbf{x}$，若损失对输出的梯度为 $\boldsymbol{\delta}$，则 $\partial L/\partial W_{kj} = \delta_k x_j$，即单个样本的权重梯度是外积 $\boldsymbol{\delta}\mathbf{x}^T$；整批的梯度是这些外积之和，也就是一次矩阵乘法。它的第 $k$ 行 $\sum_i \delta_{ik}\mathbf{x}_i^T$，正是 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §3 中单个神经元的梯度（那里对整批取平均，所以这里的 $\delta_{ik}$ 对应那里的 $e_i/N$）。外积之和也是低秩结构的来源：$r$ 个外积之和的秩不超过 $r$，LoRA 等低秩近似正是利用这一点（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §4）。GPU 的分块矩阵乘法也是沿 $k$ 方向一块一块地把部分乘积累加到结果上。

### 3. 顺序与结合律：矩阵乘法就是层的先后

概念入门 §2 说明，$\mathbf{A}\mathbf{B}$ 是“先 $\mathbf{B}$、后 $\mathbf{A}$”的合成。取 $\mathbf{x} = [1, -1]$，把 $\mathbf{A}$、$\mathbf{B}$ 看成先后两层（不加偏置）：

| 计算方式 | 第一层的输出 | 最终输出 |
| --- | --- | --- |
| 先 $\mathbf{B}$ 后 $\mathbf{A}$：$\mathbf{A}(\mathbf{B}\mathbf{x})$ | $\mathbf{B}\mathbf{x} = [5 - 6,\ 7 - 8] = [-1, -1]$ | $\mathbf{A}[-1, -1] = [-1 - 2,\ -3 - 4] = [-3, -7]$ |
| 合并成一层：$(\mathbf{A}\mathbf{B})\mathbf{x}$ | — | $\mathbf{C}\mathbf{x} = [19 - 22,\ 43 - 50] = [-3, -7]$ |
| 先 $\mathbf{A}$ 后 $\mathbf{B}$：$\mathbf{B}(\mathbf{A}\mathbf{x})$ | $\mathbf{A}\mathbf{x} = [1 - 2,\ 3 - 4] = [-1, -1]$ | $\mathbf{B}[-1, -1] = [-5 - 6,\ -7 - 8] = [-11, -15]$ |
| 中间插入 ReLU：$\mathbf{A}\,\operatorname{ReLU}(\mathbf{B}\mathbf{x})$ | $\operatorname{ReLU}([-1, -1]) = [0, 0]$ | $[0, 0]$ |

* **结合律让两层合并成一层**：$\mathbf{A}(\mathbf{B}\mathbf{x}) = (\mathbf{A}\mathbf{B})\mathbf{x}$，前两行结果相同。没有激活函数时，两个线性层等价于一个线性层 $\mathbf{C} = \mathbf{A}\mathbf{B}$，这就是 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §2 中的“线性坍塌”。
* **交换律不成立，层的顺序不能换**：第一行与第三行的第一层输出恰好都是 $[-1, -1]$，但第二层不同，最终输出 $[-3, -7]$ 与 $[-11, -15]$ 相差很大。$\mathbf{B}(\mathbf{A}\mathbf{x}) = (\mathbf{B}\mathbf{A})\mathbf{x}$，而 $\mathbf{B}\mathbf{A} \ne \mathbf{A}\mathbf{B}$（Step 9）。
* **非线性打断了合并**：插入 ReLU 之后，$f(\mathbf{x}) = \mathbf{A}\,\operatorname{ReLU}(\mathbf{B}\mathbf{x})$ 不再等于任何一个矩阵乘 $\mathbf{x}$。反例：$f([1, -1]) = [0, 0]$，而 $f([-1, 1]) = \mathbf{A}\,\operatorname{ReLU}([1, 1]) = [3, 7]$；如果 $f(\mathbf{x}) = \mathbf{M}\mathbf{x}$，就必须有 $f(-\mathbf{x}) = -f(\mathbf{x}) = [0, 0]$，矛盾。这正是深层网络必须在层与层之间放激活函数的原因。
* **结合律还决定计算量**：结果相同，计算顺序的代价却可能相差很大。对 $d \times d$ 的矩阵与 $d$ 维向量，$\mathbf{A}(\mathbf{B}\mathbf{x})$ 是两次矩阵乘向量，共 $2d^2$ 次乘加；$(\mathbf{A}\mathbf{B})\mathbf{x}$ 要先做一次 $d^3$ 次乘加的矩阵乘法。$d = 4096$ 时，前者约 $3.4 \times 10^7$ 次，后者约 $6.9 \times 10^{10}$ 次，相差约 $2000$ 倍。LoRA 训练时把权重增量写成 $d \times r$ 与 $r \times d$ 两个瘦长矩阵的乘积，按“先乘右边、再乘左边”的顺序对输入计算，共 $2dr$ 次乘加，从不显式构造 $d \times d$ 的增量矩阵；部署时也可以把这个乘积一次性合并进原权重，推理时不增加计算。

### 4. 代码实现与数值细节

```python
import numpy as np

A = np.array([[1, 2], [3, 4]])   # 按行书写：[1, 2] 是第 1 行
B = np.array([[5, 6], [7, 8]])

A @ B              # [[19, 22], [43, 50]]  矩阵乘法
np.matmul(A, B)    # 同上；对二维数组，np.dot(A, B) 也是矩阵乘法
B @ A              # [[23, 34], [31, 46]]  换了顺序，结果不同
A * B              # [[ 5, 12], [21, 32]]  逐元素乘法（Hadamard 积），不是矩阵乘法！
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

* **计算量**：$(m \times n)(n \times p)$ 需要 $mnp$ 次乘法、$mp(n - 1)$ 次加法，通常记作 $mnp$ 次乘加，约 $2mnp$ FLOPs（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2）。本题是 $8$ 次乘法、$4$ 次加法。对 $d \times d$ 的方阵，计算量随 $d^3$ 增长：$d$ 翻倍，计算量变为 $8$ 倍。
* **循环顺序影响速度**：在行优先存储的数组里，上面 i-j-k 顺序的最内层循环沿 $\mathbf{B}$ 的一列跳着读内存；改成 i-k-j 顺序，最内层循环就连续读 $\mathbf{B}$ 的一行、连续写 $\mathbf{C}$ 的一行，在 C 等编译型语言的朴素实现中会快不少。实际工程中不要手写循环，NumPy 调用的 BLAS 与 GPU 上的 cuBLAS 会做分块、向量化与并行。
* **整数精确，浮点不一定逐位相同**：本题全是小整数，结果是精确的。换成浮点数后，不同的库、不同的矩阵形状会选择不同的分块与求和顺序，结果可能在最后几位不同，比较时应使用 `np.allclose`（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5 的批量不变性）。
* **PyTorch 中的对应函数**：`torch.matmul` 与 `@` 支持批量维度的广播；`torch.mm` 只接受二维矩阵；`torch.bmm` 接受形状为 $(b, m, n)$ 与 $(b, n, p)$ 的三维张量，对 $b$ 个矩阵对分别相乘，不做广播。

### 5. 常见误区 (Common Pitfalls)

* **把 `A * B` 当成矩阵乘法**：NumPy 与 PyTorch 中 `*` 是**逐元素乘法（Hadamard 积）**，得到 $\begin{bmatrix} 5 & 12 \\ 21 & 32 \end{bmatrix}$；**矩阵乘法运算符**是 `@`（`matmul`）。不要把 `*` 口头混称为“点乘”而与一维点积、二维 `@` 矩阵乘法混淆。
* **行乘行**：用 $\mathbf{A}$ 的第 1 行去配 $\mathbf{B}$ 的第 1 **行**，会得到 $[1, 2]\cdot[5, 6] = 17$，而不是 $19$。这样算出的是 $\mathbf{A}\mathbf{B}^T = \begin{bmatrix} 17 & 23 \\ 39 & 53 \end{bmatrix}$，一个不同的乘积。它本身有正当用途，例如 $\mathbf{Q}\mathbf{K}^T$ 与 $\mathbf{X}\mathbf{W}^T$，但那时转置是明确写出来的。
* **随手交换顺序**：$\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$（Step 9），化简矩阵表达式时不能像实数那样交换因子。
* **转置不反序**：$(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T = \begin{bmatrix} 19 & 43 \\ 22 & 50 \end{bmatrix}$，而 $\mathbf{A}^T\mathbf{B}^T = \begin{bmatrix} 23 & 31 \\ 34 & 46 \end{bmatrix}$，它等于 $(\mathbf{B}\mathbf{A})^T$。
* **下标读反**：$C_{12}$ 是第 1 行第 2 列，等于 $22$；$C_{21}$ 是第 2 行第 1 列，等于 $43$。
* **形状对不上**：相乘前先检查内侧维度。$(2 \times 3)(2 \times 3)$ 没有定义，代码会报形状不匹配的错误；实际调试中，绝大多数矩阵乘法的报错都来自形状。

### 6. 术语加油站 (Terminology Glossary)

* **矩阵 (Matrix)**：按 $m$ 行 $n$ 列排列的数表，形状记作 $m \times n$；元素 $A_{ij}$ 位于第 $i$ 行第 $j$ 列。
* **方阵 (Square Matrix)**：行数与列数相等的矩阵；只有方阵才有迹与行列式。
* **行优先 (Row-Major)**：按行把矩阵元素连续存放在内存中，NumPy 与 PyTorch 的默认方式；同一行的元素相邻，同一列的元素相隔一整行。
* **形状相容 (Shape Compatibility)**：$\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数时 $\mathbf{A}\mathbf{B}$ 才有定义，$(m \times n)(n \times p)$ 得到 $m \times p$。
* **非交换性 (Non-commutativity)**：一般 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$；交换后形状可能改变，甚至可能无法相乘。
* **矩阵乘法结合律 (Associativity of Matrix Multiplication)**：$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，结果相同，但不同的计算顺序代价可能相差很大。
* **外积展开 (Outer-Product Expansion)**：$\mathbf{A}\mathbf{B} = \sum_k \mathbf{A}_{:,k}\mathbf{B}_{k,:}$，把矩阵乘积写成 $n$ 个秩 $1$ 矩阵之和。
* **迹 (Trace)**：方阵主对角线元素之和 $\operatorname{tr}(\mathbf{A})$；即使 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$，也有 $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$。

---

> **核心要点 (Key Takeaway)**:  
> **矩阵乘法就是一组点积：$\mathbf{C} = \mathbf{A}\mathbf{B}$ 的每个元素 $C_{ij}$ 是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列的点积，例如 $C_{11} = 1 \times 5 + 2 \times 7 = 19$。$2 \times 2$ 乘 $2 \times 2$ 共做 $4$ 次二维点积，得到 $\mathbf{C} = \begin{bmatrix} 19 & 22 \\ 43 & 50 \end{bmatrix}$。**
>
> 把 $\mathbf{A}$ 的行看作一层神经元的权重、$\mathbf{B}$ 的列看作一批输入，$\mathbf{C}$ 就是这一层对整批输入的全部预激活值（单个输入时退化为矩阵乘向量 $\mathbf{W}\mathbf{x}$）。这些点积互不依赖，可以并行计算，这正是 GPU 在训练与推理中做得最多的工作。但矩阵乘法不满足交换律：$\mathbf{B}\mathbf{A} = \begin{bmatrix} 23 & 34 \\ 31 & 46 \end{bmatrix} \ne \mathbf{A}\mathbf{B}$。乘法的顺序就是层的先后，不能随意调换。
