# 分块矩阵乘法：相容分块、GPU SRAM 分片与 Transformer 优化 (Block Matrix Multiplication: Compatible Partitioning, GPU SRAM Tiling, and Transformer Optimization)

[Problem 31](./31-multiply-2x2-matrices.md) 介绍了按标量元素计算矩阵乘法 $C_{ij} = \sum_k A_{ik}B_{kj}$，[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) 指出 GPU 真正提速靠的是把大矩阵切成小块放进高速片上内存（Tiled GEMM）。本篇把这两块内容接起来：**分块矩阵乘法 (Block Matrix Multiplication)**。

把 $4 \times 4$ 矩阵切成 $4$ 块 $2 \times 2$ 子矩阵后，只要满足**相容分块 (Compatible Partitioning)** 条件，块与块之间仍服从标量的“行乘列再相加”规则，只是数字乘法换成了子矩阵乘法。工程上还要分清三点：哪些块可以并行、哪些必须累加（概念入门 §3）；分块减少的是慢速显存（HBM）流量而不是乘法次数（AI 拓展 §1）；注意力层为什么还需要 **FlashAttention**（AI 拓展 §2）。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么矩阵可以“切成块再按标量规则相乘”？

设 $\mathbf{A}$、$\mathbf{B}$ 都是 $4 \times 4$ 矩阵，在第 $2$ 行和第 $2$ 列之后各切一刀，各分成 $2 \times 2$ 的分块矩阵：

$$\mathbf{A} = \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}, \qquad \mathbf{B} = \begin{bmatrix} \mathbf{B}_{11} & \mathbf{B}_{12} \\ \mathbf{B}_{21} & \mathbf{B}_{22} \end{bmatrix}, \qquad \mathbf{C} = \mathbf{A}\mathbf{B} = \begin{bmatrix} \mathbf{C}_{11} & \mathbf{C}_{12} \\ \mathbf{C}_{21} & \mathbf{C}_{22} \end{bmatrix}$$

以左上角 $2 \times 2$ 子块 $\mathbf{C}_{11}$ 为例，按标量定义展开它的任意元素 $C_{ij}$（$i, j \in \{1, 2\}$）：

$$C_{ij} = \sum_{k=1}^{4} A_{ik}B_{kj} = \underbrace{\sum_{k=1}^{2} A_{ik}B_{kj}}_{(\mathbf{A}_{11}\mathbf{B}_{11})_{ij}} + \underbrace{\sum_{k=3}^{4} A_{ik}B_{kj}}_{(\mathbf{A}_{12}\mathbf{B}_{21})_{ij}}$$

求和号一拆为二，前半段恰好是 $\mathbf{A}_{11}\mathbf{B}_{11}$，后半段恰好是 $\mathbf{A}_{12}\mathbf{B}_{21}$。因此整块满足：

$$\mathbf{C}_{IJ} = \sum_{K=1}^{2} \mathbf{A}_{IK}\mathbf{B}_{KJ} \quad (I, J \in \{1, 2\})$$

加法满足交换律和结合律，所以“先乘出各块再相加”与“按标量直接乘”在数学上**完全等价**。

### 2. 相容分块条件：块不必是方阵，但“内侧刀口”必须对齐

切分必须满足三条规则：

1. **$\mathbf{A}$ 的列划分必须与 $\mathbf{B}$ 的行划分完全一致**：$\mathbf{A} \in \mathbb{R}^{m \times n}$ 按列切成宽 $n_1 + n_2 + \cdots + n_r = n$，$\mathbf{B} \in \mathbb{R}^{n \times p}$ 按行切出的高度必须**一一对应**为同样的 $n_1, \ldots, n_r$，每个子乘积 $\mathbf{A}_{IK}\mathbf{B}_{KJ}$ 的内侧维度 $n_K$ 才相容。
2. **外侧划分相互独立，子块不必是方阵或等大**：$\mathbf{A}$ 的行划分和 $\mathbf{B}$ 的列划分可以各自任取（Step 7 按 $(1+3)\times(2+2)$ 乘 $(2+2)\times(3+1)$ 切分，同样正确）。
3. **块内乘序不能交换**：$\mathbf{A}_{11}\mathbf{B}_{11}$ 不能写成 $\mathbf{B}_{11}\mathbf{A}_{11}$，子矩阵乘法一般不满足交换律（[Problem 31](./31-multiply-2x2-matrices.md)）。

### 3. 并行与累加的分工：哪些算得独立，哪些必须汇合？

* **不同输出块 $\mathbf{C}_{IJ}$ 之间完全独立**：$\mathbf{C}_{11}$、$\mathbf{C}_{12}$、$\mathbf{C}_{21}$、$\mathbf{C}_{22}$ 不写同一块结果内存，GPU 可以把它们分给不同的流式多处理器（SM）同时计算。
* **同一输出块 $\mathbf{C}_{IJ}$ 内部的 $K$ 分块必须累加**：算 $\mathbf{C}_{11}$ 时，$\mathbf{A}_{11}\mathbf{B}_{11}$ 和 $\mathbf{A}_{12}\mathbf{B}_{21}$ 都只是部分和，相加后才是 $\mathbf{C}_{11}$。

---

## 数学符号说明 (Notation)

- **分块前的原矩阵**: $\mathbf{A}, \mathbf{B} \in \mathbb{R}^{4 \times 4}$，乘积 $\mathbf{C} = \mathbf{A}\mathbf{B} \in \mathbb{R}^{4 \times 4}$
- **分块子矩阵 (Submatrix Blocks)**: $\mathbf{A}_{IK}, \mathbf{B}_{KJ}, \mathbf{C}_{IJ} \in \mathbb{R}^{2 \times 2}$（$I, J, K \in \{1, 2\}$），大写下标表示“第 $I$ 块行、第 $J$ 块列”
- **相容分块 (Compatible Partitioning)**: $\mathbf{A}$ 的第 $K$ 列块宽度 $n_K$ 等于 $\mathbf{B}$ 的第 $K$ 行块高度 $n_K$

---

## 实践练习 (Problem 43)

### 分块矩阵乘法 (Block Matrix Multiplication)

**难度等级**: Expert (高阶)  
**核心概念**: 把大矩阵切分成满足相容条件的子块并用行乘列规则相乘 (Partitioning large matrices into compatible blocks that multiply via the row-column rule)

#### 问题描述 (Problem Statement)

给定一个 $4 \times 4$ 矩阵 $\mathbf{A}$，将其均匀切分为四个 $2 \times 2$ 子块 $\mathbf{A}_{11}, \mathbf{A}_{12}, \mathbf{A}_{21}, \mathbf{A}_{22}$。请搭配另一个同为 $2 \times 2$ 分块的 $4 \times 4$ 矩阵 $\mathbf{B}$，写出分块乘法公式并逐块计算乘积 $\mathbf{C} = \mathbf{A}\mathbf{B}$，验证其结果与直接对完整 $4 \times 4$ 矩阵相乘完全一致。

#### 给定数值 (Given Values)

$$\mathbf{A} = \begin{bmatrix} 1 & 2 & 3 & 4 \\ 5 & 6 & 7 & 8 \\ 9 & 10 & 11 & 12 \\ 13 & 14 & 15 & 16 \end{bmatrix}, \qquad \mathbf{B} = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 0 \\ 2 & 1 & 0 & 1 \\ 1 & 0 & 1 & 2 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “切分为四个 $2\times 2$ 子块” | 沿中线切成 $2\times 2$ 网格 | 写出 $\mathbf{A}_{IK}$ 与 $\mathbf{B}_{KJ}$（Step 1） |
| “写出分块乘法公式并逐块计算” | $\mathbf{C}_{IJ} = \mathbf{A}_{I1}\mathbf{B}_{1J} + \mathbf{A}_{I2}\mathbf{B}_{2J}$ | 逐块展开四组 $2\times 2$ 乘法并相加（Step 2–5） |
| “与直接相乘完全一致” | 核对拼回的 $4\times 4$ 结果 | 直接验算，再检验非方阵的相容分块（Step 6–7） |

#### 分块矩阵乘法示意图 (Block Matrix Multiplication Diagram)

```text
        A (4 x 4)                                    B (4 x 4)
  +---------+---------+                        +---------+---------+
  |  1   2  |  3   4  |  A11 | A12             |  1   0  |  2   1  |  B11 | B12
  |  5   6  |  7   8  |                        |  0   1  |  1   0  |
  +---------+---------+                        +---------+---------+
  |  9  10  | 11  12  |  A21 | A22             |  2   1  |  0   1  |  B21 | B22
  | 13  14  | 15  16  |                        |  1   0  |  1   2  |
  +---------+---------+                        +---------+---------+

                            C = A B (4 x 4)
              +-------------------+-------------------+
              | C11 = A11B11      | C12 = A11B12      |
              |     + A12B21      |     + A12B22      |
              +-------------------+-------------------+
              | C21 = A21B11      | C22 = A21B12      |
              |     + A22B21      |     + A22B22      |
              +-------------------+-------------------+
```

把子块当成“放大版的元素”：$\mathbf{C}_{IJ}$ 由 $\mathbf{A}$ 的第 $I$ 块行与 $\mathbf{B}$ 的第 $J$ 块列对应相乘再相加。四个输出块共需 $8$ 次 $2\times 2$ 乘法（$8\times 8=64$ 次标量乘加），与直接乘两个 $4\times 4$ 矩阵（$4^3=64$ 次）完全相同。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出 $\mathbf{A}$ 与 $\mathbf{B}$ 的 $2 \times 2$ 分块**

$$\mathbf{A}_{11} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix}, \quad \mathbf{A}_{12} = \begin{bmatrix} 3 & 4 \\ 7 & 8 \end{bmatrix}, \quad \mathbf{A}_{21} = \begin{bmatrix} 9 & 10 \\ 13 & 14 \end{bmatrix}, \quad \mathbf{A}_{22} = \begin{bmatrix} 11 & 12 \\ 15 & 16 \end{bmatrix}$$

$$\mathbf{B}_{11} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad \mathbf{B}_{12} = \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix}, \quad \mathbf{B}_{21} = \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix}, \quad \mathbf{B}_{22} = \begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix}$$

$\mathbf{A}$ 的列划分 $(2 + 2)$ 与 $\mathbf{B}$ 的行划分 $(2 + 2)$ 一致，满足相容分块条件。

**Step 2: 计算左上块 $\mathbf{C}_{11} = \mathbf{A}_{11}\mathbf{B}_{11} + \mathbf{A}_{12}\mathbf{B}_{21}$**

每一项都是一次 $2 \times 2$ 矩阵乘法（[Problem 31](./31-multiply-2x2-matrices.md)）：

$$\mathbf{A}_{11}\mathbf{B}_{11} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix}, \qquad \mathbf{A}_{12}\mathbf{B}_{21} = \begin{bmatrix} 3 & 4 \\ 7 & 8 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 10 & 3 \\ 22 & 7 \end{bmatrix}$$

（单位矩阵 $\mathbf{B}_{11} = \mathbf{I}_2$ 保持 $\mathbf{A}_{11}$ 不变，见 [Problem 36](./36-identity-matrix-no-transformation.md)。）将两块相加：

$$\mathbf{C}_{11} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix} + \begin{bmatrix} 10 & 3 \\ 22 & 7 \end{bmatrix} = \begin{bmatrix} 11 & 5 \\ 27 & 13 \end{bmatrix}$$

**Step 3: 计算右上块 $\mathbf{C}_{12} = \mathbf{A}_{11}\mathbf{B}_{12} + \mathbf{A}_{12}\mathbf{B}_{22}$**

$$\mathbf{A}_{11}\mathbf{B}_{12} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 4 & 1 \\ 16 & 5 \end{bmatrix}, \qquad \mathbf{A}_{12}\mathbf{B}_{22} = \begin{bmatrix} 3 & 4 \\ 7 & 8 \end{bmatrix}\begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix} = \begin{bmatrix} 4 & 11 \\ 8 & 23 \end{bmatrix}$$

$$\mathbf{C}_{12} = \begin{bmatrix} 4 & 1 \\ 16 & 5 \end{bmatrix} + \begin{bmatrix} 4 & 11 \\ 8 & 23 \end{bmatrix} = \begin{bmatrix} 8 & 12 \\ 24 & 28 \end{bmatrix}$$

**Step 4: 计算左下块 $\mathbf{C}_{21} = \mathbf{A}_{21}\mathbf{B}_{11} + \mathbf{A}_{22}\mathbf{B}_{21}$**

$$\mathbf{A}_{21}\mathbf{B}_{11} = \begin{bmatrix} 9 & 10 \\ 13 & 14 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \begin{bmatrix} 9 & 10 \\ 13 & 14 \end{bmatrix}, \qquad \mathbf{A}_{22}\mathbf{B}_{21} = \begin{bmatrix} 11 & 12 \\ 15 & 16 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 34 & 11 \\ 46 & 15 \end{bmatrix}$$

$$\mathbf{C}_{21} = \begin{bmatrix} 9 & 10 \\ 13 & 14 \end{bmatrix} + \begin{bmatrix} 34 & 11 \\ 46 & 15 \end{bmatrix} = \begin{bmatrix} 43 & 21 \\ 59 & 29 \end{bmatrix}$$

**Step 5: 计算右下块 $\mathbf{C}_{22} = \mathbf{A}_{21}\mathbf{B}_{12} + \mathbf{A}_{22}\mathbf{B}_{22}$**

$$\mathbf{A}_{21}\mathbf{B}_{12} = \begin{bmatrix} 9 & 10 \\ 13 & 14 \end{bmatrix}\begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 28 & 9 \\ 40 & 13 \end{bmatrix}, \qquad \mathbf{A}_{22}\mathbf{B}_{22} = \begin{bmatrix} 11 & 12 \\ 15 & 16 \end{bmatrix}\begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix} = \begin{bmatrix} 12 & 35 \\ 16 & 47 \end{bmatrix}$$

$$\mathbf{C}_{22} = \begin{bmatrix} 28 & 9 \\ 40 & 13 \end{bmatrix} + \begin{bmatrix} 12 & 35 \\ 16 & 47 \end{bmatrix} = \begin{bmatrix} 40 & 44 \\ 56 & 60 \end{bmatrix}$$

**Step 6: 拼回完整 $4 \times 4$ 矩阵并与直接相乘核对**

$$\mathbf{C}_{\text{block}} = \begin{bmatrix} \mathbf{C}_{11} & \mathbf{C}_{12} \\ \mathbf{C}_{21} & \mathbf{C}_{22} \end{bmatrix} = \begin{bmatrix} 11 & 5 & 8 & 12 \\ 27 & 13 & 24 & 28 \\ 43 & 21 & 40 & 44 \\ 59 & 29 & 56 & 60 \end{bmatrix}$$

直接按 $4 \times 4$ 标量定义验算第 $1$ 行与最后一行：
* 第 $1$ 行 $[1, 2, 3, 4]$ 分别点积 $\mathbf{B}$ 的 $4$ 列：$1+0+6+4 = 11$，$0+2+3+0 = 5$，$2+2+0+4 = 8$，$1+0+3+8 = 12$ $\checkmark$；
* 第 $4$ 行 $[13, 14, 15, 16]$ 点积第 $4$ 列 $[1, 0, 1, 2]^T$：$13 + 0 + 15 + 32 = 60$ $\checkmark$。

**Step 7（补充）: 检验非方阵的相容分块（子块不必是 $2\times 2$ 方阵）**

把 $\mathbf{A}$ 切为行 $(1 + 3)$、列 $(2 + 2)$，把 $\mathbf{B}$ 切为行 $(2 + 2)$、列 $(3 + 1)$，左上块 $\mathbf{C}'_{11}$ 是 $1 \times 3$ 矩阵：

$$\mathbf{C}'_{11} = \begin{bmatrix} 1 & 2 \end{bmatrix}\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{bmatrix} + \begin{bmatrix} 3 & 4 \end{bmatrix}\begin{bmatrix} 2 & 1 & 0 \\ 1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 & 4 \end{bmatrix} + \begin{bmatrix} 10 & 3 & 4 \end{bmatrix} = \begin{bmatrix} 11 & 5 & 8 \end{bmatrix} \;\checkmark$$

这正是完整输出矩阵第 $1$ 行的前 $3$ 个元素。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 分块 GEMM (Tiled GEMM) 如何把 HBM 流量缩小 $b$ 倍？

分块不减少算术乘法次数（总乘加次数永远是 $N^3$），而是让每个从慢速显存读进来的数被多用几次。算术强度 (Arithmetic Intensity)、屋顶线模型 (Roofline Model) 和 A100 约 $156$ FLOP/byte 的拐点见 [Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1，这里只看分块改变了什么。GPU 上有两级关键的存储：

* **容量大但较慢的高带宽显存 (HBM)**：如 A100 80 GB 版本，带宽约 $2.0$ TB/s。不分块时，每算一个 $C_{ij}$ 都从 HBM 读 $\mathbf{A}$ 的一整行和 $\mathbf{B}$ 的一整列，$N^2$ 个输出各读 $2N$ 个数，共 $2N^3$ 个元素。
* **容量极小但极快的片上共享内存 (SRAM) 与寄存器**：A100 每个 SM 的共享内存最多约 $164$ KB。把 $\mathbf{A}, \mathbf{B}, \mathbf{C}$ 切成 $b \times b$ 的块 (Tile)，每个线程块负责一个输出块 $\mathbf{C}_{IJ}$：沿 $K$ 依次把 $\mathbf{A}_{IK}$、$\mathbf{B}_{KJ}$ 读进 SRAM，部分积在寄存器里累加，算完所有 $K$ 块才把 $\mathbf{C}_{IJ}$ 写回 HBM。块内的 $b^3$ 次乘加由多个 warp 拆成小片交给 Tensor Core，每条指令只处理很小的一片（如 A100 上 FP16 的 $16 \times 8 \times 16$）。总 HBM 读取量变为：
  $$\text{HBM 读取量} \approx \underbrace{\left(\frac{N}{b}\right)^2}_{\text{输出块数}} \cdot \underbrace{\frac{N}{b}}_{K\ \text{块数}} \cdot\, 2b^2 = \frac{2N^3}{b}$$
  **HBM 流量缩小了 $b$ 倍**。以 $N = 4096,\ b = 128$ 为例，不分块时要读约 $1.37 \times 10^{11}$ 个元素，$128 \times 128$ 分块只需约 $1.07 \times 10^9$ 个，少了 $128$ 倍。

**只靠这一级分块还跨不过拐点**。按上面的模型，FP16（每元素 $2$ 字节）下的算术强度为

$$\frac{2N^3\ \text{FLOP}}{(2N^3/b) \times 2\ \text{B}} = \frac{b}{2}\ \text{FLOP/byte}$$

$b = 128$ 时只有 $64$，低于 A100 约 $156$ 的拐点；换成 $b_m \times b_n$ 的矩形块，强度是 $\frac{b_m b_n}{b_m + b_n}$，$256 \times 128$ 时约 $85$，仍然不够。实际的 GEMM 内核还靠两点进入计算受限：同时运行的线程块读取相同的 $\mathbf{A}$ 行块与 $\mathbf{B}$ 列块，它们在 L2 缓存（A100 为 $40$ MB）里反复命中，落到 HBM 的读取量远低于 $2N^3/b$；寄存器级的再分块进一步减少 SRAM 读写。复用到极致时每个元素只从 HBM 读一次，强度上限就是 [Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1 的公式，$N = 4096$ 的方阵约为 $N/3 \approx 1365$ FLOP/byte。

### 2. Transformer 优化的真正核心：为什么仅有普通分块 GEMM 还不够？

线性层投影（$\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ 与 FFN）早已通过 cuBLAS 使用上述分块 GEMM。长文本 Transformer 的瓶颈是夹在两步矩阵乘法中间的 **Self-Attention**：

$$\mathbf{O} = \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$

* **普通做法的瓶颈**：$\mathbf{Q}\mathbf{K}^T$ 的分数矩阵是 $T \times T$（$T = 32{,}768$ 时单个头约 $1.07 \times 10^9$ 个元素）。标准分块 GEMM 算完 $\mathbf{S} = \mathbf{Q}\mathbf{K}^T$ 后要先写回 HBM，再读出来做整行 Softmax，再读回做 $\mathbf{P}\mathbf{V}$，HBM 读写量和显存占用都按 $O(T^2)$ 增长。
* **FlashAttention = 分块矩阵乘法 + Online Softmax**：FlashAttention 将 $\mathbf{Q}$ 按行分块、$\mathbf{K}$ 和 $\mathbf{V}$ 按 token 分块依次装进 SRAM，遍历 $K$ 分块时维护每行的局部最大值 $m_i$ 与指数和 $\ell_i$（**Online Softmax**），每扫过一个块就用修正系数 $e^{m_{\text{old}} - m_{\text{new}}}$ 重缩放部分输出块 $\mathbf{O}_I$。整套“$\mathbf{Q}\mathbf{K}^T \to \text{Softmax} \to \mathbf{P}\mathbf{V}$”在 SRAM 中完成，**从不在 HBM 里物化 $T \times T$ 矩阵**；结果与标准注意力精确相等（只差浮点舍入），额外显存只有每行的 $m_i$ 与 $\ell_i$，从 $O(T^2)$ 降到 $O(T)$。
* **省的是 HBM 读写，不是 FLOPs**：乘加次数仍是 $O(T^2 d)$；反向传播时它不读取保存的 $\mathbf{P}$，而是用 $\mathbf{Q}$、$\mathbf{K}$、$\mathbf{V}$ 和每行统计量把 $\mathbf{S}$、$\mathbf{P}$ 分块重算，FLOPs 反而略增。长序列注意力受内存带宽限制，省下的 HBM 读写比多出的计算更值钱。

### 3. 从单卡分块到分布式与量化：张量并行 (Tensor Parallelism) 与分块量化

同一代数结构还支撑着两项大模型系统技术：

1. **分布式张量并行 (Megatron-LM)**：权重矩阵大到一张 GPU 放不下时，按块切到多张卡上：
   * **列并行 (Column-Parallel)**：$\mathbf{W} = [\mathbf{W}_1 \mid \mathbf{W}_2]$，两张卡各算 $\mathbf{X}\mathbf{W}_1$ 与 $\mathbf{X}\mathbf{W}_2$，各出半截列块，**中间零通信**；
   * **行并行 (Row-Parallel)**：下一层按行切成 $\begin{bmatrix} \mathbf{W}_3 \\ \mathbf{W}_4 \end{bmatrix}$，两张卡算出部分积 $(\mathbf{X}\mathbf{W}_1)\mathbf{W}_3$ 与 $(\mathbf{X}\mathbf{W}_2)\mathbf{W}_4$，再用一次 `all-reduce` 求和，即跨设备的 $\mathbf{C}_{11} = \mathbf{A}_{11}\mathbf{B}_{11} + \mathbf{A}_{12}\mathbf{B}_{21}$。
2. **分块量化 (Block-wise Quantization)**：FP8 / INT4 量化中，每个小块（如一行中每 $128$ 个元素，或 $128\times 128$ 的二维块）各用一个缩放系数，分块乘法内核按块恢复数值，几个离群值只影响所在的块，而不会拖垮整张矩阵的精度。

### 4. 代码实现与数值细节

```python
import numpy as np

A = np.array([[ 1,  2,  3,  4],
              [ 5,  6,  7,  8],
              [ 9, 10, 11, 12],
              [13, 14, 15, 16]], dtype=int)
B = np.array([[1, 0, 2, 1],
              [0, 1, 1, 0],
              [2, 1, 0, 1],
              [1, 0, 1, 2]], dtype=int)

C_direct = A @ B

# 1. 非方阵相容分块：A 按 (1+3)x(2+2)，B 按 (2+2)x(3+1)，拼回后与直接相乘一致
C_nonsq = np.block([
    [A[:1, :2] @ B[:2, :3] + A[:1, 2:] @ B[2:, :3],
     A[:1, :2] @ B[:2, 3:] + A[:1, 2:] @ B[2:, 3:]],
    [A[1:, :2] @ B[:2, :3] + A[1:, 2:] @ B[2:, :3],
     A[1:, :2] @ B[:2, 3:] + A[1:, 2:] @ B[2:, 3:]],
])
assert np.array_equal(C_direct, C_nonsq)

# 2. 浮点数下分块累加顺序不同会导致最后几位微小差异 (不可用 == 比较)
rng = np.random.default_rng(0)
Af = rng.standard_normal((256, 256), dtype=np.float32)
Bf = rng.standard_normal((256, 256), dtype=np.float32)
Cf_direct = Af @ Bf
Cf_tiled = np.zeros_like(Cf_direct)
b = 64
for i in range(0, 256, b):
    for j in range(0, 256, b):
        for k in range(0, 256, b):
            Cf_tiled[i:i + b, j:j + b] += Af[i:i + b, k:k + b] @ Bf[k:k + b, j:j + b]

print("float32 逐位 == :", np.array_equal(Cf_direct, Cf_tiled))   # False
print("最大绝对误差:", np.max(np.abs(Cf_direct - Cf_tiled)))        # 4.196167e-05
```

### 5. 常见误区 (Common Pitfalls)

* **以为各块积可以各自独立算完**：输出块之间独立，但同一 $\mathbf{C}_{IJ}$ 沿 $K$ 的块积 $\mathbf{A}_{IK}\mathbf{B}_{KJ}$ 必须相加（概念入门 §3）。
* **以为分块加速是因为减少了乘法次数，或以为 FlashAttention 减少了计算量**：两者省的都是 HBM 读写，乘加次数不变，FlashAttention 的 FLOPs 甚至略增（AI 拓展 §1–§2）。
* **在浮点数下用 `==` 检验分块结果**：不同分块尺寸改变加法顺序，IEEE-754 结果常在最后几位不同（AI 拓展 §4），要用 `allclose`。

---

> **核心要点 (Key Takeaway)**:  
> **将满足相容分块条件（$\mathbf{A}$ 的列划分等于 $\mathbf{B}$ 的行划分）的矩阵切分成子块后，分块乘法严格服从 $\mathbf{C}_{IJ} = \sum_K \mathbf{A}_{IK}\mathbf{B}_{KJ}$——与标量矩阵乘法同形，只是每个“元素”换成不可交换的子矩阵乘积，且所得结果在实数意义上与直接整矩阵相乘完全一致（本题均得 $\mathbf{C} = \begin{bmatrix} 11 & 5 & 8 & 12 \\ 27 & 13 & 24 & 28 \\ 43 & 21 & 40 & 44 \\ 59 & 29 & 56 & 60 \end{bmatrix}$）。**
>
> 输出块之间可以并行，块内沿 $K$ 累加。GPU 的分块 GEMM 利用这一点，在不减少乘加次数的前提下把 HBM 读取量减少约 $b$ 倍（$4096\times 4096$ 取 $b=128$ 时从约 $1.37 \times 10^{11}$ 降到 $1.07 \times 10^9$ 个元素），但一级分块在 FP16 下的算术强度只有约 $b/2 = 64$ FLOP/byte，还要靠 L2 缓存复用才能进入计算受限。同一结构还支撑着 **FlashAttention**（分块 + Online Softmax，省 HBM 读写而非 FLOPs）与**张量并行**。
