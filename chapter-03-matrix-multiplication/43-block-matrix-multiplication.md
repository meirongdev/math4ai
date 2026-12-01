# 分块矩阵乘法：相容分块、GPU SRAM 分片与 Transformer 优化 (Block Matrix Multiplication: Compatible Partitioning, GPU SRAM Tiling, and Transformer Optimization)

[Problem 31](./31-multiply-2x2-matrices.md) 介绍了按标量元素计算矩阵乘法 $C_{ij} = \sum_k A_{ik}B_{kj}$，[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) 指出 GPU 真正提速靠的是把大矩阵切成小块放进高速片上内存（Tiled GEMM）。本篇正式把这两块内容接起来：**分块矩阵乘法 (Block Matrix Multiplication)**。

把 $4 \times 4$ 矩阵切分成 $4$ 块 $2 \times 2$ 子矩阵后，只要满足**相容分块 (Compatible Partitioning)** 条件，块与块之间的乘法依然服从和标量一模一样的“行乘列再相加”规则——只是把数字乘法换成了子矩阵乘法。但走到工程深处还有三点必须分清：第一，输出分块之间互不干扰可以并行，但**同一输出块内部的各组内侧乘积必须相加**（而且每个块内乘序不能交换）；第二，分块没有减少一次浮点乘法，它省下的是百倍级慢速显存（HBM）读写；第三，Transformer 中的注意力层之所以单靠普通分块 GEMM 还不够、需要 **FlashAttention**，正是因为 $\mathbf{Q}\mathbf{K}^T$ 与 $\mathbf{P}\mathbf{V}$ 之间夹着一行必须先归约再加权的 Softmax。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么矩阵可以“切成块再按标量规则相乘”？

设 $\mathbf{A}$、$\mathbf{B}$ 都是 $4 \times 4$ 矩阵，沿着第 $2$ 行之后和第 $2$ 列之后各画一刀，把它们各分成 $2 \times 2$ 的分块矩阵：

$$\mathbf{A} = \begin{bmatrix} \mathbf{A}_{11} & \mathbf{A}_{12} \\ \mathbf{A}_{21} & \mathbf{A}_{22} \end{bmatrix}, \qquad \mathbf{B} = \begin{bmatrix} \mathbf{B}_{11} & \mathbf{B}_{12} \\ \mathbf{B}_{21} & \mathbf{B}_{22} \end{bmatrix}, \qquad \mathbf{C} = \mathbf{A}\mathbf{B} = \begin{bmatrix} \mathbf{C}_{11} & \mathbf{C}_{12} \\ \mathbf{C}_{21} & \mathbf{C}_{22} \end{bmatrix}$$

以左上角 $2 \times 2$ 子块 $\mathbf{C}_{11}$ 为例，按标量定义展开它的任意元素 $C_{ij}$（$i, j \in \{1, 2\}$）：

$$C_{ij} = \sum_{k=1}^{4} A_{ik}B_{kj} = \underbrace{\sum_{k=1}^{2} A_{ik}B_{kj}}_{(\mathbf{A}_{11}\mathbf{B}_{11})_{ij}} + \underbrace{\sum_{k=3}^{4} A_{ik}B_{kj}}_{(\mathbf{A}_{12}\mathbf{B}_{21})_{ij}}$$

把求和号一拆为二，前半段恰好是子矩阵乘积 $\mathbf{A}_{11}\mathbf{B}_{11}$，后半段恰好是 $\mathbf{A}_{12}\mathbf{B}_{21}$！因此整块满足：

$$\mathbf{C}_{IJ} = \sum_{K=1}^{2} \mathbf{A}_{IK}\mathbf{B}_{KJ} \quad (I, J \in \{1, 2\})$$

加法本来就满足交换律和结合律，所以“先分别乘出整块再把块加起来”与“把大矩阵按标量直接乘出来”在数学上**完全等价**。

### 2. 相容分块条件：块不必是方阵，但“内侧刀口”必须对齐

切分大矩阵时不能随手乱切，必须满足三条边界规则：

1. **$\mathbf{A}$ 的列划分必须与 $\mathbf{B}$ 的行划分完全一致**：设 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 按列切成宽 $n_1 + n_2 + \cdots + n_r = n$，则 $\mathbf{B} \in \mathbb{R}^{n \times p}$ 按行切出的高度必须**一一对应**为 $n_1 + n_2 + \cdots + n_r = n$，这样每个子乘积 $\mathbf{A}_{IK}\mathbf{B}_{KJ}$ 的内侧维度 $n_K$ 才相容。
2. **外侧划分相互独立，子块不必是方阵或等大**：$\mathbf{A}$ 的行划分 $(m_1 + m_2 + \cdots)$ 和 $\mathbf{B}$ 的列划分 $(p_1 + p_2 + \cdots)$ 可以各自任取（例如 Step 7 会把 $4\times 4$ 矩阵按 $(1+3)\times(2+2)$ 乘 $(2+2)\times(3+1)$ 切分，同样完全正确）。
3. **块内乘序绝不能交换**：$\mathbf{A}_{11}\mathbf{B}_{11}$ 不能写成 $\mathbf{B}_{11}\mathbf{A}_{11}$，因为子矩阵乘法一般不满足交换律（[Problem 31](./31-multiply-2x2-matrices.md)）。

### 3. 并行与累加的分工：哪些算得独立，哪些必须汇合？

* **不同输出块 $\mathbf{C}_{IJ}$ 之间完全独立**：算 $\mathbf{C}_{11}$、$\mathbf{C}_{12}$、$\mathbf{C}_{21}$、$\mathbf{C}_{22}$ 彼此不写同一块结果内存，GPU 可以把它们直接分给不同流式多处理器（SM）同时并行计算，互不锁步。
* **同一输出块 $\mathbf{C}_{IJ}$ 内部的 $K$ 分块必须累加**：例如算 $\mathbf{C}_{11}$ 时，$\mathbf{A}_{11}\mathbf{B}_{11}$ 和 $\mathbf{A}_{12}\mathbf{B}_{21}$ 都只是部分和，必须相加才能得到最终的 $\mathbf{C}_{11}$。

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
| “划分为四个 $2\times 2$ 子块” | 把 $4\times 4$ 矩阵沿中线切成 $2\times 2$ 网格 | 写出 $\mathbf{A}_{IK}$ 与 $\mathbf{B}_{KJ}$ 各自对应的 $2\times 2$ 子矩阵（Step 1） |
| “验证遵循相同的行乘列规则” | 检验 $\mathbf{C}_{IJ} = \mathbf{A}_{I1}\mathbf{B}_{1J} + \mathbf{A}_{I2}\mathbf{B}_{2J}$ | 逐块展开四组 $2\times 2$ 乘法并相加（Step 2–5） |
| “与直接 $4\times 4$ 相乘结果完全一致” | 核对 $16$ 个元素及更一般的非方阵分块 | 直接算一遍对比，并验证非对称相容分块（Step 6–7） |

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

* **把子块当成“放大版的元素”**：求 $\mathbf{C}_{IJ}$ 时，把 $\mathbf{A}$ 的第 $I$ 块行与 $\mathbf{B}$ 的第 $J$ 块列对应相乘再相加。
* **四块之间互不依赖，每块内部各需两次 $2\times 2$ 乘加**：总计 $8$ 次 $2\times 2$ 乘法（共 $8\times 8=64$ 次标量乘加），与直接乘两个 $4\times 4$ 矩阵（$4^3=64$ 次标量乘加）计算量完全相同。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出 $\mathbf{A}$ 与 $\mathbf{B}$ 的 $2 \times 2$ 分块**

$$\mathbf{A}_{11} = \begin{bmatrix} 1 & 2 \\ 5 & 6 \end{bmatrix}, \quad \mathbf{A}_{12} = \begin{bmatrix} 3 & 4 \\ 7 & 8 \end{bmatrix}, \quad \mathbf{A}_{21} = \begin{bmatrix} 9 & 10 \\ 13 & 14 \end{bmatrix}, \quad \mathbf{A}_{22} = \begin{bmatrix} 11 & 12 \\ 15 & 16 \end{bmatrix}$$

$$\mathbf{B}_{11} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix}, \quad \mathbf{B}_{12} = \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix}, \quad \mathbf{B}_{21} = \begin{bmatrix} 2 & 1 \\ 1 & 0 \end{bmatrix}, \quad \mathbf{B}_{22} = \begin{bmatrix} 0 & 1 \\ 1 & 2 \end{bmatrix}$$

这里 $\mathbf{A}$ 的列划分 $(2 + 2)$ 与 $\mathbf{B}$ 的行划分 $(2 + 2)$ 完全匹配，满足相容分块条件。

**Step 2: 计算左上块 $\mathbf{C}_{11} = \mathbf{A}_{11}\mathbf{B}_{11} + \mathbf{A}_{12}\mathbf{B}_{21}$**

其中的每一项本身都是一次 $2 \times 2$ 矩阵乘法（[Problem 31](./31-multiply-2x2-matrices.md)）：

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

只要 $\mathbf{A}$ 的列切法等于 $\mathbf{B}$ 的行切法，外侧切法可以随意选。例如把 $\mathbf{A}$ 切为行 $(1 + 3)$、列 $(2 + 2)$，把 $\mathbf{B}$ 切为行 $(2 + 2)$、列 $(3 + 1)$，于是左上块 $\mathbf{C}'_{11}$ 为 $1 \times 3$ 矩阵：

$$\mathbf{C}'_{11} = \begin{bmatrix} 1 & 2 \end{bmatrix}\begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \end{bmatrix} + \begin{bmatrix} 3 & 4 \end{bmatrix}\begin{bmatrix} 2 & 1 & 0 \\ 1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 & 4 \end{bmatrix} + \begin{bmatrix} 10 & 3 & 4 \end{bmatrix} = \begin{bmatrix} 11 & 5 & 8 \end{bmatrix} \;\checkmark$$

这正是完整输出矩阵第 $1$ 行的前 $3$ 个元素。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 现代 GPU 如何靠分块矩阵乘法 (Tiled GEMM) 节省百倍显存带宽？

把矩阵切成块并不是为了减少算术乘法次数（总 MAC 永远是 $N^3$），而是为了匹配 GPU 的**两级存储结构**（衔接 [Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）：

* **容量大但较慢的高带宽显存 (HBM)**：例如 NVIDIA A100 有 $80$ GB 容量、带宽约 $2.0$ TB/s；若不算分块地直接从 HBM 取数算 $N \times N$ 乘法，每个标量位置都要反复读取两整条长 $N$ 的向量，总读取次数高达 $2N^3$ 级。
* **容量极小但极快的片上共享内存 (SRAM) 与寄存器**：把 $\mathbf{A}, \mathbf{B}, \mathbf{C}$ 切成 $b \times b$ 的瓷砖块（Tile），每次从 HBM 读入一对 $b \times b$ 块进 SRAM 并送进 Tensor Core 一次完成全部 $b^3$ 次乘加，再沿 $K$ 块在寄存器里累加完 $\mathbf{C}_{IJ}$ 后才写回 HBM。总 HBM 读取次数降为：
  $$\text{HBM 读取量} \approx \left(\frac{N}{b}\right)^3 \cdot 2b^2 = \frac{2N^3}{b}$$
  **HBM 流量直接缩小了 $b$ 倍**！以 $N = 4096,\ b = 128$ 为例，朴素按元素读取约 $1.37 \times 10^{11}$ 次，而 $128 \times 128$ 分块仅需约 $1.07 \times 10^9$ 次——足足省下 **$128$ 倍** HBM 访问，让算术强度瞬间跨过 GPU 的屋顶线拐点。

### 2. Transformer 优化的真正核心：为什么仅有普通分块 GEMM 还不够？

线性层投影（$\mathbf{Q}, \mathbf{K}, \mathbf{V}, \mathbf{O}$ 与 FFN）早已通过 cuBLAS 默认使用了上述分块 GEMM。真正长期卡住长文本 Transformer 训练和推理的瓶颈，是夹在两步矩阵乘法中间的 **Self-Attention**：

$$\mathbf{O} = \operatorname{Softmax}\!\left(\frac{\mathbf{Q}\mathbf{K}^T}{\sqrt{d_k}}\right)\mathbf{V}$$

* **普通做法的瓶颈**：$\mathbf{Q}\mathbf{K}^T$ 产出的注意力分数矩阵尺寸是 $T \times T$（当序列长 $T = 32{,}768$ 时，单个头就超过 $10^9$ 个元素！）。标准分块 GEMM 算完 $\mathbf{S} = \mathbf{Q}\mathbf{K}^T$ 后，必须先写回 HBM，再读出来做整行归一化 Softmax，最后再读回做 $\mathbf{P}\mathbf{V}$——HBM 读写和显存占用呈 $O(T^2)$ 爆炸。
* **FlashAttention = 分块矩阵乘法 + Online Softmax**：FlashAttention 将 $\mathbf{Q}$ 按行分块、将 $\mathbf{K}$ 和 $\mathbf{V}$ 按列/行分块依次装进 SRAM，并在遍历 $K$ 分块时动态维护每行局部最大值 $m_i$ 与指数和归一化因子 $\ell_i$（称为 **Online Softmax**），每扫过一个块就按指数修正系数 $e^{m_{\text{old}} - m_{\text{new}}}$ 实时重缩放部分输出块 $\mathbf{O}_I$，整套“$\mathbf{Q}\mathbf{K}^T \to \text{Softmax} \to \mathbf{P}\mathbf{V}$”全程留在 SRAM 中完成，**从不在 HBM 里物化 $T \times T$ 矩阵**，从而在保持精确等价的同时把显存压成 $O(T)$、大幅加速训练。

### 3. 从单卡分块到分布式与量化：张量并行 (Tensor Parallelism) 与分块量化

分块矩阵乘法的代数结构，还直接支撑着大模型系统里的另外两项核心工程技术：

1. **分布式张量并行 (Megatron-LM)**：当单个权重矩阵大到一张 GPU 放不下时，直接按块切分到多张卡上：
   * **列并行 (Column-Parallel)**：把权重按列切成 $\mathbf{W} = [\mathbf{W}_1 \mid \mathbf{W}_2]$，两张卡各算 $\mathbf{X}\mathbf{W}_1$ 与 $\mathbf{X}\mathbf{W}_2$，各自只出半截列块，**中间零通信**；
   * **行并行 (Row-Parallel)**：紧接着下一层按行切成 $\begin{bmatrix} \mathbf{W}_3 \\ \mathbf{W}_4 \end{bmatrix}$，两张卡算出部分积 $(\mathbf{X}\mathbf{W}_1)\mathbf{W}_3$ 与 $(\mathbf{X}\mathbf{W}_2)\mathbf{W}_4$，再执行一次 `all-reduce` 求和——这在数学上就是跨物理设备的 $\mathbf{C}_{11} = \mathbf{A}_{11}\mathbf{B}_{11} + \mathbf{A}_{12}\mathbf{B}_{21}$！
2. **分块量化 (Block-wise Quantization)**：在 FP8 / INT4 量化中，如果整张大矩阵共用一个全局缩放因子，只要出现几个极大离群值就会拖垮全矩阵精度；把矩阵切成 $16\times 16$ 或 $1\times 128$ 的小块后，每个小块各自独立维护缩放系数，再直接送入分块矩阵乘法内核恢复数值，大幅降低量化误差。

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

# 1. 2x2 分块相乘并拼接
A11, A12, A21, A22 = A[:2, :2], A[:2, 2:], A[2:, :2], A[2:, 2:]
B11, B12, B21, B22 = B[:2, :2], B[:2, 2:], B[2:, :2], B[2:, 2:]

C_block = np.block([
    [A11 @ B11 + A12 @ B21, A11 @ B12 + A12 @ B22],
    [A21 @ B11 + A22 @ B21, A21 @ B12 + A22 @ B22],
])
assert np.array_equal(C_direct, C_block)

# 2. 非方阵相容分块验证：A 按 (1+3)x(2+2)，B 按 (2+2)x(3+1)
C_nonsq = np.block([
    [A[:1, :2] @ B[:2, :3] + A[:1, 2:] @ B[2:, :3],
     A[:1, :2] @ B[:2, 3:] + A[:1, 2:] @ B[2:, 3:]],
    [A[1:, :2] @ B[:2, :3] + A[1:, 2:] @ B[2:, :3],
     A[1:, :2] @ B[:2, 3:] + A[1:, 2:] @ B[2:, 3:]],
])
assert np.array_equal(C_direct, C_nonsq)

# 3. 浮点数下分块累加顺序不同会导致最后几位微小差异 (不可用 == 比较)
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

* **以为“切分成的各个块产品可以各自独立算完”**：输出块 $\mathbf{C}_{IJ}$ 彼此独立，但计算单个 $\mathbf{C}_{IJ}$ 时，沿内侧块索引 $K$ 算出的各块积 $\mathbf{A}_{IK}\mathbf{B}_{KJ}$ **必须相加**，不是独立输出。
* **以为分块必须切成等大的小方阵**：只要 $\mathbf{A}$ 的列划分与 $\mathbf{B}$ 的行划分一一对齐（相容分块），各块可以是任意大小不均的矩形子矩阵。
* **以为“分块加速是因为减少了乘法次数”**：分块做的标量乘加总数依然是 $mnp$；加速来自提高片上 SRAM 复用率、把慢速 HBM 带宽流量砍掉 $b$ 倍。
* **以为普通分块 GEMM 就足以高效跑通 Transformer 注意力**：普通分块 GEMM 无法直接越过中间的逐行 Softmax；高效注意力必须配合 Online Softmax（即 FlashAttention），才能免去在 HBM 里读写 $T \times T$ 注意力矩阵。
* **在子块乘积中交换顺序，或在浮点数下用 `==` 检验分块结果**：子矩阵不满足交换律，且不同分块尺寸改变加法结合顺序，IEEE-754 浮点结果往往在最后几位有微小偏移（必须用 `allclose`）。

### 6. 术语加油站 (Terminology Glossary)

* **相容分块 (Compatible Partitioning)**：将 $\mathbf{A}\mathbf{B}$ 分块时要求 $\mathbf{A}$ 的列划分宽度与 $\mathbf{B}$ 的行划分高度一一相等的合法切分条件。
* **分块矩阵乘法 (Tiled GEMM)**：把大矩阵切进 GPU 片上共享内存 (SRAM) 与寄存器反复读写计算的底层算法，将慢速显存 (HBM) 访问量压缩约块边长 $b$ 倍。
* **Online Softmax**：沿 Key 分块逐块维护局部最大值与指数和缩放因子的归约算法，使 Softmax 无需提前读完一整行全局分数即可精确分块计算。
* **FlashAttention**：将分块矩阵乘法与 Online Softmax 融合在 GPU SRAM 中的注意力算法，避免在显存中物化 $O(T^2)$ 规模的注意力矩阵。

---

> **核心要点 (Key Takeaway)**:  
> **将满足相容分块条件（$\mathbf{A}$ 的列划分等于 $\mathbf{B}$ 的行划分）的矩阵切分成子块后，分块乘法严格服从 $\mathbf{C}_{IJ} = \sum_K \mathbf{A}_{IK}\mathbf{B}_{KJ}$——与标量矩阵乘法同形，只是每个“元素”换成不可交换的子矩阵乘积，且所得结果在实数意义上与直接整矩阵相乘完全一致（本题均得 $\mathbf{C} = \begin{bmatrix} 11 & 5 & 8 & 12 \\ 27 & 13 & 24 & 28 \\ 43 & 21 & 40 & 44 \\ 59 & 29 & 56 & 60 \end{bmatrix}$）。**
>
> 在工程上，输出块 $\mathbf{C}_{IJ}$ 之间相互独立可并行计算，而块内沿 $K$ 的累加复用使片上 SRAM 分块（Tiled GEMM）能在不减少总乘加次数的情况下把慢速 HBM 读写量缩小约块边长 $b$ 倍（如 $4096\times 4096$ 取 $b=128$ 时省下 $128\times$ 访问）；进一步结合 **Online Softmax** 构成的 **FlashAttention** 以及跨卡分块累加的**张量并行**，才是现代 Transformer 高效训练与长序列推理的底层支柱。
