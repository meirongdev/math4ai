# 4 个输入样本批量乘以权重矩阵：并行处理与算术强度 (Multiply Batch of 4 Inputs × Weight Matrix: Batch Processing and Arithmetic Intensity)

[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 把 $4$ 个输入样本叠成矩阵 $\mathbf{X}$，演示了**一个神经元**如何通过 $\mathbf{X}\mathbf{w}$ 一次算出整批得分；[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 引入了**行样本约定** $\mathbf{X}\mathbf{W}_{\text{row}}$，把多个神经元也并排进矩阵右侧，将算式推广到 $(m \times n)(n \times p)$。本篇把这两条线索合在一起：用 $4$ 个 $3$ 维输入样本组成批矩阵 $\mathbf{X}$（$4 \times 3$），一次性乘以 $3 \to 2$ 的全连接层权重矩阵 $\mathbf{W}$（$3 \times 2$），在一次运算中得到全部 $4$ 个样本的 $2$ 维输出 $\mathbf{Z} = \mathbf{X}\mathbf{W}$（$4 \times 2$）。

这一步手算非常直观，但工程上最容易被误解的恰恰是“**为什么 GPU 喜欢这样批处理**”。把 $4$ 次向量乘矩阵并成 $1$ 次矩阵乘矩阵，**乘加总次数一次也没有减少**（都是 $24$ 次）；而且就算只有 $1$ 个样本，单次矩阵乘向量内部也早有大量乘法和求和可以并行。真正让 GPU 提速数倍乃至上百倍的，是同一份权重矩阵 $\mathbf{W}$ 只需从显存读取一次就能被 $N$ 个样本重复使用——把受限于显存带宽的矩阵乘向量（GEMV）变成高**算术强度 (Arithmetic Intensity)** 的分块矩阵乘法（GEMM），让 Tensor Core 跑满算力。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 把 $N$ 个样本叠成矩阵：从“算 $N$ 次向量”到“算 $1$ 次矩阵”

[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 用列向量约定 $\mathbf{z} = \mathbf{W}_{\text{col}}\mathbf{x}$ 把单个 $3$ 维输入映射成 $2$ 维输出。如果要依次处理 $N = 4$ 个 $3$ 维样本 $\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3, \mathbf{x}_4 \in \mathbb{R}^3$，按工程框架常用的**行样本约定**（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2），只需把每个样本转置成行向量 $\mathbf{x}_i^T \in \mathbb{R}^{1 \times 3}$，由上到下叠成一个 $4 \times 3$ 的**批输入矩阵 (Batch Input Matrix)** $\mathbf{X}$：

$$\mathbf{X} = \begin{bmatrix} \mathbf{x}_1^T \\ \mathbf{x}_2^T \\ \mathbf{x}_3^T \\ \mathbf{x}_4^T \end{bmatrix} \in \mathbb{R}^{4 \times 3}, \qquad \mathbf{Z} = \mathbf{X}\mathbf{W} = \begin{bmatrix} \mathbf{x}_1^T\mathbf{W} \\ \mathbf{x}_2^T\mathbf{W} \\ \mathbf{x}_3^T\mathbf{W} \\ \mathbf{x}_4^T\mathbf{W} \end{bmatrix} \in \mathbb{R}^{4 \times 2}$$

对应 $(m \times n)(n \times p) = (m \times p)$ 的维度分工（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2）：

* **$m = N = 4$（左侧外维度）**：**批大小 (Batch Size)**，表示一次一起前向传播 $4$ 个样本；
* **$n = d_{\text{in}} = 3$（内侧维度）**：每个输入样本的特征维度，在求和中消去；
* **$p = d_{\text{out}} = 2$（右侧外维度）**：这一层的输出神经元数量，也是每个样本输出的维度。

注意记号上的细节：因为本书默认把孤立向量 $\mathbf{x}_i$ 写成列向量（$3 \times 1$），所以当它作为矩阵 $\mathbf{X}$ 的第 $i$ 行放在 $\mathbf{W}$（$3 \times 2$）左边时，应当写成行向量 $\mathbf{x}_i^T$ 或切片 $\mathbf{X}_{i,:}$（$1 \times 3$），这样 $(1 \times 3)(3 \times 2) = (1 \times 2)$ 的形状才合法。

### 2. 行线性组合视角 vs. 列神经元点积视角

计算 $\mathbf{Z} = \mathbf{X}\mathbf{W}$ 有两种完全等价、但在理解神经网络时分工不同的读法（[Problem 31](./31-multiply-2x2-matrices.md) Step 5–6）：

| 读法 | 公式 | 在网络中的物理含义 | 本题 $\mathbf{W} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$ 下怎么看 |
| --- | --- | --- | --- |
| **按样本行展开**（行视角） | $\mathbf{z}_i^T = \sum_{k=1}^{3} X_{ik}\mathbf{W}_{k,:}$ | 第 $i$ 个样本的 $3$ 个特征，分别乘以各特征对应的“输出分配行”再相加 | 特征 $1$ 只去输出 $1$（$[1, 0]$），特征 $2$ 只去输出 $2$（$[0, 1]$），特征 $3$ 同时等量贡献给两个输出（$[1, 1]$） |
| **按神经元列展开**（列视角） | $\mathbf{Z}_{:,j} = \mathbf{X}\mathbf{W}_{:,j}$ | 第 $j$ 个神经元拿着自己的权重列，一次给整批 $4$ 个样本打分（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)） | 神经元 $1$ 计算 $x_1 + x_3$（权重 $[1, 0, 1]^T$），神经元 $2$ 计算 $x_2 + x_3$（权重 $[0, 1, 1]^T$） |

两种视角最终会算出完全一样的 $8$ 个数字：对任意输入 $[x_1, x_2, x_3]$，本层权重矩阵执行的线性规则都是 $[x_1 + x_3,\ x_2 + x_3]$。手算本题时，用行视角可以一次把一个样本的两个输出分量同时算出来，因此只需写 $4$ 步（Step 2–5）；列视角则直接把结果联系回 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 的批量点积（Step 7）。

### 3. 样本独立性与完整的神经层公式

观察 $\mathbf{Z} = \mathbf{X}\mathbf{W}$ 的每一行：$\mathbf{z}_i^T = \mathbf{x}_i^T\mathbf{W}$ **只依赖第 $i$ 个输入样本 $\mathbf{x}_i$ 和共享的权重 $\mathbf{W}$**，与其他样本 $\mathbf{x}_{k \ne i}$ 完全无关。这带来两个直接性质（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §2）：

1. **逐样本前向独立**：把第 $1$ 个样本单独算一次，和把它放进 $4$ 个样本的批次里一起算，数学结果完全相同；
2. **置换等变性 (Permutation Equivariance)**：把 $\mathbf{X}$ 的行顺序打乱，输出 $\mathbf{Z}$ 只是按相同顺序重新排列行，数值本身不变。

不过要留意，纯矩阵乘法 $\mathbf{X}\mathbf{W}$ 只是完整全连接层的**线性预激活部分**。真实网络层通常还要加上广播偏置 $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ 和逐元素非线性激活 $\sigma(\cdot)$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) AI 拓展 §1）：

$$\mathbf{H} = \sigma\!\left(\mathbf{X}\mathbf{W} + \mathbf{1}_N\mathbf{b}^T\right)$$

其中 $\mathbf{1}_N\mathbf{b}^T$ 把长度 $d_{\text{out}}$ 的偏置向量复制并加到每一行上（现代部分大语言模型的线性投影层会省略偏置 $\mathbf{b}$）。

---

## 数学符号说明 (Notation)

- **批量输入矩阵 (Batch Input Matrix)**: $\mathbf{X} \in \mathbb{R}^{4 \times 3}$，第 $i$ 行 $\mathbf{X}_{i,:} = \mathbf{x}_i^T \in \mathbb{R}^{1 \times 3}$ 表示第 $i$ 个 $3$ 维输入样本（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)、[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）
- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{3 \times 2}$，行样本约定 $\mathbf{W}_{\text{row}}$：第 $k$ 行 $\mathbf{W}_{k,:}$ 表示第 $k$ 个特征对输出各维的贡献权重，第 $j$ 列 $\mathbf{W}_{:,j}$ 表示第 $j$ 个神经元的权重向量（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）
- **批量输出矩阵 (Batch Output Matrix)**: $\mathbf{Z} = \mathbf{X}\mathbf{W} \in \mathbb{R}^{4 \times 2}$，第 $i$ 行 $\mathbf{Z}_{i,:} = \mathbf{z}_i^T \in \mathbb{R}^{1 \times 2}$ 为第 $i$ 个样本的 $2$ 维预激活输出
- **形状参数 (Shape Parameters)**: 批大小 $N = 4$（外侧行维 $m$），输入维度 $d_{\text{in}} = 3$（内侧维 $n$），输出维度 $d_{\text{out}} = 2$（外侧列维 $p$）
- **全 1 向量 (All-Ones Vector)**: $\mathbf{1}_N \in \mathbb{R}^N$，用于行列校验和 $\mathbf{1}_4^T\mathbf{Z} = (\mathbf{1}_4^T\mathbf{X})\mathbf{W}$ 及偏置广播 $\mathbf{1}_N\mathbf{b}^T$（[Problem 31](./31-multiply-2x2-matrices.md) Step 8）
- **梯度矩阵 (Gradient Matrices)**: $\mathbf{G}_{\mathbf{Z}} = \nabla_{\mathbf{Z}}L \in \mathbb{R}^{4 \times 2}$、$\mathbf{G}_{\mathbf{W}} = \nabla_{\mathbf{W}}L \in \mathbb{R}^{3 \times 2}$、$\mathbf{G}_{\mathbf{X}} = \nabla_{\mathbf{X}}L \in \mathbb{R}^{4 \times 3}$（AI 拓展 §2）

---

## 实践练习 (Problem 38)

### 4 个输入样本批量乘以权重矩阵 (Multiply Batch of 4 Inputs × Weight Matrix)

**难度等级**: Intermediate (中级)  
**核心概念**: 通过矩阵乘法同时处理多个样本 (Processing multiple samples simultaneously via matrix multiplication)

#### 问题描述 (Problem Statement)

将 $4$ 个 $3$ 维输入样本按行堆叠成矩阵 $\mathbf{X}$（形状 $4 \times 3$），乘以权重矩阵 $\mathbf{W}$（形状 $3 \times 2$），在一次矩阵乘法中同时求出全部 $4$ 个样本的输出 $\mathbf{Z} = \mathbf{X}\mathbf{W}$。

#### 给定数值 (Given Values)

$$\mathbf{X} = \begin{bmatrix} 1 & 0 & 2 \\ 0 & 1 & 1 \\ 2 & 1 & 0 \\ 1 & 1 & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 3}, \qquad \mathbf{W} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}$$

按行写成列表形式为 `X = [[1, 0, 2], [0, 1, 1], [2, 1, 0], [1, 1, 1]]` 与 `W = [[1, 0], [0, 1], [1, 1]]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “$4$ 个 $3$ 维样本堆叠成 $\mathbf{X}$ ($4 \times 3$)” | 把 $\mathbf{x}_1^T, \ldots, \mathbf{x}_4^T$ 按行排成批矩阵 | 先确认内侧维度 $3 = 3$ 相容，结果共有 $4 \times 2 = 8$ 个元素（Step 1） |
| “乘以权重矩阵 $\mathbf{W}$ ($3 \times 2$)” | 行样本约定 $\mathbf{Z} = \mathbf{X}\mathbf{W}$ | 用 $\mathbf{W}$ 各行的线性组合逐样本算出 $\mathbf{z}_1^T, \ldots, \mathbf{z}_4^T$（Step 2–5） |
| “在一次运算中求出全部输出” | 合并为整批矩阵 $\mathbf{Z}$ 并核对正确性 | 汇总 $\mathbf{Z}$，再分别从列点积、外积之和与校验和交叉验算（Step 6–8） |

#### 批处理结构示意图 (Batch Processing Diagram)

```text
                                 col 1  col 2
                                   |      |
                                   v      v
                           W = [   1      0   ]  (3 x 2)  <- row 1: x1 -> z1
                               [   0      1   ]           <- row 2: x2 -> z2
                               [   1      1   ]           <- row 3: x3 -> (z1, z2)

                X                  Z = X W
sample 1 -> [ 1  0  2 ]        [   3      2   ]
sample 2 -> [ 0  1  1 ]        [   1      2   ]  (4 x 2)
sample 3 -> [ 2  1  0 ]        [   2      1   ]
sample 4 -> [ 1  1  1 ]        [   2      2   ]
              (4 x 3)
```

* **左侧 $\mathbf{X}$ 每一行是一个样本**：沿着每一行往右看，就是该样本在 $\mathbf{Z}$ 中对应的 $2$ 维输出向量。
* **上方 $\mathbf{W}$ 每一列是一个神经元**：沿着每一列往下看，就是该神经元为整批 $4$ 个样本分别打出的分数。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 核对形状规则与总计算量**

$$\mathbf{X}\text{ 的形状为 } 4 \times \mathbf{3}, \qquad \mathbf{W}\text{ 的形状为 } \mathbf{3} \times 2 \quad\Longrightarrow\quad \mathbf{Z} = \mathbf{X}\mathbf{W}\text{ 的形状为 } 4 \times 2$$

内侧维度 $d_{\text{in}} = 3$ 相等，在点积求和中消去；外侧维度 $N = 4$ 与 $d_{\text{out}} = 2$ 留作输出形状，共需计算 $4 \times 2 = 8$ 个元素。每个元素需要 $3$ 次乘法与 $2$ 次加法，整批共计 $4 \times 3 \times 2 = 24$ 次乘法与 $4 \times 2 \times (3 - 1) = 16$ 次加法（即 $24$ 次乘加 / $40$ 次基础算术运算）。注意如果逐个样本单独乘 $\mathbf{W}$，每次需 $3 \times 2 = 6$ 次乘加，$4$ 次合计仍然是 $4 \times 6 = 24$ 次乘加——批处理**没有减少乘加总数**。

**Step 2: 计算第 1 个样本的输出 $\mathbf{z}_1^T = \mathbf{x}_1^T\mathbf{W}$**

按行视角（概念入门 §2），把 $\mathbf{x}_1^T = [1, 0, 2]$ 的三个特征当作系数，对 $\mathbf{W}$ 的三行做线性组合：

$$\mathbf{z}_1^T = \mathbf{x}_1^T\mathbf{W} = 1 \cdot [1, 0] + 0 \cdot [0, 1] + 2 \cdot [1, 1] = [1 + 0 + 2,\; 0 + 0 + 2] = [3,\; 2]$$

第 $1$ 个样本在第 $1$ 个特征上有 $1$，第 $3$ 个特征上有 $2$，因此输出为 $[3, 2]$。

**Step 3: 计算第 2 个样本的输出 $\mathbf{z}_2^T = \mathbf{x}_2^T\mathbf{W}$**

代入 $\mathbf{x}_2^T = [0, 1, 1]$：

$$\mathbf{z}_2^T = \mathbf{x}_2^T\mathbf{W} = 0 \cdot [1, 0] + 1 \cdot [0, 1] + 1 \cdot [1, 1] = [0 + 0 + 1,\; 0 + 1 + 1] = [1,\; 2]$$

**Step 4: 计算第 3 个样本的输出 $\mathbf{z}_3^T = \mathbf{x}_3^T\mathbf{W}$**

代入 $\mathbf{x}_3^T = [2, 1, 0]$：

$$\mathbf{z}_3^T = \mathbf{x}_3^T\mathbf{W} = 2 \cdot [1, 0] + 1 \cdot [0, 1] + 0 \cdot [1, 1] = [2 + 0 + 0,\; 0 + 1 + 0] = [2,\; 1]$$

注意第 $3$ 个样本的第 $3$ 个特征为 $0$，所以前两个特征直接原样落到了输出的两个位置上（因为 $\mathbf{W}$ 的前两行正好构成 $2 \times 2$ 单位矩阵 $\mathbf{I}_2$，见 [Problem 36](./36-identity-matrix-no-transformation.md)）。

**Step 5: 计算第 4 个样本的输出 $\mathbf{z}_4^T = \mathbf{x}_4^T\mathbf{W}$**

代入全 $1$ 样本 $\mathbf{x}_4^T = [1, 1, 1]$：

$$\mathbf{z}_4^T = \mathbf{x}_4^T\mathbf{W} = 1 \cdot [1, 0] + 1 \cdot [0, 1] + 1 \cdot [1, 1] = [1 + 0 + 1,\; 0 + 1 + 1] = [2,\; 2]$$

全 $1$ 样本乘以 $\mathbf{W}$，等价于把 $\mathbf{W}$ 的三行直接相加——即统计 $\mathbf{W}$ 每一列之和（[Problem 31](./31-multiply-2x2-matrices.md) Step 8）。

**Step 6: 汇总整批输出矩阵 $\mathbf{Z}$**

将 $4$ 个样本的输出按原行号堆叠起来：

$$\mathbf{Z} = \mathbf{X}\mathbf{W} = \begin{bmatrix} 3 & 2 \\ 1 & 2 \\ 2 & 1 \\ 2 & 2 \end{bmatrix} \in \mathbb{R}^{4 \times 2}$$

列表形式为 `Z = [[3, 2], [1, 2], [2, 1], [2, 2]]`。用概念入门 §2 的规则 $[x_1 + x_3,\ x_2 + x_3]$ 心算复核：$[1+2,\ 0+2] = [3, 2]$，$[0+1,\ 1+1] = [1, 2]$，$[2+0,\ 1+0] = [2, 1]$，$[1+1,\ 1+1] = [2, 2]$ $\checkmark$。

**Step 7（补充）: 列视角点积、外积展开与校验和验算**

1. **列视角验算**（每个神经元单独对整批 $4$ 个样本做批量点积，见 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)）：
   $$\mathbf{Z}_{:,1} = \mathbf{X}\begin{bmatrix} 1 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 + 2 \\ 0 + 1 \\ 2 + 0 \\ 1 + 1 \end{bmatrix} = \begin{bmatrix} 3 \\ 1 \\ 2 \\ 2 \end{bmatrix}, \qquad \mathbf{Z}_{:,2} = \mathbf{X}\begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 + 2 \\ 1 + 1 \\ 1 + 0 \\ 1 + 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 2 \\ 1 \\ 2 \end{bmatrix} \;\checkmark$$

2. **外积展开**（把输出拆成 $3$ 个输入特征各自对整批贡献的秩 $1$ 矩阵之和，见 [Problem 31](./31-multiply-2x2-matrices.md) Step 7）：
   $$\mathbf{X}\mathbf{W} = \begin{bmatrix} 1 \\ 0 \\ 2 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \end{bmatrix} + \begin{bmatrix} 0 \\ 1 \\ 1 \\ 1 \end{bmatrix}\begin{bmatrix} 0 & 1 \end{bmatrix} + \begin{bmatrix} 2 \\ 1 \\ 0 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \\ 2 & 0 \\ 1 & 0 \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 0 & 1 \\ 0 & 1 \\ 0 & 1 \end{bmatrix} + \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ 0 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 2 \\ 1 & 2 \\ 2 & 1 \\ 2 & 2 \end{bmatrix} \;\checkmark$$

3. **校验和验算**（基于算法的容错，[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) Step 7）：
   * **列和校验**：$\mathbf{1}_4^T\mathbf{X} = [1+0+2+1,\; 0+1+1+1,\; 2+1+0+1] = [4, 3, 4]$，乘以 $\mathbf{W}$ 得 $[4, 3, 4]\mathbf{W} = [4+4,\; 3+4] = [8, 7]$；核对 $\mathbf{Z}$ 的两列之和：$[3+1+2+2,\; 2+2+1+2] = [8, 7]$ $\checkmark$。
   * **行和校验**：$\mathbf{W}\mathbf{1}_2 = [1+0,\; 0+1,\; 1+1]^T = [1, 1, 2]^T$，左乘 $\mathbf{X}$ 得 $\mathbf{X}[1, 1, 2]^T = [5, 3, 3, 4]^T$；核对 $\mathbf{Z}$ 的四行之和：$[3+2,\; 1+2,\; 2+1,\; 2+2]^T = [5, 3, 3, 4]^T$ $\checkmark$。

**Step 8（补充）: PyTorch 存储约定与样本间的线性关系验证**

* **PyTorch 的转置存储**：`nn.Linear(3, 2, bias=False)` 把权重矩阵按 `(out_features, in_features)` 存为 $\mathbf{W}_{\text{pt}} = \mathbf{W}^T = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$，前向时执行 `X @ weight.T`，得到的正是相同的 $4 \times 2$ 矩阵 $\mathbf{Z}$（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §2，[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1）。若改用数学课本常见的列样本约定，算出的结果则是 $\mathbf{W}_{\text{pt}}\mathbf{X}^T = \mathbf{Z}^T$（$2 \times 4$）。
* **批中样本的线性关系检查**：由于 $\mathbf{X}$ 的前 $3$ 行线性无关、张成整个 $\mathbb{R}^3$，第 $4$ 个样本必可写成前 $3$ 行的线性组合：实际上 $\mathbf{x}_4 = 0.2\,\mathbf{x}_1 + 0.6\,\mathbf{x}_2 + 0.4\,\mathbf{x}_3$。因为矩阵乘法是线性映射，输出第 $4$ 行也必然满足同样系数：
  $$0.2\,[3, 2] + 0.6\,[1, 2] + 0.4\,[2, 1] = [0.6 + 0.6 + 0.8,\; 0.4 + 1.2 + 0.4] = [2,\; 2] = \mathbf{z}_4^T \;\checkmark$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 批处理在 GPU 上真正为什么快：从 GEMV 到 GEMM 与双侧数据复用

把“批处理加速”简单归结为“矩阵乘法解锁了并行计算”并不准确，必须拆开三层来看（结合 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §1）：

1. **总乘加次数并没有减少，单样本也早已能并行**：Step 1 已经看到，处理 $4$ 个样本无论是循环算 $4$ 次还是合并成一次 $\mathbf{X}\mathbf{W}$，都恰好是 $24$ 次乘加；而且就算 $N = 1$（算 $\mathbf{x}_1^T\mathbf{W}$），$3 \times 2$ 个元素乘法也可以同时跑在 GPU 线程上。
2. **核心原因：算术强度跃升，摆脱显存带宽瓶颈**：从数值计算库 BLAS 的视角看，$N = 1$ 的单个样本前向是**矩阵乘向量 (GEMV)**，凑成 $N$ 个样本后变成**矩阵乘矩阵 (GEMM)**。对于形状 $(N \times d_{\text{in}})(d_{\text{in}} \times d_{\text{out}})$ 的 FP16（每元素 $2$ 字节）运算，总浮点运算量为 $2 N d_{\text{in}} d_{\text{out}}$，至少需要从高带宽显存 (HBM) 读写的数据量约为 $2(N d_{\text{in}} + d_{\text{in}} d_{\text{out}} + N d_{\text{out}})$ 字节，因此**算术强度 (Arithmetic Intensity)** 为：
   $$\text{Arithmetic Intensity} = \frac{N d_{\text{in}} d_{\text{out}}}{N d_{\text{in}} + d_{\text{in}} d_{\text{out}} + N d_{\text{out}}} = \frac{1}{\dfrac{1}{d_{\text{out}}} + \dfrac{1}{N} + \dfrac{1}{d_{\text{in}}}}\ \text{FLOP/byte}$$
   以大模型常见尺寸 $d_{\text{in}} = d_{\text{out}} = 4096$ 为例，对照 NVIDIA A100 的屋顶线模型 (Roofline Model) 拐点（半精度算力约 $312$ TFLOPS、显存带宽约 $2.0$ TB/s，拐点约 $156$ FLOP/byte）：

   | 批大小 $N$ | 算术强度 (FLOP/byte) | 相对 $N = 1$ 复用倍率 | 瓶颈状态（相对 A100 $156$ 拐点） |
   | --- | --- | --- | --- |
   | $1$（GEMV） | $1.00$ | $1\times$ | 严重**内存受限 (Memory-Bound)**：算力利用率不足 $1\%$ |
   | $4$（本题大小） | $3.99$ | $\sim 4\times$ | 仍为内存受限，但权重读取开销摊薄到 $1/4$ |
   | $64$ | $62.06$ | $\sim 62\times$ | 接近拐点，吞吐随 $N$ 近似线性增长 |
   | $256$ | $227.56$ | $\sim 228\times$ | 跨过 $156$ 拐点，进入**计算受限 (Compute-Bound)** |
   | $1024$ | $682.67$ | $\sim 683\times$ | 充分计算受限，算力单元接近跑满 |

3. **分块矩阵乘法 (Tiled GEMM)、Tensor Core 与 Kernel 启动开销**：
   * 现代 GPU 通过**分块矩阵乘法 (Tiled GEMM)** 实现这种复用：把 $\mathbf{X}$ 的小块和 $\mathbf{W}$ 的小块从慢速 HBM 搬进片上高速共享内存 (SRAM) 与寄存器，让片上的每个权重和输入块反复做多次乘加；同时调用专为矩阵块（如 $16 \times 16$）设计的 **Tensor Core** 硬件单元。$N = 1$ 时一个 Tensor Core 矩阵片绝大多数行都是空的，硬件根本吃不饱。
   * 此外，在 Python / CUDA 中对 $N$ 个样本各自发一次算子，每次都要付出数微秒的 **Kernel 启动开销 (Kernel Launch Overhead)**，对小矩阵来说启动耗时甚至远超计算本身；一次 `X @ W` 只需要启动 $1$ 个 Kernel。

* **吞吐量 vs. 延迟，以及大模型中的 Prefill 与 Decode**：批处理提升的是单位时间处理的总样本数（**吞吐量**），而不是让单个样本变快（**延迟**；若需等其他请求凑齐一批，单样本等待时间反而增加）。在 LLM 推理中，一次吃进整段提示词的 **Prefill** 阶段把 $T$ 个 token 排成 $(T \times d)$ 矩阵，天然是高算术强度的 GEMM；而逐词自回归生成的 **Decode** 阶段每个请求一次只产生 $1$ 个新 token（$N = 1$ 的 GEMV），现代推理引擎必须用 **Continuous Batching** 把多个并发请求的新 token 拼成一个批次，才能重新拼出 GEMM 提升吞吐量（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §1）。

### 2. 完整神经层的批量前向与批量反向传播：梯度如何聚合？

把本题的 $\mathbf{Z} = \mathbf{X}\mathbf{W}$ 放进真实训练循环。设目标输出为 $\mathbf{T} \in \mathbb{R}^{4 \times 2}$，总平方误差损失为 $L = \frac{1}{2}\sum_{i=1}^{4}\|\mathbf{z}_i - \mathbf{t}_i\|^2$（若取批平均损失，只需把下述梯度同除以 $N = 4$）。输出端梯度为 $\mathbf{G}_{\mathbf{Z}} = \nabla_{\mathbf{Z}}L = \mathbf{Z} - \mathbf{T}$。具体取 $\mathbf{T} = \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ 2 & 2 \\ 1 & 2 \end{bmatrix}$，则 $\mathbf{G}_{\mathbf{Z}} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & -1 \\ 1 & 0 \end{bmatrix}$。

由反向传播矩阵求导规律（[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1，[反向传播入门](../ai-primers/backpropagation.md)），整批的反向传播同样是**两次 GEMM**：

1. **权重梯度 $\mathbf{G}_{\mathbf{W}}$（整批样本外积之和）**：
   $$\mathbf{G}_{\mathbf{W}} = \mathbf{X}^T\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{4}\mathbf{x}_i\,(\mathbf{G}_{\mathbf{Z}})_{i,:} = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 1 \\ 2 & 1 & 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & -1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 2 & -2 \\ 1 & 0 \\ 3 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}$$
   因为 $\mathbf{W}$ 被 $4$ 个样本共享，每个样本各自算出一份外积 $\mathbf{x}_i(\mathbf{G}_{\mathbf{Z}})_{i,:}$，再用一次矩阵乘法 $\mathbf{X}^T\mathbf{G}_{\mathbf{Z}}$ 把它们全加起来。若这一层还有偏置 $\mathbf{b}$，则偏置梯度为批内按列求和 $\mathbf{g}_{\mathbf{b}} = \mathbf{G}_{\mathbf{Z}}^T\mathbf{1}_4 = [2, 0]^T$。
2. **输入梯度 $\mathbf{G}_{\mathbf{X}}$（逐样本独立传回前一层）**：
   $$\mathbf{G}_{\mathbf{X}} = \mathbf{G}_{\mathbf{Z}}\mathbf{W}^T = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & -1 \\ 1 & 0 \end{bmatrix}\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 0 & -1 & -1 \\ 1 & 0 & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 3}$$
   第 $i$ 行的输出误差只传回第 $i$ 个样本的输入，依然保持样本间互不干扰。

由此可见，线性层的训练一步需要**三次矩阵乘法**：前向 $\mathbf{X}\mathbf{W}$、反传输入梯度 $\mathbf{G}_{\mathbf{Z}}\mathbf{W}^T$、以及反传权重梯度 $\mathbf{X}^T\mathbf{G}_{\mathbf{Z}}$（后两次也享受与前向相同的批量复用红利）。若有非线性激活 $\mathbf{H} = \sigma(\mathbf{Z})$，只需在反传开始前将上游梯度逐元素乘以 $\sigma'(\mathbf{Z})$。

### 3. 批大小的工程边界：为什么不是越大越好？

既然批越大算术强度越高，是不是把批大小 $N$ 设到无限大最好？工程实践中有四条硬边界：

* **激活值显存随 $N$ 线性膨胀**：为了能在反向传播时算出 $\mathbf{G}_{\mathbf{W}} = \mathbf{X}^T\mathbf{G}_{\mathbf{Z}}$，前向传播必须把每一层的中间激活矩阵 $\mathbf{X}$ 缓存在显存里，占用空间正比于 $N \times \text{层数} \times d$。批太大时显存先爆（OOM）。工程上用**微批次与梯度累积 (Micro-batching & Gradient Accumulation)** 破解：利用上面看到的求和结构 $\mathbf{X}^T\mathbf{G}_{\mathbf{Z}} = \mathbf{X}_{1:2}^T\mathbf{G}_{\mathbf{Z}, 1:2} + \mathbf{X}_{3:4}^T\mathbf{G}_{\mathbf{Z}, 3:4}$，把大批量拆成几个小微批次依次前向、反传并累加 `.grad`（每步结束后统一更新一次），用时间换显存；或配合**激活检查点 (Activation Checkpointing)**（[反向传播入门](../ai-primers/backpropagation.md)）。
* **优化动态与临界批大小**：过大的批会削弱小批量随机梯度下降自带的正则化噪声，常导致测试集泛化下降，且超过**临界批大小 (Critical Batch Size)** 后，再翻倍批大小只能带来边际收敛收益，往往需要配合学习率线性缩放和 Warmup。
* **变长序列的填充浪费 (Padding Waste)**：在文本与多模态任务中，同批里长短不一的序列必须补零到最长序列的长度，补出来的 `<pad>` 位置虽然不进损失，却照样参与了 `X @ W` 的计算和显存占用（工程上用序列打包 Sequence Packing 或变长核缓解）。
* **数值上的批量不完全不变性**：虽然数学上每个样本各自独立，但 GPU 上不同批大小会触发不同分块的累加顺序，浮点加法不满足结合律会导致结果最后几位有微小差异（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。

### 4. 代码实现与数值细节

```python
import numpy as np
import torch
import torch.nn as nn

# 1. NumPy：三种等价写法验证批量前向
X_np = np.array([[1, 0, 2],
                 [0, 1, 1],
                 [2, 1, 0],
                 [1, 1, 1]], dtype=float)   # (4, 3)
W_np = np.array([[1, 0],
                 [0, 1],
                 [1, 1]], dtype=float)      # (3, 2)

Z_batch = X_np @ W_np
Z_loop = np.vstack([x @ W_np for x in X_np])        # 逐样本拼回
Z_einsum = np.einsum("ik,kj->ij", X_np, W_np)
assert np.allclose(Z_batch, Z_loop) and np.allclose(Z_batch, Z_einsum)
# [[3, 2],
#  [1, 2],
#  [2, 1],
#  [2, 2]]

# 2. 校验和与外积之和验证
assert np.array_equal(X_np.sum(axis=0) @ W_np, Z_batch.sum(axis=0))  # [8, 7]
assert np.array_equal(X_np @ W_np.sum(axis=1), Z_batch.sum(axis=1))  # [5, 3, 3, 4]
outer_sum = sum(np.outer(X_np[:, k], W_np[k, :]) for k in range(3))
assert np.array_equal(outer_sum, Z_batch)

# 3. PyTorch nn.Linear(3, 2)：前向、反向梯度与微批次梯度累积
X_t = torch.tensor(X_np, dtype=torch.float32, requires_grad=True)
layer = nn.Linear(3, 2, bias=False)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(W_np, dtype=torch.float32).T)    # (2, 3)

Z_t = layer(X_t)  # 等价于 X_t @ layer.weight.T
T_t = torch.tensor([[2.0, 2.0],
                    [1.0, 1.0],
                    [2.0, 2.0],
                    [1.0, 2.0]])
loss = 0.5 * ((Z_t - T_t) ** 2).sum()
loss.backward()

print("layer.weight.shape:", tuple(layer.weight.shape))       # (2, 3)
print("dL/dW:", layer.weight.grad.T.tolist())                 # [[2.0, -2.0], [1.0, 0.0], [3.0, 1.0]]
print("dL/dX:", X_t.grad.tolist())                            # [[1.0, 0.0, 1.0], [0.0, 1.0, 1.0], [0.0, -1.0, -1.0], [1.0, 0.0, 1.0]]

# 把 4 个样本拆成 2 个微批次（每批 2 个），梯度累积结果与整批完全一致
layer.zero_grad()
for start in (0, 2):
    sub_loss = 0.5 * ((layer(X_t[start:start + 2]) - T_t[start:start + 2]) ** 2).sum()
    sub_loss.backward()
print("Accumulated dL/dW:", layer.weight.grad.T.tolist())     # [[2.0, -2.0], [1.0, 0.0], [3.0, 1.0]]
```

### 5. 常见误区 (Common Pitfalls)

* **以为批处理减少了总计算量**：$4$ 个样本逐个算需要 $4 \times 6 = 24$ 次乘加，合成 `X @ W` 依然是 $24$ 次乘加；变少的是权重读取次数与算子启动次数。
* **以为单样本（$N = 1$）在 GPU 上不能并行**：单样本矩阵乘向量内部同样有并行乘法和树形归约求和，它慢是因为算术强度接近 $1$ FLOP/byte、卡在显存带宽上（Memory-Bound），而不是没有并行度。
* **把 $\mathbf{X}\mathbf{W}$ 当作神经网络层的完整计算**：实际全连接层还要加上广播偏置 $+\,\mathbf{1}_N\mathbf{b}^T$ 和非线性激活 $\sigma(\cdot)$；在 PyTorch 中 `nn.Linear(3, 2)` 的权重还以转置形式 `(2, 3)` 存储，直接手写 `X @ layer.weight` 会触发形状错误。
* **在公式里不区分列向量 $\mathbf{x}_1$ 与行向量 $\mathbf{x}_1^T$**：按本书约定，$\mathbf{x}_1$ 是 $3 \times 1$ 列向量，直接写 $\mathbf{x}_1\mathbf{W}$ 形状 $(3 \times 1)(3 \times 2)$ 不相容；放到 $\mathbf{W}$ 左边按行相乘时，必须取其转置行向量 $\mathbf{x}_1^T$（$1 \times 3$）。
* **盲目调大 Batch Size**：批大小受激活值显存 $O(N)$ 限制，大到一定程度还会导致泛化退化；显存不足时应通过微批次梯度累积来等效放大批大小，而不是硬撑单步 `N`。

### 6. 术语加油站 (Terminology Glossary)

* **算术强度 (Arithmetic Intensity)**：每从内存读写 $1$ 字节数据所完成的浮点运算次数（FLOP/byte）。批处理通过权重与输入的双侧复用提高算术强度，使 GEMM 跨越屋顶线拐点进入计算受限区。
* **分块矩阵乘法 (Tiled GEMM)**：把大矩阵切成小块放进 GPU 共享内存 (SRAM) 与寄存器中反复读写计算，避免每次乘加都访问慢速显存 (HBM) 的底层加速算法。
* **Tensor Core**：现代 GPU 上专门用于执行小矩阵块乘加（如 $16 \times 16$ 矩阵乘法累加）的硬件单元；需要足够大的矩阵维度（即足够的批大小）才能喂饱其算力。
* **微批次与梯度累积 (Micro-batching & Gradient Accumulation)**：显存不足以一次放下大批量时，把大批量拆成若干微批次依次前向、反传并将权重梯度 $\mathbf{X}_{(k)}^T\mathbf{G}_{\mathbf{Z},(k)}$ 相加，在全部微批次完成后再更新一次参数。
* **Prefill vs. Decode**：大语言模型推理的两个阶段：Prefill 一次处理整段提示词（长矩阵 GEMM，计算受限）；Decode 每次每个请求只生成 $1$ 个新 token（$N = 1$ GEMV，显存带宽受限，需靠 Continuous Batching 凑批提速）。

---

> **核心要点 (Key Takeaway)**:  
> **把 $4$ 个 $3$ 维输入按行叠成 $\mathbf{X} \in \mathbb{R}^{4 \times 3}$，一次性右乘权重矩阵 $\mathbf{W} \in \mathbb{R}^{3 \times 2}$，在单次运算中同时算出全部样本的输出 $\mathbf{Z} = \mathbf{X}\mathbf{W} = \begin{bmatrix} 3 & 2 \\ 1 & 2 \\ 2 & 1 \\ 2 & 2 \end{bmatrix} \in \mathbb{R}^{4 \times 2}$，每行都是该样本特征对 $\mathbf{W}$ 各行的线性组合。**
>
> 批处理并没有减少总乘加次数（依然是 $24$ 次 MAC），且单样本运算内部原本就能并行；它真正让 GPU 发挥威力的原因，是让同一份权重只从显存读一次就被 $N$ 个样本复用，通过分块 GEMM 将算术强度随 $N$ 推高、喂饱 Tensor Core 并摊薄 Kernel 启动开销。而在工程落地中，仍须把偏置广播与非线性激活考虑在内，并在激活显存（可用微批次梯度累积缓解）、填充浪费与优化泛化之间权衡批大小。
