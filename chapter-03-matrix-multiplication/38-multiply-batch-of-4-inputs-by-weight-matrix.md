# 4 个输入样本批量乘以权重矩阵：并行处理与算术强度 (Multiply Batch of 4 Inputs × Weight Matrix: Batch Processing and Arithmetic Intensity)

[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 用 $\mathbf{X}\mathbf{w}$ 让**一个神经元**一次算出整批得分；[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 的**行样本约定** $\mathbf{X}\mathbf{W}_{\text{row}}$ 把多个神经元并排放进右侧。本篇把两条线索合在一起：$4$ 个 $3$ 维样本组成 $\mathbf{X}$（$4 \times 3$），一次乘以 $3 \to 2$ 的权重矩阵 $\mathbf{W}$（$3 \times 2$），得到全部输出 $\mathbf{Z} = \mathbf{X}\mathbf{W}$（$4 \times 2$）。

手算很直观，容易误解的是“**为什么 GPU 喜欢批处理**”：合并成一次矩阵乘法，**乘加总次数一次也没有减少**；真正的差别在于一批 $N$ 个样本能把从显存读一次的 $\mathbf{W}$ 复用 $N$ 次（AI 拓展 §1）。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 把 $N$ 个样本叠成矩阵：从“算 $N$ 次向量”到“算 $1$ 次矩阵”

[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 用 $\mathbf{z} = \mathbf{W}_{\text{col}}\mathbf{x}$ 处理单个输入。要处理 $N = 4$ 个样本 $\mathbf{x}_1, \dots, \mathbf{x}_4 \in \mathbb{R}^3$，按**行样本约定**（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2）把每个样本转置成行向量 $\mathbf{x}_i^T \in \mathbb{R}^{1 \times 3}$，叠成 $4 \times 3$ 的**批输入矩阵 (Batch Input Matrix)** $\mathbf{X}$：

$$\mathbf{X} = \begin{bmatrix} \mathbf{x}_1^T \\ \mathbf{x}_2^T \\ \mathbf{x}_3^T \\ \mathbf{x}_4^T \end{bmatrix} \in \mathbb{R}^{4 \times 3}, \qquad \mathbf{Z} = \mathbf{X}\mathbf{W} = \begin{bmatrix} \mathbf{x}_1^T\mathbf{W} \\ \mathbf{x}_2^T\mathbf{W} \\ \mathbf{x}_3^T\mathbf{W} \\ \mathbf{x}_4^T\mathbf{W} \end{bmatrix} \in \mathbb{R}^{4 \times 2}$$

三个维度依次是批大小 (Batch Size) $N = 4$、输入特征数 $d_{\text{in}} = 3$（在求和中消去）与输出神经元数 $d_{\text{out}} = 2$（分工见 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2）。

记号上：本书默认孤立向量 $\mathbf{x}_i$ 是列向量（$3 \times 1$），放在 $\mathbf{W}$ 左边按行相乘时要写成行向量 $\mathbf{x}_i^T$ 或切片 $\mathbf{X}_{i,:}$（$1 \times 3$），$(1 \times 3)(3 \times 2) = (1 \times 2)$ 才合法。本篇带下标的粗体 $\mathbf{x}_i$ 一律指第 $i$ 个**样本**，第 $i$ 个样本的第 $k$ 个**特征**写作 $X_{ik}$。

### 2. 行线性组合视角 vs. 列神经元点积视角

$\mathbf{Z} = \mathbf{X}\mathbf{W}$ 有两种等价读法（[Problem 31](./31-multiply-2x2-matrices.md) Step 6）：

| 读法 | 公式 | 含义 | 本题 $\mathbf{W} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \end{bmatrix}$ 下怎么看 |
| --- | --- | --- | --- |
| **行视角**（按样本） | $\mathbf{z}_i^T = \sum_{k=1}^{3} X_{ik}\mathbf{W}_{k,:}$ | 样本的各特征乘以各自的“输出分配行”再相加 | 特征 $1$ 只去输出 $1$（$[1, 0]$），特征 $2$ 只去输出 $2$（$[0, 1]$），特征 $3$ 等量贡献给两个输出（$[1, 1]$） |
| **列视角**（按神经元） | $\mathbf{Z}_{:,j} = \mathbf{X}\mathbf{W}_{:,j}$ | 第 $j$ 个神经元用自己的权重列给整批打分 | 神经元 $1$ 算 $X_{i1} + X_{i3}$，神经元 $2$ 算 $X_{i2} + X_{i3}$ |

两种视角算出同样的 $8$ 个数：本层把样本 $i$ 的特征 $[X_{i1}, X_{i2}, X_{i3}]$ 映射成 $[X_{i1} + X_{i3},\ X_{i2} + X_{i3}]$。行视角一次算出一个样本的两个输出（Step 2–5），列视角联系回 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 的批量点积（Step 7）。

### 3. 样本独立性与完整的神经层公式

$\mathbf{z}_i^T = \mathbf{x}_i^T\mathbf{W}$ **只依赖第 $i$ 个样本和共享的 $\mathbf{W}$**，因此（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §2）：

1. **逐样本前向独立**：样本单独算与放进批次里算，数学结果相同；
2. **置换等变性 (Permutation Equivariance)**：打乱 $\mathbf{X}$ 的行顺序，$\mathbf{Z}$ 的行按同样顺序重排，数值不变。

$\mathbf{X}\mathbf{W}$ 只是全连接层的**线性预激活部分**，完整的层还要加广播偏置 $\mathbf{b} \in \mathbb{R}^{d_{\text{out}}}$ 并经过非线性激活 $\sigma(\cdot)$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) AI 拓展 §1）：

$$\mathbf{H} = \sigma\!\left(\mathbf{X}\mathbf{W} + \mathbf{1}_N\mathbf{b}^T\right)$$

其中 $\mathbf{1}_N\mathbf{b}^T$ 把偏置复制到每一行（部分大语言模型的线性投影层不用偏置）。

---

## 数学符号说明 (Notation)

- **批量输入矩阵 (Batch Input Matrix)**: $\mathbf{X} \in \mathbb{R}^{4 \times 3}$，第 $i$ 行 $\mathbf{X}_{i,:} = \mathbf{x}_i^T \in \mathbb{R}^{1 \times 3}$ 表示第 $i$ 个 $3$ 维输入样本，元素 $X_{ik}$ 是第 $i$ 个样本的第 $k$ 个特征（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)、[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）
- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{3 \times 2}$（行样本约定 $\mathbf{W}_{\text{row}}$），第 $k$ 行是第 $k$ 个特征对各输出的权重，第 $j$ 列是第 $j$ 个神经元的权重向量（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）
- **批量输出矩阵 (Batch Output Matrix)**: $\mathbf{Z} = \mathbf{X}\mathbf{W} \in \mathbb{R}^{4 \times 2}$，第 $i$ 行 $\mathbf{Z}_{i,:} = \mathbf{z}_i^T \in \mathbb{R}^{1 \times 2}$ 为第 $i$ 个样本的 $2$ 维预激活输出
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
| “$4 \times 3$ 的 $\mathbf{X}$ 乘以 $3 \times 2$ 的 $\mathbf{W}$” | 行样本约定 $\mathbf{Z} = \mathbf{X}\mathbf{W}$，内侧 $3 = 3$，结果 $4 \times 2$ | 核对形状与计算量（Step 1），逐样本算出 $\mathbf{z}_i^T$（Step 2–5） |
| “在一次运算中求出全部输出” | 合并为整批矩阵 $\mathbf{Z}$ 并核对正确性 | 汇总 $\mathbf{Z}$，再用列点积、外积之和与校验和验算（Step 6–8） |

#### 批处理结构示意图 (Batch Processing Diagram)

```text
                                 col 1  col 2
                                   |      |
                                   v      v
                           W = [   1      0   ]  (3 x 2)  <- feature 1 -> output 1
                               [   0      1   ]           <- feature 2 -> output 2
                               [   1      1   ]           <- feature 3 -> outputs 1, 2

                X                  Z = X W
sample 1 -> [ 1  0  2 ]        [   3      2   ]
sample 2 -> [ 0  1  1 ]        [   1      2   ]  (4 x 2)
sample 3 -> [ 2  1  0 ]        [   2      1   ]
sample 4 -> [ 1  1  1 ]        [   2      2   ]
              (4 x 3)
```

$\mathbf{X}$ 的每一行是一个样本，向右看是它的 $2$ 维输出；$\mathbf{W}$ 的每一列是一个神经元，向下看是它给 $4$ 个样本打的分。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 核对形状规则与总计算量**

$$\mathbf{X}\text{ 的形状为 } 4 \times \mathbf{3}, \qquad \mathbf{W}\text{ 的形状为 } \mathbf{3} \times 2 \quad\Longrightarrow\quad \mathbf{Z} = \mathbf{X}\mathbf{W}\text{ 的形状为 } 4 \times 2$$

内侧维度 $d_{\text{in}} = 3$ 相等，在点积求和中消去；外侧 $N = 4$ 与 $d_{\text{out}} = 2$ 留作输出形状，共 $8$ 个元素。每个元素需要 $3$ 次乘法与 $2$ 次加法，整批共 $4 \times 3 \times 2 = 24$ 次乘法与 $4 \times 2 \times (3 - 1) = 16$ 次加法（$24$ 次乘加）。逐个样本单独乘 $\mathbf{W}$，每次 $3 \times 2 = 6$ 次乘加，$4$ 次合计仍是 $24$ 次：批处理**没有减少乘加总数**。

**Step 2: 计算第 1 个样本的输出 $\mathbf{z}_1^T = \mathbf{x}_1^T\mathbf{W}$**

按行视角（概念入门 §2），以 $\mathbf{x}_1^T = [1, 0, 2]$ 的三个特征为系数，对 $\mathbf{W}$ 的三行做线性组合：

$$\mathbf{z}_1^T = \mathbf{x}_1^T\mathbf{W} = 1 \cdot [1, 0] + 0 \cdot [0, 1] + 2 \cdot [1, 1] = [1 + 0 + 2,\; 0 + 0 + 2] = [3,\; 2]$$


**Step 3: 计算第 2 个样本的输出 $\mathbf{z}_2^T = \mathbf{x}_2^T\mathbf{W}$**

代入 $\mathbf{x}_2^T = [0, 1, 1]$：

$$\mathbf{z}_2^T = \mathbf{x}_2^T\mathbf{W} = 0 \cdot [1, 0] + 1 \cdot [0, 1] + 1 \cdot [1, 1] = [0 + 0 + 1,\; 0 + 1 + 1] = [1,\; 2]$$

**Step 4: 计算第 3 个样本的输出 $\mathbf{z}_3^T = \mathbf{x}_3^T\mathbf{W}$**

代入 $\mathbf{x}_3^T = [2, 1, 0]$：

$$\mathbf{z}_3^T = \mathbf{x}_3^T\mathbf{W} = 2 \cdot [1, 0] + 1 \cdot [0, 1] + 0 \cdot [1, 1] = [2 + 0 + 0,\; 0 + 1 + 0] = [2,\; 1]$$

第 $3$ 个特征为 $0$，前两个特征原样落到输出上，因为 $\mathbf{W}$ 的前两行正好是 $\mathbf{I}_2$（[Problem 36](./36-identity-matrix-no-transformation.md)）。

**Step 5: 计算第 4 个样本的输出 $\mathbf{z}_4^T = \mathbf{x}_4^T\mathbf{W}$**

代入全 $1$ 样本 $\mathbf{x}_4^T = [1, 1, 1]$：

$$\mathbf{z}_4^T = \mathbf{x}_4^T\mathbf{W} = 1 \cdot [1, 0] + 1 \cdot [0, 1] + 1 \cdot [1, 1] = [1 + 0 + 1,\; 0 + 1 + 1] = [2,\; 2]$$

全 $1$ 样本乘以 $\mathbf{W}$ 就是把 $\mathbf{W}$ 的三行相加，即 $\mathbf{W}$ 的列和（[Problem 31](./31-multiply-2x2-matrices.md) Step 8）。

**Step 6: 汇总整批输出矩阵 $\mathbf{Z}$**

$$\mathbf{Z} = \mathbf{X}\mathbf{W} = \begin{bmatrix} 3 & 2 \\ 1 & 2 \\ 2 & 1 \\ 2 & 2 \end{bmatrix} \in \mathbb{R}^{4 \times 2}$$

用概念入门 §2 的规则 $[X_{i1} + X_{i3},\ X_{i2} + X_{i3}]$ 心算复核：$[1+2,\ 0+2] = [3, 2]$，$[0+1,\ 1+1] = [1, 2]$，$[2+0,\ 1+0] = [2, 1]$，$[1+1,\ 1+1] = [2, 2]$ $\checkmark$。

**Step 7（补充）: 列视角点积、外积展开与校验和验算**

1. **列视角验算**（每个神经元单独对整批 $4$ 个样本做批量点积，见 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)）：
   $$\mathbf{Z}_{:,1} = \mathbf{X}\begin{bmatrix} 1 \\ 0 \\ 1 \end{bmatrix} = \begin{bmatrix} 1 + 2 \\ 0 + 1 \\ 2 + 0 \\ 1 + 1 \end{bmatrix} = \begin{bmatrix} 3 \\ 1 \\ 2 \\ 2 \end{bmatrix}, \qquad \mathbf{Z}_{:,2} = \mathbf{X}\begin{bmatrix} 0 \\ 1 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 + 2 \\ 1 + 1 \\ 1 + 0 \\ 1 + 1 \end{bmatrix} = \begin{bmatrix} 2 \\ 2 \\ 1 \\ 2 \end{bmatrix} \;\checkmark$$

2. **外积展开**（把输出拆成 $3$ 个输入特征各自对整批贡献的秩 $1$ 矩阵之和，见 [Problem 31](./31-multiply-2x2-matrices.md) Step 7）：
   $$\mathbf{X}\mathbf{W} = \begin{bmatrix} 1 \\ 0 \\ 2 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \end{bmatrix} + \begin{bmatrix} 0 \\ 1 \\ 1 \\ 1 \end{bmatrix}\begin{bmatrix} 0 & 1 \end{bmatrix} + \begin{bmatrix} 2 \\ 1 \\ 0 \\ 1 \end{bmatrix}\begin{bmatrix} 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \\ 2 & 0 \\ 1 & 0 \end{bmatrix} + \begin{bmatrix} 0 & 0 \\ 0 & 1 \\ 0 & 1 \\ 0 & 1 \end{bmatrix} + \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ 0 & 0 \\ 1 & 1 \end{bmatrix} = \begin{bmatrix} 3 & 2 \\ 1 & 2 \\ 2 & 1 \\ 2 & 2 \end{bmatrix} \;\checkmark$$

3. **校验和验算**（基于算法的容错，[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) Step 7）：
   * **列和校验**：$\mathbf{1}_4^T\mathbf{X} = [1+0+2+1,\; 0+1+1+1,\; 2+1+0+1] = [4, 3, 4]$，乘以 $\mathbf{W}$ 得 $[4, 3, 4]\mathbf{W} = [4+4,\; 3+4] = [8, 7]$；核对 $\mathbf{Z}$ 的两列之和：$[3+1+2+2,\; 2+2+1+2] = [8, 7]$ $\checkmark$。
   * **行和校验**：$\mathbf{W}\mathbf{1}_2 = [1+0,\; 0+1,\; 1+1]^T = [1, 1, 2]^T$，左乘 $\mathbf{X}$ 得 $\mathbf{X}[1, 1, 2]^T = [5, 3, 3, 4]^T$；核对 $\mathbf{Z}$ 的四行之和：$[3+2,\; 1+2,\; 2+1,\; 2+2]^T = [5, 3, 3, 4]^T$ $\checkmark$。

**Step 8（补充）: PyTorch 存储约定与样本间的线性关系验证**

* **PyTorch 的转置存储**：`nn.Linear(3, 2, bias=False)` 按 `(out_features, in_features)` 存 $\mathbf{W}_{\text{pt}} = \mathbf{W}^T = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix}$，前向执行 `X @ weight.T`，得到同一个 $\mathbf{Z}$（[Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）；列样本约定则算出 $\mathbf{W}_{\text{pt}}\mathbf{X}^T = \mathbf{Z}^T$（$2 \times 4$）。
* **批中样本的线性关系**：$\mathbf{X}$ 的前 $3$ 行线性无关、张成 $\mathbb{R}^3$，所以 $\mathbf{x}_4$ 是它们的线性组合：$\mathbf{x}_4 = 0.2\,\mathbf{x}_1 + 0.6\,\mathbf{x}_2 + 0.4\,\mathbf{x}_3$。矩阵乘法是线性映射，输出第 $4$ 行满足同样的系数：
  $$0.2\,[3, 2] + 0.6\,[1, 2] + 0.4\,[2, 1] = [0.6 + 0.6 + 0.8,\; 0.4 + 1.2 + 0.4] = [2,\; 2] = \mathbf{z}_4^T \;\checkmark$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 批处理在 GPU 上真正为什么快：从 GEMV 到 GEMM 与算术强度

“矩阵乘法解锁了并行计算”不是批处理加速的原因。下面按计数、瓶颈、规模、实现、推理五步来看。

1. **计数：乘加次数没有减少，单样本也能并行**。一次 $n$ 维点积是 $n$ 次**乘加 (Multiply-Accumulate, MAC)** $s \leftarrow s + a_ib_i$，$1$ 次乘加记为 $2$ 次浮点运算 (FLOPs)。合并成 $\mathbf{X}\mathbf{W}$ 仍是 $24$ 次乘加（Step 1）。即使 $N = 1$，点积内部的 $n$ 次乘法也互不依赖，求和可以两两相加、约 $\log_2 n$ 轮完成，GPU 并不缺并行的工作。
2. **瓶颈：读内存，而不是算**。BLAS 把矩阵乘向量叫 **GEMV**，矩阵乘矩阵叫 **GEMM**。单样本 $\mathbf{x}_1^T\mathbf{W}$ 是 GEMV：从高带宽显存 (HBM) 读进的每个权重只做 $1$ 次乘加；$N$ 个样本叠成 GEMM 后，同一个权重读一次做 $N$ 次乘加。每读写 $1$ 字节所做的浮点运算次数称为**算术强度 (Arithmetic Intensity)**。对 $(N \times d_{\text{in}})(d_{\text{in}} \times d_{\text{out}})$ 的 FP16（每元素 $2$ 字节）运算，浮点运算量为 $2 N d_{\text{in}} d_{\text{out}}$；理想情况下每个矩阵只从 HBM 读写一次，数据量约 $2(N d_{\text{in}} + d_{\text{in}} d_{\text{out}} + N d_{\text{out}})$ 字节，所以
   $$\text{Arithmetic Intensity} = \frac{N d_{\text{in}} d_{\text{out}}}{N d_{\text{in}} + d_{\text{in}} d_{\text{out}} + N d_{\text{out}}} = \frac{1}{\dfrac{1}{d_{\text{out}}} + \dfrac{1}{N} + \dfrac{1}{d_{\text{in}}}}\ \text{FLOP/byte}$$
   $N$ 远小于 $d_{\text{in}}$、$d_{\text{out}}$ 时，分母由权重的 $d_{\text{in}} d_{\text{out}}$ 主导，算术强度约等于 $N$。**屋顶线模型 (Roofline Model)** 用峰值算力除以显存带宽得到**拐点 (Ridge Point)**：算术强度低于拐点时耗时由读写数据决定，称为**内存受限 (Memory-Bound)**；高于拐点时由算力决定，称为**计算受限 (Compute-Bound)**。以 NVIDIA A100 80GB 为例（FP16 Tensor Core 峰值约 $312$ TFLOPS、显存带宽约 $2.0$ TB/s），拐点约 $312 / 2.0 = 156$ FLOP/byte。取大模型常见尺寸 $d_{\text{in}} = d_{\text{out}} = 4096$：

   | 批大小 $N$ | 算术强度 (FLOP/byte) | 相当于拐点 $156$ 的 | 瓶颈状态 |
   | --- | --- | --- | --- |
   | $1$（GEMV） | $1.00$ | 约 $0.6\%$ | 严重内存受限，计算单元大部分时间在等数据 |
   | $4$（本题大小） | $3.99$ | 约 $2.6\%$ | 仍内存受限，权重读取摊到 $4$ 个样本上 |
   | $64$ | $62.06$ | 约 $40\%$ | 拐点以下，吞吐量随 $N$ 近似线性增长 |
   | $256$ | $227.56$ | 约 $146\%$ | 越过拐点，进入计算受限 |
   | $1024$ | $682.67$ | 约 $438\%$ | 计算受限，再加大 $N$ 不提高每秒运算量 |

3. **规模：以 LLaMA-7B 为例**（隐藏维度 $4096$、前馈层维度 $11008$、$32$ 层、词表 $32000$）。每个 token 在每层的 Q、K、V、O 投影共 $4 \times 4096^2$ 次乘加，SwiGLU 前馈层三个投影共 $3 \times 4096 \times 11008$ 次，$32$ 层再加输出层的 $32000 \times 4096$ 次，合计约 $66$ 亿次乘加，每个权重参与一次。逐 token 生成时，每一步都要把约 $66$ 亿个 FP16 权重（约 $13$ GB）从显存读一遍，在 A100 80GB 上至少约 $6.6$ 毫秒；这一步的约 $130$ 亿次浮点运算按峰值只需约 $0.04$ 毫秒。把 $N$ 个请求的 token 放进同一步，权重仍只读一次，吞吐量几乎随 $N$ 成倍增长，直到接近拐点。（不计 KV Cache 与注意力分数，是粗略估算。）
4. **实现：分块 GEMM、Tensor Core 与 Kernel 启动**。上面的公式假设每个矩阵只从 HBM 读写一次，GPU 靠**分块 GEMM (Tiled GEMM)** 逼近这一点：把小块搬进片上共享内存 (SRAM) 与寄存器反复使用（[Problem 43](./43-block-matrix-multiplication.md) AI 拓展 §1）。乘加由 **Tensor Core** 执行，它专做小矩阵块乘加（如 $16 \times 16$）；$N = 1$ 时送进去的块大多是空行，算力吃不饱。对 $N$ 个样本各发一次算子，每次还要付出数微秒的 **Kernel 启动开销 (Kernel Launch Overhead)**，小矩阵时可能超过计算本身；一次 `X @ W` 只启动 $1$ 个 Kernel。
5. **推理：吞吐量与延迟，Prefill 与 Decode**。批处理提高单位时间处理的样本数（**吞吐量**），单个样本并不变快（**延迟**；等其他请求凑批还会增加等待）。LLM 推理的 **Prefill** 阶段一次吃进整段提示词，$T$ 个 token 排成 $(T \times d)$ 的矩阵，是高算术强度的 GEMM；**Decode** 阶段每个请求每步只产生 $1$ 个新 token，单看一个请求是 GEMV。推理服务把并发请求在同一步的新 token 合成一次 GEMM；**Continuous Batching** 每生成一个 token 就把完成的请求移出、把新请求补进来，让批保持满载，不必等一批里最长的请求结束。完整的生成循环、KV Cache 对 Decode 速度的影响与各种加速方法，见 [大模型推理入门](../ai-primers/llm-inference.md)。

### 2. 完整神经层的批量前向与批量反向传播：梯度如何聚合？

把 $\mathbf{Z} = \mathbf{X}\mathbf{W}$ 放进训练循环。设目标输出为 $\mathbf{T} \in \mathbb{R}^{4 \times 2}$，总平方误差损失为 $L = \frac{1}{2}\sum_{i=1}^{4}\|\mathbf{z}_i - \mathbf{t}_i\|^2$（若取批平均损失，只需把下述梯度同除以 $N = 4$）。输出端梯度为 $\mathbf{G}_{\mathbf{Z}} = \nabla_{\mathbf{Z}}L = \mathbf{Z} - \mathbf{T}$。具体取 $\mathbf{T} = \begin{bmatrix} 2 & 2 \\ 1 & 1 \\ 2 & 2 \\ 1 & 2 \end{bmatrix}$，则 $\mathbf{G}_{\mathbf{Z}} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & -1 \\ 1 & 0 \end{bmatrix}$。

由 [Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1 的规则（另见 [反向传播入门](../ai-primers/backpropagation.md)），整批反向传播是**两次 GEMM**：

1. **权重梯度 $\mathbf{G}_{\mathbf{W}}$（整批样本外积之和）**：
   $$\mathbf{G}_{\mathbf{W}} = \mathbf{X}^T\mathbf{G}_{\mathbf{Z}} = \sum_{i=1}^{4}\mathbf{x}_i\,(\mathbf{G}_{\mathbf{Z}})_{i,:} = \begin{bmatrix} 1 & 0 & 2 & 1 \\ 0 & 1 & 1 & 1 \\ 2 & 1 & 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & -1 \\ 1 & 0 \end{bmatrix} = \begin{bmatrix} 2 & -2 \\ 1 & 0 \\ 3 & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 2}$$
   $\mathbf{W}$ 被 $4$ 个样本共享，每个样本贡献一份外积 $\mathbf{x}_i(\mathbf{G}_{\mathbf{Z}})_{i,:}$，一次矩阵乘法 $\mathbf{X}^T\mathbf{G}_{\mathbf{Z}}$ 把它们全加起来。若有偏置 $\mathbf{b}$，其梯度是按列求和 $\mathbf{g}_{\mathbf{b}} = \mathbf{G}_{\mathbf{Z}}^T\mathbf{1}_4 = [2, 0]^T$。
2. **输入梯度 $\mathbf{G}_{\mathbf{X}}$（逐样本独立传回前一层）**：
   $$\mathbf{G}_{\mathbf{X}} = \mathbf{G}_{\mathbf{Z}}\mathbf{W}^T = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 0 & -1 \\ 1 & 0 \end{bmatrix}\begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 1 & 1 \\ 0 & -1 & -1 \\ 1 & 0 & 1 \end{bmatrix} \in \mathbb{R}^{4 \times 3}$$
   第 $i$ 行的误差只传回第 $i$ 个样本，样本间互不干扰。

所以线性层训练一步需要**三次矩阵乘法**：前向 $\mathbf{X}\mathbf{W}$、输入梯度 $\mathbf{G}_{\mathbf{Z}}\mathbf{W}^T$、权重梯度 $\mathbf{X}^T\mathbf{G}_{\mathbf{Z}}$，后两次同样受益于批量复用。若有激活 $\mathbf{H} = \sigma(\mathbf{Z})$，反传前先把上游梯度逐元素乘以 $\sigma'(\mathbf{Z})$。

### 3. 批大小的工程边界：为什么不是越大越好？

批越大算术强度越高，但批大小有四条边界：

* **激活显存随 $N$ 线性膨胀**：为了在反向时算出 $\mathbf{G}_{\mathbf{W}} = \mathbf{X}^T\mathbf{G}_{\mathbf{Z}}$，前向必须缓存每层的输入激活，占用正比于 $N \times \text{层数} \times d$，批太大时显存先耗尽（OOM）。**微批次与梯度累积 (Micro-batching & Gradient Accumulation)** 利用求和结构 $\mathbf{X}^T\mathbf{G}_{\mathbf{Z}} = \mathbf{X}_{1:2}^T\mathbf{G}_{\mathbf{Z}, 1:2} + \mathbf{X}_{3:4}^T\mathbf{G}_{\mathbf{Z}, 3:4}$，把大批量拆成微批次依次前向、反传并累加 `.grad`，全部结束后更新一次，用时间换显存。累加结果等于整批梯度有两个前提：损失按样本求和（每个微批次用平均损失时，要再除以微批次数，且各微批次等大）；网络里没有依赖批统计量的层（BatchNorm 只在每个微批次内统计均值与方差）。也可以配合**激活检查点 (Activation Checkpointing)**（[反向传播入门](../ai-primers/backpropagation.md)）。
* **优化动态与临界批大小**：过大的批削弱小批量随机梯度下降自带的噪声，常导致泛化下降；超过**临界批大小 (Critical Batch Size)** 后，再翻倍批大小只带来边际收益，通常还要配合学习率缩放和 Warmup。
* **填充浪费 (Padding Waste)**：同批变长序列要补齐到最长长度，`<pad>` 位置不进损失，却照样参与 `X @ W` 的计算和显存占用（可用序列打包 Sequence Packing 或变长核缓解）。
* **数值上不完全批量不变**：不同批大小会触发不同的分块累加顺序，浮点加法不满足结合律，结果最后几位可能不同（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。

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

# 2. PyTorch nn.Linear(3, 2)：前向、反向梯度与微批次梯度累积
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

# 把 4 个样本拆成 2 个微批次（每批 2 个）。损失按样本求和，所以累积结果与整批完全一致；
# 若改用 mean，每个 sub_loss 还要再除以微批次数 2
layer.zero_grad()
for start in (0, 2):
    sub_loss = 0.5 * ((layer(X_t[start:start + 2]) - T_t[start:start + 2]) ** 2).sum()
    sub_loss.backward()
print("Accumulated dL/dW:", layer.weight.grad.T.tolist())     # [[2.0, -2.0], [1.0, 0.0], [3.0, 1.0]]
```

### 5. 常见误区 (Common Pitfalls)

* **以为批处理减少了计算量，或以为 $N = 1$ 时 GPU 没有并行度**：乘加仍是 $24$ 次，变少的是权重读取与算子启动次数；单样本慢在算术强度约 $1$ FLOP/byte、卡在显存带宽上（AI 拓展 §1）。
* **把 $\mathbf{X}\mathbf{W}$ 当作完整的层**：还要加广播偏置 $\mathbf{1}_N\mathbf{b}^T$ 与激活；PyTorch 的权重存为 `(2, 3)`，手写 `X @ layer.weight` 会形状报错（概念入门 §3，Step 8）。
* **把列向量 $\mathbf{x}_1$ 直接写在 $\mathbf{W}$ 左边**：$\mathbf{x}_1\mathbf{W}$ 是 $(3 \times 1)(3 \times 2)$，不相容；应写 $\mathbf{x}_1^T\mathbf{W}$（概念入门 §1）。
* **盲目调大批大小**：受激活显存、泛化与填充浪费限制；梯度累积要让损失按样本求和或按微批次数缩放（AI 拓展 §3）。

---

> **核心要点 (Key Takeaway)**:  
> **把 $4$ 个 $3$ 维样本按行叠成 $\mathbf{X} \in \mathbb{R}^{4 \times 3}$，一次右乘 $\mathbf{W} \in \mathbb{R}^{3 \times 2}$，就同时得到全部样本的输出 $\mathbf{Z} = \mathbf{X}\mathbf{W} = \begin{bmatrix} 3 & 2 \\ 1 & 2 \\ 2 & 1 \\ 2 & 2 \end{bmatrix}$：每一行只依赖对应的样本，共 $24$ 次乘加，与逐个样本计算完全相同。**
>
> 批处理不减少乘加次数，它让同一份权重从显存读一次就被 $N$ 个样本复用，把单样本的 GEMV 变成 GEMM，算术强度随 $N$ 上升：$d = 4096$ 时 $N = 1$ 约 $1$ FLOP/byte，$N = 256$ 才越过 A100 约 $156$ 的拐点。批大小的上限来自激活显存、填充浪费与泛化。
