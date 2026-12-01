# 线性层的矩阵方程表示：形状映射与参数统计 (Linear Layer as a Matrix Equation: Shape Mapping and Parameter Counting)

[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 首次把一层神经元的输出写成矩阵形式 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 演练了不带偏置的纯矩阵变换 $\mathbf{W}\mathbf{x}$。本篇把焦点拉回**结构映射与参数统计**：把一张“$3$ 个输入、$2$ 个输出”的全连接层（Fully Connected / Dense Layer）结构翻译成矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，确定四个矩阵/向量的维度，并推导通用的参数量公式。

“数维度、数参数”有三个常见的坑：网络图里从 $x_j$ 连到 $z_i$ 的边在矩阵里是 $W_{ij}$ 还是 $W_{ji}$；$\mathbf{W}\mathbf{x} + \mathbf{b}$ 严格来说是**仿射变换 (Affine Transformation)**，真实隐藏层后面还要接非线性激活，现代大模型又常设 `bias=False`；PyTorch 的 `nn.Linear(512, 256)` 与 Keras 的 `Dense(256)` 参数签名和权重存储形状都不同。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 从网络连线图到矩阵方程：下标 $W_{ij}$ 为什么“目标在前、来源在后”？

把一个 $3$ 输入、$2$ 输出的全连接层展开成代数方程，每个输出神经元 $z_i$ 都接收全部 $3$ 个输入并加上自己的偏置 $b_i$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）：

$$\begin{aligned}
z_1 &= W_{11}x_1 + W_{12}x_2 + W_{13}x_3 + b_1 \\
z_2 &= W_{21}x_1 + W_{22}x_2 + W_{23}x_3 + b_2
\end{aligned}$$

观察系数下标的规律：$W_{ij}$ 代表**从第 $j$ 个输入节点 $x_j$ 连向第 $i$ 个输出神经元 $z_i$ 的那条边**——**行号 $i$ 是目标（输出神经元），列号 $j$ 是来源（输入特征）**。之所以这样编号，是因为按照 [Problem 31](./31-multiply-2x2-matrices.md) 与 [Problem 34](./34-layer-wise-matrix-transform-of-input.md) 的矩阵乘法规则，输出向量第 $i$ 个分量 $z_i$ 恰好等于 $\mathbf{W}$ 的**第 $i$ 行**与列向量 $\mathbf{x}$ 的点积再加上 $b_i$：

$$z_i = \mathbf{W}_{i,:}\cdot\mathbf{x} + b_i = \sum_{j=1}^{n} W_{ij}x_j + b_i$$

记住**“几条输出就写几行，几个输入就写几列”**，就能确定列向量方程中四个符号的形状：
* $\mathbf{x}$ 有 $n$ 个输入，形状为 $n \times 1$；
* $\mathbf{W}$ 有 $m$ 行（每个输出神经元占一行）、$n$ 列（每个输入特征占一列），形状为 $m \times n$；
* $\mathbf{b}$ 与 $\mathbf{z}$ 一样，每个输出神经元各 $1$ 个值，形状同为 $m \times 1$。

这与 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 的行样本批处理 $\mathbf{X}\mathbf{W}_{\text{row}}$ 正好互为转置：输入按行放在左边时，权重变成 $n \times m$。PyTorch 的 `nn.Linear` 按 $m \times n$ 存储权重，与这里的 $W_{ij}$ 一致（AI 拓展 §1）。

### 2. 为什么叫“线性层”，数学上却是“仿射变换”？

* **$\mathbf{W}\mathbf{x}$ 是线性变换，$\mathbf{W}\mathbf{x} + \mathbf{b}$ 是仿射变换**：线性变换满足 $f(\mathbf{0}) = \mathbf{0}$，只能围绕原点旋转、缩放或投影，超平面决策边界必须经过原点；加上偏置 $\mathbf{b}$ 后 $f(\mathbf{0}) = \mathbf{b}$，即“先线性变换，再整体平移”，数学上称为仿射变换（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)，[Problem 37](./37-matrix-times-a-zero-vector.md)）。工程上仍习惯称之为线性层（`nn.Linear`）或全连接层（`Dense`）。
* **增广矩阵（Bias Trick）把两个操作合成一个**：借鉴 [Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5 的增广写法，把 $\mathbf{b}$ 作为第 $n+1$ 列拼进 $\mathbf{W}$、把常数 $1$ 作为第 $n+1$ 个分量拼进 $\mathbf{x}$：
  $$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} = \begin{bmatrix} \mathbf{W} & \mathbf{b} \end{bmatrix}\begin{bmatrix} \mathbf{x} \\ 1 \end{bmatrix} = \tilde{\mathbf{W}}\tilde{\mathbf{x}}$$
  $\tilde{\mathbf{W}}$ 的形状为 $m \times (n + 1)$，可直接读出共 $m(n + 1) = mn + m$ 个参数。

### 3. 全连接层参数量的结构规律

从图论上看，$n$ 输入、$m$ 输出的全连接层是一座**完全二分图 (Complete Bipartite Graph)**：每个输入节点连向全部 $m$ 个输出节点，共 $n \times m$ 条带权重的边，再加上每个输出节点 $1$ 个偏置，总参数量为 $n \times m + m$。由此有两条直觉：

1. **参数量与批大小 $N$ 无关**：每次前向喂 $1$ 个样本还是 $1024$ 个样本，学习的都是同一套 $\mathbf{W}$ 和 $\mathbf{b}$（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §1）。
2. **权重占绝对大头**：权重数随宽度呈 $O(nm)$ 增长，偏置仅呈 $O(m)$ 增长；$512 \to 256$ 时偏置仅占 $256 / 131{,}328 \approx 0.195\%$。

---

## 数学符号说明 (Notation)

- **输入与输出维度**: $n$ 为输入特征数（本题 $n = 3$），$m$ 为输出神经元数（本题 $m = 2$）
- **输入列向量 (Input Vector)**: $\mathbf{x} \in \mathbb{R}^{n \times 1}$（本题 $3 \times 1$）
- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{m \times n}$（本题 $2 \times 3$），元素 $W_{ij}$ 为从第 $j$ 个输入连向第 $i$ 个输出神经元的权重（[Problem 34](./34-layer-wise-matrix-transform-of-input.md)）
- **偏置向量 (Bias Vector)**: $\mathbf{b} \in \mathbb{R}^{m \times 1}$（本题 $2 \times 1$），第 $i$ 个分量 $b_i$ 对应第 $i$ 个输出神经元的偏置（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）
- **输出预激活向量 (Pre-activation Output Vector)**: $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^{m \times 1}$（本题 $2 \times 1$）
- **增广矩阵与增广向量**: $\tilde{\mathbf{W}} = [\mathbf{W}\ \ \mathbf{b}] \in \mathbb{R}^{m \times (n+1)}$，$\tilde{\mathbf{x}} = [\mathbf{x}^T\ \ 1]^T \in \mathbb{R}^{(n+1) \times 1}$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5）

---

## 实践练习 (Problem 39)

### 将全连接层写成矩阵方程 (Linear Layer as a Matrix Equation)

**难度等级**: Intermediate (中级)  
**核心概念**: 将全连接层结构图映射为矩阵形式 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ (Mapping the fully connected layer diagram to its matrix form $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$)

#### 问题描述 (Problem Statement)

一个全连接层有 $3$ 个输入和 $2$ 个输出。请将该层表示为矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，确定 $\mathbf{W}$、$\mathbf{x}$、$\mathbf{b}$ 与 $\mathbf{z}$ 的维度，并计算这一层共有多少个可学习参数。

#### 给定数值 (Given Values)

$$\text{输入数 } n = 3, \qquad \text{输出数 } m = 2$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “确定维度” | $(m \times n)(n \times 1) + (m \times 1) = (m \times 1)$ | 代入 $n = 3,\ m = 2$（Step 1） |
| “表示为 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$” | 把连线图上的 $6$ 条边与 $2$ 个偏置排成矩阵和向量 | 写出显式矩阵并按行核对（Step 2，Step 4） |
| “计算总参数量” | 统计全部可学习标量（权重 + 偏置） | $3 \times 2 + 2 = 8$，推广到 $n \times m + m$（Step 3，Step 5–6） |

#### 网络拓扑与矩阵映射示意图 (Layer Diagram & Matrix Mapping)

```text
   Inputs x (3x1)            Fully Connected Edges               Outputs z (2x1)

     ( x1 ) ---+--- W11 ---------------------------------------> (+) ---> z1   (+ b1)
               |                                                 ^ ^
               +--- W21 ---+                                     | |
                           |                                     | |
     ( x2 ) ---+--- W12 ---|-------------------------------------+ |
               |           |                                       |
               +--- W22 ---|--+                                    |
                           |  |                                    |
     ( x3 ) ---+--- W13 ---|--|------------------------------------+
               |           |  |
               +--- W23 ---|--+--------------------------------> (+) ---> z2   (+ b2)
                           |                                     ^
                           +-------------------------------------+

   Mapping edges to W (2x3):   row 1 (weights of z1) = [ W11  W12  W13 ]
                               row 2 (weights of z2) = [ W21  W22  W23 ]
```

每个输入分出 $2$ 条边、每个输出汇总 $3$ 条边，共 $3 \times 2 = 6$ 条边，另有 $2$ 个偏置 $b_1, b_2$；汇入 $z_i$ 的 $3$ 条边构成 $\mathbf{W}$ 的第 $i$ 行。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 确定 $\mathbf{x}$、$\mathbf{W}$、$\mathbf{b}$ 与 $\mathbf{z}$ 的维度**

* **输入向量 $\mathbf{x}$**：$3 \times 1$ 列向量（包含 $3$ 个输入特征 $x_1, x_2, x_3$）；
* **权重矩阵 $\mathbf{W}$**：$2 \times 3$ 矩阵（行数为输出数 $m = 2$，列数为输入数 $n = 3$）；
* **偏置向量 $\mathbf{b}$**：$2 \times 1$ 列向量（每个输出神经元对应 $1$ 个偏置 $b_1, b_2$）；
* **输出向量 $\mathbf{z}$**：$2 \times 1$ 列向量（包含 $2$ 个神经元输出 $z_1, z_2$）。

用矩阵乘法维度规则检验（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）：

$$(2 \times \mathbf{3})\,(\mathbf{3} \times 1) + (2 \times 1) = (2 \times 1) + (2 \times 1) = (2 \times 1) \;\checkmark$$

内侧维度 $3 = 3$ 匹配消去，外侧留下 $2 \times 1$，与 $\mathbf{b}$ 形状一致，可以逐元素相加。

**Step 2: 写出完整的矩阵方程展开式**

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \quad\Longleftrightarrow\quad \begin{bmatrix} z_1 \\ z_2 \end{bmatrix} = \begin{bmatrix} W_{11} & W_{12} & W_{13} \\ W_{21} & W_{22} & W_{23} \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} + \begin{bmatrix} b_1 \\ b_2 \end{bmatrix}$$

其中 $\mathbf{W}$ 含有 $2 \times 3 = 6$ 个可学习的权重标量，$\mathbf{b}$ 含有 $2$ 个可学习的偏置标量。

**Step 3: 统计总参数量**

$$\text{总参数量} = \text{权重数} + \text{偏置数} = 6 + 2 = 8$$

**Step 4: 用行视角核对每个输出神经元的计算**

按行展开，每个 $z_i$ 是**自己那一行权重与 $\mathbf{x}$ 的点积，再加上偏置 $b_i$**：

$$\begin{aligned}
z_1 &= \mathbf{W}_{1,:}\cdot\mathbf{x} + b_1 = W_{11}x_1 + W_{12}x_2 + W_{13}x_3 + b_1 \\
z_2 &= \mathbf{W}_{2,:}\cdot\mathbf{x} + b_2 = W_{21}x_1 + W_{22}x_2 + W_{23}x_3 + b_2
\end{aligned}$$

“$1$ 个全连接层”就是把 $2$ 个各有独立参数的神经元打包成一次矩阵运算（与 CNN 的滑窗权重共享相对，见 [卷积神经网络入门](../ai-primers/convolutional-neural-networks.md)）。

**Step 5: 推广到一般规则（$n$ 输入、$m$ 输出）**

对任意有 $n$ 个输入、$m$ 个输出的全连接层：
* $\mathbf{x} \in \mathbb{R}^{n \times 1}$，$\mathbf{W} \in \mathbb{R}^{m \times n}$，$\mathbf{b} \in \mathbb{R}^{m \times 1}$，$\mathbf{z} \in \mathbb{R}^{m \times 1}$；
* 若保留偏置，总参数量为：
  $$\text{总参数量} = n \times m + m = m(n + 1)$$
* 若禁用偏置（如 `bias=False`），总参数量为 $n \times m$。

**Step 6（补充）: 带入具体数值与增广矩阵验算**

沿用 [Problem 34](./34-layer-wise-matrix-transform-of-input.md) 的权重与输入 $\mathbf{W} = \begin{bmatrix} 0.5 & -0.3 & 0.8 \\ 0.2 & 0.7 & -0.1 \end{bmatrix}$、$\mathbf{x} = [2, -1, 3]^T$（已算出 $\mathbf{W}\mathbf{x} = [3.7, -0.6]^T$），再设 $\mathbf{b} = [0.1, -0.4]^T$：

$$\mathbf{z} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.4 \end{bmatrix} = \begin{bmatrix} 3.8 \\ -1.0 \end{bmatrix}$$

用概念入门 §2 的增广矩阵 $\tilde{\mathbf{W}}\tilde{\mathbf{x}}$ 验算：

$$\tilde{\mathbf{W}}\tilde{\mathbf{x}} = \begin{bmatrix} 0.5 & -0.3 & 0.8 & 0.1 \\ 0.2 & 0.7 & -0.1 & -0.4 \end{bmatrix}\begin{bmatrix} 2 \\ -1 \\ 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.0 + 0.3 + 2.4 + 0.1 \\ 0.4 - 0.7 - 0.3 - 0.4 \end{bmatrix} = \begin{bmatrix} 3.8 \\ -1.0 \end{bmatrix} \;\checkmark$$

$\tilde{\mathbf{W}}$ 的形状为 $2 \times 4$，元素总数正好是 $8$ 个参数。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 代码中的 API 对照：PyTorch `nn.Linear(512, 256)` vs. Keras `Dense(256)`

把 $n = 512,\ m = 256$ 代入 Step 5 的参数公式：

$$\text{权重数} = 512 \times 256 = 131{,}072, \qquad \text{偏置数} = 256, \qquad \text{总参数量} = 131{,}072 + 256 = 131{,}328$$

这仅占 $513.00\text{ KiB}$（FP32，每个参数 $4$ 字节）或 $256.50\text{ KiB}$（FP16/BF16）；训练时还要为每个参数存梯度与优化器状态（[Problem 46](../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2）。两大框架的接口参数与内存布局不同（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §2 在 `nn.Linear(2, 4)` 上初次遇到，本节给出完整对照）：

| 写法 | 参数含义 | 内部权重与偏置形状 | 批处理前向运算（输入 `X` 为 `(N, 512)`） | 参数量 |
| --- | --- | --- | --- | --- |
| 数学公式 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ | $n = 512$ 输入，$m = 256$ 输出 | $\mathbf{W}$：`(256, 512)`<br>$\mathbf{b}$：`(256,)` | 单样本 $\mathbf{W}\mathbf{x} + \mathbf{b}$ | $131{,}328$ |
| PyTorch `nn.Linear(512, 256)` | `(in_features, out_features)` | `weight`：`(256, 512)`<br>`bias`：`(256,)` | `X @ weight.T + bias` | $131{,}328$ |
| Keras `Dense(256)`（接在 `512` 维后） | 第 1 参数仅填 `units=256`，第 2 参数是 `activation`（**不是**输出维） | `kernel`：`(512, 256)`<br>`bias`：`(256,)` | `X @ kernel + bias` | $131{,}328$ |

**Keras 没有 `Dense(512, 256)` 这种双维度写法**：`Dense(units, activation=None, ...)` 的输入维度由上一层或 `input_shape=(512,)` 推断，第 $2$ 个位置参数传整数 `256` 会报错；它的 `kernel` 是本文 $\mathbf{W}$ 的转置，而 `nn.Linear(512, 256)` 的 `weight` 与 $\mathbf{W}$ 完全一致。

PyTorch 选择 `(out_features, in_features)` 而不是更“顺手”的 `(in, out)`，有三个原因：

* **与列向量公式一致**：`weight` 就是概念入门 §1 的 $\mathbf{W}$，`weight[i]` 是第 $i$ 个输出神经元的权重向量。
* **每个神经元的权重在内存里连续**：行优先存储下，`(256, 512)` 的每一行（一个神经元的 $512$ 个权重）相邻存放；存成 `(512, 256)` 则会分散在各行的同一列上。
* **前向的 `.T` 不复制数据**：转置只是换一种步幅读法（[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §2），BLAS / cuBLAS 的 GEMM 接口直接接受“按转置读取”的标志（如 `transb`）。反向传播由输出梯度 $\mathbf{G}_{\mathbf{Z}}$ 求输入梯度用的是 `G_Z @ weight`，不需要转置（[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1）。

在框架之间搬运权重时最容易出错：把 Keras 的 `kernel` 载入 `nn.Linear(512, 256)` 必须写 `weight = kernel.T`；若是方阵（如 `512 → 512`），忘记转置不会报错，只会悄悄算错。

### 2. 真实全连接层与纯 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 的三点工程边界

1. **隐藏层几乎总是接非线性激活函数**：不接 ReLU、GELU 等非线性函数时，两层仿射变换 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$ 会合并成一层（线性坍塌，见 [Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2）。只有输出 logits 供 Softmax 分类的线性头通常不接激活函数。
2. **现代架构常常关闭偏置（`bias=False`）**：LLaMA、Mistral 等大语言模型的注意力投影（Q/K/V/O）和前馈网络（SwiGLU）普遍设 `bias=False`（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5）；紧跟在 BatchNorm 之前的线性层或卷积层也常设 `bias=False`，因为 BN 的减均值会抵消常数偏置。此时参数量就是 $n \times m$。
3. **参数规模与现代变体**：以 LLaMA-7B 的无偏置 SwiGLU 前馈层为例（$d = 4096 \to d_{\text{ff}} = 11008$，含 gate、up、down 三个投影矩阵），仅这一层就有 $3 \times 4096 \times 11008 = 135{,}266{,}304$ 个参数（约 $1.35$ 亿）。两种常见变体都不减少模型的总参数量：
   * **LoRA** 冻结原权重，只训练 $r(n+m)$ 个参数的低秩增量（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1），减少的是**可训练参数**与优化器状态；
   * **MoE（混合专家）** 把一个前馈层换成多个专家，总参数量成倍增加，只是每个 token 只激活其中 $k$ 个，减少的是**每个 token 的计算量**（[Problem 44](./44-sparse-matrix-zero-weights.md) AI 拓展 §2）。

### 3. 从单样本 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 到批处理 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T$

工程前向通常一次处理 $N$ 个行样本构成的矩阵 $\mathbf{X} \in \mathbb{R}^{N \times n}$（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)）。用本文的 $\mathbf{W} \in \mathbb{R}^{m \times n}$（即 PyTorch `nn.Linear(n, m).weight`），批量公式为：

$$\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T \in \mathbb{R}^{N \times m}$$

批大小 $N$ 只决定 $\mathbf{X}$、$\mathbf{Z}$ 的行数与乘加次数 $Nnm$，参数量仍是 $nm + m$。

### 4. 代码实现与数值细节

```python
import torch
import torch.nn as nn

# 1. 验证 3 -> 2 的形状与参数量
layer_small = nn.Linear(3, 2, bias=True)
print("nn.Linear(3, 2) weight:", tuple(layer_small.weight.shape))       # (2, 3)
print("nn.Linear(3, 2) bias:", tuple(layer_small.bias.shape))           # (2,)
print("总参数量 (bias=True):", sum(p.numel() for p in layer_small.parameters()))   # 8

layer_nobias = nn.Linear(3, 2, bias=False)
print("总参数量 (bias=False):", sum(p.numel() for p in layer_nobias.parameters())) # 6

# 2. 验证 512 -> 256 的参数量与内存占用
layer_512 = nn.Linear(512, 256, bias=True)
n_params = sum(p.numel() for p in layer_512.parameters())
print("nn.Linear(512, 256) weight:", tuple(layer_512.weight.shape),
      "bias:", tuple(layer_512.bias.shape), "params:", n_params)       # (256, 512), (256,), 131328
print(f"FP32: {n_params * 4 / 1024:.2f} KiB, FP16: {n_params * 2 / 1024:.2f} KiB")
# FP32: 513.00 KiB, FP16: 256.50 KiB

# 3. 批量输入只改变输出的行数
X_batch = torch.randn(4, 3)
print("Batch output shape:", tuple(layer_small(X_batch).shape))         # (4, 2)
```

### 5. 常见误区 (Common Pitfalls)

* **把列向量方程中的 $\mathbf{W}$ 写成 $3 \times 2$**：`输入数 × 输出数` 只用于按行放置批输入的 `X @ W_row`（概念入门 §1）。
* **写出 `Dense(512, 256)`**：这是把 PyTorch 的 `nn.Linear(in, out)` 签名套到 Keras 上（AI 拓展 §1）。
* **以为 Linear / Dense 层没有平移、不用接激活，或参数量总有 $+m$**：带偏置时它是仿射变换，隐藏层后要接非线性激活；`bias=False` 时参数量只有 $n \times m$（AI 拓展 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **一个 $n$ 输入、$m$ 输出的全连接层可写成列向量矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，其中 $\mathbf{x} \in \mathbb{R}^{n \times 1}$、$\mathbf{W} \in \mathbb{R}^{m \times n}$、$\mathbf{b}, \mathbf{z} \in \mathbb{R}^{m \times 1}$；当 $n = 3,\ m = 2$ 时，$\mathbf{W}$ 为 $2 \times 3$（$6$ 个权重）、$\mathbf{b}$ 为 $2 \times 1$（$2$ 个偏置），共 $8$ 个参数，一般规律为 $n \times m + m = m(n + 1)$（`bias=False` 时为 $n \times m$）。**
>
> 第 $i$ 个输出对应 $\mathbf{W}$ 的第 $i$ 行，从第 $j$ 个输入连向它的边权重是 $W_{ij}$。数学上这是**仿射变换**，隐藏层之后还须接非线性激活才能防止多层坍塌。写代码时要分辨两大框架：PyTorch `nn.Linear(512, 256)` 接收 `(in, out)`，权重存为 `(256, 512)`（共 $131{,}328$ 个参数）；Keras `Dense(256)` 只接收输出维 `units`，内核存为转置形状 `(512, 256)`。
