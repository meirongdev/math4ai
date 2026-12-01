# 线性层的矩阵方程表示：形状映射与参数统计 (Linear Layer as a Matrix Equation: Shape Mapping and Parameter Counting)

[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 首次把一层神经元的输出写成矩阵形式 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 演练了不带偏置的纯矩阵变换 $\mathbf{W}\mathbf{x}$。本篇把焦点拉回**结构映射与参数统计**：给定一张“$3$ 个输入、$2$ 个输出”的全连接层（Fully Connected / Dense Layer）结构，如何把它精确地翻译成矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，锁定四个矩阵/向量的维度，并推导出通用的参数量计算公式。

看似简单的“数维度、数参数”，工程落地时有三个极易踩中的坑：第一，网络图里从输入 $x_j$ 连到输出 $z_i$ 的边，在矩阵里究竟是 $W_{ij}$ 还是 $W_{ji}$；第二，$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 严格来说是**仿射变换 (Affine Transformation)**，而且真实隐藏层后面还要接非线性激活、现代大模型又常设 `bias=False`；第三，PyTorch 的 `nn.Linear(512, 256)` 与 Keras 的 `Dense(256)` 在参数签名和权重存储形状上恰好不同，切勿把两套 API 混为一谈。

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

因此只要在纸上记住口诀——**“几条输出就写几行，几个输入就写几列”**——就能立刻写死列向量方程中四个符号的形状：
* $\mathbf{x}$ 有 $n$ 个输入，形状为 $n \times 1$；
* $\mathbf{W}$ 有 $m$ 行（每个输出神经元占一行）、$n$ 列（每个输入特征占一列），形状为 $m \times n$；
* $\mathbf{b}$ 与 $\mathbf{z}$ 一样，每个输出神经元各 $1$ 个值，形状同为 $m \times 1$。

这与 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 的行样本批处理 $\mathbf{X}\mathbf{W}_{\text{row}}$ 正好互为转置：在 $\mathbf{X}\mathbf{W}_{\text{row}}$ 中输入按行放左边，权重变成 $(n \times m)$；而 PyTorch 的 `nn.Linear(in_features, out_features)` 之所以把权重存成 `(out_features, in_features)`（即 $m \times n$），正是为了与这里的数学定义 $\mathbf{W}_{ij}$ 保持一致（前向时再算 `X @ weight.T`）。

### 2. 为什么叫“线性层”，数学上却是“仿射变换”？

* **$\mathbf{W}\mathbf{x}$ 是线性变换，$\mathbf{W}\mathbf{x} + \mathbf{b}$ 是仿射变换**：纯粹的线性变换满足 $f(\mathbf{0}) = \mathbf{0}$，也就是说它只能围绕原点旋转、缩放或投影，超平面决策边界必须经过原点；加上偏置向量 $\mathbf{b}$ 后，$f(\mathbf{0}) = \mathbf{b}$，等价于“先做线性变换，再整体平移”，这在数学上称为**仿射变换 (Affine Transformation)**（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)，[Problem 37](./37-matrix-times-a-zero-vector.md)）。深度学习工程里习惯仍将其称为线性层（`nn.Linear`）或全连接层（`Dense`）。
* **增广矩阵（Bias Trick）把两个操作合成一个**：借鉴 [Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §4 的增广写法，把 $\mathbf{b}$ 作为第 $n+1$ 列拼进 $\mathbf{W}$、把常数 $1$ 作为第 $n+1$ 个分量拼进 $\mathbf{x}$：
  $$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} = \begin{bmatrix} \mathbf{W} & \mathbf{b} \end{bmatrix}\begin{bmatrix} \mathbf{x} \\ 1 \end{bmatrix} = \tilde{\mathbf{W}}\tilde{\mathbf{x}}$$
  此时 $\tilde{\mathbf{W}}$ 的形状直接变成 $m \times (n + 1)$，一眼就能看出它一共有 $m(n + 1) = mn + m$ 个参数。

### 3. 全连接层参数量的结构规律

从图论上看，一个 $n$ 输入、$m$ 输出的全连接层就是一座**完全二分图 (Complete Bipartite Graph)**：每个输入节点都连向全部 $m$ 个输出节点，共有 $n \times m$ 条带权重的边，再加上每个输出节点各自的 $1$ 个偏置，总参数量为 $n \times m + m$。两条直觉非常实用：

1. **参数量与批大小 $N$ 无关**：无论每次前向喂 $1$ 个样本还是 $1024$ 个样本，学习的永远是同一套 $\mathbf{W}$ 和 $\mathbf{b}$，参数总量始终是 $mn + m$（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §1）。
2. **权重占绝对大头，偏置只占零头**：权重数量随宽度呈 $O(nm)$ 增长，偏置仅呈 $O(m)$ 增长。层越宽，偏置占比越微不足道（例如 $512 \to 256$ 时，偏置仅占 $256 / 131{,}328 \approx 0.195\%$）。

---

## 数学符号说明 (Notation)

- **输入与输出维度**: $n$ 为输入特征数（本题 $n = 3$），$m$ 为输出神经元数（本题 $m = 2$）
- **输入列向量 (Input Vector)**: $\mathbf{x} \in \mathbb{R}^{n \times 1}$（本题 $3 \times 1$）
- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{m \times n}$（本题 $2 \times 3$），元素 $W_{ij}$ 为从第 $j$ 个输入连向第 $i$ 个输出神经元的权重（[Problem 34](./34-layer-wise-matrix-transform-of-input.md)）
- **偏置向量 (Bias Vector)**: $\mathbf{b} \in \mathbb{R}^{m \times 1}$（本题 $2 \times 1$），第 $i$ 个分量 $b_i$ 对应第 $i$ 个输出神经元的偏置（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）
- **输出预激活向量 (Pre-activation Output Vector)**: $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^{m \times 1}$（本题 $2 \times 1$）
- **增广矩阵与增广向量**: $\tilde{\mathbf{W}} = [\mathbf{W}\ \ \mathbf{b}] \in \mathbb{R}^{m \times (n+1)}$，$\tilde{\mathbf{x}} = [\mathbf{x}^T\ \ 1]^T \in \mathbb{R}^{(n+1) \times 1}$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §4）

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
| “有 $3$ 个输入和 $2$ 个输出” | 已知 $n = 3,\ m = 2$ | 根据 $(m \times n)(n \times 1) + (m \times 1) = (m \times 1)$ 确定四个对象的形状（Step 1） |
| “表示为 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$” | 把网络连线图上的 $6$ 条边与 $2$ 个偏置排成矩阵和向量 | 写出显式矩阵形式，并核对每个输出神经元的行点积公式（Step 2，Step 4） |
| “计算总参数量” | 统计所有可学习标量（权重 + 偏置）的个数 | 代入 $3 \times 2 + 2 = 8$，并推广到一般公式 $n \times m + m$（Step 3，Step 5–6） |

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

* **每个输入分出 $2$ 条边，每个输出汇总 $3$ 条边**：共有 $3 \times 2 = 6$ 条连接边，加上 $2$ 个输出节点的偏置 $b_1, b_2$。
* **$\mathbf{W}$ 的行对应输出节点，列对应输入节点**：第 $1$ 行 $[W_{11}, W_{12}, W_{13}]$ 全部汇入 $z_1$；第 $2$ 行 $[W_{21}, W_{22}, W_{23}]$ 全部汇入 $z_2$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 确定 $\mathbf{x}$、$\mathbf{W}$、$\mathbf{b}$ 与 $\mathbf{z}$ 的维度**

* **输入向量 $\mathbf{x}$**：$3 \times 1$ 列向量（包含 $3$ 个输入特征 $x_1, x_2, x_3$）；
* **权重矩阵 $\mathbf{W}$**：$2 \times 3$ 矩阵（行数为输出数 $m = 2$，列数为输入数 $n = 3$）；
* **偏置向量 $\mathbf{b}$**：$2 \times 1$ 列向量（每个输出神经元对应 $1$ 个偏置 $b_1, b_2$）；
* **输出向量 $\mathbf{z}$**：$2 \times 1$ 列向量（包含 $2$ 个神经元输出 $z_1, z_2$）。

用矩阵乘法维度规则检验（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）：

$$(2 \times \mathbf{3})\,(\mathbf{3} \times 1) + (2 \times 1) = (2 \times 1) + (2 \times 1) = (2 \times 1) \;\checkmark$$

内侧维度 $3 = 3$ 匹配消去，外侧留下 $2 \times 1$，恰好与偏置向量 $\mathbf{b}$ 的形状 $2 \times 1$ 一致，可以逐元素相加。

**Step 2: 写出完整的矩阵方程展开式**

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \quad\Longleftrightarrow\quad \begin{bmatrix} z_1 \\ z_2 \end{bmatrix} = \begin{bmatrix} W_{11} & W_{12} & W_{13} \\ W_{21} & W_{22} & W_{23} \end{bmatrix} \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} + \begin{bmatrix} b_1 \\ b_2 \end{bmatrix}$$

其中 $\mathbf{W}$ 含有 $2 \times 3 = 6$ 个可学习的权重标量，$\mathbf{b}$ 含有 $2$ 个可学习的偏置标量。

**Step 3: 统计总参数量**

$$\text{总参数量} = \text{权重数} + \text{偏置数} = 6 + 2 = 8$$

**Step 4: 用行视角核对每个输出神经元的计算**

将 $\mathbf{W}\mathbf{x} + \mathbf{b}$ 按行展开，每个输出分量 $z_i$ 就是**自己那一行的权重向量与 $\mathbf{x}$ 的点积，再加上偏置 $b_i$**：

$$\begin{aligned}
z_1 &= \mathbf{W}_{1,:}\cdot\mathbf{x} + b_1 = W_{11}x_1 + W_{12}x_2 + W_{13}x_3 + b_1 \\
z_2 &= \mathbf{W}_{2,:}\cdot\mathbf{x} + b_2 = W_{21}x_1 + W_{22}x_2 + W_{23}x_3 + b_2
\end{aligned}$$

这说明“$1$ 个全连接层”在数学上就是把 $2$ 个互相独立参数的神经元计算打包成一次矩阵运算（与 CNN 的滑窗权重共享相对，见 [卷积神经网络入门](../ai-primers/convolutional-neural-networks.md)）。

**Step 5: 推广到一般规则（$n$ 输入、$m$ 输出）**

对任意有 $n$ 个输入、$m$ 个输出的全连接层：
* $\mathbf{x} \in \mathbb{R}^{n \times 1}$，$\mathbf{W} \in \mathbb{R}^{m \times n}$，$\mathbf{b} \in \mathbb{R}^{m \times 1}$，$\mathbf{z} \in \mathbb{R}^{m \times 1}$；
* 若保留偏置，总参数量为：
  $$\text{总参数量} = n \times m + m = m(n + 1)$$
* 若禁用偏置（如 `bias=False`），总参数量为 $n \times m$。

**Step 6（补充）: 带入具体数值与增广矩阵验算**

沿用 [Problem 34](./34-layer-wise-matrix-transform-of-input.md) 的权重与输入 $\mathbf{W} = \begin{bmatrix} 0.5 & -0.3 & 0.8 \\ 0.2 & 0.7 & -0.1 \end{bmatrix}$、$\mathbf{x} = [2, -1, 3]^T$（之前已算出 $\mathbf{W}\mathbf{x} = [3.7, -0.6]^T$），再设偏置 $\mathbf{b} = [0.1, -0.4]^T$，则：

$$\mathbf{z} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.4 \end{bmatrix} = \begin{bmatrix} 3.8 \\ -1.0 \end{bmatrix}$$

用概念入门 §2 的增广矩阵 $\tilde{\mathbf{W}}\tilde{\mathbf{x}}$ 验算：

$$\tilde{\mathbf{W}}\tilde{\mathbf{x}} = \begin{bmatrix} 0.5 & -0.3 & 0.8 & 0.1 \\ 0.2 & 0.7 & -0.1 & -0.4 \end{bmatrix}\begin{bmatrix} 2 \\ -1 \\ 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.0 + 0.3 + 2.4 + 0.1 \\ 0.4 - 0.7 - 0.3 - 0.4 \end{bmatrix} = \begin{bmatrix} 3.8 \\ -1.0 \end{bmatrix} \;\checkmark$$

增广矩阵 $\tilde{\mathbf{W}}$ 的形状为 $2 \times 4$，元素总数正好是 $2 \times 4 = 8$ 个参数。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 代码中的 API 对照：PyTorch `nn.Linear(512, 256)` vs. Keras `Dense(256)`

把 $n = 512,\ m = 256$ 代入 Step 5 的参数公式：

$$\text{权重数} = 512 \times 256 = 131{,}072, \qquad \text{偏置数} = 256, \qquad \text{总参数量} = 131{,}072 + 256 = 131{,}328$$

在常见浮点精度下，这仅占 $131{,}328 \times 4\text{ B} = 513.00\text{ KiB}$（FP32）或 $256.50\text{ KiB}$（FP16/BF16）。但在实际写代码时，**务必分清 PyTorch 与 TensorFlow/Keras 在接口参数与内存布局上的差异**（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §2）：

| 写法 | 参数含义 | 内部权重与偏置形状 | 批处理前向运算（输入 `X` 为 `(N, 512)`） | 参数量 |
| --- | --- | --- | --- | --- |
| 数学公式 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ | $n = 512$ 输入，$m = 256$ 输出 | $\mathbf{W}$：`(256, 512)`<br>$\mathbf{b}$：`(256,)` | 单样本 $\mathbf{W}\mathbf{x} + \mathbf{b}$ | $131{,}328$ |
| PyTorch `nn.Linear(512, 256)` | `(in_features, out_features)` | `weight`：`(256, 512)`<br>`bias`：`(256,)` | `X @ weight.T + bias` | $131{,}328$ |
| Keras `Dense(256)`（接在 `512` 维后） | 第 1 参数仅填 `units=256`，第 2 参数是 `activation`（**不是**输出维） | `kernel`：`(512, 256)`<br>`bias`：`(256,)` | `X @ kernel + bias` | $131{,}328$ |

特别留意：**在 TensorFlow/Keras 中不存在 `Dense(512, 256)` 这种写法**——`Dense(units, activation=None, ...)` 的第 $1$ 个参数就已经是输出神经元数 `units=256`（输入维度由上一层或 `input_shape=(512,)` 自动推断），第 $2$ 个位置参数接收的是激活函数，直接传整数 `256` 会报错；并且 Keras 把权重矩阵存成 `(512, 256)`（`in × out`），刚好是本文数学公式中 $\mathbf{W}$（`256 × 512`）的转置。而 `nn.Linear(512, 256)` 才是双参数 `(in, out)`，且内部存储的 `weight` 形状 `(256, 512)` 与本文 $\mathbf{W}$ 完全一致。

### 2. 真实全连接层与纯 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 的三点工程边界

1. **隐藏层几乎总是接非线性激活函数**：如 [Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §3 所述，如果不接 ReLU、GELU、SiLU 等非线性函数，连续两层仿射变换 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$ 会合并成单一层仿射变换（线性坍塌），网络深度白白浪费。只有最终输出 logits 供 Softmax 分类的线性头通常不接激活函数。
2. **现代架构常常关闭偏置（`bias=False`）**：[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5 指出，LLaMA、Mistral 等主流大语言模型中的注意力投影（Q/K/V/O）和前馈网络（SwiGLU）普遍设 `bias=False`；此外，紧跟在 BatchNorm 之前的线性层或卷积层也常设 `bias=False`，因为 BN 的减均值操作会直接抵消常数偏置。此时参数量就是纯 $n \times m$。
3. **参数规模效应与现代变体**：标准全连接层的参数量按 $O(nm)$ 平方级增长——以常见大模型尺寸 $d = 4096 \to d_{\text{ff}} = 11008$ 的无偏置 SwiGLU 前馈层为例（含 gate、up、down 三个投影矩阵），仅这一层就有 $3 \times 4096 \times 11008 = 135{,}266{,}304$ 个参数（约 $1.35$ 亿）。为此现代架构常通过低秩微调（LoRA，仅额外训练 $r(n+m)$ 个参数）或混合专家（MoE，仅激活部分专家的线性层）来平衡表达力与参数/计算开销。

### 3. 从单样本 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 到批处理 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T$

工程前向通常一次处理 $N$ 个行样本构成的矩阵 $\mathbf{X} \in \mathbb{R}^{N \times n}$（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)）。若按本文 $\mathbf{W} \in \mathbb{R}^{m \times n}$（也就是 PyTorch `nn.Linear(n, m).weight`）来写，批量公式为：

$$\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T \in \mathbb{R}^{N \times m}$$

其中批大小 $N$ 只决定输入 $\mathbf{X}$ 和输出 $\mathbf{Z}$ 的行数以及乘加次数 $Nnm$，**绝不改变权重 $\mathbf{W}$ 和偏置 $\mathbf{b}$ 的参数量 $nm + m$**。

### 4. 代码实现与数值细节

```python
import numpy as np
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

# 3. 数值代入与增广矩阵 (Bias Trick) 验证
W = np.array([[0.5, -0.3, 0.8],
              [0.2,  0.7, -0.1]])
b = np.array([0.1, -0.4])
x = np.array([2.0, -1.0, 3.0])

z = W @ x + b                                  # [ 3.8, -1. ]
W_aug = np.column_stack([W, b])                # (2, 4)
x_aug = np.append(x, 1.0)                      # (4,)
assert np.allclose(z, W_aug @ x_aug)

# 4. 批量输入不改变参数量
with torch.no_grad():
    layer_small.weight.copy_(torch.tensor(W, dtype=torch.float32))
    layer_small.bias.copy_(torch.tensor(b, dtype=torch.float32))
X_batch = torch.randn(4, 3)
print("Batch output shape:", tuple(layer_small(X_batch).shape))         # (4, 2)
```

### 5. 常见误区 (Common Pitfalls)

* **把列向量方程中的 $\mathbf{W}$ 写成 `输入数 × 输出数`（$3 \times 2$）**：$\mathbf{W}\mathbf{x}$ 中 $\mathbf{W}$ 在列向量 $\mathbf{x}$ 左边，形状必须为 `输出数 × 输入数`（$2 \times 3$）；只有把批输入按行放在左边写成 `X @ W_row` 时才使用 $3 \times 2$。
* **误用 `Dense(512, 256)`**：`nn.Linear(512, 256)` 是 PyTorch 写法（`in, out`）；TensorFlow/Keras 的 `Dense(256)` 第 $1$ 个参数就是输出神经元数，第 $2$ 个位置参数是 `activation`，且内核存储形状为 `(512, 256)`。
* **以为“Linear / Dense 层”没有平移或不用接激活函数**：带非零偏置时它是**仿射变换**；且除输出 logits 外，隐藏层后通常要接非线性激活，否则多层会线性坍塌。
* **忽略 `bias=False` 带来的参数公式变化**：如果层关闭了偏置（如多数大模型线性投影和 BN 前的层），参数量只有 $n \times m$，没有 $+m$。
* **误以为增大批大小会增加层参数量**：批大小 $N$ 只改变激活张量形状 `(N, m)` 与单步计算量，可学习参数永远是 $nm + m$。

### 6. 术语加油站 (Terminology Glossary)

* **全连接层 (Fully Connected / Dense Layer)**：每个输出神经元都与上一层所有输入相连的神经层，列向量式为 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，对应 PyTorch `nn.Linear` 或 Keras `Dense`。
* **仿射变换 (Affine Transformation)**：“线性变换 + 平移”的组合 $\mathbf{W}\mathbf{x} + \mathbf{b}$；纯线性变换必把零点映到零点，加上偏置 $\mathbf{b}$ 才允许超平面决策边界脱离原点。
* **完全二分图 (Complete Bipartite Graph)**：由输入节点集（$n$ 个）与输出节点集（$m$ 个）构成、且两集合之间每对节点都有边相连的图，边数恰好为 $n \times m$。
* **增广矩阵 / Bias Trick**：把偏置 $\mathbf{b}$ 作为额外一列拼入 $\mathbf{W}$、把常数 $1$ 拼入 $\mathbf{x}$，将 $\mathbf{W}\mathbf{x} + \mathbf{b}$ 写成单次乘法 $\tilde{\mathbf{W}}\tilde{\mathbf{x}}$ 的技巧，其形状 $m \times (n + 1)$ 直接给出总参数量。

---

> **核心要点 (Key Takeaway)**:  
> **一个 $n$ 输入、$m$ 输出的全连接层可写成列向量矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，其中 $\mathbf{x} \in \mathbb{R}^{n \times 1}$、$\mathbf{W} \in \mathbb{R}^{m \times n}$、$\mathbf{b}, \mathbf{z} \in \mathbb{R}^{m \times 1}$；当 $n = 3,\ m = 2$ 时，$\mathbf{W}$ 为 $2 \times 3$（$6$ 个权重）、$\mathbf{b}$ 为 $2 \times 1$（$2$ 个偏置），共 $8$ 个参数，一般规律为 $n \times m + m = m(n + 1)$（`bias=False` 时为 $n \times m$）。**
>
> 从网络图到矩阵有一一对应的下标规则：第 $i$ 个输出对应 $\mathbf{W}$ 的第 $i$ 行，从第 $j$ 个输入连向第 $i$ 个输出的边权重正是 $W_{ij}$；数学上这一步属于“线性变换 + 平移”的**仿射变换**，完整隐藏层之后还须接入非线性激活函数才能防止多层坍塌。写工程代码时还须分辨两大框架接口：PyTorch 的 `nn.Linear(512, 256)` 接收 `(in, out)` 并直接存成 `(256, 512)` 权重与 `256` 个偏置（共 $131{,}328$ 参数），而 Keras `Dense(256)` 只接收输出维 `units`（第二参数是 `activation`）并将内核存为转置形状 `(512, 256)`。
