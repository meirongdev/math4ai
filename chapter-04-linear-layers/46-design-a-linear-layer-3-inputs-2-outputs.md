# 设计一个线性层：3 个输入、2 个输出 (Design a Linear Layer: 3 Inputs, 2 Outputs)

[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 已经把一个 $3$ 输入、$2$ 输出的全连接层写成矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，并数出 $8$ 个参数。本题从设计者的角度重新看这一层：训练开始之前，哪些量由数据决定、哪些由设计者选定、哪些交给训练；怎样在节点连线图上给每个参数命名；数出来的参数量又能用来估算什么。

参数量是估算模型成本的基本数字：权重占多少显存、训练时还要多占多少、每处理一个样本要做多少次乘加，都能从它推出来。但它不衡量模型能表达多少东西：同样 $8$ 个参数，用作二分类的两个 logit 时，只有 $4$ 个真正起作用。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 机器学习中的“线性层”：一种保存参数的网络层

在机器学习中，**层 (Layer)** 是网络里的一个计算模块：它保存一组参数，并规定输入怎样变成输出（神经网络中“层”的基本含义见 [卷积神经网络入门](../ai-primers/convolutional-neural-networks.md) §1.2）。**线性层 (Linear Layer)** 是其中最基本的一种：参数是权重矩阵 $\mathbf{W}$ 与偏置向量 $\mathbf{b}$，前向计算是 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。PyTorch 中是 `nn.Linear`，Keras 中是 `Dense`；因为每个输出与每个输入之间都有一条连接，它也叫**全连接层 (Fully Connected Layer, FC)** 或稠密层 (Dense Layer)。Transformer 中称为“投影 (Projection)”的 $\mathbf{W}_Q$、$\mathbf{W}_K$、$\mathbf{W}_V$、$\mathbf{W}_O$ 也都是线性层。

它与几个名字相近的概念不是一回事：

| 概念 | 是什么 | 与线性层的关系 |
| --- | --- | --- |
| 线性变换 (Linear Transformation) | 满足 $f(a\mathbf{u} + c\mathbf{v}) = af(\mathbf{u}) + cf(\mathbf{v})$ 的映射，即 $\mathbf{x} \mapsto \mathbf{W}\mathbf{x}$ | 带偏置的线性层是仿射变换，不是线性变换；名字中的“线性”来自 $\mathbf{W}\mathbf{x}$ 部分（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §2） |
| 线性模型 (Linear Model) | 预测由输入的仿射函数决定的整个模型，如线性回归，以及再接一个 Sigmoid 的逻辑回归 | 一个线性模型可以只由一个线性层构成；深度网络则由多个线性层与非线性激活函数交替组成 |
| 全连接层 | 线性层的另一个名字；有时连同后面的激活函数一起算作一层，如 Keras 的 `Dense(units, activation="relu")` | 本文的线性层只指 $\mathbf{W}\mathbf{x} + \mathbf{b}$，激活函数另算 |

### 2. 设计一个线性层要定下哪些量

| 量 | 由谁决定 | 本题 |
| --- | --- | --- |
| 输入维度 $n_{\text{in}}$ | 输入数据的特征数，或上一层的输出维度，不能自由选 | $3$ |
| 输出维度 $n_{\text{out}}$ | 输出层由任务决定（回归目标的个数、类别数）；隐藏层的宽度是设计者选的超参数 | $2$ |
| 是否带偏置 | 设计者；后面紧跟 BatchNorm 时常省掉（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §2） | 带 |
| 初始值 | 初始化方案（AI 拓展 §1） | 框架默认 |
| $\mathbf{W}$、$\mathbf{b}$ 的具体数值 | 训练：由梯度下降逐步更新 | $6 + 2$ 个数 |

前四行在训练开始前就定下，属于架构与超参数；只有最后一行是**可学习参数 (Learnable Parameters)**，即优化器根据梯度更新的那些数（参数与超参数的区别见 [Problem 1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) 概念入门 §3）。激活函数也由设计者选，但不属于线性层本身；ReLU、GELU 等常用激活函数没有参数，不计入参数量。

### 3. 在连线图上给参数命名：偏置节点与两种数法

* **边的下标先写目标、再写来源**：从输入 $x_j$ 连向输出 $z_i$ 的边，权重记作 $W_{ij}$，所以汇入 $z_i$ 的 $n_{\text{in}}$ 条边正好是 $\mathbf{W}$ 的第 $i$ 行（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §1）。
* **偏置也画成一条边**：添加一个恒输出 $1$ 的**偏置节点 (Bias Node)**，它连向 $z_i$ 的边的权重就是 $b_i$，因为 $b_i \cdot 1 = b_i$。这样一层的全部参数都是边：$n_{\text{in}} + 1$ 个源节点与 $n_{\text{out}}$ 个输出节点两两相连。这是 [Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §2 增广矩阵 $[\mathbf{W}\ \ \mathbf{b}]$ 的连线图版本。
* **两种数法**：按边数是 $n_{\text{in}}n_{\text{out}} + n_{\text{out}}$；按神经元数，每个输出神经元拥有自己的 $n_{\text{in}}$ 个权重和 $1$ 个偏置，共 $n_{\text{out}}(n_{\text{in}} + 1)$。后一种数法说明参数归属于输出神经元：多一个输出神经元，就多一整行权重和一个偏置（Step 6）。

---

## 数学符号说明 (Notation)

- **输入与输出维度 (Input / Output Dimensions)**: $n_{\text{in}}$ 为输入特征数，$n_{\text{out}}$ 为输出神经元数（本题为 $3$ 与 $2$；[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 记作 $n$ 与 $m$）
- **输入向量 (Input Vector)**: $\mathbf{x} = [x_1, x_2, x_3]^T \in \mathbb{R}^{3 \times 1}$
- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in}}}$，元素 $W_{ij}$ 是从 $x_j$ 连向 $z_i$ 的边的权重（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md)）
- **偏置向量 (Bias Vector)**: $\mathbf{b} \in \mathbb{R}^{n_{\text{out}} \times 1}$，$b_i$ 是偏置节点连向 $z_i$ 的边的权重
- **输出预激活 (Pre-activation Output)**: $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^{n_{\text{out}} \times 1}$
- **参数量 (Parameter Count)**: $P = n_{\text{in}}n_{\text{out}} + n_{\text{out}}$
- **乘加与浮点运算 (MAC & FLOPs)**: 一次乘加 $s \leftarrow s + ab$ 计为 $2$ FLOPs（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2）
- **训练计算量 (Training Compute)**: $C \approx 6PD$，$D$ 为训练用的样本数或 token 数（AI 拓展 §3）

---

## 实践练习 (Problem 46)

### 设计一个 3 输入、2 输出的线性层 (Design a Linear Layer: 3 Inputs, 2 Outputs)

**难度等级**: Beginner (初学者)  
**核心概念**: 全连接层的基本结构 (Architecture of a Basic Fully Connected Layer)

#### 问题描述 (Problem Statement)

设计一个有 $3$ 个输入特征、$2$ 个输出神经元的线性层：画出节点连线图，标出所有权重与偏置，并统计可学习参数的总数。

#### 给定数值 (Given Values)

$$n_{\text{in}} = 3, \qquad n_{\text{out}} = 2$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “设计一个线性层” | 定出 $\mathbf{W}$、$\mathbf{b}$ 的形状，以及是否带偏置 | 按概念入门 §2 列出各项决定（Step 4） |
| “画出连线图，标出所有权重与偏置” | 列出 $3 \times 2$ 条权重边与 $2$ 个偏置，给每个参数一个下标 | 连线示意图，Step 1–2 |
| “统计可学习参数” | 权重数加偏置数 | Step 3，推广到一般公式（Step 5） |

#### 连线示意图 (Connection Diagram)

```text
               W11                 W21
      +<-----------------(x1)---------------->+
      |        W12                 W22        |
      +<-----------------(x2)---------------->+
      |        W13                 W23        |
      +<-----------------(x3)---------------->+
      |        b1                  b2         |
      +<-----------------(1)----------------->+
      |                                       |
      v                                       v
     (z1)                                    (z2)
```

* 中间一列是 $4$ 个源节点：$3$ 个输入 $x_1, x_2, x_3$，以及恒输出 $1$ 的偏置节点；
* 每个源节点向左、向右各连出一条边：向左的边汇入 $z_1$，标着 $W_{1j}$ 或 $b_1$；向右的边汇入 $z_2$，标着 $W_{2j}$ 或 $b_2$；
* 每个输出节点把汇入的 $4$ 条边上“权重 $\times$ 源节点的值”相加，如 $z_1 = W_{11}x_1 + W_{12}x_2 + W_{13}x_3 + b_1 \cdot 1$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 数权重边**

每个输出神经元连接全部 $3$ 个输入，各有 $3$ 条入边：

$$\text{权重数} = \underbrace{3}_{\text{每个输出的入边}} \times \underbrace{2}_{\text{输出神经元}} = 6$$

从输入一侧数也一样：每个输入向 $2$ 个输出各发出 $1$ 条边，$3 \times 2 = 6$。它们是 $W_{11}, W_{12}, W_{13}$（汇入 $z_1$）与 $W_{21}, W_{22}, W_{23}$（汇入 $z_2$）。

**Step 2: 数偏置**

每个输出神经元有自己的偏置 $b_1$、$b_2$，共 $2$ 个。偏置属于接收信号的输出神经元，所以个数是 $n_{\text{out}} = 2$，而不是输入数 $3$。

**Step 3: 求和**

$$P = 6 + 2 = 8$$

按神经元数验算：每个输出神经元有 $3$ 个权重加 $1$ 个偏置，共 $4$ 个参数，$2 \times 4 = 8$ ✓。

**Step 4: 写出形状与方程**

把汇入 $z_i$ 的权重排成第 $i$ 行：

$$\underbrace{\begin{bmatrix} z_1 \\ z_2 \end{bmatrix}}_{2 \times 1} = \underbrace{\begin{bmatrix} W_{11} & W_{12} & W_{13} \\ W_{21} & W_{22} & W_{23} \end{bmatrix}}_{2 \times 3}\underbrace{\begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix}}_{3 \times 1} + \underbrace{\begin{bmatrix} b_1 \\ b_2 \end{bmatrix}}_{2 \times 1}$$

$\mathbf{W}$ 为 $2 \times 3$、$\mathbf{b}$ 为 $2 \times 1$，元素个数 $6 + 2 = 8$，与 Step 3 一致。代码中 PyTorch `nn.Linear(3, 2)` 的 `weight` 形状为 `(2, 3)`，`bias` 是一维的 `(2,)`。

**Step 5: 推广到一般公式**

$$P = n_{\text{in}}n_{\text{out}} + n_{\text{out}} = n_{\text{out}}(n_{\text{in}} + 1)$$

代入本题：$3 \times 2 + 2 = 2 \times (3 + 1) = 8$ ✓。不设偏置（`bias=False`）时 $P = n_{\text{in}}n_{\text{out}} = 6$。

**Step 6（补充）: 改一处设计，参数量变多少**

由 $P = n_{\text{out}}(n_{\text{in}} + 1)$：

| 改动 | 参数量 | 变化 |
| --- | --- | --- |
| 原设计 $3 \to 2$ | $2 \times 4 = 8$ | — |
| 多一个输出神经元，$3 \to 3$ | $3 \times 4 = 12$ | $+(n_{\text{in}} + 1) = +4$：多一整行权重和一个偏置 |
| 多一个输入特征，$4 \to 2$ | $2 \times 5 = 10$ | $+n_{\text{out}} = +2$：每个输出神经元各多一个权重 |
| 去掉偏置 | $6$ | $-n_{\text{out}} = -2$ |

**Step 7（补充）: 这 8 个参数占多少字节、算多少次**

* **存储**：FP32 每个参数 $4$ 字节，共 $8 \times 4 = 32$ 字节；BF16 每个 $2$ 字节，共 $16$ 字节。
* **一个样本的前向计算**：每个权重做一次乘法，共 $6$ 次；每个输出把 $3$ 个乘积相加要 $2$ 次加法，再加偏置 $1$ 次，共 $2 \times 3 = 6$ 次加法。合计

$$6 + 6 = 12 \text{ FLOPs} = 2 \times 6 \text{ 个权重}$$

不带偏置时为 $6 + 2 \times 2 = 10$ FLOPs。AI 拓展 §2–§3 把这两笔账推广到大模型。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 这 8 个参数从哪里开始：PyTorch 的默认初始化

设计好形状后，框架会给参数赋初始值。PyTorch `nn.Linear` 默认把权重和偏置都从均匀分布 $U(-1/\sqrt{n_{\text{in}}},\ 1/\sqrt{n_{\text{in}}})$ 中抽取，本题的上下界为 $\pm 1/\sqrt{3} \approx \pm 0.5774$。均匀分布 $U(-a, a)$ 的方差是 $a^2/3$，所以权重方差为

$$\operatorname{Var}(W_{ij}) = \frac{1}{3n_{\text{in}}} = \frac{1}{9} \approx 0.1111$$

只有 He 初始化 $2/n_{\text{in}} \approx 0.6667$ 的 $1/6$（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3）。设权重独立同分布、零均值且与输入独立，输入各分量满足 $\mathbb{E}[x_j^2] = 1$（如零均值、单位方差），则交叉项期望为 $0$，

$$\operatorname{Var}\big((\mathbf{W}\mathbf{x})_i\big) = \sum_{j=1}^{n_{\text{in}}} \operatorname{Var}(W_{ij})\,\mathbb{E}[x_j^2] = n_{\text{in}} \cdot \frac{1}{3n_{\text{in}}} = \frac{1}{3}$$

结果与 $n_{\text{in}}$ 无关：输入再多，信号也不会被放大；但每经过一层的线性部分，方差约缩小为原来的 $1/3$。所以构建较深的 ReLU 网络时，常显式改用 He 初始化（如 `nn.init.kaiming_normal_`）。

### 2. 参数量换算显存：推理只存权重，训练还要存梯度与优化器状态

**推理**只需存权重：显存约为 $P \times$ 每个参数的字节数。本题 FP32 下为 $32$ 字节（Step 7）；一个 $7 \times 10^9$ 参数的模型，FP32、BF16、INT8 下分别约 $28$、$14$、$7$ GB（$1$ GB $= 10^9$ 字节；不含量化的缩放系数、KV Cache 与激活）。

**训练**时每个参数还要存梯度和优化器状态。以混合精度 (Mixed Precision) 训练配 Adam 优化器为例，每个参数要存：

| 存什么 | 精度 | 字节 |
| --- | --- | --- |
| 权重（前向、反向用） | BF16 / FP16 | $2$ |
| 梯度 | BF16 / FP16 | $2$ |
| 权重的 FP32 主副本（参数更新在这份上做） | FP32 | $4$ |
| Adam 一阶矩 $m$（梯度的滑动平均） | FP32 | $4$ |
| Adam 二阶矩 $v$（梯度平方的滑动平均） | FP32 | $4$ |
| 合计 | | $16$ |

纯 FP32 训练是权重、梯度、$m$、$v$ 各 $4$ 字节，同样是 $16$ 字节。所以本题 $8$ 个参数训练时约占 $8 \times 16 = 128$ 字节，$7 \times 10^9$ 参数的模型约占 $112$ GB，这还没有算激活。激活不由参数量决定：它随批大小与序列长度增长，要留到反向传播用完才能释放（[反向传播入门](../ai-primers/backpropagation.md) §4.2）。

减少这 $16$ 字节的办法各针对其中几项：多卡训练时把优化器状态、梯度乃至权重切分到各张卡上（如 ZeRO、FSDP），每张卡只存一部分；LoRA 冻结原权重，只为少量低秩增量参数存梯度和 Adam 状态（[Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。

### 3. 参数量换算计算量：每个权重每个样本一次乘加

Step 7 的 $12 = 2 \times 6$ 不是巧合：前向时每个权重恰好参与一次乘加，偏置的加法正好补上每个输出少的那一次加法，所以

$$\text{前向 FLOPs} = 2\,n_{\text{in}}n_{\text{out}} \approx 2P$$

反向传播还要做两次同样规模的乘法（[Problem 40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) 概念入门 §2）：求权重梯度 $\partial L/\partial\mathbf{W} = \boldsymbol{\delta}\mathbf{x}^T$，以及把梯度传回上一层的 $\partial L/\partial\mathbf{x} = \mathbf{W}^T\boldsymbol{\delta}$，各 $n_{\text{in}}n_{\text{out}}$ 次乘加。于是

$$\text{反向} \approx 2 \times \text{前向}, \qquad \text{训练一个样本} \approx 6 \times \text{权重数} \text{ FLOPs}$$

本题训练一个样本约 $6 \times 6 = 36$ FLOPs。对整个模型，若每个参数都这样使用，训练 $D$ 个 token 的总计算量约为 $C \approx 6PD$：$7 \times 10^9$ 参数的模型每个 token 前向约 $1.4 \times 10^{10}$ FLOPs，训练约 $4.2 \times 10^{10}$ FLOPs。

“每个参数对每个 token 恰好用一次”这个前提在以下情形不成立：

* **卷积层**：同一组权重在每个位置都用一次，计算量远大于 $2P$（[卷积神经网络入门](../ai-primers/convolutional-neural-networks.md) §4.2）；
* **嵌入查表**：嵌入矩阵参数很多，但每个 token 只取其中一行，几乎不做乘加；
* **注意力分数**：$\mathbf{Q}\mathbf{K}^T$ 与对 Value 的加权求和没有参数，计算量却随序列长度增长，序列很长时不可忽略；
* **混合专家 (MoE)**：每个 token 只经过被选中的几个专家，$P$ 应按每个 token 实际用到的参数计（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §2）。

### 4. 参数量不等于表达能力：两个 logit 只有 4 个有效参数

如果本题的 $2$ 个输出是二分类的两个 logit，再经过 Softmax，那么起作用的只有两者之差（[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §1）：

$$p_1 = \frac{e^{z_1}}{e^{z_1} + e^{z_2}} = \sigma(z_1 - z_2), \qquad z_1 - z_2 = (\mathbf{W}_{1,:} - \mathbf{W}_{2,:})\cdot\mathbf{x} + (b_1 - b_2)$$

用 [Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) Step 6 的数值验算：$\mathbf{W} = \begin{bmatrix} 0.5 & -0.3 & 0.8 \\ 0.2 & 0.7 & -0.1 \end{bmatrix}$，$\mathbf{b} = [0.1, -0.4]^T$，$\mathbf{x} = [2, -1, 3]^T$ 时 $\mathbf{z} = [3.8, -1.0]^T$，$p_1 = \sigma(4.8) \approx 0.9918$。

* 给两行权重都加上 $\mathbf{c} = [1, 1, 1]$、两个偏置都加上 $0.5$：每个 logit 都加上 $\mathbf{c}\cdot\mathbf{x} + 0.5 = 2 - 1 + 3 + 0.5 = 4.5$，$\mathbf{z}$ 变成 $[8.3, 3.5]^T$，差仍是 $4.8$，概率不变；
* 预测只取决于差向量 $\mathbf{W}_{1,:} - \mathbf{W}_{2,:} = [0.3, -1.0, 0.9]$ 与 $b_1 - b_2 = 0.5$ 这 $4$ 个数：$0.3 \times 2 + (-1.0) \times (-1) + 0.9 \times 3 + 0.5 = 0.6 + 1.0 + 2.7 + 0.5 = 4.8$。

所以 $8$ 个参数中只有 $4$ 个有效自由度，能表达的预测与只有 $1$ 个输出、后接 Sigmoid 的线性层（$3 + 1 = 4$ 个参数）完全相同。一般地，$K$ 类 Softmax 输出层有 $K(n_{\text{in}} + 1)$ 个参数，有效的只有 $(K - 1)(n_{\text{in}} + 1)$ 个；沿其余方向移动参数，损失完全不变，训练停在哪一点由初始化和权重衰减决定。二分类因此既可以用 $1$ 个 logit 配 `BCEWithLogitsLoss`，也可以用 $2$ 个 logit 配 `CrossEntropyLoss`，后者多出的 $4$ 个参数不增加表达能力。

参数量与表达能力脱钩的另一个例子是层间没有激活函数的堆叠：参数变多，能表达的映射仍不超过一层（[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §2）。

### 5. 代码实现与数值细节

```python
import numpy as np

n_in, n_out = 3, 2
W = np.array([[0.5, -0.3, 0.8],
              [0.2, 0.7, -0.1]])        # 第 i 行：汇入 z_i 的权重
b = np.array([0.1, -0.4])
x = np.array([2.0, -1.0, 3.0])

# Step 3、Step 5：按边数与按神经元数
print(W.size + b.size, n_out * (n_in + 1))      # 8 8

# Step 7：一个样本的前向计算
mults = n_in * n_out                            # 每个权重一次乘法
adds = n_out * (n_in - 1) + n_out               # 每个输出：乘积相加 2 次，再加偏置 1 次
print(mults, adds, mults + adds)                # 6 6 12

# AI 拓展 §2：混合精度 Adam 每个参数约 16 字节
print((W.size + b.size) * 16, 7e9 * 16 / 1e9)   # 128 112.0

# AI 拓展 §4：两行同加 [1, 1, 1]、两个偏置同加 0.5，Softmax 概率不变
softmax = lambda v: np.exp(v - v.max()) / np.exp(v - v.max()).sum()
z = W @ x + b
z_shift = (W + 1.0) @ x + (b + 0.5)
print(z, z_shift)                               # [ 3.8 -1. ] [8.3 3.5]
print(softmax(z).round(4), softmax(z_shift).round(4))   # [0.9918 0.0082] [0.9918 0.0082]
d, db = W[0] - W[1], b[0] - b[1]
print(d.round(4), round(float(d @ x + db), 4))  # [0.3 -1.0 0.9] 4.8
```

在 PyTorch 中查看形状、参数量与默认初始化的范围：

```python
import torch
import torch.nn as nn

layer = nn.Linear(3, 2)                         # n_in = 3, n_out = 2，默认 bias=True
for name, p in layer.named_parameters():
    print(name, tuple(p.shape), p.numel())      # weight (2, 3) 6，然后 bias (2,) 2
print(sum(p.numel() for p in layer.parameters()))                         # 8
print(sum(p.numel() for p in nn.Linear(3, 2, bias=False).parameters()))   # 6

# AI 拓展 §1：默认初始化的上下界 1/sqrt(3)
bound = 1 / 3 ** 0.5
print(round(bound, 4), bool(layer.weight.abs().max() <= bound), bool(layer.bias.abs().max() <= bound))  # 0.5774 True True
```

### 6. 常见误区 (Common Pitfalls)

* **用 `state_dict()` 的元素总数当参数量**：`state_dict` 还包含 buffer，即随模型保存、但不由梯度更新的张量。`nn.BatchNorm1d(2)` 只有 $4$ 个参数（缩放 $\gamma$ 与平移 $\beta$ 各 $2$ 个），`state_dict` 却有 $9$ 个元素：再加 `running_mean`、`running_var` 各 $2$ 个与计数器 `num_batches_tracked`。统计可训练参数应写 `sum(p.numel() for p in model.parameters() if p.requires_grad)`，冻结的参数不计入。
* **逐层相加时把共享的权重算两次**：语言模型把嵌入矩阵与输出头绑定时，两处是同一个张量（[Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4）；`model.parameters()` 只返回它一次，按层手算则会重复计入。

---

> **核心要点 (Key Takeaway)**:  
> **一个 3 输入、2 输出的线性层：每个输出神经元连接全部 $3$ 个输入并有自己的偏置，$\mathbf{W}$ 为 $2 \times 3$、$\mathbf{b}$ 为 $2 \times 1$，共 $6 + 2 = 8$ 个可学习参数；一般为 $n_{\text{in}}n_{\text{out}} + n_{\text{out}} = n_{\text{out}}(n_{\text{in}} + 1)$，不设偏置时为 $n_{\text{in}}n_{\text{out}}$。**
>
> 参数量能直接换算成成本：推理的权重显存（FP32 下 $8 \times 4 = 32$ 字节），混合精度 Adam 训练约 $16$ 字节/参数（不含激活），以及每个样本约 $2$ FLOPs/权重的前向、$6$ FLOPs/权重的训练计算。但它不衡量表达能力：两个 logit 的二分类输出层只有 $4$ 个有效参数，层间没有激活函数的多层也只相当于一层。
