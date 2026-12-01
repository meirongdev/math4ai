# 矩阵乘以零向量：信息湮灭与零初始化陷阱 (Matrix Times a Zero Vector)

单位矩阵 $\mathbf{I}$ 是矩阵乘法里的“$1$”（[Problem 36](./36-identity-matrix-no-transformation.md)）。本篇看另一个极端：矩阵乘以**零向量 (Zero Vector)** $\mathbf{0}$。

无论 $\mathbf{W}$ 里存着什么，输入为 $\mathbf{0}$ 时输出必然是 $\mathbf{0}$，$\mathbf{W}$ 的信息在输出端被**彻底抹除**。这个简单的等式 $\mathbf{W}\mathbf{0} = \mathbf{0}$ 能解释**对称性破缺失败**、**死亡 ReLU** 为何阻断学习，以及为什么偏置 $\mathbf{b} = \mathbf{0}$ 与 **LoRA** 的局部零初始化却能正常工作。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么任何矩阵乘以零向量都必定是零？

对任意矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 与 $n$ 维零向量 $\mathbf{0}_n = [0, \dots, 0]^T$，矩阵乘向量有两条互补的理解（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1）：

1. **行视角（每一项点积都乘上了 $0$）**：第 $i$ 个输出分量是 $\mathbf{W}$ 的第 $i$ 行与 $\mathbf{0}_n$ 的点积：
   $$(\mathbf{W}\mathbf{0}_n)_i = \sum_{j=1}^n W_{ij} \cdot 0 = 0 + 0 + \cdots + 0 = 0$$
2. **列视角（所有列向量都取系数 $0$）**：把 $\mathbf{x} = \mathbf{0}_n$ 看成 $\mathbf{W}$ 各列的线性组合系数：
   $$\mathbf{W}\mathbf{0}_n = 0\cdot\mathbf{W}_{:,1} + 0\cdot\mathbf{W}_{:,2} + \cdots + 0\cdot\mathbf{W}_{:,n} = \mathbf{0}_m$$

由此得到两个事实：

* **所有线性变换都固定原点**：原点 $\mathbf{0}$ 永远映射到 $\mathbf{0}$（$\mathbf{0}$ 属于任何矩阵的零空间 $\ker(\mathbf{W})$）。只有加上**偏置 (Bias)** 变成**仿射变换 (Affine Transformation)** $\mathbf{W}\mathbf{x} + \mathbf{b}$，输入 $\mathbf{0}$ 才落到 $\mathbf{b}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 概念入门 §2）。
* **信息湮灭 (Information Collapse)**：$\begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix}$、$\begin{bmatrix} -9 & 100 \\ 0.5 & 7 \end{bmatrix}$ 甚至零矩阵乘以 $\mathbf{0}$ 都得到 $[0, 0]^T$，只看输出无法反推出 $\mathbf{W}$。

### 2. 真实网络层收到全零输入时，一定会输出全零吗？

**不一定**，要看偏置以及激活函数在 $0$ 处的值。完整的全连接层是 $\mathbf{a} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）：

$$\mathbf{x} = \mathbf{0} \;\Longrightarrow\; \mathbf{z} = \mathbf{W}\mathbf{0} + \mathbf{b} = \mathbf{b} \;\Longrightarrow\; \mathbf{a} = \sigma(\mathbf{b})$$

* **$\mathbf{b} = \mathbf{0}$ 且 $\sigma(0) = 0$**（如 $\operatorname{ReLU}$、$\operatorname{LeakyReLU}$、$\tanh$、$\operatorname{GELU}$、$\operatorname{SiLU}$）：输出才是全零；
* **$\sigma(0) \ne 0$**：**Sigmoid** 输出 $[0.5, 0.5]^T$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) 概念入门 §2），**Softmax** 对全零 logits 输出均匀分布 $[1/K, \dots, 1/K]^T$；
* **$\mathbf{b} \ne \mathbf{0}$**：输出 $\sigma(\mathbf{b})$ 完全由偏置决定，不会因输入为 $0$ 而全零。

### 3. 反向传播的真相：零输入卡住“本层权重梯度”，但未必阻断“穿透梯度”

“全零输入 / 全零输出”不等于“梯度彻底清零”。把反向传播的两条公式并排写出来（[Problem 35](./35-transpose-a-weight-matrix.md) 概念入门 §2，[反向传播入门](../ai-primers/backpropagation.md) §3）：

$$\underbrace{\frac{\partial L}{\partial \mathbf{W}} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T}_{\text{本层权重梯度（外积）}}, \qquad \underbrace{\frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} = \mathbf{W}^T\!\left(\frac{\partial L}{\partial \mathbf{a}} \odot \sigma'(\mathbf{z})\right)}_{\text{向更浅层穿透传回的梯度}}$$

1. **当一层的输入是 $\mathbf{x} = \mathbf{0}$ 时**：
   * **本层权重 $\mathbf{W}$ 的梯度必为 $\mathbf{0}$**：外积 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{0}^T = \mathbf{0}$，无论上游误差多大，$\mathbf{W}$ 都**无法更新**（偏置梯度 $\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta}_{\mathbf{z}}$ 仍可非零）。
   * **梯度能否穿过本层，要看 $\mathbf{W}$ 和 $\sigma'(0)$**：$\mathbf{W} \ne \mathbf{0}$ 且 $\sigma$ 是线性或 $\tanh$（$\tanh'(0) = 1$）时，即使本层输入、输出都是 $\mathbf{0}$，穿透梯度 $\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$ 仍能**穿过本层**（Step 6）。
2. **穿透梯度只在两种情况下被彻底阻断**：
   * **激活导数为 $0$**：如 ReLU（框架约定 $\operatorname{ReLU}'(0) = 0$，或 $z_i < 0$），$\boldsymbol{\delta}_{\mathbf{z}} = \frac{\partial L}{\partial \mathbf{a}} \odot \mathbf{0} = \mathbf{0}$；
   * **$\mathbf{W} = \mathbf{0}$**：$\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} = \mathbf{0}$，更浅的层收不到梯度。

---

## 数学符号说明 (Notation)

- **权重矩阵**: $\mathbf{W} \in \mathbb{R}^{2 \times 2}$，第 $i$ 行第 $j$ 列元素为 $W_{ij}$（[Problem 31](./31-multiply-2x2-matrices.md)）
- **零向量与零矩阵**: $\mathbf{0} = [0, 0]^T \in \mathbb{R}^{2 \times 1}$（[Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)）；全零矩阵记作 $\mathbf{0}_{m \times n}$
- **预激活向量与激活输出**: $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，$\mathbf{a} = \sigma(\mathbf{z})$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）
- **损失梯度**: $\boldsymbol{\delta}_{\mathbf{z}} = \partial L / \partial \mathbf{z}$；权重梯度 $\partial L/\partial\mathbf{W} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$，传回输入的梯度 $\partial L/\partial\mathbf{x} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$（[Problem 35](./35-transpose-a-weight-matrix.md)）

---

## 实践练习 (Problem 37)

### 矩阵乘以零向量 (Matrix Times a Zero Vector)

**难度等级**: Beginner (初学者)  
**核心概念**: 零输入如何抹除权重信息——以及它与零初始化失效之间的数学联系 (How zero input erases weight information and connects to zero initialization failure)

#### 问题描述 (Problem Statement)

将矩阵 $\mathbf{W} = \begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix}$ 乘以零向量 $\mathbf{0} = [0, 0]^T$。说明无论 $\mathbf{W}$ 的元素如何取值，输出会变成什么，并从矩阵乘法与反向传播两个层面解释为什么。

#### 给定数值 (Given Values)

$$\mathbf{W} = \begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix} \in \mathbb{R}^{2 \times 2}, \qquad \mathbf{0} = \begin{bmatrix} 0 \\ 0 \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$

代码列表形式为 `W = [[2, 3], [4, 1]]`，`zero = [0, 0]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “$\mathbf{W}$ 乘以零向量 $\mathbf{0}$” | $(2 \times 2)(2 \times 1) = (2 \times 1)$ 矩阵乘向量 | 用 $\mathbf{W}$ 的两行依次与 $[0, 0]^T$ 做点积（Step 1–3） |
| “无论 $\mathbf{W}$ 如何取值，输出怎样” | 把具体数值推广为任意 $W_{ij} \in \mathbb{R}$ | 用行视角与列视角证明普适结论，并检验梯度流向（Step 4–6） |

#### 计算示意图 (Computation Diagram)

```text
                         0 (2 x 1)
                         [ 0 ]
                         [ 0 ]
                           |
  W (2 x 2)                v     z = W 0 (2 x 1)
[  2   3 ]    ----->     [ 0 ]   (2)(0) + (3)(0) = 0
[  4   1 ]    ----->     [ 0 ]   (4)(0) + (1)(0) = 0
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第 $1$ 个输出分量 $z_1$**

$$z_1 = \mathbf{W}_{1,:}\cdot\mathbf{0} = (2)(0) + (3)(0) = 0 + 0 = 0$$

**Step 2: 计算第 $2$ 个输出分量 $z_2$**

$$z_2 = \mathbf{W}_{2,:}\cdot\mathbf{0} = (4)(0) + (1)(0) = 0 + 0 = 0$$

**Step 3: 组合输出向量**

$$\mathbf{W}\mathbf{0} = \begin{bmatrix} 0 \\ 0 \end{bmatrix} = \mathbf{0} \;\checkmark$$

**Step 4: 推广到任意矩阵 $\mathbf{W}$**

把 $2, 3, 4, 1$ 换成任意实数，或推广到任意 $\mathbf{W} \in \mathbb{R}^{m \times n}$，输出**永远**是 $\mathbf{0}_m$：输入为 $\mathbf{0}$ 时，输出端无法区分不同的 $\mathbf{W}$。

**Step 5: 从行视角与列视角解释原因**

* **行视角**：$z_i = \sum_{j=1}^n W_{ij} \cdot 0$ 的**每一项都带着因子 $0$**。
* **列视角**：$\mathbf{W}\mathbf{0} = 0\cdot\begin{bmatrix} 2 \\ 4 \end{bmatrix} + 0\cdot\begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$，所有列都以系数 $0$ 参与组合。

**Step 6（补充）: 检查输入为 $\mathbf{0}$ 时的反向传播梯度**

把本题的 $\mathbf{W}_1 = \begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix}$ 放进一个无偏置两层小网络 $\mathbf{z}_1 = \mathbf{W}_1\mathbf{x},\ \mathbf{a}_1 = \sigma(\mathbf{z}_1),\ \hat{y} = \mathbf{W}_2\mathbf{a}_1$（取 $\mathbf{W}_2 = [1, -2]$、目标 $y = 1$、损失 $L = \frac{1}{2}(\hat{y} - 1)^2$），输入 $\mathbf{x} = [0, 0]^T$：

1. 若 $\sigma = \tanh$：前向得 $\mathbf{z}_1 = \mathbf{0},\ \mathbf{a}_1 = \mathbf{0},\ \hat{y} = 0$，上游误差 $\delta_{\hat{y}} = \hat{y} - 1 = -1$。反向计算：
   * 传回 $\mathbf{a}_1$ 的梯度：$\frac{\partial L}{\partial \mathbf{a}_1} = \mathbf{W}_2^T(-1) = [-1, 2]^T$；
   * 穿过 $\tanh$（$\tanh'(0) = 1$）：$\boldsymbol{\delta}_{\mathbf{z}_1} = [-1, 2]^T \odot [1, 1]^T = [-1, 2]^T$；
   * **第 $2$ 层与第 $1$ 层的权重梯度**：因为各自输入 $\mathbf{a}_1 = \mathbf{0}$、$\mathbf{x} = \mathbf{0}$，外积均归零：
     $$\frac{\partial L}{\partial \mathbf{W}_2} = (-1)\mathbf{a}_1^T = [0,\ 0], \qquad \frac{\partial L}{\partial \mathbf{W}_1} = \boldsymbol{\delta}_{\mathbf{z}_1}\mathbf{x}^T = \begin{bmatrix} 0 & 0 \\ 0 & 0 \end{bmatrix}$$
   * **但传回输入 $\mathbf{x}$ 的穿透梯度并不为零**（因为 $\mathbf{W}_1 \ne \mathbf{0}$ 且 $\tanh'(0) = 1$；若 $\mathbf{x}$ 是上层输出或可学习的词嵌入，仍会照常收到这笔更新）：
     $$\frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}_1^T \boldsymbol{\delta}_{\mathbf{z}_1} = \begin{bmatrix} 2 & 4 \\ 3 & 1 \end{bmatrix}\begin{bmatrix} -1 \\ 2 \end{bmatrix} = \begin{bmatrix} 6 \\ -1 \end{bmatrix} \ne \mathbf{0}$$
2. 若换成 $\sigma = \operatorname{ReLU}$（框架约定 $\operatorname{ReLU}'(0) = 0$）：则 $\boldsymbol{\delta}_{\mathbf{z}_1} = [-1, 2]^T \odot [0, 0]^T = \mathbf{0}$，此时连 $\frac{\partial L}{\partial \mathbf{x}}$ 也一起归零。

两种激活下，接收全零输入的层权重梯度都为 $\mathbf{0}$；穿透梯度只在 ReLU 下被切断，与概念入门 §3 一致。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 零初始化的三种情形：为什么“隐藏层权重全零”不行，而“偏置/LoRA 局部零初始化”可行？

“把参数初始化为 $0$”不是一刀切的禁忌，要区分**哪些地方不能为 $0$**、**哪些地方专门设为 $0$**（初始化的一般讨论见 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3）：

| 初始化做法 | 数学表现与梯度变化 | 工程结论 |
| --- | --- | --- |
| **隐藏层权重全零** $\mathbf{W} = \mathbf{0}$ | 同层神经元的前向输出全部相同；若 $\mathbf{b} = \mathbf{0}$ 且 $\sigma(0) = 0$，还会让下一层的权重梯度与传回上游的梯度都变成 $\mathbf{0}$ | **不要这样做**，用 Xavier / He 等随机初始化 |
| **偏置全零** $\mathbf{b} = \mathbf{0}$ | 随机的 $\mathbf{W}$ 已经打破对称性；$\partial L/\partial \mathbf{b} = \boldsymbol{\delta}_{\mathbf{z}}$ 不乘输入，照常更新 | **可行**，是常见默认做法 |
| **增量旁路的局部零初始化**（LoRA 的 $\mathbf{B} = \mathbf{0}$、Zero-Gamma） | 第 $0$ 步增量为 $\mathbf{0}$，保留预训练模型的输出；上游输入非零，梯度第 $1$ 步就非零 | **刻意使用**；但两个因子同时为 $\mathbf{0}$ 会互相锁死 |

表中第 1、3 行的原因：

* **隐藏层权重全零**：同层神经元收到同一个输入、用同一组权重，前向输出相同。第 $i$ 个神经元的权重梯度是 $\delta_i\mathbf{x}^T$，$\delta_i$ 取决于它的出边权重。**整个网络用同一个常数初始化时（出边权重也相同），各行梯度完全相同，神经元永远同步更新，整层退化成“$1$ 个神经元”**；出边权重随机时各行梯度不同，对称性可以打破，但所有神经元从同一点出发（只有一个输出时第一步的各行梯度彼此成比例），仍不如随机初始化（代码实验 B）。若再有 $\mathbf{b} = \mathbf{0}$ 且 $\sigma(0) = 0$，这一层输出 $\mathbf{a} = \mathbf{0}$，下一层权重梯度 $\boldsymbol{\delta}\mathbf{a}^T = \mathbf{0}$，$\mathbf{W}^T\boldsymbol{\delta} = \mathbf{0}$ 还阻断了向更浅层的回传（概念入门 §3）。
* **增量旁路零初始化**：LoRA 把权重增量写成 $\mathbf{B}(\mathbf{A}\mathbf{x})$（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1），$\mathbf{A}$ 随机、$\mathbf{B} = \mathbf{0}$；Zero-Gamma 把残差分支末层的缩放系数初始设为 $0$。第 $0$ 步增量为 $\mathbf{0}$，模型保持预训练时的行为（恒等基线，见 [Problem 36](./36-identity-matrix-no-transformation.md)）。因为 $\mathbf{B}$ 的输入 $\mathbf{A}\mathbf{x} \ne \mathbf{0}$，$\partial L/\partial \mathbf{B} = \boldsymbol{\delta}(\mathbf{A}\mathbf{x})^T \ne \mathbf{0}$，第 $1$ 步后 $\mathbf{B} \ne \mathbf{0}$，$\mathbf{A}$ 的梯度 $\mathbf{B}^T\boldsymbol{\delta}\mathbf{x}^T$ 随之非零。$\mathbf{A}$、$\mathbf{B}$ **同时**为 $\mathbf{0}$ 时两者梯度恒为 $\mathbf{0}$，永远无法更新。

前馈网络（MLP / CNN / Transformer）初始化的是**权重**，不是激活值。只有 RNN 的初始隐状态 $\mathbf{h}_0 = \mathbf{0}$ 算是初始化激活，而只要 $\mathbf{x}_1 \ne \mathbf{0}$ 或 $\mathbf{b} \ne \mathbf{0}$，$\mathbf{h}_1 = \sigma(\mathbf{W}_{xh}\mathbf{x}_1 + \mathbf{W}_{hh}\mathbf{0} + \mathbf{b})$ 马上就不为零。

### 2. 训练与推理中“出现零输入”的常见工程场景

即使权重不为 $0$，训练与推理中也常遇到全零或局部置零的输入：

1. **死亡 ReLU (Dying ReLU)**：过大的学习率或很负的偏置可能让某神经元对所有样本都有 $z_i < 0$，它就永远输出 $a_i = 0$：自身 $\operatorname{ReLU}'(z_i) = 0$ 无法更新，下一层与它相连的那一列权重也因输入为 $0$ 得不到梯度。常见解法是 **Leaky ReLU / GELU / SiLU**（[Problem 21](../chapter-02-dot-product/21-dot-product-with-negative-weights.md) AI 拓展 §2）或 He 初始化配合学习率预热。
2. **填充位 (Padding Token) 与掩码**：批处理时短序列末尾常补全零向量。无偏置线性层对这些位置输出 $\mathbf{0}$，但有偏置的层或 LayerNorm（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)；分母靠 $\epsilon$ 避免 $0/0$ 后输出偏置 $\boldsymbol{\beta}$）仍会造出非零输出，所以 Transformer 要在注意力分数上显式加 Padding Mask（设为 $-\infty$，见 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)），防止填充位影响有效 token。
3. **用 `0` 填补缺失值**：对未中心化的正数特征（如收入），缺失填 `0` 会让该特征列的权重梯度 $\delta_z \cdot 0$ 在缺失样本上消失，还把“缺失”和“真的等于 $0$”混为一谈；通常配合缺失指示位或先做均值/中位数填补。
4. **深层信号衰减**：输入各分量互不相关、零均值、单位方差时 $\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \lVert\mathbf{w}\rVert_2^2$（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）。每层权重初始化太小（如标准差 $0.01$）时，信号逐层缩小，几十层后 $\mathbf{a} \approx \mathbf{0}$，后续层的权重梯度 $\boldsymbol{\delta}\mathbf{a}^T$ 也趋于 $\mathbf{0}$。
5. **主动局部置零（Dropout 与门控）**：按列视角 $\mathbf{W}\mathbf{x} = \sum_j x_j \mathbf{W}_{:,j}$，Dropout（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）把部分 $x_j$ 置 $0$，就在不改形状的前提下屏蔽了 $\mathbf{W}$ 对应列的前向贡献与本次梯度。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch

# 1. 基础验证：任意 W 乘以零向量都是零
W = np.array([[2, 3], [4, 1]], dtype=float)
zero = np.zeros(2)
assert np.array_equal(W @ zero, np.zeros(2))

# 2. 反向传播实验 A：输入 x=0，对比 tanh 与 ReLU 的穿透梯度
for name, act in [("tanh", torch.tanh), ("ReLU", torch.relu)]:
    x = torch.zeros(2, requires_grad=True)
    W1 = torch.tensor([[2.0, 3.0], [4.0, 1.0]], requires_grad=True)
    W2 = torch.tensor([[1.0, -2.0]], requires_grad=True)
    a1 = act(W1 @ x)
    loss = 0.5 * (W2 @ a1 - 1.0) ** 2
    loss.backward()
    print(f"{name:4s} | dL/dW2={W2.grad.tolist()} | dL/dW1={W1.grad.tolist()} | dL/dx={x.grad.tolist()}")
# tanh | dL/dW2=[[-0.0, -0.0]] | dL/dW1=[[-0.0, -0.0], [0.0, 0.0]] | dL/dx=[6.0, -1.0]
# ReLU | dL/dW2=[[-0.0, -0.0]] | dL/dW1=[[0.0, 0.0], [0.0, 0.0]] | dL/dx=[0.0, 0.0]

# 3. 实验 B：隐藏层权重全零初始化 (W1=0)，以 Sigmoid 为例
#    两行梯度是否相同，取决于出边权重 W2 是否相同
x_s = torch.tensor([1.0, 2.0])
for w2 in ([1.0, 1.0], [1.0, -2.0]):
    W1_zero = torch.zeros((2, 2), requires_grad=True)
    W2_s = torch.tensor([w2])
    loss_s = 0.5 * (W2_s @ torch.sigmoid(W1_zero @ x_s) - 2.0) ** 2
    loss_s.backward()
    print(f"W2={w2}: dL/dW1 =", W1_zero.grad.tolist())
# W2=[1.0, 1.0]:  [[-0.25, -0.5], [-0.25, -0.5]]   出边权重相同 -> 两行梯度相同；
#                 若 W2 也用同一常数初始化（也同步更新），两个神经元永远学成一样
# W2=[1.0, -2.0]: [[-0.625, -1.25], [1.25, 2.5]]   出边权重不同 -> 两行梯度不同

# 4. 实验 C：LoRA 只把 B 初始化为 0（A 非零）—— 第 1 步即有非零梯度打破零态
x_l = torch.tensor([1.0, 2.0])
A = torch.tensor([[0.5, -0.3]], requires_grad=True)
B = torch.zeros((2, 1), requires_grad=True)
y_l = (torch.eye(2) + B @ A) @ x_l
loss_l = 0.5 * ((y_l - torch.tensor([2.0, 1.0])) ** 2).sum()
loss_l.backward()
print("LoRA B.grad:", B.grad.tolist(), "A.grad:", A.grad.tolist())
# LoRA B.grad: [[0.10000002...], [-0.10000002...]] A.grad: [[0.0, 0.0]]   (float32 下的 +-0.1)
# B 的梯度非零；B 更新为非零后，下一步 A.grad 也会非零
```

### 4. 常见误区 (Common Pitfalls)

* **以为全零输入经过任意神经元都输出 $0$**：偏置或 $\sigma(0) \ne 0$ 的激活仍给出非零输出（概念入门 §2）。
* **混淆“激活值为零”与“权重零初始化”，或以为所有参数都不能初始化为 $0$**：不能全零的是隐藏层权重；零偏置、$\mathbf{h}_0 = \mathbf{0}$ 与 LoRA 的 $\mathbf{B} = \mathbf{0}$ 都是常规做法（AI 拓展 §1）。
* **以为输出全零的层一定阻断梯度**：被清零的是接收全零输入那一层的权重梯度；穿透梯度只在 $\sigma'(0) = 0$ 或 $\mathbf{W} = \mathbf{0}$ 时被切断（概念入门 §3）。
* **以为 $\mathbf{W}\mathbf{x} = \mathbf{0}$ 只有 $\mathbf{x} = \mathbf{0}$ 一个解**：不可逆方阵或降维矩阵的零空间里还有非零解（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) Step 6）。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{W} = \begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix}$ 乘以零向量得 $\mathbf{W}\mathbf{0} = [(2)(0) + (3)(0),\ (4)(0) + (1)(0)]^T = [0, 0]^T$；对任意 $\mathbf{W}$，每一项都乘上 $0$，输出恒为零向量，输出中不留下 $\mathbf{W}$ 的任何信息。**
>
> 在神经网络中，零输入让接收它的那一层权重梯度 $\boldsymbol{\delta}\mathbf{x}^T$ 归零，这是死亡 ReLU 与深层信号衰减阻碍学习的原因之一；但偏置与 $\sigma(0) \ne 0$ 的激活仍可产生非零输出，$\mathbf{W} \ne \mathbf{0}$ 时梯度也能穿过本层（Step 6）。隐藏层权重不能全设为 $\mathbf{0}$，而零偏置和 LoRA 的 $\mathbf{B} = \mathbf{0}$（配合随机的 $\mathbf{A}$）都能正常训练。
