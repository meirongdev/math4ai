# 矩阵乘以零向量：信息湮灭与零初始化陷阱 (Matrix Times a Zero Vector)

上一篇的单位矩阵 $\mathbf{I}$ 是矩阵乘法里的“$1$”，把输入原封不动地保留下来（[Problem 36](./36-identity-matrix-no-transformation.md)）。本篇看另一个极端——矩阵乘以线性代数里的“$0$”，即**零向量 (Zero Vector)** $\mathbf{0}$。

无论权重矩阵 $\mathbf{W}$ 里存着多精细的特征检测器，只要送入它的输入是全零向量 $\mathbf{0}$，输出就必然塌陷成 $\mathbf{0}$，权重矩阵的一切信息在输出端被**彻底抹除**。这个小学算术般显而易见的等式 $\mathbf{W}\mathbf{0} = \mathbf{0}$，恰恰是理解深度网络**对称性破缺失败**、**死亡 ReLU** 阻断学习，以及为什么偏置 $\mathbf{b} = \mathbf{0}$ 与低秩微调方法 **LoRA** 的局部零初始化反而能正常工作的共同钥匙。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么任何矩阵乘以零向量都必定是零？

对任意矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 与 $n$ 维零向量 $\mathbf{0}_n = [0, \dots, 0]^T$，矩阵乘向量有两条互补的理解（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1）：

1. **行视角（每一项点积都乘上了 $0$）**：第 $i$ 个输出分量是 $\mathbf{W}$ 的第 $i$ 行与 $\mathbf{0}_n$ 的点积：
   $$(\mathbf{W}\mathbf{0}_n)_i = \sum_{j=1}^n W_{ij} \cdot 0 = 0 + 0 + \cdots + 0 = 0$$
2. **列视角（所有列向量都取系数 $0$）**：把 $\mathbf{x} = \mathbf{0}_n$ 看成 $\mathbf{W}$ 各列的线性组合系数：
   $$\mathbf{W}\mathbf{0}_n = 0\cdot\mathbf{W}_{:,1} + 0\cdot\mathbf{W}_{:,2} + \cdots + 0\cdot\mathbf{W}_{:,n} = \mathbf{0}_m$$

这说明两个关键事实：

* **所有线性变换都固定原点**：无论 $\mathbf{W}$ 怎么旋转、缩放或压缩空间，原点 $\mathbf{0}$ 永远映射到原点 $\mathbf{0}$（即 $\mathbf{0}$ 必然属于任何矩阵的零空间 $\ker(\mathbf{W})$）。只有加上**偏置 (Bias)** 变成**仿射变换 (Affine Transformation)** $\mathbf{W}\mathbf{x} + \mathbf{b}$，输入 $\mathbf{0}$ 才脱离原点落到 $\mathbf{b}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 概念入门 §2）。
* **信息湮灭（不可逆的信息丢失）**：对于 $\mathbf{W}_1 = \begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix}$、$\mathbf{W}_2 = \begin{bmatrix} -9 & 100 \\ 0.5 & 7 \end{bmatrix}$ 甚至零矩阵，乘以 $\mathbf{0}$ 统统得到同一个 $[0, 0]^T$。只看输出，根本无法反推出 $\mathbf{W}$ 里原来是什么数。

### 2. 真实网络层收到全零输入时，一定会输出全零吗？

**不一定**！这取决于该层有没有偏置以及激活函数在 $0$ 处的值。完整的一层全连接运算是 $\mathbf{a} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）：

$$\mathbf{x} = \mathbf{0} \;\Longrightarrow\; \mathbf{z} = \mathbf{W}\mathbf{0} + \mathbf{b} = \mathbf{b} \;\Longrightarrow\; \mathbf{a} = \sigma(\mathbf{b})$$

* **当无偏置（或 $\mathbf{b} = \mathbf{0}$）时**：预激活 $\mathbf{z} = \mathbf{0}$。此时若激活函数满足 $\sigma(0) = 0$（如 $\operatorname{ReLU}$、$\operatorname{LeakyReLU}$、$\tanh$、$\operatorname{GELU}$、$\operatorname{SiLU}$），输出才是全零 $\mathbf{a} = \mathbf{0}$；
* **但若 $\sigma(0) \ne 0$**：例如 **Sigmoid** 满足 $\sigma(0) = 0.5$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6），输出向量是 $[0.5, 0.5]^T$ 而不是 $[0, 0]^T$；**Softmax** 面对全零 logits 会输出均匀概率分布 $[1/K, \dots, 1/K]^T$；
* **当偏置 $\mathbf{b} \ne \mathbf{0}$ 时**：即便 $\mathbf{W}\mathbf{0} = \mathbf{0}$，输出 $\sigma(\mathbf{b})$ 也完全由偏置主导，不会因为输入为 $0$ 而全零。

### 3. 反向传播的真相：零输入卡住“本层权重梯度”，但未必阻断“穿透梯度”

很多人容易把“全零输入 / 全零输出”与“梯度彻底清零”混为一谈。把反向传播的两条公式并排写出来（[Problem 35](./35-transpose-a-weight-matrix.md) 概念入门 §2，[反向传播入门](../ai-primers/backpropagation.md) §3），因果关系一清二楚：

$$\underbrace{\frac{\partial L}{\partial \mathbf{W}} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T}_{\text{本层权重梯度（外积）}}, \qquad \underbrace{\frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} = \mathbf{W}^T\!\left(\frac{\partial L}{\partial \mathbf{a}} \odot \sigma'(\mathbf{z})\right)}_{\text{向更浅层穿透传回的梯度}}$$

1. **当一层的输入是 $\mathbf{x} = \mathbf{0}$ 时**：
   * **本层权重 $\mathbf{W}$ 的梯度必定为 $\mathbf{0}$**：因为外积 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{0}^T = \mathbf{0}$——无论上游误差 $\boldsymbol{\delta}_{\mathbf{z}}$ 多大，只要这一层吃进来的激活值是全零，这一层的权重 $\mathbf{W}$ 就**完全无法更新**（偏置梯度 $\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta}_{\mathbf{z}}$ 仍可非零）。
   * **梯度能否穿过这一层继续往回传，要看 $\mathbf{W}$ 和 $\sigma'(0)$**：如果这一层 $\mathbf{W} \ne \mathbf{0}$ 且 $\sigma$ 是纯线性或 $\tanh$（$\tanh'(0) = 1$），哪怕本层输入 $\mathbf{x} = \mathbf{0}$、输出 $\mathbf{a} = \mathbf{0}$，只要下游传回非零 $\boldsymbol{\delta}_{\mathbf{z}}$，穿透梯度 $\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$ 仍然**可以穿过本层**（见 Step 6 数值验算）！
2. **什么情况下穿透梯度才会真正被彻底阻断？**
   * **激活导数为 $0$**：例如使用 ReLU 时（框架约定 $\operatorname{ReLU}'(0) = 0$，或进入 $z_i < 0$ 的死亡区），$\boldsymbol{\delta}_{\mathbf{z}} = \frac{\partial L}{\partial \mathbf{a}} \odot \mathbf{0} = \mathbf{0}$，直接切断往浅层传的梯度；
   * **权重矩阵本身全为 $0$（$\mathbf{W} = \mathbf{0}$）**：此时无论下游误差是多少，$\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} = \mathbf{0}^T\boldsymbol{\delta}_{\mathbf{z}} = \mathbf{0}$，上游所有层都收不到任何梯度！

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

无论 $\mathbf{W}$ 里填什么数（哪怕把 $2, 3, 4, 1$ 换成任意实数 $W_{ij} \in \mathbb{R}$，或推广到任意 $m \times n$ 矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$），输出**永远**是全零向量 $\mathbf{0}_m$。输入为 $\mathbf{0}$ 时，输出端对 $\mathbf{W}$ 没有任何区分能力。

**Step 5: 从行视角与列视角解释原因**

* **行视角**：每个输出分量 $z_i = \sum_{j=1}^n W_{ij} \cdot 0$ 中，**每一项乘积都带着一个因子 $0$**，不管权重 $W_{ij}$ 多大，相乘后全部归零。
* **列视角**：$\mathbf{W}\mathbf{0} = 0\cdot\begin{bmatrix} 2 \\ 4 \end{bmatrix} + 0\cdot\begin{bmatrix} 3 \\ 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$，以 $0$ 为系数把 $\mathbf{W}$ 的所有列向量全部缩成了零长度。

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

这个对比说明：**全零激活首先杀死了“接收全零作为输入的那一层”的权重学习能力（$\boldsymbol{\delta}\mathbf{a}^T = \mathbf{0}$）；只有当激活导数为 $0$（如 ReLU）或权重本身为 $\mathbf{0}$ 时，穿透梯度才会被彻底锁死。**

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 零初始化的三种情形：为什么“隐藏层权重全零”致命，而“偏置/LoRA 局部零初始化”可行？

在神经网络训练中，“把参数初始化为 $0$”并不总是一刀切的禁忌——准确区分**哪些地方不能为 $0$**、**哪些地方专门设为 $0$**，才能真正看懂初始化理论（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3）：

| 初始化做法 | 数学表现与梯度变化 | 工程结论 |
| --- | --- | --- |
| **隐藏层权重全零** $\mathbf{W} = \mathbf{0}$ | ① **对称性破缺失败**：同层所有神经元前向输出完全相等，反向梯度也逐行完全相同，整层 $d$ 个神经元永远同步退化成“$1$ 个神经元”；<br>② 若 $\mathbf{b}=\mathbf{0}$ 且后接线性/$\tanh$/$\operatorname{ReLU}$，下一层收到全零输入 $\mathbf{a}=\mathbf{0}$ 使 $\frac{\partial L}{\partial \mathbf{W}_{\text{next}}}=\mathbf{0}$，同时 $\mathbf{W}^T\boldsymbol{\delta}=\mathbf{0}$ 阻断回传 | **绝对禁止**（必须随机初始化如 Xavier / He） |
| **偏置全零** $\mathbf{b} = \mathbf{0}$ | 随机初始化的 $\mathbf{W}$ 已经打破对称性；$\frac{\partial L}{\partial \mathbf{b}} = \boldsymbol{\delta}_{\mathbf{z}}$ 不乘输入 $\mathbf{x}$，照常更新 | **完全可行**（PyTorch 等框架的常见默认习惯） |
| **增量旁路/残差末端零初始化**<br>（如 LoRA $\mathbf{B} = \mathbf{0}$、Zero-Gamma） | 在低秩微调（LoRA，[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3）$\Delta\mathbf{W}\mathbf{x} = \mathbf{B}(\mathbf{A}\mathbf{x})$ 中保持 $\mathbf{A}$ 随机非零、只令 $\mathbf{B}=\mathbf{0}$（或如 Zero-Gamma 把残差分支末层缩放系数初始设为 $0$）：第 $0$ 步输出增量为 $\mathbf{0}$（保留预训练模型恒等基线，见 [Problem 36](./36-identity-matrix-no-transformation.md)）；因上游输入 $\mathbf{A}\mathbf{x} \ne \mathbf{0}$，$\frac{\partial L}{\partial \mathbf{B}} = \boldsymbol{\delta}(\mathbf{A}\mathbf{x})^T \ne \mathbf{0}$，第 $1$ 步就打破零状态并唤醒 $\mathbf{A}$ | **现代大模型刻意使用**（但若把 $\mathbf{A}$ 和 $\mathbf{B}$ **同时**初始化为 $0$，则双方梯度皆为 $\mathbf{0}$ 彻底死锁） |

另外要注意术语区分：前馈神经网络（MLP / CNN / Transformer）通常说的是**权重初始化**，而不是“激活值初始化”（只有循环神经网络 RNN 的初始隐状态 $\mathbf{h}_0 = \mathbf{0}$ 会初始化激活，而且只要输入 $\mathbf{x}_1 \ne \mathbf{0}$ 或 $\mathbf{b} \ne \mathbf{0}$，$\mathbf{h}_1 = \sigma(\mathbf{W}_{xh}\mathbf{x}_1 + \mathbf{W}_{hh}\mathbf{0} + \mathbf{b})$ 马上就不为零）。

### 2. 训练与推理中“出现零输入”的常见工程场景

即使权重没有初始化为 $0$，真实网络在训练和推理过程中依然经常遇到 $\mathbf{W}\mathbf{0} = \mathbf{0}$ 或局部置零的情形：

1. **死亡 ReLU (Dying ReLU)**：若过大的学习率或负向大偏置把某神经元的预激活压到对所有样本都满足 $z_i < 0$，它就永远输出 $a_i = 0$。不仅该神经元自身 $\operatorname{ReLU}'(z_i) = 0$ 无法再更新，下游连接该神经元的那一列权重也因为乘以输入 $0$ 而得不到梯度。常见解法是使用 **Leaky ReLU / GELU / SiLU**（[Problem 21](../chapter-02-dot-product/21-dot-product-with-negative-weights.md) AI 拓展 §2）或配合 He 初始化与学习率预热。
2. **序列填充位 (Padding Token) 与掩码**：NLP 和多模态批处理中，短句子末尾常补全零向量（用于把不等长序列对齐的填充占位词元）。无偏置线性层处理这些位置会得到 $\mathbf{W}\mathbf{0} = \mathbf{0}$；但**有偏置层或带 LayerNorm（层归一化，[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）的层**仍会从 $\mathbf{0}$ 造出非零输出（如 $\sigma(\mathbf{b})$，LayerNorm 也会在分母靠 $\epsilon$ 避免 $0/0$ 后直接输出偏置 $\boldsymbol{\beta}$），因此 Transformer 必须在注意力分数矩阵上显式加上 Padding Mask（设为 $-\infty$，见 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)），防止无效零位污染有效 token。
3. **特征工程里用 `0` 填补缺失值**：对于未经中心化的原始正数特征（如收入、点击次数），把缺失值直接填成 `0` 会让对应特征列的权重梯度 $\delta_z \cdot 0$ 在缺失样本上消失，还会把“缺失”和“数值真的等于 $0$”混为一谈；通常应配合缺失指示位（missingness mask）或先做均值/中位数填补。
4. **深层网络信号衰减（近似进入 $\mathbf{W}\mathbf{0}$ 陷阱）**：如 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) 所推导的 $\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \lVert\mathbf{w}\rVert_2^2$，如果每层权重初始化太小（例如标准差只有 $0.01$），信号每过一层就缩小一截，几十层后激活向量指数衰减到机器精度级别（$\mathbf{a} \approx \mathbf{0}$），后续层的权重梯度 $\boldsymbol{\delta}\mathbf{a}^T$ 同样陷入 $\mathbf{0}$ 陷阱。
5. **主动局部置零（Dropout 与门控）**：按列视角 $\mathbf{W}\mathbf{x} = \sum_j x_j \mathbf{W}_{:,j}$，训练时用随机失活掩码 Dropout（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）把部分分量 $x_j$ 置为 $0$，就能在不改矩阵形状的前提下精准屏蔽 $\mathbf{W}$ 对应列的前向贡献与本次梯度更新，而不影响其余通道。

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

# 3. 实验 B：隐藏层权重全零初始化 (W1=0) 的对称性破缺失败（以 Sigmoid 为例）
x_s = torch.tensor([1.0, 2.0])
W1_zero = torch.zeros((2, 2), requires_grad=True)
W2_s = torch.tensor([[1.0, 1.0]], requires_grad=True)
loss_s = 0.5 * (W2_s @ torch.sigmoid(W1_zero @ x_s) - 2.0) ** 2
loss_s.backward()
print("W1=0 Sigmoid 梯度两行完全相等:", W1_zero.grad.tolist())
# [[-0.25, -0.5], [-0.25, -0.5]] -> 两个神经元永远学成完全一样的权重

# 4. 实验 C：LoRA 只把 B 初始化为 0（A 非零）—— 第 1 步即有非零梯度打破零态
x_l = torch.tensor([1.0, 2.0])
A = torch.tensor([[0.5, -0.3]], requires_grad=True)
B = torch.zeros((2, 1), requires_grad=True)
y_l = (torch.eye(2) + B @ A) @ x_l
loss_l = 0.5 * ((y_l - torch.tensor([2.0, 1.0])) ** 2).sum()
loss_l.backward()
print("LoRA B.grad:", B.grad.tolist(), "A.grad:", A.grad.tolist())
# B.grad=[[0.1], [-0.1]]（非零，更新后下步 A.grad 也激活）
```

### 4. 常见误区 (Common Pitfalls)

* **以为“全零输入经过任意神经元都会输出 $0$”**：$\mathbf{W}\mathbf{0} = \mathbf{0}$ 只清除了权重项；若存在偏置 $\mathbf{b} \ne \mathbf{0}$，或激活函数在 $0$ 处非零（如 Sigmoid 输出 $0.5$、Softmax 输出均匀分布），输出依然不为 $0$。
* **混淆“激活值为零”与“权重零初始化”**：前馈层不初始化激活值，灾难源于**隐藏层权重 $\mathbf{W} = \mathbf{0}$**（破坏对称性破缺、且 $\mathbf{W}^T\boldsymbol{\delta} = \mathbf{0}$ 切断上游梯度）；而偏置 $\mathbf{b} = \mathbf{0}$ 与 RNN 初始隐状态 $\mathbf{h}_0 = \mathbf{0}$ 都是常规安全做法。
* **以为“输出全零的层绝对无法让梯度穿透”**：当输入 $\mathbf{x} = \mathbf{0}$ 导致线性/$\tanh$ 层输出 $\mathbf{a} = \mathbf{0}$ 时，真正被清零的是**下一层接收 $\mathbf{a} = \mathbf{0}$ 的权重梯度** $\boldsymbol{\delta}\mathbf{a}^T$，而只要 $\mathbf{W} \ne \mathbf{0}$ 且 $\sigma'(0) \ne 0$，穿透梯度 $\mathbf{W}^T\boldsymbol{\delta}$ 仍能回传给 $\mathbf{x}$；唯有 $\operatorname{ReLU}'(0)=0$ 或 $\mathbf{W}=\mathbf{0}$ 才会把穿透梯度也切断。
* **以为“所有参数都不能初始化为 $0$”**：LoRA 的低秩分支 $\mathbf{B} = \mathbf{0}$ 与残差末端的零缩放（Zero-Gamma）刻意把局部参数初始化为 $0$，因为其上游输入非零，第一步就能获得非零梯度破除对称。
* **以为 $\mathbf{W}\mathbf{x} = \mathbf{0}$ 只有 $\mathbf{x} = \mathbf{0}$ 一个解**：对不可逆方阵或降维矩形矩阵，任何落在零空间 $\ker(\mathbf{W})$ 里的非零输入 $\mathbf{n} \ne \mathbf{0}$ 同样满足 $\mathbf{W}\mathbf{n} = \mathbf{0}$（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) Step 6）。

### 5. 术语加油站 (Terminology Glossary)

* **零向量与零矩阵 (Zero Vector & Zero Matrix)**：所有分量或元素全为 $0$ 的向量 $\mathbf{0}$ 与矩阵 $\mathbf{0}_{m \times n}$，在加法中起“$0$”的作用，在乘法中把任意相容对象压成零。
* **信息湮灭 (Information Collapse)**：$\mathbf{W}\mathbf{0} = \mathbf{0}$ 把截然不同的权重矩阵映射到同一个零向量，使输出完全无法区分参数差异。
* **对称性破缺 (Symmetry Breaking)**：通过随机初始化让同层不同神经元一开始拥有互异的权重与梯度；若全零初始化权重，神经元会同步更新而永远无法分化。
* **死亡 ReLU (Dying ReLU)**：神经元对所有样本的预激活均落入 $z \le 0$ 区域，导致激活输出与局部斜率恒为 $0$、参数彻底停止更新的现象。

---

> **核心要点 (Key Takeaway)**:  
> **对 $\mathbf{W} = \begin{bmatrix} 2 & 3 \\ 4 & 1 \end{bmatrix}$ 与零向量 $\mathbf{0} = [0, 0]^T$，结果为 $\mathbf{W}\mathbf{0} = [0, 0]^T = \mathbf{0}$；推广到任意矩阵 $\mathbf{W}$，因为每一项点积都乘上 $0$（列视角中每列权重系数均为 $0$），输出恒为零向量并彻底抹除 $\mathbf{W}$ 的所有参数信息。**
>
> 在神经网络中，全零激活首先使“接收该零输入”的层权重梯度归零（$\boldsymbol{\delta}\mathbf{x}^T = \mathbf{0}$），是死亡 ReLU 与深层信号衰减阻断学习的原因之一（但偏置 $\mathbf{b}$ 与 Sigmoid 等 $\sigma(0)\ne 0$ 激活仍可输出非零，且 $\mathbf{W}\ne\mathbf{0}$ 的线性/$\tanh$ 层仍允许穿透梯度 $\mathbf{W}^T\boldsymbol{\delta}$ 回传）。真正使网络失去表征分化能力的是**隐藏层权重全零初始化**（对称性破缺失败与 $\mathbf{W}^T\boldsymbol{\delta}=\mathbf{0}$），而偏置 $\mathbf{b}=\mathbf{0}$、RNN $\mathbf{h}_0=\mathbf{0}$ 以及 LoRA $\mathbf{B}=\mathbf{0}$（配合非零 $\mathbf{A}\mathbf{x}$）则都能安全更新。
