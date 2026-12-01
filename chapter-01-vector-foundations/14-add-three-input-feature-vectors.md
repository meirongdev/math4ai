# 多个特征向量相加：特征融合与残差连接 (Adding Multiple Feature Vectors: Feature Fusion and Residual Connections)

在 [Problem 2](./02-vector-addition-combining-signals.md) 中，我们把两个传感器通道的向量逐元素相加。真实网络中常有多个分支（模块）各自输出一个特征向量，再**合并成一个向量**交给下游，即**特征融合 (Feature Fusion)**。本题把加法推广到多个向量，并说明它为什么出现在**残差连接 (Residual Connection)**、Transformer 的 residual stream 以及 BERT 的输入表示里。

从 [Problem 12](./12-linear-combination-neuron-input.md) 的视角看，向量相加就是**权重全为 $1$ 的线性组合**：$\mathbf{m} = 1\cdot\mathbf{f}_1 + 1\cdot\mathbf{f}_2 + 1\cdot\mathbf{f}_3$。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 从两个向量到多个向量：交换律与结合律
* **生活例子**：三位评委各自给出三项指标的分数，汇总时无论先加哪两位评委，总分都不变。
* **数学表述**：向量加法满足
  * **交换律 (Commutativity)**：$\mathbf{a} + \mathbf{b} = \mathbf{b} + \mathbf{a}$；
  * **结合律 (Associativity)**：$(\mathbf{a} + \mathbf{b}) + \mathbf{c} = \mathbf{a} + (\mathbf{b} + \mathbf{c})$。

  因此 $\mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3$ 不需要括号，可以写成 $\sum_{i=1}^{3}\mathbf{f}_i$：每个分量独立地相加。
* **浮点细节**：浮点数加法有舍入误差，不同的求和顺序（如大规模并行求和）可能在末位略有差异。

### 2. 相加的前提：维度对齐，且“同一位置含义相同”
* **维度必须一致**：只有同维度向量才能逐元素相加（见 [Problem 2](./02-vector-addition-combining-signals.md)）。
* **语义也要对齐**：各模块输出的第 $j$ 个分量必须代表同一个特征维度，即相加发生在**同一个特征空间**里（[Problem 8](./08-feature-space-data-points-as-vectors.md)）。
* 维度不同时，要么先用线性层映射到同一维度，要么改用**拼接 (Concatenation)**（AI 拓展 §3）。

---

## 数学符号说明 (Notation)

- **特征向量 (Feature Vector)**: $\mathbf{f}_i \in \mathbb{R}^d$，第 $i$ 个模块输出的向量；本题 $d = 3$
- **分量 (Component)**: $f_{i,j}$，$\mathbf{f}_i$ 的第 $j$ 个分量
- **合并向量 (Merged Vector)**: $\mathbf{m} = \mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3 = \sum_{i=1}^{3}\mathbf{f}_i$，即 $m_j = f_{1,j} + f_{2,j} + f_{3,j}$
- **L2 范数 (L2 Norm)**: $\|\mathbf{v}\|$，向量的欧几里得长度（见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）
- **残差函数 (Residual Function)**: $F(\mathbf{x})$，某一层（或子网络）对输入 $\mathbf{x}$ 的变换；**残差连接**的输出为 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$
- **雅可比矩阵 (Jacobian)**: $\mathbf{J}_F = \partial F/\partial \mathbf{x}$，记录 $F$ 的每个输出分量对每个输入分量的变化率（导数、梯度与链式法则见 [AI 背景知识：反向传播入门](../ai-primers/backpropagation.md)；本题只需把它理解为“输入的微小变化如何线性地传到输出”）
- **写入方向与系数 (Write Direction & Coefficient)**: $\hat{\mathbf{q}}_j$ 为单位方向向量，$c_j$ 为沿该方向写入的强度；读出 $\mathbf{m}\cdot\hat{\mathbf{q}}_j$（见 AI 拓展 §5）

---

## 实践练习 (Problem 14)

### 相加三个输入特征向量 (Add Three Input Feature Vectors)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过加法合并多个特征向量 (Combining multiple feature vectors through addition)

#### 问题描述 (Problem Statement)

三个模块分别输出特征向量：$\mathbf{f}_1 = [1, 4, -2]$，$\mathbf{f}_2 = [3, -1, 5]$，$\mathbf{f}_3 = [-2, 2, 1]$。

请计算合并向量 $\mathbf{m} = \mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3$。

#### 给定数值 (Given Values)

$$\mathbf{f}_1 = \begin{bmatrix} 1 \\ 4 \\ -2 \end{bmatrix}, \quad \mathbf{f}_2 = \begin{bmatrix} 3 \\ -1 \\ 5 \end{bmatrix}, \quad \mathbf{f}_3 = \begin{bmatrix} -2 \\ 2 \\ 1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “合并向量” | 用**逐元素相加**把三路特征融合成一路 | $m_j = f_{1,j} + f_{2,j} + f_{3,j}$，注意负号 |
| 核心要点中的“残差连接” | 残差连接 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 也是一次向量相加 | 见 AI 拓展 §1：把 $\mathbf{x}$ 本身也看成一路“模块”的输出 |

#### 向量相加示意图 (Addition Diagram)

按列对齐，每一列是同一个特征维度：

```text
            dim 1    dim 2    dim 3
   f1   = [    1  ,     4  ,    -2  ]
   f2   = [    3  ,    -1  ,     5  ]
 + f3   = [   -2  ,     2  ,     1  ]
          --------------------------------
   m    = [    2  ,     5  ,     4  ]
```

三路特征汇聚成一路：

```text
  input --> [ Module 1 ] --> f1 --+
  input --> [ Module 2 ] --> f2 --+--> ( + ) --> m = f1 + f2 + f3
  input --> [ Module 3 ] --> f3 --+
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第一个分量**

$$m_1 = f_{1,1} + f_{2,1} + f_{3,1} = 1 + 3 + (-2) = 2$$

**Step 2: 计算第二个分量**

$$m_2 = f_{1,2} + f_{2,2} + f_{3,2} = 4 + (-1) + 2 = 5$$

**Step 3: 计算第三个分量**

$$m_3 = f_{1,3} + f_{2,3} + f_{3,3} = (-2) + 5 + 1 = 4$$

**Step 4: 写出结果**

$$\mathbf{m} = \begin{bmatrix} 2 \\ 5 \\ 4 \end{bmatrix} \checkmark$$

**Step 5（补充）: 换一种分组与顺序验证（结合律与交换律）**

| 计算方式 | 过程 | 结果 |
| --- | --- | --- |
| $(\mathbf{f}_1 + \mathbf{f}_2) + \mathbf{f}_3$ | $[4, 3, 3] + [-2, 2, 1]$ | $[2, 5, 4]$ |
| $\mathbf{f}_1 + (\mathbf{f}_2 + \mathbf{f}_3)$ | $[1, 4, -2] + [1, 1, 6]$ | $[2, 5, 4]$ |
| $\mathbf{f}_3 + \mathbf{f}_1 + \mathbf{f}_2$ | 换顺序逐位相加 | $[2, 5, 4]$ |

三种算法结果一致，符合交换律与结合律。

**Step 6（补充）: 合并之后的“大小”——范数检查**

先分别计算各向量的 L2 范数（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）：

$$\|\mathbf{f}_1\|^2 = 1 + 16 + 4 = 21,\quad \|\mathbf{f}_2\|^2 = 9 + 1 + 25 = 35,\quad \|\mathbf{f}_3\|^2 = 4 + 4 + 1 = 9,\quad \|\mathbf{m}\|^2 = 4 + 25 + 16 = 45$$

于是 $\|\mathbf{m}\| = \sqrt{45} \approx 6.708$，而三者长度之和为 $\sqrt{21} + \sqrt{35} + 3 \approx 4.583 + 5.916 + 3 = 13.499$。合并后的向量**比各部分长度之和短得多**，因为不同模块的信号在某些分量上相互抵消（AI 拓展 §4）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 残差连接 (Residual Connection)：把输入 $\mathbf{x}$ 也当作一路“模块”

残差连接（又称 skip connection）让一层的输出与它自己的输入相加：

$$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$$

```text
  x --+-------------------------------+   (skip connection: identity)
      |                               v
      +--> [ layer F ] --> F(x) --> ( + ) --> y = x + F(x)
```

这就是本题的结构：取 $\mathbf{f}_1 = \mathbf{x}$（输出等于输入的**恒等映射 (Identity Mapping)**），$\mathbf{f}_2 = F(\mathbf{x})$，做一次逐元素相加。代码里跳连就是 `x + f(x)`，不需要真的乘单位矩阵（写成 $\mathbf{I}\mathbf{x}$ 的矩阵视角见 [Problem 36](../chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md)）。

**形状必须相同，否则改用投影捷径。** 相加**要求 $F(\mathbf{x})$ 与 $\mathbf{x}$ 形状相同**。若某个阶段改变了通道数或空间尺寸（如 ResNet 中通道数从 $64$ 变为 $128$、同时步幅 $2$ 下采样），跳连支路要换成**投影捷径 (Projection Shortcut)** $\mathbf{y} = F(\mathbf{x}) + \mathbf{W}_s\mathbf{x}$，$\mathbf{W}_s$ 是线性投影（ResNet 用步幅为 $2$ 的 $1\times 1$ 卷积；也可以对多出的通道补零）。

**前向：默认就是“什么都不改”。** 残差分支学不到有用的东西时，只要 $F(\mathbf{x}) \approx \mathbf{0}$，整块就退化为 $\mathbf{y} \approx \mathbf{x}$。没有跳连时，一层要输出“和输入一样的东西”，得让参数恰好凑出恒等映射，这并不容易：He et al. (2015) 观察到，不带残差的普通网络加深后连**训练误差**都会上升，称为**退化问题 (Degradation Problem)**。残差连接把恒等映射建在结构里，每块只需学习修正量 $F(\mathbf{x})$。

**反向：梯度多了一条直通路径。** 对 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 求导，得到 $\partial\mathbf{y}/\partial\mathbf{x} = \mathbf{I} + \mathbf{J}_F$，所以损失 $\mathcal{L}$ 对输入的梯度为

$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}\,(\mathbf{I} + \mathbf{J}_F) = \underbrace{\frac{\partial \mathcal{L}}{\partial \mathbf{y}}}_{\text{不经过 } F \text{ 的直通路径}} + \frac{\partial \mathcal{L}}{\partial \mathbf{y}}\,\mathbf{J}_F$$

第一项**不穿过 $F$**，梯度可以沿跳连直接传回浅层。标量玩具模型：$20$ 层，每层的局部导数大小为 $0.1$：

* 无残差：梯度是连乘 $0.1^{20} = 10^{-20}$，几乎消失；
* 有残差：每层因子变为 $(1 + 0.1)$，连乘 $1.1^{20} \approx 6.73$，没有消失。

**恒等路径在哪些架构里是“纯”的。** 上面的推导假设跳连支路上什么都不做，真实架构未必如此：

* 原始 ResNet（v1）在相加之后还过一次 ReLU，$\mathbf{y} = \operatorname{ReLU}(\mathbf{x} + F(\mathbf{x}))$，主干上的负值被截掉；Pre-activation ResNet（v2，He et al., 2016）把 BatchNorm 和 ReLU 移进分支 $F$，跳连才成为纯恒等映射。
* 最初的 Transformer 用 **Post-LN**，$\mathbf{y} = \operatorname{LN}(\mathbf{x} + F(\mathbf{x}))$，主干每层都经过一次 LayerNorm；如今多数大语言模型用 **Pre-LN**，$\mathbf{y} = \mathbf{x} + F(\operatorname{LN}(\mathbf{x}))$，归一化只作用于分支的输入，主干保持纯相加（完整的一层见 AI 拓展 §2）。

> **限定说明**：残差连接**缓解**而非消除深层网络的训练困难。只堆叠 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 而不加控制，残差流的幅度会随深度增长（指数还是线性，见 AI 拓展 §4）。上百层的网络能稳定训练，靠的是**残差连接 + 归一化层（BatchNorm / LayerNorm / RMSNorm）+ 合适的初始化或分支缩放**共同作用：例如 GPT-2 初始化时把残差层的权重乘以 $1/\sqrt{N}$（$N$ 为残差层的个数）；也可以让每个残差分支一开始输出 $0$（如 ResNet 每块最后一个 BatchNorm 的缩放参数 $\gamma$ 初始化为 $0$，或 ReZero 的 $\mathbf{y} = \mathbf{x} + \alpha F(\mathbf{x})$ 取 $\alpha$ 初值为 $0$），使每块在训练开始时就是恒等映射。

### 2. 真实模型中的“多路相加”

* **Transformer 的 residual stream**：每个子层（注意力、前馈网络 MLP）的输出都被**加回**主干向量。以 Pre-LN 串行写法为例，第 $l$ 层是
  $$\mathbf{h} = \mathbf{x}_l + \text{Attn}(\text{LN}(\mathbf{x}_l)),\qquad \mathbf{x}_{l+1} = \mathbf{h} + \text{MLP}(\text{LN}(\mathbf{h}))$$
  把各子层的输出依次记为 $\mathbf{f}_1, \ldots, \mathbf{f}_K$，经过 $K$ 个子层后
  $$\mathbf{x}_{\text{final}} = \mathbf{x}_0 + \mathbf{f}_1 + \mathbf{f}_2 + \cdots + \mathbf{f}_K$$
  最终的表示是初始嵌入与许多模块输出的**总和**，正是本题“三个模块相加”的放大版。GPT-J、PaLM 等模型用**并行块** $\mathbf{x}_{l+1} = \mathbf{x}_l + \text{Attn}(\text{LN}(\mathbf{x}_l)) + \text{MLP}(\text{LN}(\mathbf{x}_l))$：注意力与 MLP 读同一个输入，与主干三路同时相加，形式上更接近本题。
* **BERT 的输入表示**：每个 token 的输入向量是 **token 嵌入 + segment 嵌入 + position 嵌入**，恰好是三个同维度向量的逐元素相加。
* **特征金字塔 (FPN)**：图像模型中，把自顶向下传来的粗分辨率特征图与横向连接的特征图逐元素相加融合。

### 3. 相加 (Add) 与 拼接 (Concatenate)

| | 相加 (Add) | 拼接 (Concatenate) |
| --- | --- | --- |
| 输出维度 | 不变，仍为 $d$ | 变为 $3d$ |
| 前提 | 同维度，且位置语义对齐 | 维度可以不同 |
| 来源信息 | 混合在一起，不再区分 | 分开保留 |
| 典型使用 | 残差连接、FPN | U-Net 的跳跃连接、多路特征拼接后接线性层 |

两者有一个直接的联系。把本题三个向量拼接得到 $[1, 4, -2, 3, -1, 5, -2, 2, 1]$（$9$ 维），再用 $\mathbf{W} = [\mathbf{W}_1\ \mathbf{W}_2\ \mathbf{W}_3]$ 做线性变换：

$$\mathbf{W}\begin{bmatrix}\mathbf{f}_1 \\ \mathbf{f}_2 \\ \mathbf{f}_3\end{bmatrix} = \mathbf{W}_1\mathbf{f}_1 + \mathbf{W}_2\mathbf{f}_2 + \mathbf{W}_3\mathbf{f}_3$$

取 $\mathbf{W}_i = \mathbf{I}$ 时，结果就是 $\mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3 = [2, 5, 4]$。所以**相加是“拼接 + 线性层”在权重固定为单位矩阵时的特例**；权重可学习时融合更灵活。注意力的输出是 Value 向量的**加权和**（权重由 Softmax 给出、总和为 $1$），也是线性组合（[Problem 12](./12-linear-combination-neuron-input.md)）。

### 4. 叠加、抵消与量级

* **分量层面：叠加与抵消**。第 $1$ 维是 $1 + 3 + (-2) = 2$：绝对值之和是 $6$，结果只有 $2$。三个维度的绝对值之和为 $(6, 7, 8)$，结果为 $(2, 5, 4)$：符号相反的信号相互抵消，与 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) 中“负权重抑制”是同一个道理。
* **向量层面：三角不等式 (Triangle Inequality)**。$\|\mathbf{m}\| \le \sum_i\|\mathbf{f}_i\|$，本题为 $6.708 \le 13.499$；等号仅在所有向量方向相同时成立。
* **为什么 $\|\mathbf{m}\|^2 = 45$ 而不是 $21 + 35 + 9 = 65$？** 展开平方：
  $$\|\mathbf{m}\|^2 = \sum_i \|\mathbf{f}_i\|^2 + 2\sum_{i<j}\mathbf{f}_i\cdot\mathbf{f}_j$$
  这里 $\mathbf{f}_1\cdot\mathbf{f}_2 = -11$，$\mathbf{f}_1\cdot\mathbf{f}_3 = 4$，$\mathbf{f}_2\cdot\mathbf{f}_3 = -3$，交叉项为 $2\times(-11 + 4 - 3) = -20$，所以 $65 - 20 = 45$ ✓。**只有各向量两两正交（交叉项全为 $0$）时，平方范数才等于各自平方范数之和**，这与 [Problem 13](./13-identify-basis-vectors-in-2d-space.md) 里“交叉项被正交性消掉”是同一件事（多个正交向量的勾股定理见 [Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) 概念入门 §4）。
* **残差流的幅度会增长**：若各模块的输出与主干近似独立且零均值，累加后每个分量的方差是各项方差之和，方差随项数线性增长，范数约按项数的平方根增长（[Problem 13](./13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5）。这对应 Pre-LN：每个分支的输入先被归一化，输出的量级大致固定。若完全没有归一化，分支输出随主干一起变大，方差逐层按倍数（指数）增长。所以深层残差网络必须搭配归一化与合适的初始化（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)、AI 拓展 §1）。

### 5. 相加会混合信息：什么时候还能分得开？

**问题：加法是“有损”的。** 加法不记录“谁贡献了什么”：只看 $\mathbf{m} = [3, 2, 0]$，无法判断它来自 $[3,0,0] + [0,2,0]$ 还是 $[1,1,0] + [2,1,0]$ 或其他无数种拆分。下游能否把各路贡献分开，取决于各模块**写入的方向**。

**情形一：写入方向互相正交 → 可以无损读出。** 每个模块只沿自己的一个**单位方向**写入一个强度（系数）：$\mathbf{a} = c_A\hat{\mathbf{q}}_1$，$\mathbf{b} = c_B\hat{\mathbf{q}}_2$。下游只看得到 $\mathbf{m}$，方向 $\hat{\mathbf{q}}_j$ 事先已知（在网络中由训练学到），要还原的是系数 $c_A$、$c_B$：用点积 $\mathbf{m}\cdot\hat{\mathbf{q}}_j$ **读出**系数，再乘以方向就得到 $\mathbf{a}$、$\mathbf{b}$ 本身。

**例 1：写到不同的坐标轴上。** 取 $\hat{\mathbf{q}}_1 = \hat{\mathbf{e}}_1$，$\hat{\mathbf{q}}_2 = \hat{\mathbf{e}}_2$，A 写入 $c_A = 3$，B 写入 $c_B = 2$：$\mathbf{a} = [3, 0, 0]$，$\mathbf{b} = [0, 2, 0]$，$\mathbf{m} = [3, 2, 0]$。两者写在不同分量上、互不覆盖，“取第 $1$ 个分量”正是与 $\hat{\mathbf{e}}_1$ 做点积：$\mathbf{m}\cdot\hat{\mathbf{e}}_1 = 3$，同理 $\mathbf{m}\cdot\hat{\mathbf{e}}_2 = 2$。

**例 2：方向旋转之后（单看数字已经看不出来）。** 取另一组互相正交的单位方向：

$$\hat{\mathbf{q}}_1 = [0.6,\ 0.8,\ 0],\qquad \hat{\mathbf{q}}_2 = [-0.8,\ 0.6,\ 0]$$

检验：$\|\hat{\mathbf{q}}_1\|^2 = 0.36 + 0.64 = 1$，$\|\hat{\mathbf{q}}_2\|^2 = 0.64 + 0.36 = 1$，$\hat{\mathbf{q}}_1\cdot\hat{\mathbf{q}}_2 = -0.48 + 0.48 = 0$ ✓。A 仍写入 $3$，B 仍写入 $2$：

$$\mathbf{a} = 3\hat{\mathbf{q}}_1 = [1.8,\ 2.4,\ 0],\quad \mathbf{b} = 2\hat{\mathbf{q}}_2 = [-1.6,\ 1.2,\ 0],\quad \mathbf{m} = \mathbf{a} + \mathbf{b} = [0.2,\ 3.6,\ 0]$$

$\mathbf{m} = [0.2, 3.6, 0]$ 中已经找不到 $3$ 和 $2$ 的影子。还原分三步：

* **第 1 步：读 A 的系数**：$\mathbf{m}\cdot\hat{\mathbf{q}}_1 = 0.2\times 0.6 + 3.6\times 0.8 = 0.12 + 2.88 = 3.0$
* **第 2 步：读 B 的系数**：$\mathbf{m}\cdot\hat{\mathbf{q}}_2 = 0.2\times(-0.8) + 3.6\times 0.6 = -0.16 + 2.16 = 2.0$
* **第 3 步：系数 × 方向，还原完整向量**：$\mathbf{a} = 3.0\,\hat{\mathbf{q}}_1 = [1.8, 2.4, 0]$，$\mathbf{b} = 2.0\,\hat{\mathbf{q}}_2 = [-1.6, 1.2, 0]$；验证 $\mathbf{a} + \mathbf{b} = [0.2, 3.6, 0] = \mathbf{m}$ ✓

**原理**：把 $\mathbf{m}$ 展开后与 $\hat{\mathbf{q}}_1$ 做点积（点积对加法满足分配律）：

$$\mathbf{m}\cdot\hat{\mathbf{q}}_1 = (c_A\hat{\mathbf{q}}_1 + c_B\hat{\mathbf{q}}_2)\cdot\hat{\mathbf{q}}_1 = c_A\underbrace{(\hat{\mathbf{q}}_1\cdot\hat{\mathbf{q}}_1)}_{=1\ \text{（单位长度）}} + c_B\underbrace{(\hat{\mathbf{q}}_2\cdot\hat{\mathbf{q}}_1)}_{=0\ \text{（正交）}} = c_A$$

单位长度保证“自己读自己”不被缩放，正交保证“别人的贡献”在点积中变成 $0$。一般地，若 $\mathbf{m} = \sum_i c_i\hat{\mathbf{q}}_i$ 且 $\{\hat{\mathbf{q}}_i\}$ 标准正交，则 $\mathbf{m}\cdot\hat{\mathbf{q}}_j = c_j$，即 $\mathbf{m}$ 在以 $\hat{\mathbf{q}}_j$ 为坐标轴的坐标系中的坐标（[Problem 13](./13-identify-basis-vectors-in-2d-space.md) 的标准正交基读数）。这不是凭空还原：不给方向时，$\mathbf{m}$ 仍有无数种拆法；能还原，靠的是**方向事先已知**且**互相正交**这两条额外信息。

**情形二：方向有重叠 → 读数被污染。** 把 $\mathbf{b}$ 的方向换成与 $\hat{\mathbf{e}}_1$ 夹角为 $\theta$ 的单位向量 $\hat{\mathbf{f}} = [\cos\theta, \sin\theta, 0]$，即 $\mathbf{m} = 3\hat{\mathbf{e}}_1 + 2\hat{\mathbf{f}}$。此时

$$\mathbf{m}\cdot\hat{\mathbf{e}}_1 = 3 + 2\cos\theta,\qquad \mathbf{m}\cdot\hat{\mathbf{f}} = 3\cos\theta + 2$$

多出的 $2\cos\theta$（或 $3\cos\theta$）就是**干扰 (Interference)**：对方的强度 × 两个方向的余弦相似度（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

| 夹角 $\theta$ | $\cos\theta$ | 读 $\hat{\mathbf{e}}_1$（真值 $3$） | 读 $\hat{\mathbf{f}}$（真值 $2$） |
| --- | --- | --- | --- |
| $90^\circ$（正交） | $0$ | $3$ | $2$ |
| $60^\circ$ | $0.5$ | $4$ | $3.5$ |
| $0^\circ$（同向） | $1$ | $5$ | $5$ |

$\theta = 60^\circ$ 时 $\mathbf{m} \approx [4, 1.732, 0]$，读出的 $4$ 与 $3.5$ 都不是原值；$\theta = 0^\circ$ 时两路信号完全重合，无法分开。

**情形三：高维空间里，随机方向“几乎正交”。** 由 [Problem 13](./13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5，$\mathbb{R}^d$ 中两个随机单位向量的余弦相似度标准差为 $1/\sqrt{d}$，而且近似正交的方向可以远多于 $d$ 个。代入情形二的干扰公式，典型干扰约为“对方强度 $\times\, 1/\sqrt{d}$”：$d = 3$ 时系数约 $0.58$，几乎无法忽略；$d = 768$ 时只有 $0.036$，强度为 $2$ 的信号带来的典型干扰约 $2 \times 0.036 \approx 0.07$。

**与 residual stream 的联系。** Transformer 每一层（AI 拓展 §2）的注意力头与 MLP 都把输出“写入”同一个主干向量，后续层再通过线性映射（每个输出分量是权重行与 $\mathbf{x}$ 的点积）“读出”需要的内容。只要各模块倾向于写入彼此近似正交的方向，下游就能分别读出；高维空间能容纳的近似正交方向远多于维度数，所以 residual stream 能同时承载大量信息。

> **限定说明**：
> 1. 无损读出要求读数方向标准正交；方向不是单位长度时，需要先归一化（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)），否则读数会被模长缩放。
> 2. “特征以近似正交的方向叠加存储”对应可解释性研究中的 *superposition* 假说（Elhage et al., 2022, *Toy Models of Superposition*）。它是**常用的几何直觉**，不是已证明的定理；真实模型里的特征方向并不严格正交。
> 3. 干扰会随同时活跃的特征数累积：若有 $n$ 个特征同时写入且干扰近似独立，总干扰量级约为 $\sqrt{n/d}$。因此这种机制更适合**稀疏**的特征（任一时刻只有少数特征活跃）。

### 6. 常见误区 (Common Pitfalls)

* **求和不等于平均**：求和的幅度随项数增加，平均需要再除以 $n$。本题 $\mathbf{m}/3 \approx [0.667, 1.667, 1.333]$。

---

> **核心要点 (Key Takeaway)**:  
> **多个同维度的特征向量通过逐元素相加合并：$\mathbf{m} = \sum_i \mathbf{f}_i = [2, 5, 4]$；$\lVert\mathbf{m}\rVert = \sqrt{45} \approx 6.708$，比三者长度之和 $13.499$ 短，因为各路信号在部分分量上相互抵消。**
>
> 相加是残差连接 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 与 Transformer residual stream 的基础：跳连让梯度多了一条不经过 $F$ 的直通路径（$\mathbf{I} + \mathbf{J}_F$），但仍需归一化与合适的初始化。相加要求维度与语义对齐，会混合各路信息（写入方向近似正交时才能分别读出），幅度也随项数累积。
