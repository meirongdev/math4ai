# 向量归一化：单位长度与训练稳定性 (Vector Normalization: Unit Length and Training Stability)

[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) 计算了向量的长度。本题把长度统一为 $1$：把向量除以它自己的长度，得到方向相同、长度为 $1$ 的**单位向量 (Unit Vector)**。这个操作称为**向量归一化 (Vector Normalization)**，也叫 **L2 归一化 (L2 Normalization)**。

归一化之后，比较两个向量时只剩下方向上的差别，这正是余弦相似度（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）的思路。LayerNorm、RMSNorm、BatchNorm 等**归一化层 (Normalization Layer)** 也控制数值的尺度，但做法与本题不完全相同，AI 拓展 §2 逐一对照。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 归一化就是乘以 $1/\|\mathbf{x}\|$

$$\hat{\mathbf{u}} = \frac{\mathbf{x}}{\|\mathbf{x}\|} = \frac{1}{\|\mathbf{x}\|}\,\mathbf{x}, \qquad \mathbf{x} \ne \mathbf{0}$$

“除以 $\|\mathbf{x}\|$”是**标量除法 (Scalar Division)**：每个分量都除以同一个数，等价于用正数 $1/\|\mathbf{x}\|$ 做数乘（[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)）。由此立即得到两条结论：

* **方向不变**：乘的是正数，方向保持不变，各分量之间的比例也不变。
* **长度变为 $1$**：由齐次性（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) Step 3），$\|\hat{\mathbf{u}}\| = \frac{1}{\|\mathbf{x}\|}\,\|\mathbf{x}\| = 1$。

反过来，任何非零向量都可以写成“长度 × 方向”：$\mathbf{x} = \|\mathbf{x}\|\,\hat{\mathbf{u}}$。归一化就是丢掉前一个因子、只保留后一个。

### 2. 均值、标准差与均方根

AI 拓展 §2 的归一化层要用到三个统计量。对一个 $d$ 维向量 $\mathbf{x}$，在它自己的 $d$ 个分量上计算：

* **均值 (Mean)**：$\mu = \frac{1}{d}\sum_{i=1}^{d} x_i$，分量的平均水平；
* **标准差 (Standard Deviation)**：$\sigma = \sqrt{\frac{1}{d}\sum_{i=1}^{d}(x_i - \mu)^2}$，分量偏离均值的程度；
* **均方根 (Root Mean Square, RMS)**：$\operatorname{RMS}(\mathbf{x}) = \sqrt{\frac{1}{d}\sum_{i=1}^{d} x_i^2} = \dfrac{\|\mathbf{x}\|}{\sqrt{d}}$，即 L2 范数再除以 $\sqrt{d}$。

三者满足 $\operatorname{RMS}^2 = \mu^2 + \sigma^2$：均值为 $0$ 时，均方根就等于标准差。注意这里是在**一个向量的各分量**之间统计；[Problem 8](./08-feature-space-data-points-as-vectors.md) AI 拓展 §1 的特征缩放则是在**同一列特征的不同样本**之间统计，二者方向不同。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{x} \in \mathbb{R}^d$，本题 $d = 3$
- **单位向量 (Unit Vector)**: $\hat{\mathbf{u}}$，满足 $\|\hat{\mathbf{u}}\| = 1$
- **模长 (Magnitude / Norm)**: $\|\mathbf{x}\|$，L2 范数（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）
- **标量除法 (Scalar Division)**: $\mathbf{x}/c = \frac{1}{c}\mathbf{x}$，每个分量都除以同一个标量 $c \ne 0$
- **数值稳定项 (Epsilon)**: $\epsilon$，防止除以零的极小正数
- **均值、标准差、均方根**: $\mu$、$\sigma$、$\operatorname{RMS}(\mathbf{x})$，在一个向量的各分量上计算（概念入门 §2）
- **可学习增益与偏移 (Learnable Gain & Bias)**: $\boldsymbol{\gamma}, \boldsymbol{\beta} \in \mathbb{R}^d$，归一化层中逐维的缩放与平移

---

## 实践练习 (Problem 6)

### 归一化向量：转换为单位向量 (Normalize a Vector to Unit Length)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过归一化把向量的长度统一为 $1$，只保留方向信息 (Vector normalization for stable computation)

#### 问题描述 (Problem Statement)

给定向量 $\mathbf{x} = [6, 0, 8]$，将它归一化为单位向量 $\hat{\mathbf{u}}$（即使其模长等于 $1$），并验证结果。

#### 给定数值 (Given Values)

$$\mathbf{x} = [6, 0, 8]$$

#### 几何示意图 (Geometry Diagram)

$\mathbf{x}$ 的第 $2$ 个分量是 $0$，$\mathbf{x}$ 与 $\hat{\mathbf{u}}$ 都落在 $x_1$–$x_3$ 平面内，可以画在二维图上：

```text
      x3
      ^
      |
      |              * x = [6, 0, 8], ||x|| = 10
      |             /
      |           ~
      |          /
      |        /
    1 +....   /
      |   ..*. u = [0.6, 0, 0.8], ||u|| = 1
      |    / ...
      |  /     ..
      | /       .
      O---------+-----------> x1
                1
```

* `.` 是半径为 $1$ 的单位圆的四分之一，圆上每一点到原点的距离都是 $1$。归一化就是沿向量所在的射线，把它缩放到这个圆上（三维中是单位球面）。
* $\hat{\mathbf{u}}$ 与 $\mathbf{x}$ 在同一条射线上：方向相同，长度从 $10$ 变为 $1$（Step 2）。`~` 以下按比例绘制（横向每个单位 $10$ 个字符，纵向每个单位 $5$ 行），`~` 处省略了一段：按这个比例，$\mathbf{x}$ 的终点在 $\hat{\mathbf{u}}$ 的 $10$ 倍远处。

---

#### 逐步解析 (Step-by-Step Solution)

归一化就是把向量除以它自己的模长。

**Step 1: 计算向量 $\mathbf{x}$ 的模长**

$$\|\mathbf{x}\| = \sqrt{6^2 + 0^2 + 8^2} = \sqrt{36 + 0 + 64} = \sqrt{100} = 10$$

**Step 2: 除以模长，得到单位向量 $\hat{\mathbf{u}}$**

$$\hat{\mathbf{u}} = \frac{\mathbf{x}}{\|\mathbf{x}\|} = \left[\frac{6}{10},\ \frac{0}{10},\ \frac{8}{10}\right] = [0.6,\ 0,\ 0.8]$$

各分量的比例不变：$6 : 0 : 8 = 0.6 : 0 : 0.8$。原向量可以写成 $\mathbf{x} = 10 \times [0.6, 0, 0.8]$，即“长度 $10$ × 方向 $\hat{\mathbf{u}}$”。

**Step 3: 验证**

$$\|\hat{\mathbf{u}}\| = \sqrt{0.6^2 + 0^2 + 0.8^2} = \sqrt{0.36 + 0 + 0.64} = \sqrt{1} = 1 \quad \checkmark$$

**Step 4（补充）: 零向量不能归一化**

归一化要除以 $\|\mathbf{x}\|$，所以前提是 $\mathbf{x} \neq \mathbf{0}$：

* **零向量**：$\|\mathbf{0}\| = 0$，$\mathbf{0}/\|\mathbf{0}\|$ 是 $0/0$，没有定义。几何上零向量也没有方向，“只保留方向”无从谈起。
* **模长极小的向量**同样危险：除以一个接近 $0$ 的数，会把微小的噪声放大成长度为 $1$ 的向量，得到的方向几乎是随机的。
* **工程做法**：加一个很小的数值稳定项 $\epsilon$。例如 PyTorch 的 `torch.nn.functional.normalize` 计算 $\mathbf{x} / \max(\|\mathbf{x}\|, \epsilon)$，默认 $\epsilon = 10^{-12}$，零向量的输出仍是零向量。AI 拓展 §2 中 LayerNorm、RMSNorm 公式里的 $\epsilon$ 也是为了避免除以零。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 归一化的对象：单个样本，还是一列特征

“数值大小不平衡”有两种，要用不同的工具处理：

* **不同特征的量纲差异很大**（如身高以米计、年收入以元计）：模型会偏向数值大的特征。这时应做**按列的特征缩放**（Z-score、Min-Max），每一列用自己的统计量（[Problem 8](./08-feature-space-data-points-as-vectors.md) AI 拓展 §1）。
* **不同样本的整体强度不同，而任务只关心方向**（如一篇长文档的词频向量整体比短文档大，但两篇文档的主题可能相同）：这时才用本题的**样本级 L2 归一化**，每一行除以自己的长度。

用样本级归一化去解决量纲问题是无效的。样本 $[1.8,\ 50000]$（身高 $1.8$ 米、年收入 $50000$ 元）归一化后约为 $[0.000036,\ 1.0]$：两个分量的比例不变，身高仍然被收入淹没。第三种“控制大小”的操作是约束模型参数的 L2 权重衰减（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §1），作用对象又不相同。

### 2. 归一化层：LayerNorm、RMSNorm 与 BatchNorm

神经网络内部各层的激活值在训练中会不断变化，数值范围也会漂移。归一化层在每一层重新控制激活值的尺度，帮助训练稳定、加速收敛。用本题的 $\mathbf{x} = [6, 0, 8]$（$d = 3$）对照三种常见的归一化层，先忽略 $\epsilon$ 和可学习参数：

* **RMSNorm (Root Mean Square Normalization)**：不减均值，直接除以均方根。$\operatorname{RMS}(\mathbf{x}) = \sqrt{100/3} \approx 5.774$，
  $$\operatorname{RMSNorm}(\mathbf{x}) = \frac{\mathbf{x}}{\operatorname{RMS}(\mathbf{x})} = \sqrt{d}\cdot\frac{\mathbf{x}}{\|\mathbf{x}\|} \approx [1.039,\ 0,\ 1.386] = \sqrt{3} \times [0.6,\ 0,\ 0.8]$$
  它恰好是本题单位向量的 $\sqrt{d}$ 倍，是几种归一化层中与本题最接近的一个，LLaMA 等大语言模型采用它。
* **LayerNorm (Layer Normalization)**：先减去均值，再除以标准差。$\mu = 14/3 \approx 4.667$，中心化后为 $[1.333,\ -4.667,\ 3.333]$（中心化见 [Problem 3](./03-vector-subtraction-measuring-displacement.md) AI 拓展 §3），$\sigma \approx 3.399$，
  $$\operatorname{LayerNorm}(\mathbf{x}) = \frac{\mathbf{x} - \mu}{\sigma} \approx [0.392,\ -1.373,\ 0.981]$$
  它的长度是 $\sqrt{3} \approx 1.732$。一般地，LayerNorm 的输出均值为 $0$、L2 范数为 $\sqrt{d}$：相当于把**中心化后**的向量缩放到固定长度 $\sqrt{d}$。
* **BatchNorm (Batch Normalization)**：统计的方向不同。它对**每一个特征**，在一批样本之间计算均值和标准差，再做标准化（卷积网络中还包括所有空间位置，见 [CNN 入门](../ai-primers/convolutional-neural-networks.md)）。它不是对单个向量做归一化，输出的长度也不固定；训练时同一个样本的结果还取决于同一批里的其他样本。

| 方法 | 在哪些数上统计 | 减均值 | 除以 | 输出长度（忽略 $\epsilon$ 与可学习参数） |
| --- | --- | --- | --- | --- |
| L2 归一化（本题） | 一个向量的各分量 | 否 | $\lVert\mathbf{x}\rVert$ | $1$ |
| RMSNorm | 一个向量的各分量 | 否 | $\operatorname{RMS}(\mathbf{x}) = \lVert\mathbf{x}\rVert/\sqrt{d}$ | $\sqrt{d}$ |
| LayerNorm | 一个向量的各分量 | 是 | 标准差 $\sigma$ | $\sqrt{d}$ |
| BatchNorm | 同一特征在一批样本中的取值 | 是 | 该特征在批内的标准差 | 不固定 |

**可学习参数**：归一化之后，LayerNorm 再做 $\boldsymbol{\gamma}\odot\hat{\mathbf{x}} + \boldsymbol{\beta}$，逐维缩放并平移（$\odot$ 是逐元素乘法，[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §2）；RMSNorm 通常只有 $\boldsymbol{\gamma}$。这让网络可以学到最合适的尺度，所以归一化层的最终输出一般不再是固定长度。

### 3. 归一化之后的点积就是余弦

两个单位向量的点积等于它们夹角的余弦（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。所以向量检索常先把嵌入做 L2 归一化，再用点积打分；但当向量的长度本身带有信息时，归一化会把这部分信息丢掉，是否归一化要与模型训练时的相似度定义一致（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §1）。注意力中对 Query、Key 做的 QK-Norm 用的是 RMSNorm 或 LayerNorm，点积并不严格等于余弦（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) AI 拓展 §2）。

### 4. 代码实现与数值细节

```python
import numpy as np

x = np.array([6.0, 0.0, 8.0])
u = x / np.linalg.norm(x)
print(u, np.linalg.norm(u))

X = np.array([[6.0, 0.0, 8.0],
              [3.0, 4.0, 0.0],
              [0.0, 0.0, 2.0]])
norms = np.linalg.norm(X, axis=1, keepdims=True)  # 形状 (3, 1)
print(X / norms)                                  # 每一行除以自己的长度
print(X / np.linalg.norm(X, axis=1))              # 形状 (3,)：按列相除，结果错误
# [0.6 0.  0.8] 1.0
# [[0.6 0.  0.8]
#  [0.6 0.8 0. ]
#  [0.  0.  1. ]]
# [[0.6 0.  4. ]
#  [0.3 0.8 0. ]
#  [0.  0.  1. ]]
```

* **批量归一化每一行时保留维度**：`np.linalg.norm(X, axis=1)` 得到形状 `(3,)` 的长度向量，直接相除时会按广播规则与**每一列**对齐：每一行都被逐分量地除以 $[10, 5, 2]$，第 $j$ 列除以的是第 $j$ 行的长度。这个例子恰好是方阵，所以不会报错；加上 `keepdims=True` 得到形状 `(3, 1)`，才是每一行除以自己的长度。
* **用库函数并加上 $\epsilon$**：PyTorch 中写 `F.normalize(X, dim=1)`，它已经处理了零向量（Step 4）。
* **低精度下先算范数**：长度要先求平方和，半精度下可能溢出（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §4）。

### 5. 常见误区 (Common Pitfalls)

* **除以分量之和而不是长度**：$\mathbf{x}/\sum_i x_i = [0.429, 0, 0.571]$ 的 L2 长度约为 $0.714$，不是单位向量。
* **“归一化”一词的多种用法**：中文资料中，Min-Max 缩放、L2 归一化、归一化层都常被叫作“归一化”。读到这个词时先确认是对谁、按什么统计量做的。

---

> **核心要点 (Key Takeaway)**:  
> **$\|\mathbf{x}\| = \sqrt{36 + 0 + 64} = 10$，$\hat{\mathbf{u}} = \mathbf{x}/10 = [0.6, 0, 0.8]$，验证 $\|\hat{\mathbf{u}}\| = 1$：归一化把长度变为 $1$，方向和各分量之间的比例不变。**
>
> 归一化之后比较向量只看方向（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。它不能消除不同特征之间的量纲差异（那需要按列的特征缩放，[Problem 8](./08-feature-space-data-points-as-vectors.md)），零向量也不能归一化。RMSNorm、LayerNorm 与它密切相关，但输出长度是 $\sqrt{d}$ 而不是 $1$，还带有可学习的参数。
