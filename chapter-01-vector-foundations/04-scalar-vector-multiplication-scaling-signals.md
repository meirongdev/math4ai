# 标量与向量的乘法：缩放与翻转 (Scalar-Vector Multiplication: Scaling and Flipping Signals)

[Problem 2](./02-vector-addition-combining-signals.md) 与 [Problem 3](./03-vector-subtraction-measuring-displacement.md) 是两个向量之间的运算。本题是一个数与一个向量之间的运算：**标量与向量的乘法 (Scalar-Vector Multiplication)**，简称**数乘**。它把向量的每个分量乘以同一个数，从而放大、缩小或翻转整个向量。

神经网络中，“乘以一个系数”是调节信号强弱的基本手段：权重决定一个输入被强调还是被抑制，学习率决定一步更新走多远，注意力分数要除以 $\sqrt{d_k}$ 才不至于过大。本题分别用一个正数和一个负数去乘同一个向量，观察长度与方向的变化。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 数乘：每个分量乘以同一个数

标量 $w$ 乘以向量 $\mathbf{x} \in \mathbb{R}^n$，结果仍是 $n$ 维向量：

$$w\,\mathbf{x} = [w x_1,\ w x_2,\ \ldots,\ w x_n]$$

* **几何上**：$w\mathbf{x}$ 与 $\mathbf{x}$ 落在同一条过原点的直线上。$w > 0$ 时同向，$w < 0$ 时反向，两种情况都称为**平行 (Parallel)** 或**共线 (Collinear)**（[Problem 20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) 概念入门 §1）。
* **分量之间的比例不变**：每个分量乘的是同一个数，所以 $x_1 : x_2 : x_3$ 的比例保持不变，这正是“方向不变”的代数含义。

### 2. 数乘与加法的配合规则

数乘与 [Problem 2](./02-vector-addition-combining-signals.md) 的加法配合使用时，满足下面几条规则，都可以逐个分量验证：

* **分配律**：$w(\mathbf{x} + \mathbf{y}) = w\mathbf{x} + w\mathbf{y}$，$(\alpha + \beta)\mathbf{x} = \alpha\mathbf{x} + \beta\mathbf{x}$；
* **结合律**：$\alpha(\beta\mathbf{x}) = (\alpha\beta)\mathbf{x}$，例如先乘 $0.5$ 再乘 $-2$，等于直接乘 $-1$；
* **特殊的系数**：$1\cdot\mathbf{x} = \mathbf{x}$，$0\cdot\mathbf{x} = \mathbf{0}$，$(-1)\mathbf{x} = -\mathbf{x}$（相反向量，[Problem 3](./03-vector-subtraction-measuring-displacement.md) 概念入门 §1）。

加法与数乘组合起来，就得到**线性组合 (Linear Combination)** $w_1\mathbf{x}_1 + w_2\mathbf{x}_2 + \cdots$，它是神经元计算的核心（[Problem 12](./12-linear-combination-neuron-input.md)）。

---

## 数学符号说明 (Notation)

- **标量 (Scalars)**: $w, \alpha, \beta$；本题的两个权重为 $w_1 = 0.5$、$w_2 = -2$
- **向量 (Vectors)**: $\mathbf{x}, \mathbf{y} \in \mathbb{R}^3$
- **缩放因子 (Scaling Factor)**: 与向量相乘的标量 $w$
- **模长 (Magnitude)**: $\|\mathbf{x}\|$，向量的长度（计算方法见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）
- **绝对值 (Absolute Value)**: $|w|$，去掉正负号后的大小
- **逐元素乘法 (Element-wise Product)**: $\mathbf{a}\odot\mathbf{b} = [a_1b_1, \ldots, a_nb_n]$（AI 拓展 §2）

---

## 实践练习 (Problem 4)

### 缩放向量：权重的调节作用 (Scale a Vector by a Weight)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过标量乘法放大或削弱信号 (Amplifying or dampening a signal)

#### 问题描述 (Problem Statement)

给定一个输入信号向量 $\mathbf{x} = [4, -2, 6]$。分别用两个标量权重去乘它：

1. 情况 A：权重 $w_1 = 0.5$
2. 情况 B：权重 $w_2 = -2$

**任务**: 分别计算结果向量 $\mathbf{y} = w\,\mathbf{x}$，并描述它在几何上的变化（模长与方向）。

#### 给定数值 (Given Values)

$$\mathbf{x} = [4, -2, 6], \quad w_1 = 0.5, \quad w_2 = -2$$

#### 几何示意图 (Geometry Diagram)

```text
                                                  coordinates     length
  x                             +----------->     [ 4, -2,   6]    7.483
  0.5x                          +----->           [ 2, -1,   3]    3.742
  -2x   <-----------------------+                 [-8,  4, -12]   14.967
        +-----------+-----------+-----+-----+---> t
  t    -2          -1           0   0.5     1
```

* $\mathbf{x}$ 是三维向量，画不出它本身；但它的所有倍数 $t\mathbf{x}$ 都在同一条过原点的直线上，沿这条直线画成一维，长度和方向都不失真。箭头都从原点 `+` 出发，长度与模长成正比；最下面的 $t$ 轴标出每个向量是 $\mathbf{x}$ 的几倍。
* $0.5\mathbf{x}$ 与 $\mathbf{x}$ 同向、长度减半；$-2\mathbf{x}$ 指向另一侧、长度加倍（Step 1–2，模长见 Step 4）。

---

#### 逐步解析 (Step-by-Step Solution)

标量与向量的乘法，就是用这个标量分别去乘向量的每一个分量。

**Step 1: 权重 $w_1 = 0.5$**

$$\mathbf{y} = 0.5 \cdot [4, -2, 6] = [0.5 \times 4,\ 0.5 \times (-2),\ 0.5 \times 6] = [2, -1, 3]$$

**几何效应**：模长减半，方向不变；每个分量减半，符号不变。

**Step 2: 权重 $w_2 = -2$**

$$\mathbf{y} = -2 \cdot [4, -2, 6] = [-2 \times 4,\ -2 \times (-2),\ -2 \times 6] = [-8, 4, -12]$$

**几何效应**：模长翻倍，方向反转；每个分量的大小加倍，符号全部翻转。

**Step 3: 规律总结**

*   **符号效应**：正权重保持方向不变；负权重把方向反转 $180^\circ$。
*   **大小效应**：$|w| < 1$ 时向量缩短，$|w| > 1$ 时向量伸长，$|w| = 1$ 时长度不变。

**Step 4（补充）: 模长的精确关系**

模长恰好变为原来的 $|w|$ 倍，$\|w\mathbf{x}\| = |w|\,\|\mathbf{x}\|$。因为每个分量都乘以 $w$，平方后都乘以 $w^2$，开方后整体乘以 $\sqrt{w^2} = |w|$。用本题数值验证（L2 范数的计算见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）：

$$\|\mathbf{x}\| = \sqrt{16 + 4 + 36} = \sqrt{56} \approx 7.483$$

$$\|0.5\,\mathbf{x}\| = \sqrt{4 + 1 + 9} = \sqrt{14} \approx 3.742 = 0.5 \times 7.483 \quad \checkmark$$

$$\|-2\,\mathbf{x}\| = \sqrt{64 + 16 + 144} = \sqrt{224} \approx 14.967 = 2 \times 7.483 \quad \checkmark$$

注意是 $|w|$ 而不是 $w$：乘以 $-2$ 后长度是原来的 $2$ 倍，而不是 $-2$ 倍，长度永远不为负。

**Step 5（补充）: 特殊的权重**

* $w = 0$：得到**零向量 (Zero Vector)** $\mathbf{0} = [0, 0, 0]$，长度为 $0$，也不再有方向。
* $w = 1$：向量不变；$w = -1$：得到相反向量 $-\mathbf{x} = [-4, 2, -6]$，长度不变、方向反转。
* 两步缩放可以合成一步：先乘 $0.5$ 再乘 $-2$，等于直接乘 $-1$（概念入门 §2 的结合律）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 一个数缩放整个向量：神经网络中的例子

下面这些操作都是用**一个标量**去乘一个向量，只改变长度（$w < 0$ 时还反转方向），不改变各分量之间的比例：

* **参数更新**：$\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{g}$ 中，学习率 $\eta > 0$ 只决定沿 $-\mathbf{g}$ 方向走多远（[Problem 1](./01-introduction-to-scalars-and-vectors.md) 概念入门 §3）。
* **梯度裁剪 (Gradient Clipping)**：梯度过长时，把它乘以 $c/\|\mathbf{g}\|$，长度压到阈值 $c$，方向不变（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §2）。
* **缩放点积注意力**：注意力分数除以 $\sqrt{d_k}$，即乘以 $1/\sqrt{d_k}$，把分数拉回合适的量级（[Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）。
* **随机失活 (Dropout) 的补偿缩放**：训练时随机关掉一部分激活值，剩下的统一乘以 $1/(1 - p)$（$p$ 为关掉的比例），让激活值的期望与不关掉时相同。

### 2. 标量乘法 vs. 逐元素乘法

本题是**一个标量乘以整个向量**：所有分量被同一个数缩放，方向只会保持或反转。神经网络里还有另一种常见的乘法：

* **逐元素乘法 (Element-wise Product)**，也称 **Hadamard 积**，记作 $\odot$：两个同维度向量对应分量相乘，**每个分量有自己的系数**。例如
  $$[0.5, 2, 0] \odot [4, -2, 6] = [0.5 \times 4,\ 2 \times (-2),\ 0 \times 6] = [2, -4, 0]$$
  各分量被缩放的倍数不同，所以向量的**方向一般会改变**，这里第 $3$ 个分量被直接关掉。
* **与神经元的关系**：神经元给每个输入分量分配各自的权重，先做逐元素乘法、再把结果全部相加，就得到点积 $\mathbf{w}\cdot\mathbf{x} = \sum_i (\mathbf{w}\odot\mathbf{x})_i$（[Problem 12](./12-linear-combination-neuron-input.md)）。所以 Step 3 的“放大、削弱、翻转”规律，在真实神经元中是对每个分量分别成立的。
* **典型用途**：门控 (Gating) 机制（LSTM 的门、SwiGLU 中用一路信号逐元素控制另一路）、Dropout 的 $0/1$ 掩码、LayerNorm 中可学习的逐维缩放 $\boldsymbol{\gamma}\odot\hat{\mathbf{x}}$。更多场景见 [Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §2。

**注意力掩码通常是加性的，不是乘性的**。注意力先算出每个位置的分数，再用 **Softmax** 把一组分数变成一组和为 $1$ 的正权重，分数越大权重越大（定义见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）。要屏蔽某个位置，标准做法是在 Softmax 之前给它的分数**加上** $-\infty$（或一个很大的负数），而不是乘以 $0$。设三个分数为 $[2, 1, 3]$，要屏蔽第 $3$ 个：

| 做法 | Softmax 之前的分数 | Softmax 之后的权重 |
| --- | --- | --- |
| 乘以掩码 $[1, 1, 0]$ | $[2, 1, 0]$ | $[0.665,\ 0.245,\ 0.090]$ |
| 加上掩码 $[0, 0, -\infty]$ | $[2, 1, -\infty]$ | $[0.731,\ 0.269,\ 0]$ |

分数乘以 $0$ 之后变成 $0$，而 $0$ 仍是一个普通的分数，Softmax 照样分给它 $9\%$ 的权重；只有 $-\infty$ 才能让权重变成 $0$。因果掩码的完整例子见 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2。

### 3. 正数缩放与 ReLU：方向保持的意义

**ReLU** 是最常用的激活函数之一，对每个分量取 $\max(0, t)$：负数变成 $0$，正数原样保留（[Problem 12](./12-linear-combination-neuron-input.md) AI 拓展 §2）。用本题的数值检验它与数乘的关系：

* $\operatorname{ReLU}(\mathbf{x}) = [4, 0, 6]$；
* $\operatorname{ReLU}(0.5\,\mathbf{x}) = \operatorname{ReLU}([2, -1, 3]) = [2, 0, 3] = 0.5\cdot\operatorname{ReLU}(\mathbf{x})$ ✓；
* $\operatorname{ReLU}(-2\,\mathbf{x}) = \operatorname{ReLU}([-8, 4, -12]) = [0, 4, 0]$，而 $-2\cdot\operatorname{ReLU}(\mathbf{x}) = [-8, 0, -12]$ ✗。

所以对 $c > 0$ 有 $\operatorname{ReLU}(c\,\mathbf{x}) = c\cdot\operatorname{ReLU}(\mathbf{x})$，称为**正齐次性 (Positive Homogeneity)**；对负数不成立，因为翻转方向会改变哪些分量为正。一个推论是：把 ReLU 网络某一层的权重和偏置都乘以 $c > 0$、下一层的权重除以 $c$，网络的输出完全不变。因此单看某一层权重的大小，并不能判断网络学到了什么。归一化层更进一步：它让输出不受前一层权重整体缩放的影响（[Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §4）。

### 4. 代码实现与数值细节

```python
import numpy as np

x = np.array([4, -2, 6])
print(0.5 * x, -2 * x)                    # 数乘
print(np.array([0.5, 2, 0]) * x)          # 逐元素乘法
print([4, -2, 6] * 2)                     # Python 列表乘以整数是重复
print(np.linalg.norm(-2 * x) / np.linalg.norm(x))
# [ 2. -1.  3.] [ -8   4 -12]
# [ 2. -4.  0.]
# [4, -2, 6, 4, -2, 6]
# 2.0
```

* **NumPy 中 `*` 有两种含义**：标量乘数组是数乘，同形状数组相乘是逐元素乘法；点积要用 `@`（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §4）。
* **Python 列表乘以整数是重复**：`[4, -2, 6] * 2` 得到 $6$ 个元素的列表，而不是 $[8, -4, 12]$。
* **整数数组的原地运算**：对整数数组执行 `x *= 0.5` 会报错，因为结果是小数，不能写回整数数组；`x = 0.5 * x` 则会生成新的浮点数组。

### 5. 常见误区 (Common Pitfalls)

* **以为负权重“删掉”了特征**：负权重把信号反转，变成抑制项；真正关掉一个分量的是 $0$（Step 5）。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{x} = [4, -2, 6]$ 乘以 $0.5$ 得到 $[2, -1, 3]$，长度减半、方向不变；乘以 $-2$ 得到 $[-8, 4, -12]$，长度加倍、方向反转。数乘把长度变为 $|w|$ 倍（$\sqrt{56} \approx 7.483$ 变为 $3.742$ 与 $14.967$），$w$ 的符号决定方向保持还是反转。**
>
> 学习率、梯度裁剪、注意力中的 $1/\sqrt{d_k}$ 都是用一个数缩放整个向量，只改变长度。真实神经元给每个输入分量各自的权重，是逐元素乘法加求和（[Problem 12](./12-linear-combination-neuron-input.md)、[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）。
