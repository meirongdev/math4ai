# 线性组合与神经元输入：加权求和与神经网络的基石 (Linear Combination and Neuron Input: Weighted Sums as the Foundation of Neural Networks)

前面我们学习了标量与向量（[Problem 1](./01-introduction-to-scalars-and-vectors.md)）、向量加法（[Problem 2](./02-vector-addition-combining-signals.md)）以及标量乘法对信号的放大与翻转（[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)）。本题把这些操作组合起来，得到**人工神经元的核心计算**。

无论是大语言模型还是卷积神经网络，最底层的计算单元都在做同一件事：**对输入特征做线性组合（加权求和）并加上偏置**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么是线性组合 (Linear Combination)？
* **生活例子**：`总评 = 平时作业 × 0.2 + 期中考试 × 0.3 + 期末考试 × 0.5`。把多个指标分别乘以各自的权重再相加，就是线性组合。
* **AI 中的意义**：一个神经元接收多个输入特征 $x_1, x_2, \ldots, x_n$，并为每个输入分配一个可学习的权重 $w_1, w_2, \ldots, w_n$。加权后的信号求和，就是权重向量 $\mathbf{w}$ 与输入向量 $\mathbf{x}$ 的**点积 (Dot Product)**：$\sum w_i x_i = \mathbf{w} \cdot \mathbf{x}$。

### 2. 为什么加权求和之后还要加上一个“偏置 $b$ (Bias)”？
* **生活例子**：把激活阈值比作开关的“门槛”。没有偏置时，全零输入 $\mathbf{x}=\mathbf{0}$ 的结果永远是 $0$；加上偏置 $b$，神经元可以调节自身的敏感度（$b > 0$ 更容易被激活，$b < 0$ 需要更强的证据才触发）。
* **数学称呼**：$\mathbf{w} \cdot \mathbf{x}$ 是**线性变换 (Linear Transformation)**，它保持原点不动（输入 $\mathbf{0}$ 必输出 $0$），分界面被锁在原点上；加上平移项 $b$ 后的 $z = \mathbf{w} \cdot \mathbf{x} + b$ 称为**仿射变换 (Affine Transformation)**，分界面可以离开原点平移。

---

## 数学符号说明 (Notation)

- **输入向量 (Input Vector)**: $\mathbf{x} = [x_1, x_2, \ldots, x_n]^T \in \mathbb{R}^n$
- **权重向量 (Weight Vector)**: $\mathbf{w} = [w_1, w_2, \ldots, w_n]^T \in \mathbb{R}^n$
- **偏置 (Bias)**: $b \in \mathbb{R}$（标量偏移量）
- **预激活值 (Pre-activation)**: $z = \mathbf{w} \cdot \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b$。输出层的预激活值叫 **logit**：送入 Sigmoid 或 Softmax 转成概率之前的原始分数，取值范围 $(-\infty, +\infty)$；隐藏层的 $z$ 一般只叫预激活值
- **激活函数 (Activation Function)**: $\sigma(\cdot)$（如 ReLU、Sigmoid 等，用于将线性结果 $z$ 转化为非线性激活输出 $a = \sigma(z)$）

---

## 实践练习 (Problem 12)

### 将神经元输入表示为线性组合 (Describe a Neuron Input as a Linear Combination)

**难度等级**: Intermediate (中级)  
**核心概念**: 加权求和作为神经元的核心运算 (Weighted sums as the core neuron operation)

#### 问题描述 (Problem Statement)

一个人工神经元接收了三个输入信号：$x_1 = 2$，$x_2 = -1$，$x_3 = 3$；对应的连接权重分别为：$w_1 = 0.5$，$w_2 = 0.8$，$w_3 = -0.3$。

请将预激活值 $z$ 表示为输入向量的线性组合（加上偏置 $b = 0.4$），并分步计算其最终结果。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix}, \quad \mathbf{w} = \begin{bmatrix} 0.5 \\ 0.8 \\ -0.3 \end{bmatrix}, \quad b = 0.4$$

#### 神经元计算示意图 (Neuron Computation Diagram)

```text
   x1 =  2  -----( * w1 =  0.5 )----> +1.0 \
                                            \
   x2 = -1  -----( * w2 =  0.8 )----> -0.8 --+--> ( sum + b ) ---> z = -0.3 ---> [ σ(z) ]
                                            /           ^
   x3 =  3  -----( * w3 = -0.3 )----> -0.9 /            |
                                                    b = +0.4
```

* 左列的 $x_1, x_2, x_3$ 是**输入信号**，经过括号中的**权重缩放**（`*` 表示乘以 $w_i$）得到三项 $w_ix_i$：$+1.0$、$-0.8$、$-0.9$；
* 三项在 `( sum + b )` 处**汇总求和并加上偏置** $b = 0.4$，得到 $z = -0.3$；
* 最右边的 `[ σ(z) ]` 是**激活输出**，为什么需要激活函数见 AI 拓展 §2。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出线性组合加偏置的表达式**

$$z = w_1 x_1 + w_2 x_2 + w_3 x_3 + b = \mathbf{w} \cdot \mathbf{x} + b$$

**Step 2: 计算第一项加权输入**

$$w_1 x_1 = 0.5 \times 2 = 1.0$$

**Step 3: 计算第二项加权输入**

$$w_2 x_2 = 0.8 \times (-1) = -0.8$$

**Step 4: 计算第三项加权输入**

$$w_3 x_3 = (-0.3) \times 3 = -0.9$$

**Step 5: 对加权输入项求和（向量点积部分）**

$$\mathbf{w} \cdot \mathbf{x} = 1.0 + (-0.8) + (-0.9) = -0.7$$

**Step 6: 加上偏置 $b$ 得到预激活值 $z$**

$$z = -0.7 + 0.4 = -0.3$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 剖析每一项的物理含义：正激励 vs. 负抑制
三个乘积项的正负号决定了每个输入的投票方向：
* **$w_1 x_1 = +1.0$**：正权重乘以正输入，提供**正向激励（支持激活）**。
* **$w_2 x_2 = -0.8$**：正权重乘以负输入，结果为负，产生**抑制效应**。
* **$w_3 x_3 = -0.9$**：输入 $x_3 = 3$ 很大，但负权重 $w_3 = -0.3$（如 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) 中的方向翻转）把它变成了最强的抑制项。
* **偏置 $b = +0.4$**：将总和从 $-0.7$ 向上拉升了 $0.4$，最终得到 $z = -0.3$。

### 2. 为什么光有线性组合不够，必须配合“非线性激活函数”？
算出 $z = -0.3$ 后，神经元通常还要经过**非线性激活函数** $\sigma(z)$。常见的三类：
* **Sigmoid** ($\frac{1}{1+e^{-z}}$)：将数值压缩到 $(0, 1)$ 区间，适合输出二分类概率（本题 $z = -0.3$ 对应输出 $\approx 0.4256$；Sigmoid 的完整计算与性质见 [Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）；但当 $|z|$ 较大时曲线趋于平坦（梯度接近 $0$），深层训练易出现梯度消失。
* **ReLU** ($\max(0, z)$)：负数归零、正数原样放行（本题 $z = -0.3 < 0$ 输出 $0$）。计算快且正半轴不饱和，是 CNN 等网络的常用配置。
* **GELU**：在零点附近平滑过渡的 ReLU 变体，被 BERT、GPT 系列等 Transformer 采用（LLaMA 等较新的模型常用 SwiGLU 等门控变体）。

**为什么不能省略激活函数？——线性坍塌 (Linear Collapse)**：没有激活函数时，线性层叠加的结果仍然是线性的。例如两层 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$ 展开后仍是一个仿射变换 $\mathbf{W}_{\text{new}}\mathbf{x} + \mathbf{b}_{\text{new}}$，所以堆叠再多层也只相当于一层（完整推导、两种计算顺序的代价以及推理时的权重合并见 [Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2；用 XOR 这个直线分不开的例子说明激活函数与偏置为何缺一不可，见 [AI 背景知识：神经元为什么这样计算](../ai-primers/neuron-forward-pass.md)）。

非线性激活函数把直线“折弯”，许多朝向与折点不同的折线叠加起来，就能拼出弯曲的边界与复杂的函数，就像许多短直线段能拼出近似的圆弧。**通用函数近似定理 (Universal Approximation Theorem)** 把这一直觉说得更精确：只要激活函数不是多项式（如 ReLU、Sigmoid），隐藏层又足够宽，单隐藏层网络就能在有界闭区域上以任意精度逼近任意连续函数。但它只保证这样一组权重**存在**：既不告诉我们需要多少神经元，也不保证梯度下降能找到这组权重，更不保证模型在新数据上泛化良好。

### 3. 几何与矩阵视角：从单神经元到整层神经网络

#### ① 几何视角：超平面切割器与法向量
令预激活值为零的方程 $\mathbf{w} \cdot \mathbf{x} + b = 0$ 正好定义了空间中的一张**超平面 (Hyperplane)**（2D 下是一条直线，3D 下是一个平面）：
* **为什么 $\mathbf{w}$ 是平面的“法向量”？** 在平面上任取两点 $\mathbf{x}_A$、$\mathbf{x}_B$，两式相减得 $\mathbf{w} \cdot (\mathbf{x}_A - \mathbf{x}_B) = 0$。$\mathbf{x}_A - \mathbf{x}_B$ 是平面内任意方向的线段，所以 $\mathbf{w}$ 垂直于平面内的每一条线，决定了平面的朝向；
* 偏置 $b$ 决定这张平面**平移到哪里**。更精确地，点 $\mathbf{x}$ 到超平面的**有符号距离 (Signed Distance)** 为
  $$d(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$
  推导用的正是 [Problem 11](./11-vector-projection-decomposing-signals.md) 的标量投影：在平面上任取一点 $\mathbf{x}_0$（满足 $\mathbf{w}\cdot\mathbf{x}_0 = -b$），$\mathbf{x}$ 到平面的距离就是 $\mathbf{x} - \mathbf{x}_0$ 在法向量 $\mathbf{w}$ 方向上的投影长度：$\dfrac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \dfrac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$。
  * 原点到平面的距离是 $|b|/\|\mathbf{w}\|$，所以 $b$ 本身并不是距离，还要除以 $\|\mathbf{w}\|$；
  * 本题 $\|\mathbf{w}\| = \sqrt{0.25 + 0.64 + 0.09} = \sqrt{0.98} \approx 0.990$：输入点的有符号距离为 $-0.3/0.990 \approx -0.303$（位于 $z < 0$ 一侧），原点到平面的距离为 $0.4/0.990 \approx 0.404$；
  * 预激活值 $z$ 只有在 $\|\mathbf{w}\| = 1$ 时才等于几何距离。把 $\mathbf{w}$、$b$ 同时乘以 $2$，$z$ 翻倍，但平面和距离都不变。这也是支持向量机 (SVM) 要用 $\|\mathbf{w}\|$ 来定义间隔 (Margin) 的原因。
* 它将空间划为两半：一侧满足 $z > 0$，另一侧满足 $z < 0$，这就是分类模型切分样本的几何原理（呼应 [Problem 8](./08-feature-space-data-points-as-vectors.md)）。

#### ② 工程视角：从向量点积升级为矩阵乘法
* **单个神经元**：执行一次点积 $z = \mathbf{w} \cdot \mathbf{x} + b$；
* **一整层（$m$ 个神经元）**：把 $m$ 个权重向量按行叠成权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$，整层的计算就是：
  $$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$$
  [Problem 10](./10-plotting-3d-input-vectors.md) 中 **CNN 卷积核的滑动点积**，也是把局部像素展开成向量后做线性组合。
* **矩阵乘向量的规则（补充）**：输出的第 $i$ 个分量，就是 $\mathbf{W}$ 的第 $i$ **行**与 $\mathbf{x}$ 的点积：$z_i = \mathbf{W}_{i,:}\cdot\mathbf{x} + b_i$。形状必须对齐：$(m \times n)$ 的矩阵乘以 $n$ 维向量，得到 $m$ 维向量（中间的 $n$ 必须相等）。例如在本题的神经元之外，再加一个权重为 $[1, 0, 1]$、偏置为 $-1$ 的神经元：
  $$\mathbf{W} = \begin{bmatrix} 0.5 & 0.8 & -0.3 \\ 1 & 0 & 1 \end{bmatrix},\quad \mathbf{x} = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix},\quad \mathbf{b} = \begin{bmatrix} 0.4 \\ -1 \end{bmatrix} \;\Rightarrow\; \mathbf{z} = \begin{bmatrix} 0.5\cdot 2 + 0.8\cdot(-1) + (-0.3)\cdot 3 + 0.4 \\ 1\cdot 2 + 0\cdot(-1) + 1\cdot 3 - 1 \end{bmatrix} = \begin{bmatrix} -0.3 \\ 4 \end{bmatrix}$$
  第一行算出的 $-0.3$ 正是本题的结果；$2 \times 3$ 的矩阵把 $3$ 维输入变成了 $2$ 维输出。
* **转置 (Transpose)**：$\mathbf{A}^T$ 把矩阵的行与列互换，即 $(\mathbf{A}^T)_{ij} = A_{ji}$。本仓库默认向量是**列向量**（$n \times 1$），$\mathbf{x}^T$ 则是行向量（$1 \times n$），因此点积也可以写成矩阵乘法：$\mathbf{w}\cdot\mathbf{x} = \mathbf{w}^T\mathbf{x}$。矩阵乘矩阵的规则见 [Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)，转置的性质及其在反向传播中的作用见 [Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md)。

---

> **核心要点 (Key Takeaway)**:  
> **神经元的预激活值是输入的线性组合加偏置（仿射变换）：$z = \mathbf{w} \cdot \mathbf{x} + b = 1.0 - 0.8 - 0.9 + 0.4 = -0.3$。**
>
> 单独的线性组合只能画出平直的边界，多层纯线性层也会坍塌成一层；与非线性激活函数交替堆叠后，网络才能表示弯曲的边界与复杂的函数。通用函数近似定理只保证足够宽的网络存在合适的权重，不保证训练能找到它们，也不保证泛化。
