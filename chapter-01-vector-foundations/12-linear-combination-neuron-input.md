# 线性组合与神经元输入：加权求和与神经网络的基石 (Linear Combination and Neuron Input: Weighted Sums as the Foundation of Neural Networks)

在前面的章节中，我们依次学习了标量与向量的基本区分（[Problem 1](./01-introduction-to-scalars-and-vectors.md)）、向量加法（[Problem 2](./02-vector-addition-combining-signals.md)）以及标量乘法对信号的放大与翻转（[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)）。现在，我们将这些原子操作组装在一起，拼出**神经网络中每一个人工神经元的核心计算引擎**。

无论是拥有百亿参数的大语言模型，还是视觉识别里的卷积神经网络，其最底层的计算单元都在做同一件事：**对输入特征做线性组合（加权求和）并加上偏置**。

---

## 核心概念入门 (Conceptual Bridge)

在计算之前，先把握理解神经元核心运算必需的两个基本概念：

### 1. 什么是线性组合 (Linear Combination)？
* **生活例子**：计算一门课程的期末总评成绩时，老师会规定：`总评 = 平时作业 × 0.2 + 期中考试 × 0.3 + 期末考试 × 0.5`。把多个不同指标分别乘以各自的权重系数，再把结果相加，这就是最经典的线性组合。
* **AI 中的意义**：一个神经元接收多个输入特征 $x_1, x_2, \ldots, x_n$，并为每个输入分配一个可学习的权重 $w_1, w_2, \ldots, w_n$。将这些加权后的信号汇总求和，数学上等价于权重向量 $\mathbf{w}$ 与输入向量 $\mathbf{x}$ 的**点积 (Dot Product)**：$\sum w_i x_i = \mathbf{w} \cdot \mathbf{x}$。

### 2. 为什么加权求和之后还要加上一个“偏置 $b$ (Bias)”？
* **生活例子**：如果把神经元的激活阈值比作开关起跳的“门槛”，没有偏置就意味着即使外界没有任何输入（全零信号 $\mathbf{x}=\mathbf{0}$），计算结果也死死卡在 $0$。加上偏置 $b$，相当于允许神经元调节自身的敏感度或默认基准线（例如 $b > 0$ 代表更容易被激活，$b < 0$ 代表需要更强的证据才肯触发）。
* **数学称呼**：纯粹的 $\mathbf{w} \cdot \mathbf{x}$ 叫线性组合，加上常数平移项 $b$ 后的完整形式 $z = \mathbf{w} \cdot \mathbf{x} + b$ 在数学上严谨地称为**仿射变换 (Affine Transformation)**。

---

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **输入向量 (Input Vector)**: $\mathbf{x} = [x_1, x_2, \ldots, x_n]^T \in \mathbb{R}^n$
- **权重向量 (Weight Vector)**: $\mathbf{w} = [w_1, w_2, \ldots, w_n]^T \in \mathbb{R}^n$
- **偏置 (Bias)**: $b \in \mathbb{R}$（标量偏移量）
- **预激活输出 (Pre-activation Output / Logit)**: $z = \mathbf{w} \cdot \mathbf{x} + b = \sum_{i=1}^{n} w_i x_i + b$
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
   x1 =  2  -----( × w1 =  0.5 )----> +1.0 \
                                            \
   x2 = -1  -----( × w2 =  0.8 )----> -0.8 --+--> ( Σ + b ) ---> z = -0.3 ---> [ σ(z) ]
                                            /        ^
   x3 =  3  -----( × w3 = -0.3 )----> -0.9 /         |
                                                  b = +0.4
```

* 左列的 $x_1, x_2, x_3$ 是**输入信号**，经过括号中的**权重缩放**（乘以 $w_i$）得到三项 $w_ix_i$：$+1.0$、$-0.8$、$-0.9$；
* 三项在 `( Σ + b )` 处**汇总求和并加上偏置** $b = 0.4$，得到 $z = -0.3$；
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

完成了单个神经元的线性组合计算后，我们可以进一步理解这组简单公式如何支撑起整个现代深度学习大厦：

### 1. 剖析每一项的物理含义：正激励 vs. 负抑制
观察上面算出的三个乘积项，正负号直接决定了每个输入特征对神经元最终决策的投票方向：
* **$w_1 x_1 = +1.0$**：正权重乘以正输入，提供了强烈的**正向激励（支持激活）**。
* **$w_2 x_2 = -0.8$**：正权重乘以负输入，结果转负，产生了**抑制效应**。
* **$w_3 x_3 = -0.9$**：虽然输入 $x_3 = 3$ 很大，但权重 $w_3 = -0.3$ 为负数（如 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) 中的方向翻转），将强正信号反转为了强抑制项，拉低了总分。
* **偏置 $b = +0.4$**：将总和从 $-0.7$ 向上拉升了 $0.4$，最终得到 $z = -0.3$。

### 2. 为什么光有线性组合不够，必须配合“非线性激活函数”？
在上面计算出 $z = -0.3$ 后，神经元通常会再经过一个**非线性激活函数** $\sigma(z)$。常见的三类激活函数各有分工：
* **Sigmoid** ($\frac{1}{1+e^{-z}}$)：将数值压缩到 $(0, 1)$ 区间，适合输出二分类概率（本题 $z = -0.3$ 对应输出 $\approx 0.4256$；Sigmoid 的完整计算与性质见 [Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）；但当 $|z|$ 较大时曲线趋于平坦（梯度接近 $0$），深层训练易出现梯度消失。
* **ReLU** ($\max(0, z)$)：负数截断归零、正数原样放行（本题 $z = -0.3 < 0$ 输出 $0$）。计算极快且正半轴不会饱和，是 CNN 等网络的标准配置。
* **GELU**：ReLU 的“圆滑升级版”，在零点附近呈平滑过渡曲线，被 BERT、GPT 系列等 Transformer 模型广泛采用（LLaMA 等较新的模型则常用 SwiGLU 等门控变体）。

**为什么不能省略激活函数？——“线性坍塌”现象：**
假如两层神经网络都不加激活函数，第一层算 $\mathbf{h} = \mathbf{W}_1 \mathbf{x} + \mathbf{b}_1$，第二层再算 $\mathbf{y} = \mathbf{W}_2 \mathbf{h} + \mathbf{b}_2$，代数展开后会发现：

$$\mathbf{y} = \mathbf{W}_2(\mathbf{W}_1 \mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = \underbrace{(\mathbf{W}_2\mathbf{W}_1)}_{\mathbf{W}_{\text{new}}}\mathbf{x} + \underbrace{(\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)}_{\mathbf{b}_{\text{new}}}$$

这意味着：**无论你堆叠 100 层还是 1000 层纯线性组合，数学上永远等价于仅仅 1 层的线性模型！**（用 XOR 这个直线分不开的例子说明激活函数与偏置为何缺一不可，见 [AI 背景知识：神经元为什么这样计算](../ai-primers/neuron-forward-pass.md)。） 只有引入非线性激活函数将直线“折弯”，再把成百上千个不同朝向和折点的折线拼接叠加——就像用无数根短直木棍能拼出一个完美的圆弧一样——神经网络才能以任意精度拟合复杂的现实规律（即**通用函数近似定理, Universal Approximation Theorem**）。

### 3. 几何与矩阵视角：从单神经元到整层神经网络

#### ① 几何视角：超平面切割器与法向量
在三维特征空间中，令预激活值为零的方程 $\mathbf{w} \cdot \mathbf{x} + b = 0$ 正好定义了空间中的一张**超平面 (Hyperplane)**（2D 下是一条直线，3D 下是一个平面）：
* **为什么 $\mathbf{w}$ 一定是平面的“法向量”？** 在平面上任取两点 $\mathbf{x}_A$ 和 $\mathbf{x}_B$，两式相减得到 $\mathbf{w} \cdot (\mathbf{x}_A - \mathbf{x}_B) = 0$。由于 $\mathbf{x}_A - \mathbf{x}_B$ 是平面的任意切向线段，点积为 $0$ 证明 $\mathbf{w}$ 垂直于平面内的每一条线，像一根垂直插在玻璃板上的棍子决定了整块平面的朝向；
* 偏置 $b$ 决定这张平面**平移到哪里**。更精确地，点 $\mathbf{x}$ 到超平面的**有符号距离 (Signed Distance)** 为
  $$d(\mathbf{x}) = \frac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$$
  推导用的正是 [Problem 11](./11-vector-projection-decomposing-signals.md) 的标量投影：在平面上任取一点 $\mathbf{x}_0$（满足 $\mathbf{w}\cdot\mathbf{x}_0 = -b$），$\mathbf{x}$ 到平面的距离就是 $\mathbf{x} - \mathbf{x}_0$ 在法向量 $\mathbf{w}$ 方向上的投影长度：$\dfrac{\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}_0)}{\|\mathbf{w}\|} = \dfrac{\mathbf{w}\cdot\mathbf{x} + b}{\|\mathbf{w}\|}$。
  * 原点到平面的距离是 $|b|/\|\mathbf{w}\|$，所以 $b$ 本身并不是距离，还要除以 $\|\mathbf{w}\|$；
  * 本题 $\|\mathbf{w}\| = \sqrt{0.25 + 0.64 + 0.09} = \sqrt{0.98} \approx 0.990$：输入点的有符号距离为 $-0.3/0.990 \approx -0.303$（位于 $z < 0$ 一侧），原点到平面的距离为 $0.4/0.990 \approx 0.404$；
  * 预激活值 $z$ 只有在 $\|\mathbf{w}\| = 1$ 时才等于几何距离。把 $\mathbf{w}$、$b$ 同时乘以 $2$，$z$ 翻倍，但平面和距离都不变。这也是支持向量机 (SVM) 要用 $\|\mathbf{w}\|$ 来定义间隔 (Margin) 的原因。
* 它将空间划为两半：一侧满足 $z > 0$，另一侧满足 $z < 0$，这就是分类模型切分样本的几何原理（呼应 [Problem 8](./08-feature-space-data-points-as-vectors.md)）。

#### ② 工程视角：从向量点积升级为矩阵乘法
* **单个神经元**：执行一次点积 $z = \mathbf{w} \cdot \mathbf{x} + b$；
* **一整层（$m$ 个神经元）**：只需把 $m$ 个神经元的权重向量按行叠成一个二维权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$，整层网络对输入的并行计算就浓缩成了深度学习中最经典的公式：
  $$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$$
  甚至我们在 [Problem 10](./10-plotting-3d-input-vectors.md) 中见过的 **CNN 卷积核滑动点积**，本质上也是将局部像素展开成向量后进行的线性组合计算！
* **矩阵乘向量的规则（补充）**：输出的第 $i$ 个分量，就是 $\mathbf{W}$ 的第 $i$ **行**与 $\mathbf{x}$ 的点积：$z_i = \mathbf{W}_{i,:}\cdot\mathbf{x} + b_i$。形状必须对齐：$(m \times n)$ 的矩阵乘以 $n$ 维向量，得到 $m$ 维向量（中间的 $n$ 必须相等）。例如在本题的神经元之外，再加一个权重为 $[1, 0, 1]$、偏置为 $-1$ 的神经元：
  $$\mathbf{W} = \begin{bmatrix} 0.5 & 0.8 & -0.3 \\ 1 & 0 & 1 \end{bmatrix},\quad \mathbf{x} = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix},\quad \mathbf{b} = \begin{bmatrix} 0.4 \\ -1 \end{bmatrix} \;\Rightarrow\; \mathbf{z} = \begin{bmatrix} 0.5\cdot 2 + 0.8\cdot(-1) + (-0.3)\cdot 3 + 0.4 \\ 1\cdot 2 + 0\cdot(-1) + 1\cdot 3 - 1 \end{bmatrix} = \begin{bmatrix} -0.3 \\ 4 \end{bmatrix}$$
  第一行算出的 $-0.3$ 正是本题的结果；$2 \times 3$ 的矩阵把 $3$ 维输入变成了 $2$ 维输出。
* **转置 (Transpose)**：$\mathbf{A}^T$ 把矩阵的行与列互换，即 $(\mathbf{A}^T)_{ij} = A_{ji}$。本仓库默认向量是**列向量**（$n \times 1$），$\mathbf{x}^T$ 则是行向量（$1 \times n$），因此点积也可以写成矩阵乘法：$\mathbf{w}\cdot\mathbf{x} = \mathbf{w}^T\mathbf{x}$。矩阵的更多运算规则（矩阵乘矩阵、逆矩阵等）将在后续章节系统讲解。

### 4. 术语加油站 (Terminology Glossary)
* **预激活值 / Logit (Pre-activation / Logit)**：在 PyTorch 或大语言模型文档中高频出现的 `logits`，本质上就是神经元经过线性组合加偏置后、**尚未送入 Sigmoid 或 Softmax 转成概率之前的原始未归一化分数 $z = \mathbf{w}\cdot\mathbf{x} + b$**（取值范围为 $(-\infty, +\infty)$）。
* **线性变换 (Linear Transformation) vs. 仿射变换 (Affine Transformation)**：严格的“线性变换”（$\mathbf{w}\cdot\mathbf{x}$）必须保证原点不动（输入 $\mathbf{0}$ 必输出 $\mathbf{0}$），分割平面永远被锁死在原点上；加上偏置 $+ b$ 变成“仿射变换”后，允许平面脱离原点自由平移，大幅解放了模型的拟合自由度。

---

> **核心要点 (Key Takeaway)**:  
> **每一个人工神经元都在执行一次“线性组合加偏置”（仿射变换）：$z = \mathbf{w} \cdot \mathbf{x} + b$。**
>
> 单独的线性组合只能在空间中画出平直的边界；但当它与**非线性激活函数**结合并层层堆叠时，便赋予了神经网络拟合任意复杂函数与现实世界规律的强大表达能力。
