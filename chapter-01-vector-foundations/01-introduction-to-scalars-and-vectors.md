# 标量与向量：神经网络的基础 (Scalars and Vectors: The Foundation of Neural Networks)

神经网络 (Neural Network) 处理的一切数据，无论是图像中的像素 (Pixel)、单词的词嵌入 (Word Embedding) 还是传感器的读数，最终都表示为数字。这些数字有两种最基本的组织形式：单独的一个数，称为**标量 (Scalar)**；按固定顺序排成一组的数，称为**向量 (Vector)**。

本题跟踪一个人工神经元 (Artificial Neuron) 的一次计算，把其中出现的每个量归类为标量或向量。分类本身不难，但它对应着写代码时随时要回答的问题：这个量的**形状 (Shape)** 是什么，能不能和另一个量直接相加或相乘？后续各题中的向量加法、点积与范数，都从这里出发。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 标量与向量

* **标量**：单独的一个实数，如 $0.5$、$-3$。它只有大小和正负号。
* **向量**：$n$ 个实数按固定顺序排成的一组，如 $\mathbf{x} = [3, -1, 4]$。第 $i$ 个数称为第 $i$ 个**分量 (Component)**，记作 $x_i$；分量的个数 $n$ 称为向量的**维度 (Dimension)**。写作 $\mathbf{x} \in \mathbb{R}^n$，其中 $\mathbb{R}$ 表示全体实数，$\mathbb{R}^n$ 表示全体由 $n$ 个实数组成的向量。
* **顺序有意义**：$[3, -1, 4]$ 与 $[4, -1, 3]$ 是两个不同的向量。在神经网络中，同一个位置总是代表同一个特征，例如第 $1$ 个分量是温度、第 $2$ 个分量是湿度。
* **两种看法**：向量既可以看作空间中的一个**点**，坐标就是各个分量（[Problem 8](./08-feature-space-data-points-as-vectors.md) 称为特征空间中的数据点）；也可以看作从原点指向这个点的**箭头**，有方向和长度。二维、三维的向量能画出来，神经网络中常见的几百、几千维向量画不出来，但加法、长度、夹角等运算规则完全相同。
* **向量的分量是标量**：$x_2 = -1$ 是一个标量。“是标量还是向量”问的是**这个量整体**是一个数还是一组数。

### 2. 一个人工神经元在算什么

一个神经元接收输入向量 $\mathbf{x}$，用自己的权重向量 $\mathbf{w}$（与 $\mathbf{x}$ 同维度）和偏置 $b$ 依次计算：

$$z = \mathbf{w}\cdot\mathbf{x} + b = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b, \qquad a = \sigma(z)$$

* **点积 (Dot Product)** $\mathbf{w}\cdot\mathbf{x}$：两个同维度向量的对应分量相乘，再全部相加，结果是一个标量。这里先记住这个算法，它的几何意义见 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)，它在神经元中的角色见 [Problem 12](./12-linear-combination-neuron-input.md)。
* **预激活值 (Pre-activation)** $z$：加权求和再加上偏置的结果。偏置让神经元在输入全为 $0$ 时也能有非零的输出。
* **激活函数 (Activation Function)** $\sigma$：作用在 $z$ 上的非线性函数，输出**激活值 (Activation)** $a$。本题用 **Sigmoid** 函数
  $$\sigma(z) = \frac{1}{1 + e^{-z}}$$
  其中 $e \approx 2.718$ 是自然常数。它把任意实数压缩到 $(0, 1)$ 之间：$z = 0$ 时 $a = 0.5$，$z$ 越大，$a$ 越接近 $1$。

数据从输入出发，经过 $z$、$a$ 一路算到输出，这个过程称为**前向传播 (Forward Pass)**。

### 3. 训练：学习率在哪里出现

前向传播只负责算出结果。**训练 (Training)** 还要根据结果的好坏调整参数：先用**损失函数 (Loss Function)** 把预测与目标的差距概括成一个标量 $L$，再用**反向传播 (Backpropagation)** 算出 $L$ 对每个参数的**梯度 (Gradient)**，最后沿梯度的反方向更新参数（详见 [反向传播入门](../ai-primers/backpropagation.md)）：

$$\mathbf{w} \leftarrow \mathbf{w} - \eta\,\mathbf{g}$$

其中梯度 $\mathbf{g}$ 与 $\mathbf{w}$ 同形状，指示每个权重该往哪个方向调整；偏置 $b$ 也按同样的方式更新。**学习率 (Learning Rate)** $\eta$ 决定每一步走多远。它只出现在参数更新这一步，不参与前向传播：同一个神经元换一个学习率，算出的 $z$ 与 $a$ 完全不变。像 $\eta$ 这样由人事先设定、不被训练改变的量称为**超参数 (Hyperparameter)**；$\mathbf{w}$、$b$ 这样由训练学出来的量称为**参数 (Parameter)**，训练结束时参数的取值就是常说的“学到的权重”。$z$、$a$ 这类中间结果统称**激活值 (Activations)**，它们既不是参数也不是超参数：每来一个输入就重新算一次，不保存在模型里（训练时会暂存到反向传播用完，见 [反向传播入门](../ai-primers/backpropagation.md) §4.2）。

---

## 数学符号说明 (Notation)

- **标量 (Scalars)**: 普通（非粗体）字母，如 $b, z, a, \eta$，以及向量的单个分量 $x_i, w_i$
- **向量 (Vectors)**: 粗体小写字母，如 $\mathbf{x}, \mathbf{w}$
- **矩阵 (Matrices)**: 粗体大写字母，如 $\mathbf{W}$（从 [Problem 12](./12-linear-combination-neuron-input.md) 开始使用，第 3 章系统讲解）
- **维度 (Dimension)**: 向量所含分量的个数；$\mathbf{x} \in \mathbb{R}^n$ 表示 $\mathbf{x}$ 由 $n$ 个实数组成
- **点积 (Dot Product)**: $\mathbf{w}\cdot\mathbf{x} = \sum_{i=1}^{n} w_i x_i$，结果是标量（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）
- **Sigmoid 函数 (Sigmoid Function)**: $\sigma(z) = 1/(1 + e^{-z})$
- **学习率 (Learning Rate)**: $\eta$，只用于参数更新

---

## 实践练习 (Problem 1)

### 识别神经网络信号中的标量与向量 (Identify Scalars vs. Vectors in a Neural Signal)

**难度等级**: Beginner (初学者)  
**核心概念**: 区分神经网络中的标量 (Scalar) 与向量 (Vector)

#### 问题描述 (Problem Statement)

一个人工神经元在一次前向传播中用到并算出了以下数据；训练时用来更新它的参数的学习率也一并列出：

*   **偏置 (Bias)** $b = 0.5$
*   **输入 (Input)** $\mathbf{x} = [3, -1, 4]$
*   **权重 (Weights)** $\mathbf{w} = [0.2, -0.3, 0.7]$
*   **预激活值 (Pre-activation)** $z = 4.2$
*   **激活值 (Activation)** $a \approx 0.985$（激活函数为 Sigmoid）
*   **学习率 (Learning Rate)** $\eta = 0.01$（只在训练的参数更新中使用）

**任务**: 把每一项归类为标量或向量，并说明理由。

#### 给定数值 (Given Values)

$$b = 0.5, \quad \mathbf{x} = [3, -1, 4], \quad \mathbf{w} = [0.2, -0.3, 0.7], \quad z = 4.2, \quad a \approx 0.985, \quad \eta = 0.01$$

#### 神经元计算示意图 (Neuron Computation Diagram)

```text
  x = [3, -1, 4]         --+
                           +--> w.x = 3.7 --> z = 3.7 + 0.5 = 4.2 --> a = sigmoid(4.2) = 0.985
  w = [0.2, -0.3, 0.7]   --+

  update (training only):  w <- w - eta * g,   eta = 0.01
```

最后一行是训练时的参数更新，不在前向传播的路径上。

---

#### 逐步解析 (Step-by-Step Solution)

判断依据只有一条：这个量整体是**一个数**，还是**一组有序的数**。

**Step 1: 偏置 $b = 0.5$**

一个数，在加权求和之后把结果整体平移 $0.5$ $\rightarrow$ **标量**。

**Step 2: 输入 $\mathbf{x} = [3, -1, 4]$**

三个有序的数，每个分量是一个输入特征 $\rightarrow$ **向量**，$\mathbf{x} \in \mathbb{R}^3$。

**Step 3: 权重 $\mathbf{w} = [0.2, -0.3, 0.7]$**

三个有序的数，与 $\mathbf{x}$ 的分量一一对应（$w_i$ 乘以 $x_i$），所以维度必须与 $\mathbf{x}$ 相同 $\rightarrow$ **向量**，$\mathbf{w} \in \mathbb{R}^3$。

**Step 4: 预激活值 $z = 4.2$**

先验证给定的数值：

$$\mathbf{w}\cdot\mathbf{x} = 0.2 \times 3 + (-0.3) \times (-1) + 0.7 \times 4 = 0.6 + 0.3 + 2.8 = 3.7$$

$$z = \mathbf{w}\cdot\mathbf{x} + b = 3.7 + 0.5 = 4.2$$

两个向量的点积是一个数，再加上一个数，结果仍是一个数 $\rightarrow$ **标量**。

**Step 5: 激活值 $a \approx 0.985$**

$$a = \sigma(4.2) = \frac{1}{1 + e^{-4.2}} \approx \frac{1}{1 + 0.0150} \approx 0.985$$

Sigmoid 把一个数映射为一个数 $\rightarrow$ **标量**。

**Step 6: 学习率 $\eta = 0.01$**

一个数 $\rightarrow$ **标量**。它没有出现在 Step 4、Step 5 的计算中，只在训练时缩放梯度、决定参数更新的步长（概念入门 §3），是一个超参数。

**Step 7: 汇总**

| 量 | 类型 | NumPy 形状 | 角色 |
| --- | --- | --- | --- |
| $b = 0.5$ | 标量 | `()` | 参数 |
| $\mathbf{x} = [3, -1, 4]$ | 向量 | `(3,)` | 输入数据 |
| $\mathbf{w} = [0.2, -0.3, 0.7]$ | 向量 | `(3,)` | 参数 |
| $z = 4.2$ | 标量 | `()` | 中间结果 |
| $a \approx 0.985$ | 标量 | `()` | 神经元的输出 |
| $\eta = 0.01$ | 标量 | `()` | 超参数，只用于训练 |

共 **4 个标量**（$b, z, a, \eta$）和 **2 个向量**（$\mathbf{x}, \mathbf{w}$）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 是标量还是向量，取决于看多大的范围

本题只看一个神经元。把 $m$ 个神经元并排组成一**层 (Layer)**，再一次处理一批 $B$ 个样本，同样的量会依次“升一级”：

| 量 | 单个神经元、单个样本 | 一层 $m$ 个神经元、单个样本 | 一层、一批 $B$ 个样本 |
| --- | --- | --- | --- |
| 输入 | 向量 $\mathbf{x} \in \mathbb{R}^n$ | 向量 $\mathbf{x} \in \mathbb{R}^n$（各神经元共用） | 矩阵，$B$ 行 $n$ 列，每行一个样本 |
| 权重 | 向量 $\mathbf{w} \in \mathbb{R}^n$ | 矩阵 $\mathbf{W}$，$m$ 行 $n$ 列，每行一个神经元的 $\mathbf{w}$ | 同左 |
| 偏置 | 标量 $b$ | 向量 $\mathbf{b} \in \mathbb{R}^m$ | 同左 |
| 预激活值、激活值 | 标量 $z, a$ | 向量 $\mathbf{z}, \mathbf{a} \in \mathbb{R}^m$ | 矩阵，$B$ 行 $m$ 列 |
| 学习率 | 标量 $\eta$ | 标量 $\eta$ | 标量 $\eta$ |

* 一层的计算 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 见 [Problem 12](./12-linear-combination-neuron-input.md) AI 拓展 §3，矩阵运算在[第 3 章](../chapter-03-matrix-multiplication/README.md)系统展开。
* 学习率始终是一个标量。Adam 等自适应优化器会给每个参数算出不同的实际步长，但人设定的学习率本身仍是一个数。

### 2. 张量：标量、向量与矩阵的统一说法

深度学习框架（NumPy、PyTorch 等）把这些对象统称为**张量 (Tensor)**，用**轴的个数 (ndim)** 区分：

* $0$ 个轴：标量，形状 `()`；
* $1$ 个轴：向量，形状 `(n,)`；
* $2$ 个轴：矩阵，形状 `(m, n)`；
* $3$ 个轴：例如一张彩色图像，每个像素有红、绿、蓝 $3$ 个通道（[Problem 10](./10-plotting-3d-input-vectors.md)、[CNN 入门](../ai-primers/convolutional-neural-networks.md)）；一批图像再多一个轴。

**损失必须是一个标量**。训练要让“一个数”变小，梯度也是相对于这个数来求的；模型如果有多个损失项，要先加权求和成一个标量再做反向传播。在 PyTorch 中，对一个非标量的张量直接调用 `.backward()`（不传入 `gradient` 参数）会报错。

### 3. 代码实现与数值细节

```python
import numpy as np

x = np.array([3.0, -1.0, 4.0])
w = np.array([0.2, -0.3, 0.7])
b, eta = 0.5, 0.01

z = w @ x + b                    # 点积，再加偏置
a = 1 / (1 + np.exp(-z))         # Sigmoid
print(x.shape, w.shape, np.shape(z), np.shape(a))
print(round(z, 4), round(a, 4))
# (3,) (3,) () ()
# 4.2 0.9852
```

* **“维度”有两种含义**：数学上 $\mathbf{x} \in \mathbb{R}^3$ 是**三维向量**，指它有 $3$ 个分量，对应形状中的数字 `3`；NumPy 中 `x.ndim` 等于 `1`，说它是**一维数组 (1-D Array)**，指它只有一个轴，对应形状元组的长度。“一维数组”与“三维向量”说的是同一个对象。
* **`(3,)`、`(1, 3)`、`(3, 1)` 是三种不同的形状**：后两个是只有一行或一列的矩阵（$2$ 个轴）。它们与 `(3,)` 混合运算时会触发**广播 (Broadcasting)**，可能悄悄得到意料之外的形状（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §3）。
* **只含一个数的数组也要分清**：`np.array(0.5)` 的形状是 `()`，是标量；`np.array([0.5])` 的形状是 `(1,)`，是只有一个分量的向量。

### 4. 常见误区 (Common Pitfalls)

* **把正负号当作判断依据**：$-0.3$ 有正负之分，但它是一个数，仍是标量。
* **以为由向量算出来的量也是向量**：点积把两个向量变成一个标量（Step 4）。

---

> **核心要点 (Key Takeaway)**:  
> **本题有 4 个标量（$b = 0.5$、$z = 4.2$、$a \approx 0.985$、$\eta = 0.01$）和 2 个向量（$\mathbf{x}, \mathbf{w} \in \mathbb{R}^3$）：判断依据是这个量整体是一个数，还是一组有序的数。**
>
> 在代码中，这个区别就是张量的形状：`()` 与 `(3,)`。它还取决于看多大的范围：单个神经元的偏置是标量，一层神经元的偏置就是向量。学习率是训练用的超参数，不参与前向传播。
