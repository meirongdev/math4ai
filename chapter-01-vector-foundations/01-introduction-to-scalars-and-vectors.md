# 标量与向量：神经网络的基础 (Scalars and Vectors: The Foundation of Neural Networks)

在神经网络 (Neural Network) 开始学习任何知识之前，它必须首先接收数据。这些数据主要以两种基本形式存在：**标量 (Scalars)** 和 **向量 (Vectors)**。

无论是图像中的像素 (Pixel)、单词的词嵌入 (Word Embedding) 还是传感器的读数，其本质要么是一个标量，要么是向量中的一个分量。

本章节旨在建立对这些基础对象的直觉。你将学习如何对向量进行加、减和缩放操作；如何使用不同的范数 (Norms) 计算长度；如何寻找向量间的夹角；如何将一个向量投影 (Project) 到另一个向量上；以及如何将向量分解为基分量 (Basis Components)。

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: 粗体小写，如 $\mathbf{x}, \mathbf{a}, \mathbf{b}, \mathbf{v}, \mathbf{w}$
- **标量 (Scalars)**: 普通字体，如 $\alpha, b, z$，以及向量的单个分量 $x_i, w_i$
- **矩阵 (Matrices)**: 粗体大写，如 $\mathbf{W}$（从 [Problem 12](./12-linear-combination-neuron-input.md) 开始使用）
- **维度 (Dimension)**: 向量所含分量的个数；$\mathbf{x} \in \mathbb{R}^n$ 表示 $\mathbf{x}$ 是由 $n$ 个实数组成的向量
- **L1 范数 (L1 Norm)**: $\|\mathbf{x}\|_1$
- **L2 范数 (L2 Norm)**: $\|\mathbf{x}\|_2$
- **单位向量 (Unit Vector)**: $\hat{\mathbf{u}}$
- **基向量 (Basis Vector)**: $\hat{\mathbf{e}}$
- **夹角 (Angle)**: $\theta$

---

## 实践练习 (Problem 1)

### 识别神经网络信号中的标量与向量 (Identify Scalars vs. Vectors in a Neural Signal)

**难度等级**: Beginner (初学者)  
**核心概念**: 区分神经网络中的标量 (Scalar) 与向量 (Vector) 概念。

#### 问题描述 (Problem Statement)

假设一个人工神经元 (Artificial Neuron) 在执行一次前向传播 (Forward Pass) 时接收到了以下数据：

*   **学习率 (Learning Rate, LR)** = $0.01$
*   **偏置 (Bias, $b$)** = $0.5$
*   **输入 (Input, $\mathbf{x}$)** = $[3, -1, 4]$
*   **权重 (Weights, $\mathbf{w}$)** = $[0.2, -0.3, 0.7]$
*   **预激活值 (Pre-activation, $z$)** = $4.2$
*   **激活值 (Activation, $a$)** = $0.985$（以 Sigmoid 为激活函数）

**任务**: 请将上述各项参数分类为“标量”或“向量”，并说明理由。

#### 给定数值 (Given Values)
`LR = 0.01, b = 0.5, x = [3, -1, 4], w = [0.2, -0.3, 0.7], z = 4.2, a = 0.985`

---

#### 逐步解析 (Step-by-Step Solution)

1.  **Learning rate (LR) = 0.01**: 这是一个单一的数字，没有方向性 $\rightarrow$ **标量 (Scalar)**
2.  **Bias (b) = 0.5**: 这是一个单一的数值，用于在加权和基础上进行偏移 $\rightarrow$ **标量 (Scalar)**
3.  **Input (x) = [3, -1, 4]**: 包含三个分量，具有大小和方向 $\rightarrow$ **向量 (Vector)**
4.  **Weights (w) = [0.2, -0.3, 0.7]**: 包含三个分量，与输入维度相对应 $\rightarrow$ **向量 (Vector)**
5.  **Pre-activation (z) = 4.2**: 由点积 (Dot Product) 与偏置相加得到：$z = \mathbf{w}\cdot\mathbf{x} + b = 0.2\times 3 + (-0.3)\times(-1) + 0.7\times 4 + 0.5 = 4.2$，是一个单一数值 $\rightarrow$ **标量 (Scalar)**
    > 这里先记住点积的算法：**两个同维度向量的对应分量相乘，再全部相加**，结果是一个标量。完整定义与几何意义见 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)，它在神经元中的角色见 [Problem 12](./12-linear-combination-neuron-input.md)。
6.  **Activation (a) = 0.985**: 通过激活函数 (Activation Function) 计算得到的单一数值（以 Sigmoid 为例，$a = \sigma(4.2) = \frac{1}{1+e^{-4.2}} \approx 0.985$）$\rightarrow$ **标量 (Scalar)**

**总结 (Summary)**: 本次运算中，共有 4 个标量 (LR, b, z, a) 和 2 个向量 (x, W)。

> **核心要点 (Key Takeaway)**:  
> 在神经网络中，诸如激活值 (Activations) 和损失值 (Losses) 之类的单个信号是 **标量 (Scalars)**，而输入 (Inputs) 和权重 (Weights) 的集合则是 **向量 (Vectors)**。理解这种区别是掌握深度学习中所有矩阵运算 (Matrix Operations) 的基石。
