# 向量加法：信号的汇聚 (Vector Addition: Combining Neural Signals)

在上一章中，我们学习了如何区分**标量 (Scalars)** 与 **向量 (Vectors)**。现在，我们将进入更进一步的步骤：学习如何对向量进行运算。

在神经网络中，最基础的操作之一就是将来自不同渠道的信息“融合”在一起。在数学上，这种融合是通过**向量加法 (Vector Addition)** 来实现的。

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b}, \mathbf{c}$
- **分量 (Components)**: $a_i, b_i, c_i$ (其中 $i$ 代表向量中的第 $i$ 个位置)
- **逐元素操作 (Element-wise Operation)**: 指对两个相同维度的向量，对应位置的分量分别进行运算。

---

## 实践练习 (Problem 2)

### 向量加法：合并两个神经元输入 (Add Two 1D Vectors Representing Neuron Inputs)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过向量加法实现来自多个来源的信号合并 (Vector addition as combining signals)。

#### 问题描述 (Problem Statement)

假设有两个传感器通道 (Sensor channels) 向一个神经网络提供数据：
*   第一个通道提供的向量 $\mathbf{a} = [2, 5, -1]$
*   第二个通道提供的向量 $\mathbf{b} = [4, -3, 6]$

**任务**: 请通过**逐元素相加 (Element-wise addition)** 计算合并后的输入向量 $\mathbf{c} = \mathbf{a} + \mathbf{b}$。

#### 给定数值 (Given Values)
$\mathbf{a} = [2, 5, -1], \quad \mathbf{b} = [4, -3, 6]$

---

#### 逐步解析 (Step-by-Step Solution)

向量加法的规则是：将两个向量相同位置的分量分别相加。

1.  **计算第一个分量**: $c_1 = a_1 + b_1 = 2 + 4 = 6$
2.  **计算第二个分量**: $c_2 = a_2 + b_2 = 5 + (-3) = 2$
3.  **计算第三个分量**: $c_3 = a_3 + b_3 = (-1) + 6 = 5$

**最终结果 (Result)**: $\mathbf{c} = [6, 2, 5]$

---

> **核心要点 (Key Takeaway)**:  
> 当多路同维度的信号（如多个传感器通道、残差连接、嵌入相加）汇聚到一起时，它们是通过**向量加法**合并的。这种**逐元素求和 (Element-wise summing)** 是神经网络中最基础的操作之一，它允许模型将来自不同特征或不同来源的信号在同一个维度上进行累加。注意：神经元内部对输入的“加权求和”是带权重的线性组合（见 [Problem 12](./12-linear-combination-neuron-input.md)）。
