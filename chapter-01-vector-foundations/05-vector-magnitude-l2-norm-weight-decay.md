# 向量模长：L2 范数与训练稳定性 (Vector Magnitude: L2 Norm and Training Stability)

在掌握了向量的各种运算后，我们现在需要学习如何衡量一个向量的“大小”。在机器学习和深度学习中，这通常通过 **L2 范数 (L2 Norm)** 来实现。

理解 L2 范数不仅是数学上的基本要求，更是理解**权重衰减 (Weight Decay)** 和**防止梯度爆炸 (Exploding Gradients)** 等现代深度学习优化技术的基石。

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: $\mathbf{v}, \mathbf{w}$
- **L2 范数 (L2 Norm)**: $\|\mathbf{v}\|_2$，表示向量 $\mathbf{v}$ 的欧几里得长度 (Euclidean length)。
- **平方和 (Sum of Squares)**: $\sum_{i=1}^{n} v_i^2$
- **欧几里得距离 (Euclidean Distance)**: 两个点之间通过 L2 范数定义的距离。

---

## 实践练习 (Problem 5)

### 计算向量的模长 (Find Vector Magnitude)

**难度等级**: Beginner (初学者)  
**核心概念**: 计算向量的欧几里得长度 (Computing the Euclidean length)。

#### 问题描述 (Problem Statement)

计算以下两个向量的 L2 范数：
1. 一个神经元的权重向量 $\mathbf{w} = [3, 4]$。
2. 一个三维向量 $\mathbf{v} = [1, -2, 2]$。

#### 给定数值 (Given Values)
$\mathbf{w} = [3, 4], \quad \mathbf{v} = [1, -2, 2]$

---

#### 逐步解析 (Step-by-Step Solution)

**1. 计算权重向量 $\mathbf{w}$ 的 L2 范数:**
*   公式: $\|\mathbf{w}\|_2 = \sqrt{w_1^2 + w_2^2}$
*   计算: $\|\mathbf{w}\|_2 = \sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25}$
*   **结果**: $\|\mathbf{w}\|_2 = 5$

**2. 计算向量 $\mathbf{v}$ 的 L2 范数:**
*   公式: $\|\mathbf{v}\|_2 = \sqrt{v_1^2 + v_2^2 + v_3^2}$
*   计算: $\|\mathbf{v}\|_2 = \sqrt{1^2 + (-2)^2 + 2^2} = \sqrt{1 + 4 + 4} = \sqrt{9}$
*   **结果**: $\|\mathbf{v}\|_2 = 3$

---

> **核心要点 (Key Takeaway)**:  
> **L2 范数衡量的是权重的整体强度 (Overall Weight Magnitude)。** 
> 
> 在深度学习训练中，如果权重的 L2 范数变得过大，信号与梯度在层层传递中更容易被放大，这是**梯度爆炸 (Exploding Gradients)** 等数值不稳定现象的诱因之一。
> 
> 这也是优化中常使用 **L2 权重衰减 (L2 Weight Decay)** 的原因之一：它对权重的 L2 范数施加惩罚，迫使模型在学习特征的同时尽量保持权重较小。它的主要作用是限制模型复杂度、提升泛化能力（见 [Problem 9](./09-comparing-l1-and-l2-norms.md)），同时也有助于控制权重尺度；而梯度爆炸通常还需要配合合适的初始化、归一化与梯度裁剪等手段来缓解。
