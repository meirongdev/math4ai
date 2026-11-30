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

### 补充 1：范数的三条性质 (Norm Axioms)

L2 范数只是衡量向量“大小”的一种方式。数学上，任何满足下面三条性质的函数 $\|\cdot\|$ 都称为**范数 (Norm)**：

| 性质 | 表述 | 用本题 $\mathbf{w} = [3, 4]$ 验证 |
| --- | --- | --- |
| 正定性 (Positive Definiteness) | $\lVert\mathbf{v}\rVert \ge 0$，且 $\lVert\mathbf{v}\rVert = 0$ 当且仅当 $\mathbf{v} = \mathbf{0}$ | $\lVert\mathbf{w}\rVert_2 = 5 > 0$ |
| 齐次性 (Absolute Homogeneity) | $\lVert c\,\mathbf{v}\rVert = \lvert c\rvert\,\lVert\mathbf{v}\rVert$ | $\lVert 2\mathbf{w}\rVert_2 = \lVert[6, 8]\rVert_2 = 10 = 2 \times 5$（见 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)） |
| 三角不等式 (Triangle Inequality) | $\lVert\mathbf{a} + \mathbf{b}\rVert \le \lVert\mathbf{a}\rVert + \lVert\mathbf{b}\rVert$ | 取 $\mathbf{b} = [-3, 0]$：$\lVert\mathbf{w} + \mathbf{b}\rVert_2 = \lVert[0, 4]\rVert_2 = 4 \le 5 + 3$ |

* 后文的 **L1 范数**（[Problem 9](./09-comparing-l1-and-l2-norms.md)）与 **L∞ 范数**（[Problem 15](./15-which-vector-is-closer-to-the-origin.md)）也满足这三条，所以同样是范数；而“L0 范数”（非零分量的个数）不满足齐次性，只是借用了这个名字（见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md)）。
* L2 范数还可以用点积表示：$\|\mathbf{v}\|_2^2 = \mathbf{v}\cdot\mathbf{v}$（点积见 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

### 补充 2：梯度裁剪 (Gradient Clipping)

下面 Key Takeaway 提到的梯度裁剪，是 L2 范数的直接应用。先说明**梯度 (Gradient)**：它是损失函数对每个参数的偏导数排成的向量，与参数同形状，指示每个参数应该如何调整。导数、梯度与链式法则会在后续章节系统讲解，这里只需把梯度当作一个普通向量 $\mathbf{g}$。

**按范数裁剪 (Clip by Norm)**：设阈值 $c > 0$，

$$\mathbf{g} \leftarrow \begin{cases} \mathbf{g}, & \|\mathbf{g}\|_2 \le c \\[4pt] \dfrac{c}{\|\mathbf{g}\|_2}\,\mathbf{g}, & \|\mathbf{g}\|_2 > c \end{cases}$$

例如 $\mathbf{g} = [3, 4]$、$c = 1$：$\|\mathbf{g}\|_2 = 5 > 1$，裁剪后 $\mathbf{g} = \tfrac{1}{5}[3, 4] = [0.6, 0.8]$。**长度被压到 $c$，方向不变**，这正是 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 的归一化再乘以 $c$。PyTorch 的 `torch.nn.utils.clip_grad_norm_` 会把所有参数的梯度看作一个长向量来计算总 L2 范数，再按同一比例缩放，因此各参数梯度之间的相对比例保持不变。它限制的是单步更新的幅度，是缓解梯度爆炸的常用手段。

---

> **核心要点 (Key Takeaway)**:  
> **L2 范数衡量的是权重的整体强度 (Overall Weight Magnitude)。** 
> 
> 在深度学习训练中，如果权重的 L2 范数变得过大，信号与梯度在层层传递中更容易被放大，这是**梯度爆炸 (Exploding Gradients)** 等数值不稳定现象的诱因之一。
> 
> 这也是优化中常使用 **L2 权重衰减 (L2 Weight Decay)** 的原因之一：它对权重的 L2 范数施加惩罚，迫使模型在学习特征的同时尽量保持权重较小。它的主要作用是限制模型复杂度、提升泛化能力（见 [Problem 9](./09-comparing-l1-and-l2-norms.md)），同时也有助于控制权重尺度；而梯度爆炸通常还需要配合合适的初始化、归一化与梯度裁剪等手段来缓解。
