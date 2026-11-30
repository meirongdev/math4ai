# 向量减法：测量特征空间的位移 (Vector Subtraction: Measuring Displacement in Feature Space)

在掌握了向量加法之后，我们接下来学习向量减法。如果说向量加法是关于“融合”与“组合”，那么向量减法则是关于“差异”与“距离”的。

在机器学习中，我们经常需要在**特征空间 (Feature Space)** 中比较两个样本点之间的位置关系。向量减法正是实现这一目标的核心工具。

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: $\mathbf{p}, \mathbf{q}, \mathbf{d}$
- **分量 (Components)**: $p_i, q_i, d_i$ (其中 $i$ 代表向量中的第 $i$ 个位置)
- **位移向量 (Displacement Vector)**: $\mathbf{d} = \mathbf{p} - \mathbf{q}$
- **元素级运算 (Element-wise Operation)**: 指对两个相同维度的向量，对应位置的分量分别进行减法运算。

---

## 实践练习 (Problem 3)

### 减去特征向量：计算位移 (Subtract Feature Vectors: Compute Displacement)

**难度等级**: Beginner (初学者)  
**核心概念**: 将向量减法视为测量数据点之间位移 (Displacement) 的手段。

#### 问题描述 (Problem Statement)

在**特征空间 (Feature Space)** 中，有两个点：
*   **点 A** 的坐标为 $\mathbf{p} = [7, 3]$
*   **点 B** 的坐标为 $\mathbf{q} = [2, 8]$

**任务**: 
1. 计算从点 B 指向点 A 的位移向量 $\mathbf{d} = \mathbf{p} - \mathbf{q}$。
2. 计算反向位移向量 $\mathbf{d}' = \mathbf{q} - \mathbf{p}$。

#### 给定数值 (Given Values)
$\mathbf{p} = [7, 3], \quad \mathbf{q} = [2, 8]$

---

#### 逐步解析 (Step-by-Step Solution)

向量减法可以通过对相应位置的分量进行逐元素减法来实现。

**1. 计算从 B 指向 A 的位移 $\mathbf{d} = \mathbf{p} - \mathbf{q}$:**
*   第一个分量: $d_1 = p_1 - q_1 = 7 - 2 = 5$
*   第二个分量: $d_2 = p_2 - q_2 = 3 - 8 = -5$
*   **结果**: $\mathbf{d} = [5, -5]$

**2. 计算反向位移 $\mathbf{d}' = \mathbf{q} - \mathbf{p}$:**
*   第一个分量: $d'_1 = q_1 - p_1 = 2 - 7 = -5$
*   第二个分量: $d'_2 = q_2 - p_2 = 8 - 3 = 5$
*   **结果**: $\mathbf{d}' = [-5, 5]$

**3. 观察规律 (Observation)**:
注意到 $\mathbf{d}' = -\mathbf{d}$。这两个向量具有相同的模长 (Magnitude)，但方向相反 (Opposite directions)。

**4. 几何意义（补充）：终点减起点**

$\mathbf{d} = \mathbf{p} - \mathbf{q}$ 是**从 $\mathbf{q}$ 的终点指向 $\mathbf{p}$ 的终点**的箭头，记法是“终点减起点”。用 [Problem 2](./02-vector-addition-combining-signals.md) 的首尾相接法则验证：从 B 出发，再走 $\mathbf{d}$，就到达 A：

$$\mathbf{q} + \mathbf{d} = [2, 8] + [5, -5] = [7, 3] = \mathbf{p} \checkmark$$

```text
  B (2, 8)
     ●
      ╲
       ╲  d = p − q = [5, −5]
        ╲
         ▼
          ● A (7, 3)
```

这个箭头的长度就是 A、B 两点之间的距离：$\|\mathbf{d}\| = \sqrt{5^2 + (-5)^2} = \sqrt{50} \approx 7.071$（L2 范数见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)，“距离 = 差向量的范数”见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md)）。

---

> **核心要点 (Key Takeaway)**:  
> 向量减法用于衡量**特征空间 (Feature Space)** 中的差异。这种运算广泛存在于神经网络的各个环节：
> * **损失计算 (Loss Computation)**：计算预测值与目标值之差 $\hat{y} - y$（常见的损失函数，如均方误差，是对这个差值取平方后再求平均）。
> * **嵌入比较 (Embedding Comparisons)**：计算两个 Embedding 向量的差值，再取其范数（距离）来衡量它们的差异；距离越小，通常说明语义越接近。
> * **误差梯度 (Error Gradients)**：它是计算梯度、优化权重时必不可少的数学基础。

