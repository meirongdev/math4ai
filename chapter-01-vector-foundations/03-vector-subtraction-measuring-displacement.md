# 向量减法：测量特征空间的位移 (Vector Subtraction: Measuring Displacement in Feature Space)

[Problem 2](./02-vector-addition-combining-signals.md) 用加法把信号合在一起；本题反过来，用**向量减法 (Vector Subtraction)** 比较两个向量：它们差在哪里、差多少。在**特征空间 (Feature Space)** 中，每个样本是一个点（[Problem 8](./08-feature-space-data-points-as-vectors.md)），两点之差就是从一个点指向另一个点的**位移向量 (Displacement Vector)**。

机器学习中到处都是“差”：预测与目标之差是误差，两个嵌入之差的长度是距离，参数更新前后之差是这一步的更新量。本题计算两点之间正、反两个方向的位移，并观察它们的关系。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 减法就是加上相反向量

把向量 $\mathbf{q}$ 的每个分量变号，得到它的**相反向量** $-\mathbf{q} = [-q_1, -q_2, \ldots, -q_n]$。向量减法定义为加上相反向量：

$$\mathbf{p} - \mathbf{q} = \mathbf{p} + (-\mathbf{q}) = [p_1 - q_1,\ p_2 - q_2,\ \ldots,\ p_n - q_n]$$

所以减法也是逐元素运算（[Problem 2](./02-vector-addition-combining-signals.md) 概念入门 §1），同样要求两个向量维度相同。与加法不同，**减法不满足交换律**：交换顺序后每个分量都变号，$\mathbf{q} - \mathbf{p} = -(\mathbf{p} - \mathbf{q})$。

### 2. 点与箭头：位置向量与位移向量

* **位置向量 (Position Vector)**：特征空间中的点 A 可以用从原点 $O$ 指向它的箭头 $\mathbf{p}$ 表示，坐标就是 $\mathbf{p}$ 的分量。
* **位移向量**：从点 B 走到点 A 的箭头是 $\mathbf{p} - \mathbf{q}$，口诀是**终点减起点**。由首尾相接法则（[Problem 2](./02-vector-addition-combining-signals.md) Step 5），从 B 出发再走 $\mathbf{p} - \mathbf{q}$，正好到达 A：$\mathbf{q} + (\mathbf{p} - \mathbf{q}) = \mathbf{p}$。
* **位移与原点的位置无关**：把两个点同时平移一个向量 $\mathbf{t}$，位移不变，$(\mathbf{p} + \mathbf{t}) - (\mathbf{q} + \mathbf{t}) = \mathbf{p} - \mathbf{q}$。位置向量依赖原点选在哪里，两点之间的位移和距离则不依赖。AI 拓展 §3 的“中心化”就利用了这一点。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{p}, \mathbf{q} \in \mathbb{R}^2$，分别是点 A、B 的位置向量
- **分量 (Components)**: $p_i, q_i, d_i$，$i$ 表示向量中的第 $i$ 个位置
- **位移向量 (Displacement Vector)**: $\mathbf{d} = \mathbf{p} - \mathbf{q}$（从 B 指向 A），$\mathbf{d}' = \mathbf{q} - \mathbf{p}$（从 A 指向 B）
- **相反向量 (Opposite Vector)**: $-\mathbf{d}$，每个分量变号
- **模长 (Magnitude)**: $\|\mathbf{d}\|$，位移的长度，即两点间的距离（计算方法见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）

---

## 实践练习 (Problem 3)

### 减去特征向量：计算位移 (Subtract Feature Vectors: Compute Displacement)

**难度等级**: Beginner (初学者)  
**核心概念**: 用向量减法测量数据点之间的位移 (Displacement)

#### 问题描述 (Problem Statement)

在特征空间中有两个点：

*   **点 A** 的坐标为 $\mathbf{p} = [7, 3]$
*   **点 B** 的坐标为 $\mathbf{q} = [2, 8]$

**任务**:

1. 计算从点 B 指向点 A 的位移向量 $\mathbf{d} = \mathbf{p} - \mathbf{q}$。
2. 计算反向位移向量 $\mathbf{d}' = \mathbf{q} - \mathbf{p}$。

#### 给定数值 (Given Values)

$$\mathbf{p} = [7, 3], \quad \mathbf{q} = [2, 8]$$

---

#### 逐步解析 (Step-by-Step Solution)

向量减法对相应位置的分量逐个相减。

**Step 1: 从 B 指向 A 的位移 $\mathbf{d} = \mathbf{p} - \mathbf{q}$**

*   第一个分量：$d_1 = p_1 - q_1 = 7 - 2 = 5$
*   第二个分量：$d_2 = p_2 - q_2 = 3 - 8 = -5$
*   **结果**：$\mathbf{d} = [5, -5]$

**Step 2: 反向位移 $\mathbf{d}' = \mathbf{q} - \mathbf{p}$**

*   第一个分量：$d'_1 = q_1 - p_1 = 2 - 7 = -5$
*   第二个分量：$d'_2 = q_2 - p_2 = 8 - 3 = 5$
*   **结果**：$\mathbf{d}' = [-5, 5]$

**Step 3: 观察规律**

$\mathbf{d}' = -\mathbf{d}$：两个位移的每个分量都互为相反数（概念入门 §1）。它们长度相同、方向相反。

**Step 4（补充）: 几何意义——终点减起点**

$\mathbf{d} = \mathbf{p} - \mathbf{q}$ 是从 $\mathbf{q}$ 的终点 B 指向 $\mathbf{p}$ 的终点 A 的箭头。用首尾相接法则验证：从 B 出发，再走 $\mathbf{d}$，就到达 A：

$$\mathbf{q} + \mathbf{d} = [2, 8] + [5, -5] = [7, 3] = \mathbf{p} \quad \checkmark$$

```text
  B (2, 8)
     ●
      ╲
       ╲  d = p − q = [5, −5]
        ╲
         ▼
          ● A (7, 3)
```

$\mathbf{d}$ 的两个分量说明：从 B 到 A，第 $1$ 个特征增加 $5$，第 $2$ 个特征减少 $5$。$\mathbf{d}'$ 则是沿同一条线段反向走回去。

**Step 5（补充）: 位移的长度就是两点的距离**

两个方向的位移长度相同：

$$\|\mathbf{d}\| = \|\mathbf{d}'\| = \sqrt{5^2 + (-5)^2} = \sqrt{50} \approx 7.071$$

这就是 A、B 两点之间的距离。位移有方向，距离没有：$\mathbf{p} - \mathbf{q} \ne \mathbf{q} - \mathbf{p}$，但 $\|\mathbf{p} - \mathbf{q}\| = \|\mathbf{q} - \mathbf{p}\|$（L2 范数见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)，“距离 = 差向量的范数”见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md) 概念入门 §1）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 误差向量：预测减目标

模型对 $3$ 个目标值的预测为 $\hat{\mathbf{y}} = [2.5, 0.0, 2.1]$，真实值为 $\mathbf{y} = [3.0, -0.5, 2.0]$。两者之差是**误差向量 (Error Vector)**：

$$\mathbf{e} = \hat{\mathbf{y}} - \mathbf{y} = [-0.5,\ 0.5,\ 0.1]$$

* **符号说明方向**：$e_1 < 0$ 表示第 $1$ 个值预测低了，$e_2 > 0$ 表示第 $2$ 个值预测高了。
* **损失把误差概括成一个标量**：**均方误差 (Mean Squared Error, MSE)** 把每个分量平方再取平均，$\text{MSE} = (0.25 + 0.25 + 0.01)/3 = 0.17$。平方去掉了符号，所以 MSE 与减法的顺序无关。
* **梯度保留了符号**：MSE 对预测值 $\hat{\mathbf{y}}$ 的梯度是 $\tfrac{2}{n}(\hat{\mathbf{y}} - \mathbf{y}) = \tfrac{2}{3}\mathbf{e} \approx [-0.333,\ 0.333,\ 0.067]$，与误差向量同向（求导方法见 [反向传播入门](../ai-primers/backpropagation.md)）。沿梯度的反方向调整，预测低的往上调、预测高的往下调。手写训练代码时如果把减法写反，梯度的方向也会反过来，损失不降反升。

### 2. 嵌入之差：距离与关系

**嵌入 (Embedding)** 把词、图像等对象表示为向量。两个嵌入之差的长度 $\|\mathbf{p} - \mathbf{q}\|$ 就是它们的距离：

* **距离小，通常表示模型认为它们相近**。这种“相近”来自训练数据中的共现统计与任务目标，而不是拼写（[Problem 13](./13-identify-basis-vectors-in-2d-space.md) AI 拓展 §2）。距离也只在同一个模型的表示空间内可比，不同模型的嵌入不能直接相减。
* **差向量可能编码关系**。word2vec（Mikolov et al., 2013）的经典例子是 $\text{king} - \text{man} + \text{woman}$ 最接近 $\text{queen}$：“男 → 女”的位移在不同词对之间近似相同。不过这类类比只在部分词对上近似成立，而且评测时通常把 king、man、woman 本身排除在候选之外，否则最近的词常常就是输入词本身（如 king）。
* 比较嵌入时也常用只看方向的余弦相似度（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）；对单位向量，距离与余弦给出相同的排序（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 概念入门 §2）。

### 3. 中心化：减去均值，把原点移到数据中心

把每个样本减去所有样本的平均向量 $\boldsymbol{\mu}$，称为**中心化 (Centering)**。本题两个点的平均是 $\boldsymbol{\mu} = (\mathbf{p} + \mathbf{q})/2 = [4.5, 5.5]$，中心化后

$$\mathbf{p} - \boldsymbol{\mu} = [2.5, -2.5], \qquad \mathbf{q} - \boldsymbol{\mu} = [-2.5, 2.5]$$

两点关于新原点对称，而它们之间的位移 $(\mathbf{p} - \boldsymbol{\mu}) - (\mathbf{q} - \boldsymbol{\mu}) = [5, -5] = \mathbf{d}$ 不变（概念入门 §2）。中心化只移动原点，不改变点与点之间的相对位置。它是 Z-score 标准化（[Problem 8](./08-feature-space-data-points-as-vectors.md) AI 拓展 §1）和 LayerNorm（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) AI 拓展 §2）的第一步，也是计算协方差和做主成分分析的前提。

### 4. 参数的更新量也是差向量

一步训练前后参数之差 $\Delta\mathbf{w} = \mathbf{w}_{\text{new}} - \mathbf{w}_{\text{old}} = -\eta\,\mathbf{g}$，就是参数空间中的一步位移（[Problem 1](./01-introduction-to-scalars-and-vectors.md) 概念入门 §3）。训练时常监控更新量与参数本身的长度之比 $\|\Delta\mathbf{w}\| / \|\mathbf{w}\|$：比值过大说明步子太大、训练可能不稳定，过小说明几乎没在学习。斯坦福 CS231n 课程笔记给出的经验值是 $10^{-3}$ 左右，但合适的范围因模型与优化器而异。

### 5. 代码实现与数值细节

```python
import numpy as np

p = np.array([7, 3])
q = np.array([2, 8])
d = p - q
print(d, q - p, round(np.linalg.norm(d), 3))

img = np.array([2, 200], dtype=np.uint8)
ref = np.array([7, 100], dtype=np.uint8)
print(img - ref)                       # uint8 中 2 - 7 回绕成 251
print(img.astype(np.int16) - ref)      # 先转换为有符号类型
# [ 5 -5] [-5  5] 7.071
# [251 100]
# [ -5 100]
```

* **无符号整数没有负数**：`uint8` 像素相减，$2 - 7$ 回绕成 $256 - 5 = 251$，与加法的溢出是同一个问题（[Problem 2](./02-vector-addition-combining-signals.md) AI 拓展 §4）。计算像素差之前先转换为有符号整数或浮点数。
* **批量计算距离**：`np.linalg.norm(p - q)` 计算欧氏距离；对两组向量批量计算时，先确认两组的形状与广播方式（[Problem 2](./02-vector-addition-combining-signals.md) AI 拓展 §4）。

### 6. 常见误区 (Common Pitfalls)

* **写反减法的顺序**：`pred - target` 与 `target - pred` 的长度、距离和 MSE 都相同，只有方向相反，所以只看损失值发现不了这个错误，要等梯度方向反了、损失不降反升才会暴露（§1）。代码中统一一种写法，并在注释中写明。

---

> **核心要点 (Key Takeaway)**:  
> **从 B 指向 A 的位移是 $\mathbf{d} = \mathbf{p} - \mathbf{q} = [5, -5]$，反向位移是 $\mathbf{d}' = \mathbf{q} - \mathbf{p} = [-5, 5] = -\mathbf{d}$：两者长度相同（都是 $\sqrt{50} \approx 7.071$，即 A、B 两点的距离），方向相反。**
>
> 机器学习中的误差 $\hat{\mathbf{y}} - \mathbf{y}$、嵌入之间的距离、中心化 $\mathbf{x} - \boldsymbol{\mu}$ 和参数的更新量都是差向量。减法的顺序决定方向，因而决定误差与梯度的符号，但不影响长度；距离只在同一个表示空间内可比。
