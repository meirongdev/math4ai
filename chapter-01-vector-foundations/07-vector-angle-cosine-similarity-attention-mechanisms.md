# 向量夹角：余弦相似度与注意力机制 (Vector Angle: Cosine Similarity and Attention Mechanisms)

前几题讨论了向量的运算（[Problem 2](./02-vector-addition-combining-signals.md)–[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)）和长度（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)、[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）。本题研究两个向量之间的**夹角 (Angle Between Vectors)**：它们的方向有多一致。

夹角的余弦，即**余弦相似度 (Cosine Similarity)**，是机器学习中衡量相似程度最常用的度量之一：比较两个词嵌入、按语义检索文档，都要看方向是否一致。Transformer 的注意力机制则用点积给 Query 与 Key 打分，点积与余弦只差两个向量的长度。本题用点积计算两个二维向量的夹角，再说明余弦、点积与距离三者的关系。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 点积 (Dot Product) 的定义

* **代数定义**：两个同维度向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$ 的点积，是对应分量相乘再求和，结果是一个**标量**：
  $$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n$$
  维度不同的向量不能做点积。它也常写成 $\mathbf{a}^T\mathbf{b}$（转置记号见 [Problem 12](./12-linear-combination-neuron-input.md)）。
* **几何形式**：$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，$\theta$ 是两向量的夹角。在二维、三维中，这是一个可以证明的几何事实（极坐标与余弦定理两种推导见 [Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) 概念入门 §2）。在画不出夹角的高维空间中，反过来用它**定义**夹角：
  $$\theta = \arccos\frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$
* **三条常用性质**：
  * 交换律：$\mathbf{a}\cdot\mathbf{b} = \mathbf{b}\cdot\mathbf{a}$；
  * 对加法的分配律：$\mathbf{a}\cdot(\mathbf{b} + \mathbf{c}) = \mathbf{a}\cdot\mathbf{b} + \mathbf{a}\cdot\mathbf{c}$；
  * 与自身的点积等于长度的平方：$\mathbf{a}\cdot\mathbf{a} = \|\mathbf{a}\|^2$（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) Step 4）。
* **为什么 $\cos\theta$ 一定落在 $[-1, 1]$**：柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality) 保证 $|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$（只用点积展开式的证明与等号条件见 [Problem 20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) 概念入门 §2），所以算出的余弦不会越界，$\arccos$ 总有定义，上面用点积定义夹角的做法也就在任意维度都成立。前提是 $\mathbf{a}$、$\mathbf{b}$ 都不是零向量，否则分母为 $0$，夹角没有定义。

### 2. 距离与夹角的联系

用上面的性质，把 $\mathbf{a} - \mathbf{b}$ 与自身做点积并展开：

$$\|\mathbf{a} - \mathbf{b}\|^2 = (\mathbf{a} - \mathbf{b})\cdot(\mathbf{a} - \mathbf{b}) = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\,\mathbf{a}\cdot\mathbf{b}$$

加法版本 $\|\mathbf{a} + \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b}$ 同理（[Problem 14](./14-add-three-input-feature-vectors.md) 会用到）。用本题数值验证：$\mathbf{a} - \mathbf{b} = [0, -1]$，左边 $= 1$；右边 $= 1 + 2 - 2 \times 1 = 1$ ✓。

**对单位向量**（$\|\hat{\mathbf{a}}\| = \|\hat{\mathbf{b}}\| = 1$，见 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)），上式化简为

$$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 = 2 - 2\cos\theta$$

本题 $\hat{\mathbf{a}} = [1, 0]$，$\hat{\mathbf{b}} \approx [0.7071, 0.7071]$：$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 \approx 0.2929^2 + 0.7071^2 \approx 0.5858 = 2 - 2 \times 0.7071$ ✓。

* **工程意义**：向量归一化之后，“欧氏距离越小”与“余弦相似度越大”完全等价，按两者排序得到的结果相同（向量检索中的用法见 AI 拓展 §1）。
* [Problem 13](./13-identify-basis-vectors-in-2d-space.md) 中任意两个 One-Hot 向量的距离恒为 $\sqrt{2}$，就是 $\theta = 90^\circ$（$\cos\theta = 0$）时的特例。

### 3. 反余弦与弧度

* **反余弦 (Arccosine)**：已知 $\cos\theta$ 求 $\theta$。在 $0^\circ$ 到 $180^\circ$ 之间，余弦从 $1$ 单调减小到 $-1$，每个余弦值恰好对应一个角，所以 $\arccos$ 的结果总在 $[0^\circ, 180^\circ]$ 之内。两个向量的夹角不区分谁转向谁，也就不会超过 $180^\circ$。
* **弧度 (Radian)**：在半径为 $1$ 的圆（单位圆）上，圆心角 $\theta$ 所对的圆弧长度，就是这个角的弧度数。整圆周长是 $2\pi$，所以 $360^\circ = 2\pi$ rad，$180^\circ = \pi$ rad，换算关系为
  $$\theta_{\text{deg}} = \theta_{\text{rad}} \times \frac{180^\circ}{\pi}$$
* **为什么常用弧度**：NumPy、PyTorch 等库的三角函数都以弧度为单位，`np.arccos` 返回的也是弧度；需要角度时要用 `np.degrees` 转换。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$
- **夹角 (Angle)**: $\theta \in [0, \pi]$，即 $[0^\circ, 180^\circ]$
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = \sum_i a_i b_i$
- **模长 (Magnitude / Norm)**: $\|\mathbf{a}\|$，L2 范数（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）
- **余弦相似度 (Cosine Similarity)**: $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} \in [-1, 1]$
- **反余弦 (Arccosine)**: $\arccos$，把 $[-1, 1]$ 中的余弦值映射回 $[0, \pi]$ 中的角
- **Query / Key 向量**: $\mathbf{q}, \mathbf{k} \in \mathbb{R}^{d_k}$，注意力中打分用的两个向量（AI 拓展 §2）

---

## 实践练习 (Problem 7)

### 计算两个输入向量之间的夹角 (Compute the Angle Between Two Input Vectors)

**难度等级**: Intermediate (中级)  
**核心概念**: 用点积计算夹角，理解余弦相似度 (Cosine Similarity) 的几何意义

#### 问题描述 (Problem Statement)

给定两个特征向量 $\mathbf{a} = [1, 0]$ 和 $\mathbf{b} = [1, 1]$。计算它们之间的夹角 $\theta$，并分别以弧度 (Radians) 和角度 (Degrees) 给出结果。

#### 给定数值 (Given Values)

$$\mathbf{a} = [1, 0], \quad \mathbf{b} = [1, 1]$$

#### 几何示意图 (Geometry Diagram)

```text
      y
      ^
    1 +               * b = [1, 1]
      |             /
      |           /
      |         /
      |       /
      |     /)
      |   /   )    theta = 45 deg (pi/4 rad)
      | /      )
      O===============*-------> x
      0               1
                      a = [1, 0]
```

* 按比例绘制：横向每个单位 $16$ 个字符，纵向每个单位 $8$ 行。横轴上的 `=` 是 $\mathbf{a}$，斜线是 $\mathbf{b}$，它在直线 $y = x$ 上（Step 5）；
* 两者之间的弧标出夹角 $\theta = 45^\circ$，即 $\pi/4$ rad（Step 4）。

#### 余弦刻度示意图 (Cosine Scale Diagram)

`cos` 行是余弦，`deg` 行是对应的夹角（单位为度）：

```text
cos     -1                       0           0.7071      1
         +-----------------------+----------------*------+
deg    180                      90               45      0
         |                       |                |      |
         |                       |                |      +-- 同向：cos = 1
         |                       |                +-- 本题 a, b：cos = 0.7071
         |                       +-- 正交：cos = 0
         +-- 反向：cos = -1
```

余弦刻度是均匀的，夹角刻度不是：$45^\circ$ 位于 $0^\circ$ 与 $90^\circ$ 的正中间，余弦却是 $0.7071$ 而不是 $0.5$。夹角接近 $0^\circ$ 时余弦变化很慢，接近 $90^\circ$ 时变化最快。$-1$、$0$、$1$ 三个刻度的含义见 AI 拓展 §3。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算点积**

$$\mathbf{a}\cdot\mathbf{b} = 1 \times 1 + 0 \times 1 = 1$$

**Step 2: 计算两个向量的模长**

$$\|\mathbf{a}\| = \sqrt{1^2 + 0^2} = 1, \qquad \|\mathbf{b}\| = \sqrt{1^2 + 1^2} = \sqrt{2} \approx 1.4142$$

**Step 3: 计算余弦值**

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \frac{1}{1 \times \sqrt{2}} = \frac{1}{\sqrt{2}} \approx 0.7071$$

**Step 4: 求出夹角 $\theta$**

*   **弧度**：$\theta = \arccos\dfrac{1}{\sqrt{2}} = \dfrac{\pi}{4} \approx 0.7854$ rad
*   **角度**：$\theta = \dfrac{\pi}{4} \times \dfrac{180^\circ}{\pi} = 45^\circ$

用精确值 $1/\sqrt{2}$ 求反余弦，才能得到精确的 $\pi/4$。如果用四舍五入后的 $0.7071$，得到的是约 $45.0005^\circ$：中间结果应尽量保留精确形式或足够多的位数。

**Step 5（补充）: 用几何直观复核**

$\mathbf{a} = [1, 0]$ 沿 $x$ 轴正方向；$\mathbf{b} = [1, 1]$ 的两个分量相等，位于直线 $y = x$ 上，这条直线平分第一象限的直角，与 $x$ 轴成 $45^\circ$。所以两者的夹角是 $45^\circ$，与 Step 4 一致。在单位圆上，这个角所对的圆弧长度是 $\pi/4 \approx 0.7854$（概念入门 §3）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 用余弦比较嵌入

**嵌入 (Embedding)** 把词、句子、图像等对象表示为向量。比较两个嵌入是否相似时，常用余弦相似度：它只看方向、不看长度，把 $\mathbf{b}$ 拉长成 $3\mathbf{b} = [3, 3]$，与 $\mathbf{a}$ 的余弦仍是 $0.7071$。

* **归一化后，点积、余弦与距离给出相同的排序**（概念入门 §2）：**向量检索 (Vector Search)** 系统因此常存储归一化后的嵌入，检索时直接算点积。
* **长度有时带有信息**：如果模型就是用原始点积训练的，长度可能编码了热门程度等信息，这时不应随手换成余弦。何时归一化、何时保留长度，见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §1。
* **余弦的绝对数值要看模型**：高维空间中两个随机方向的余弦通常非常接近 $0$（[Problem 13](./13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5），而实际训练出的嵌入往往集中在一个较窄的锥形区域里，无关样本的余弦也明显大于 $0$。“余弦大于多少才算相似”的阈值不能跨模型照搬（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §3）。

### 2. 注意力打分：缩放点积，而不是余弦

Transformer 处理一段由 **token**（词或子词片段）组成的序列。在**注意力机制 (Attention Mechanism)** 中，当前 token 的 **Query（查询）** 向量 $\mathbf{q}$ 与序列中每个 token 的 **Key（键）** 向量 $\mathbf{k}$ 计算一个分数，表示应该关注它多少：

$$\text{score} = \frac{\mathbf{q}\cdot\mathbf{k}}{\sqrt{d_k}} = \frac{\|\mathbf{q}\|\,\|\mathbf{k}\|\cos\theta}{\sqrt{d_k}}$$

* **除以 $\sqrt{d_k}$**：$d_k$ 是 Query、Key 的维度。维度越高，点积的数值波动越大，除以 $\sqrt{d_k}$ 把分数拉回合适的量级（原因见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）。
* **Softmax 把分数变成权重**：**Softmax** 把一组分数变成一组和为 $1$ 的正数，分数越大，权重越大（定义见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）。注意力再按这些权重，把各个 token 的 **Value（值）** 向量加权平均，作为输出（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)）。权重只看分数的相对大小，与 Query 正交的 Key 也未必拿到 $0$ 权重（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §2）。
* **点积同时受方向和长度影响**：取 $\mathbf{q} = \mathbf{a} = [1, 0]$，Key $\mathbf{b} = [1, 1]$ 与 $3\mathbf{b} = [3, 3]$ 的方向相同，余弦都是 $0.7071$，点积却分别是 $1$ 和 $3$。长度大的 Key 会仅凭长度抢走更多注意力。

**QK-Norm 之后的点积并不等于余弦**。为了控制 Query、Key 的长度，部分大模型在点积之前对 $\mathbf{q}$、$\mathbf{k}$ 做归一化，称为 **QK-Norm**（例如 ViT-22B 用的是 LayerNorm，见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §1）。常用的是 RMSNorm 或 LayerNorm（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) AI 拓展 §2），而不是 L2 归一化：

* **RMSNorm 输出的长度是 $\sqrt{d}$，不是 $1$**：忽略可学习增益 $\boldsymbol{\gamma}$ 时，两个 RMSNorm 之后的向量的点积等于 $d\cos\theta$；加上增益后还要再受 $\boldsymbol{\gamma}$ 的影响（各维增益相同时，就是再乘一个常数）。用本题数值（$d = 2$）：$\operatorname{RMSNorm}(\mathbf{a}) = [1.414, 0]$，$\operatorname{RMSNorm}(\mathbf{b}) = [1, 1]$，点积为 $1.414 = 2 \times 0.7071$，是余弦的 $2$ 倍。
* **LayerNorm 还会先减去均值**：点积对应的是中心化之后两个向量夹角的余弦，乘以 $d$ 和增益。
* **只有 L2 归一化才使点积严格等于余弦**。也有模型直接这样做，再除以一个可学习的温度，例如 Swin Transformer V2 的余弦注意力 (Cosine Attention)。余弦被限制在 $[-1, 1]$ 后需要乘以足够大的系数，Softmax 才能给出有区分度的权重（[Problem 20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。

QK-Norm 的动机与工程细节见 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §3。

### 3. $0^\circ$、$90^\circ$、$180^\circ$ 各意味着什么

* **$0^\circ$（$\cos\theta = 1$）**：两个向量方向完全一致，在该表示空间中**高度相关**。
* **$90^\circ$（$\cos\theta = 0$）**：两个向量**正交 (Orthogonal)**，在该表示空间中**没有线性对齐**，常被直观地称为“无关”。但这并不等于两个对象在统计上独立，或在语义上毫无联系（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §3）。
* **$180^\circ$（$\cos\theta = -1$）**：两个向量方向完全相反，在学到的表示中**方向对立**。这不一定对应字面上的语义反义：词嵌入中的反义词出现在相似的上下文里，余弦往往是正的（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §4）。

本题的 $45^\circ$ 落在 $0^\circ$ 与 $90^\circ$ 之间，$\cos\theta \approx 0.7071 > 0$，两个向量大致同向。用点积的正负号给向量对按相似度排序，见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)。

### 4. 代码实现与数值细节

```python
import numpy as np

a = np.array([1.0, 0.0])
b = np.array([1.0, 1.0])
cos = a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
theta = np.arccos(np.clip(cos, -1.0, 1.0))   # 结果是弧度
print(round(cos, 4), round(theta, 4), round(np.degrees(theta), 2))
print(round(np.degrees(np.arccos(0.7071)), 4))  # 用四舍五入后的余弦
# 0.7071 0.7854 45.0
# 45.0005
```

* **反余弦之前先截断**：浮点舍入可能让算出的余弦略微超出 $[-1, 1]$，`np.arccos` 会返回 NaN，所以用 `np.clip` 截断。夹角很小时 `arccos` 还会损失精度，二维中可以改用 `arctan2`，见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §5。
* **零向量**：分母为 $0$，余弦没有定义，NumPy 会得到 NaN；库函数通常用 $\epsilon$ 保护（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) Step 4）。
* **批量计算**：比较一个查询与大量嵌入时，先把所有嵌入归一化一次并保存，之后每次查询只需一次矩阵乘法（矩阵乘法见第 3 章）。

### 5. 常见误区 (Common Pitfalls)

* **把弧度当作角度**：`np.arccos(0.7071)` 约为 $0.785$，是弧度而不是 $0.785^\circ$；需要角度时用 `np.degrees` 转换（概念入门 §3）。
* **用原始点积比较相似程度**：长度不同的向量，点积大不代表方向更一致（§2）。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{a}\cdot\mathbf{b} = 1$，$\|\mathbf{a}\| = 1$，$\|\mathbf{b}\| = \sqrt{2}$，所以 $\cos\theta = 1/\sqrt{2} \approx 0.7071$，夹角 $\theta = \pi/4 \approx 0.7854$ rad $= 45^\circ$。**
>
> 余弦相似度只看方向，是比较嵌入的常用度量；注意力打分用的是缩放点积，同时受长度影响，只有 Query、Key 都做了 L2 归一化时才等于余弦。余弦为 $0$ 只表示没有线性对齐，为负也不等于意思相反（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)）。
