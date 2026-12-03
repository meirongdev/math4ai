# 向量模长：L2 范数与训练稳定性 (Vector Magnitude: L2 Norm and Training Stability)

前几题对向量做了加、减和缩放。本题回答一个更基本的问题：一个向量有多“大”？最常用的答案是 **L2 范数 (L2 Norm)**，也就是向量的欧几里得长度 (Euclidean Length)。

在深度学习中，L2 范数用来衡量权重和梯度的整体大小：**L2 权重衰减 (L2 Weight Decay)** 惩罚过大的权重，**梯度裁剪 (Gradient Clipping)** 防止单步更新过大。本题先计算一个二维向量和一个三维向量的长度，再介绍范数的一般性质和这两个应用。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 长度从哪里来：勾股定理

二维向量 $\mathbf{w} = [3, 4]$ 从原点出发，沿 $x$ 方向走 $3$、沿 $y$ 方向走 $4$。两段路互相垂直，构成直角三角形的两条直角边，向量本身是斜边。由勾股定理 (Pythagorean Theorem)，斜边长 $\sqrt{3^2 + 4^2} = 5$。

三维向量 $[v_1, v_2, v_3]$ 用两次勾股定理：先在底面上得到 $[v_1, v_2]$ 的长度的平方 $v_1^2 + v_2^2$，它与竖直方向的 $v_3$ 又构成直角，所以总长度的平方是 $v_1^2 + v_2^2 + v_3^2$。同样的推理可以推广到任意 $n$ 维：

$$\|\mathbf{v}\|_2 = \sqrt{v_1^2 + v_2^2 + \cdots + v_n^2} = \sqrt{\sum_{i=1}^{n} v_i^2}$$

高维时画不出直角三角形，就直接用这个公式**定义**长度。勾股定理与正交的关系在 [Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) 概念入门 §1 中进一步展开。

### 2. 平方，再开方

* **先平方**：负分量平方后变成正数，所以 $-2$ 与 $2$ 对长度的贡献相同；长度只与各分量的大小有关，与符号无关。
* **后开方**：让结果与原向量的单位一致，并且向量放大 $c$ 倍时长度也恰好放大 $c$ 倍（Step 3 的齐次性）。
* **平方范数 (Squared Norm)**：不开方的 $\|\mathbf{v}\|_2^2 = \sum_i v_i^2$ 在优化中更常用，因为它没有根号，计算和求导都更简单（AI 拓展 §1）。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{w} \in \mathbb{R}^2$，$\mathbf{v} \in \mathbb{R}^3$
- **L2 范数 (L2 Norm)**: $\|\mathbf{v}\|_2 = \sqrt{\sum_i v_i^2}$，向量的欧几里得长度；不带下标的 $\|\mathbf{v}\|$ 默认指 L2 范数
- **平方范数 (Squared Norm)**: $\|\mathbf{v}\|_2^2 = \sum_i v_i^2 = \mathbf{v}\cdot\mathbf{v}$
- **欧几里得距离 (Euclidean Distance)**: 两点之差的 L2 范数 $\|\mathbf{p} - \mathbf{q}\|_2$（[Problem 3](./03-vector-subtraction-measuring-displacement.md) Step 5）
- **梯度 (Gradient)**: $\mathbf{g}$，与参数同形状的向量（AI 拓展 §2）
- **正则化强度 (Regularization Strength)**: $\lambda$；学习率 $\eta$（[Problem 1](./01-introduction-to-scalars-and-vectors.md)）

---

## 实践练习 (Problem 5)

### 计算向量的模长 (Find Vector Magnitude)

**难度等级**: Beginner (初学者)  
**核心概念**: 计算向量的欧几里得长度 (Computing the Euclidean length)

#### 问题描述 (Problem Statement)

计算以下两个向量的 L2 范数：

1. 一个神经元的权重向量 $\mathbf{w} = [3, 4]$。
2. 一个三维向量 $\mathbf{v} = [1, -2, 2]$。

#### 给定数值 (Given Values)

$$\mathbf{w} = [3, 4], \quad \mathbf{v} = [1, -2, 2]$$

#### 几何示意图 (Geometry Diagram)

```text
                  * w = [3, 4]
                 /|
               /  |
    ||w|| = 5 /   |
            /     | 4
           /      |
         /        |
        /         |
      O-----------+---> x
      0   1   2   3
```

* 按比例绘制：横向每个单位 $4$ 个字符，纵向每个单位 $2$ 行。从原点 O 沿 $x$ 方向走 $3$，再沿 $y$ 方向走 $4$，两段路在 `+` 处成直角；
* 斜边就是 $\mathbf{w}$ 本身，由勾股定理，长度为 $\sqrt{3^2 + 4^2} = 5$（概念入门 §1，Step 1）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 权重向量 $\mathbf{w}$ 的 L2 范数**

$$\|\mathbf{w}\|_2 = \sqrt{w_1^2 + w_2^2} = \sqrt{3^2 + 4^2} = \sqrt{9 + 16} = \sqrt{25} = 5$$

**Step 2: 向量 $\mathbf{v}$ 的 L2 范数**

$$\|\mathbf{v}\|_2 = \sqrt{v_1^2 + v_2^2 + v_3^2} = \sqrt{1^2 + (-2)^2 + 2^2} = \sqrt{1 + 4 + 4} = \sqrt{9} = 3$$

注意 $(-2)^2 = 4$：负分量平方后为正。

**Step 3（补充）: 范数的三条性质 (Norm Axioms)**

L2 范数只是衡量向量“大小”的一种方式。数学上，任何满足下面三条性质的函数 $\|\cdot\|$ 都称为**范数 (Norm)**：

| 性质 | 表述 | 用本题 $\mathbf{w} = [3, 4]$ 验证 |
| --- | --- | --- |
| 正定性 (Positive Definiteness) | $\lVert\mathbf{v}\rVert \ge 0$，且 $\lVert\mathbf{v}\rVert = 0$ 当且仅当 $\mathbf{v} = \mathbf{0}$ | $\lVert\mathbf{w}\rVert_2 = 5 > 0$ |
| 齐次性 (Absolute Homogeneity) | $\lVert c\,\mathbf{v}\rVert = \lvert c\rvert\,\lVert\mathbf{v}\rVert$ | $\lVert 2\mathbf{w}\rVert_2 = \lVert[6, 8]\rVert_2 = 10 = 2 \times 5$（见 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) Step 4） |
| 三角不等式 (Triangle Inequality) | $\lVert\mathbf{a} + \mathbf{b}\rVert \le \lVert\mathbf{a}\rVert + \lVert\mathbf{b}\rVert$ | 取 $\mathbf{b} = [-3, 0]$：$\lVert\mathbf{w} + \mathbf{b}\rVert_2 = \lVert[0, 4]\rVert_2 = 4 \le 5 + 3$ |

* 后文的 **L1 范数**（[Problem 9](./09-comparing-l1-and-l2-norms.md)）与 **L∞ 范数**（[Problem 15](./15-which-vector-is-closer-to-the-origin.md)）也满足这三条，所以同样是范数；而“L0 范数”（非零分量的个数）不满足齐次性，只是借用了这个名字（[Problem 15](./15-which-vector-is-closer-to-the-origin.md)）。
* 三角不等式的几何含义是“两边之和大于第三边”：先走 $\mathbf{a}$ 再走 $\mathbf{b}$ 的路程，不短于直接走 $\mathbf{a} + \mathbf{b}$（[Problem 2](./02-vector-addition-combining-signals.md) AI 拓展 §3）。

**Step 4（补充）: 平方范数与点积**

把向量与自身做点积（对应分量相乘再相加，[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)），得到的正是平方范数：

$$\mathbf{w}\cdot\mathbf{w} = 3 \times 3 + 4 \times 4 = 25 = \|\mathbf{w}\|_2^2, \qquad \mathbf{v}\cdot\mathbf{v} = 1 + 4 + 4 = 9 = \|\mathbf{v}\|_2^2$$

所以 $\|\mathbf{v}\|_2 = \sqrt{\mathbf{v}\cdot\mathbf{v}}$。后续文章常用这个写法把长度与点积联系起来。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. L2 权重衰减：惩罚的是范数的平方

训练时在原来的损失 $L_{\text{data}}$ 上加一项**惩罚项 (Penalty Term)**，惩罚权重的平方范数：

$$L_{\text{total}} = L_{\text{data}} + \frac{\lambda}{2}\,\|\mathbf{w}\|_2^2$$

$\lambda > 0$ 是**正则化强度**，系数 $\tfrac{1}{2}$ 只是为了让下面的梯度更简洁（也有写成 $\lambda\|\mathbf{w}\|_2^2$ 的）。以本题 $\mathbf{w} = [3, 4]$、$\lambda = 0.01$ 为例，惩罚项为 $\tfrac{0.01}{2} \times 25 = 0.125$。

* **为什么用平方**：$\|\mathbf{w}\|_2^2 = w_1^2 + w_2^2$ 对每个 $w_i$ 的偏导数是 $2w_i$，所以惩罚项的梯度就是 $\lambda\mathbf{w} = [0.03, 0.04]$，与权重本身成正比：越大的权重被往回拉得越多。不开方的版本处处光滑；开方后的 $\|\mathbf{w}\|_2$ 在 $\mathbf{w} = \mathbf{0}$ 处不可导，梯度也不再与 $\mathbf{w}$ 成正比。
* **为什么叫“衰减”**：用梯度下降更新时，
  $$\mathbf{w} \leftarrow \mathbf{w} - \eta\,(\mathbf{g}_{\text{data}} + \lambda\mathbf{w}) = (1 - \eta\lambda)\,\mathbf{w} - \eta\,\mathbf{g}_{\text{data}}$$
  每一步先把权重整体乘以略小于 $1$ 的系数（如 $\eta = 0.1$、$\lambda = 0.01$ 时为 $0.999$），再做普通的更新。对普通的随机梯度下降 (SGD)，“加 L2 惩罚”与“每步按比例衰减”等价；对 Adam 等自适应优化器两者不等价，AdamW 把衰减从梯度中分离出来单独执行。
* **主要作用是提升泛化**：限制权重的大小，降低模型对训练数据中噪声的拟合程度，即缓解**过拟合 (Overfitting)**（[Problem 9](./09-comparing-l1-and-l2-norms.md) 概念入门 §2）。L1 与 L2 惩罚的差别见 [Problem 9](./09-comparing-l1-and-l2-norms.md) AI 拓展 §2。
* **不要与另外两种“控制大小”的操作混淆**：权重衰减作用在**参数**上；样本级 L2 归一化作用在**单个输入向量**上（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）；按列特征缩放作用在**数据集的每一列**上（[Problem 8](./08-feature-space-data-points-as-vectors.md) AI 拓展 §1）。

### 2. 梯度与梯度裁剪

**梯度 (Gradient)** 是损失函数对每个参数的偏导数排成的向量，与参数同形状，指示每个参数应该往哪个方向、调整多少（计算方法见 [反向传播入门](../ai-primers/backpropagation.md)）。这里只需把它当作一个普通向量 $\mathbf{g}$。

偶尔某一步的梯度会异常大，按它更新会让参数一下子跳到很远的地方，这就是**梯度爆炸 (Exploding Gradients)** 的表现（[反向传播入门](../ai-primers/backpropagation.md) §4.3）。**按范数裁剪 (Clip by Norm)** 用 L2 范数检查梯度的长度：设阈值 $c > 0$，

$$\mathbf{g} \leftarrow \begin{cases} \mathbf{g}, & \|\mathbf{g}\|_2 \le c \\[4pt] \dfrac{c}{\|\mathbf{g}\|_2}\,\mathbf{g}, & \|\mathbf{g}\|_2 > c \end{cases}$$

例如 $\mathbf{g} = [3, 4]$、$c = 1$：$\|\mathbf{g}\|_2 = 5 > 1$，裁剪后 $\mathbf{g} = \tfrac{1}{5}[3, 4] = [0.6, 0.8]$。**长度被压到 $c$，方向不变**：这是用一个正数做数乘（[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)），也就是 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 的归一化再乘以 $c$。

PyTorch 的 `torch.nn.utils.clip_grad_norm_` 把**所有参数**的梯度拼成一个长向量来计算总的 L2 范数，再按同一比例缩放，因此各参数梯度之间的相对比例保持不变。它限制单步更新的幅度，是训练 Transformer 等大模型时的常规配置。

### 3. 范数是放大倍数的上限

神经元的输出 $\mathbf{w}\cdot\mathbf{x}$ 有多大？由柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality)（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 概念入门 §1）：

$$|\mathbf{w}\cdot\mathbf{x}| \le \|\mathbf{w}\|_2\,\|\mathbf{x}\|_2$$

对本题 $\mathbf{w} = [3, 4]$，任何长度为 $1$ 的输入 $\mathbf{x}$，输出的绝对值都不超过 $5$；输入与 $\mathbf{w}$ 同向时取到上限，如 $\mathbf{x} = [0.6, 0.8]$ 时 $\mathbf{w}\cdot\mathbf{x} = 1.8 + 3.2 = 5$。权重的范数就是这个神经元能把输入放大的最大倍数。

层层堆叠后，每层的放大倍数会连乘起来：权重范数普遍偏大，激活值和梯度都可能越传越大，这是梯度爆炸的诱因之一；偏小则信号越传越弱。在“输入各分量互不相关、均值为 $0$、方差为 $1$”的假设下，$\|\mathbf{w}\|_2^2$ 恰好是输出方差的放大倍数，Xavier、He 初始化正是据此设定权重的初始大小（[Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2、§3）。所以控制梯度爆炸要靠合适的初始化、归一化层和梯度裁剪共同完成，权重衰减只是其中的辅助。

### 4. 代码实现与数值细节

```python
import numpy as np

w = np.array([3.0, 4.0])
v = np.array([1.0, -2.0, 2.0])
print(np.linalg.norm(w), np.linalg.norm(v), np.sqrt(np.sum(v**2)))

h = np.array([300, 400], dtype=np.float16)
print(np.linalg.norm(h))                     # 平方后超出 float16 的上限
print(np.linalg.norm(h.astype(np.float32)))  # 先转换为 float32
# 5.0 3.0 3.0
# inf
# 500.0
```

* **半精度下平方会溢出**：`float16` 能表示的最大值约为 $65504$，$300^2 = 90000$ 已经超出，结果变成 `inf`，尽管真正的长度只有 $500$。混合精度训练中，范数、损失等需要求平方和的量通常用 `float32` 计算。
* **矩阵的默认范数**：`np.linalg.norm` 作用在矩阵上时，默认把所有元素当作一个长向量计算 L2 范数（称为 Frobenius 范数），与 `clip_grad_norm_` 的“总范数”是同一个思路。
* **L1 等其他范数**：`np.linalg.norm(v, ord=1)` 计算 L1 范数（[Problem 9](./09-comparing-l1-and-l2-norms.md)）。

### 5. 常见误区 (Common Pitfalls)

* **混淆 $\|\mathbf{w}\|_2$ 与 $\|\mathbf{w}\|_2^2$**：权重衰减惩罚的是平方范数，梯度为 $\lambda\mathbf{w}$（§1）。
* **以为梯度裁剪逐个参数裁剪**：`clip_grad_norm_` 按所有参数梯度的总范数统一缩放（§2）。

---

> **核心要点 (Key Takeaway)**:  
> **$\|\mathbf{w}\|_2 = \sqrt{3^2 + 4^2} = 5$，$\|\mathbf{v}\|_2 = \sqrt{1^2 + (-2)^2 + 2^2} = 3$：L2 范数是各分量平方和的平方根，即向量的欧几里得长度。**
>
> 它衡量权重或梯度的整体大小：L2 权重衰减惩罚平方范数 $\tfrac{\lambda}{2}\|\mathbf{w}\|_2^2$，主要用于提升泛化；梯度裁剪把 $\|\mathbf{g}\|_2$ 限制在阈值以内。范数只描述整体大小，不描述各分量如何分布（[Problem 9](./09-comparing-l1-and-l2-norms.md)、[Problem 15](./15-which-vector-is-closer-to-the-origin.md)）。
