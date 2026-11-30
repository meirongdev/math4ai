# 比较两个点积：同一个输入，哪个神经元响应更强 (Compare Two Dot Products: Which Neuron Responds More Strongly)

[Problem 22](./22-batch-dot-product-across-four-inputs.md) 让**同一个权重向量**与一批输入分别做点积，并发现：给输入排序时，共享的 $\mathbf{w}$ 的长度不影响排序，输入自己的长度会。本篇把角色反过来：**同一个输入**送进两个神经元，各自与自己的权重向量做点积，再比较哪个更大。这正是一层神经元的计算 $\mathbf{z} = \mathbf{W}\mathbf{x}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)），也是分类器“选出得分最高的类别”时做的事。

数值很简单：$3.8$ 对 $3.9$，神经元 B 以 $0.1$ 的微弱优势胜出。但这个结果背后有三个值得说清楚的问题。第一，B 胜出，是因为它的方向与输入更一致，还是因为它的权重更长？算一下余弦就会发现，**方向更一致的其实是 A**。第二，比较两个点积，等价于计算**一次**点积：输入与两个权重之差的点积，这决定了哪些输入归 A、哪些归 B。第三，原始点积只是预激活值的一部分，加上偏置、激活函数之后，“谁响应更强”的结论可能改变。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 一个输入，多个神经元：$\mathbf{z} = \mathbf{W}\mathbf{x}$ 的行视角

把两个神经元的权重向量按**行**叠成矩阵 $\mathbf{W}$，输入 $\mathbf{x}$ 写成列向量，矩阵乘向量的第 $j$ 个分量就是第 $j$ 行与 $\mathbf{x}$ 的点积（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）：

$$\mathbf{z} = \mathbf{W}\mathbf{x} = \begin{bmatrix} \mathbf{w}_A^T \\ \mathbf{w}_B^T \end{bmatrix}\mathbf{x} = \begin{bmatrix} \mathbf{w}_A\cdot\mathbf{x} \\ \mathbf{w}_B\cdot\mathbf{x} \end{bmatrix}$$

它与 [Problem 22](./22-batch-dot-product-across-four-inputs.md) 的 $\mathbf{z} = \mathbf{X}\mathbf{w}$ 形状相同，只是共享的一方换了：

| | [Problem 22](./22-batch-dot-product-across-four-inputs.md)：$\mathbf{X}\mathbf{w}$ | 本篇：$\mathbf{W}\mathbf{x}$ |
| --- | --- | --- |
| 共享的向量 | 一个权重向量 $\mathbf{w}$ | 一个输入 $\mathbf{x}$ |
| 矩阵的每一行 | 一个样本 $\mathbf{x}_i$ | 一个神经元的权重 $\mathbf{w}_j$ |
| 输出的每个分量 | 这个样本得到的分数 | 这个神经元的响应（预激活值） |
| 排序时**不起作用**的长度 | $\lVert\mathbf{w}\rVert$（所有分数同乘一个数） | $\lVert\mathbf{x}\rVert$（所有分数同乘一个数） |
| 排序时**起作用**的长度 | 每个样本的 $\lVert\mathbf{x}_i\rVert$ | 每个神经元的 $\lVert\mathbf{w}_j\rVert$ |

最后两行是同一条规律的两面：由 $\mathbf{w}_j\cdot\mathbf{x} = \|\mathbf{x}\|\,\|\mathbf{w}_j\|\cos\theta_j$，**共享向量的长度对所有分数一视同仁，各行自己的长度则会影响排序**。

### 2. 比较两个点积，只需一次点积：差向量与分界线

判断“B 是否比 A 响应更强”，就是判断 $\mathbf{w}_B\cdot\mathbf{x} - \mathbf{w}_A\cdot\mathbf{x}$ 的正负。由点积的分配律（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5）：

$$\mathbf{w}_B\cdot\mathbf{x} - \mathbf{w}_A\cdot\mathbf{x} = (\mathbf{w}_B - \mathbf{w}_A)\cdot\mathbf{x} = \mathbf{d}\cdot\mathbf{x}, \qquad \mathbf{d} = \mathbf{w}_B - \mathbf{w}_A$$

两个神经元谁赢，只取决于输入与**差向量 (Difference Vector)** $\mathbf{d}$ 的点积的符号：

* $\mathbf{d}\cdot\mathbf{x} > 0$：B 赢；$\mathbf{d}\cdot\mathbf{x} < 0$：A 赢；$\mathbf{d}\cdot\mathbf{x} = 0$：打平。
* **分界线**：满足 $\mathbf{d}\cdot\mathbf{x} = 0$ 的输入构成一条过原点、与 $\mathbf{d}$ 垂直的直线（高维中是超平面），这是 A、B 两个神经元之间的**决策边界 (Decision Boundary)**（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）。它把平面分成两半，一半归 A，一半归 B。
* **把输入放大，赢家不变**：$\mathbf{x}$ 乘以正数 $s$，两个点积都乘以 $s$，差值也乘以 $s$，符号不变；乘以负数，赢家对调。所以**赢家只由输入的方向决定**，与输入的长度无关（这正是 §1 表格中“$\lVert\mathbf{x}\rVert$ 不起作用”）。
* **离分界线多远**：由点到超平面的有符号距离（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)），$\mathbf{x}$ 到分界线的距离是 $\mathbf{d}\cdot\mathbf{x}/\|\mathbf{d}\|$。它衡量这次胜负有多“稳”：距离越小，输入稍有扰动，赢家就可能易主（AI 拓展 §4）。

### 3. “响应更强”有三种量法

“哪个神经元响应更强”这句话，可以有三种不同的意思，它们不一定给出同一个答案：

| 量法 | 公式 | 回答的问题 | 受什么影响 |
| --- | --- | --- | --- |
| 原始点积 | $z_j = \mathbf{w}_j\cdot\mathbf{x}$ | 预激活值谁大 | 方向与 $\lVert\mathbf{w}_j\rVert$ 都起作用 |
| 余弦相似度 | $\cos\theta_j = \dfrac{\mathbf{w}_j\cdot\mathbf{x}}{\lVert\mathbf{w}_j\rVert\,\lVert\mathbf{x}\rVert}$ | 谁的权重方向与输入更一致 | 只看方向 |
| 激活后的输出 | $a_j = \sigma(\mathbf{w}_j\cdot\mathbf{x} + b_j)$ | 神经元最终输出什么 | 还取决于偏置 $b_j$ 与激活函数 $\sigma$ |

前两者的关系可以这样看：把 $z_j = \|\mathbf{x}\|\,\big(\|\mathbf{w}_j\|\cos\theta_j\big)$ 中共享的 $\|\mathbf{x}\|$ 提出来，剩下的 $\|\mathbf{w}_j\|\cos\theta_j$ 正是**权重向量 $\mathbf{w}_j$ 在输入方向 $\hat{\mathbf{x}}$ 上的标量投影**（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）。所以：

* **比较原始点积 = 比较各个权重向量在输入方向上的投影长度**。一个权重向量方向稍差，但更长，投影仍可能更长。
* **只有各个权重向量长度相同时**，点积的排序才等于余弦的排序（与 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §1“先固定输入长度”是同一个道理，只是这里要固定的是权重的长度）。

---

## 数学符号说明 (Notation)

- **输入 (Input)**: $\mathbf{x} \in \mathbb{R}^2$，本题 $\mathbf{x} = [3, 5]$
- **权重向量 (Weight Vectors)**: 神经元 A、B 的权重 $\mathbf{w}_A, \mathbf{w}_B \in \mathbb{R}^2$；按行叠成 $\mathbf{W} = \begin{bmatrix} \mathbf{w}_A^T \\ \mathbf{w}_B^T \end{bmatrix} \in \mathbb{R}^{2 \times 2}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）
- **预激活值 (Pre-activation)**: $z_A = \mathbf{w}_A\cdot\mathbf{x}$，$z_B = \mathbf{w}_B\cdot\mathbf{x}$，$\mathbf{z} = \mathbf{W}\mathbf{x} = [z_A, z_B]$；有偏置时为 $z_j = \mathbf{w}_j\cdot\mathbf{x} + b_j$（[Problem 18](./18-dot-product-in-a-single-neuron.md)）
- **差向量 (Difference Vector)**: $\mathbf{d} = \mathbf{w}_B - \mathbf{w}_A$，满足 $z_B - z_A = \mathbf{d}\cdot\mathbf{x}$
- **模长、夹角与余弦**: $\|\mathbf{w}_j\|$，$\theta_j$ 为 $\mathbf{w}_j$ 与 $\mathbf{x}$ 的夹角，$\cos\theta_j = z_j/(\|\mathbf{w}_j\|\,\|\mathbf{x}\|)$（[Problem 17](./17-interpret-dot-product-as-similarity.md)）
- **单位向量 (Unit Vectors)**: $\hat{\mathbf{x}} = \mathbf{x}/\|\mathbf{x}\|$，$\hat{\mathbf{w}}_j = \mathbf{w}_j/\|\mathbf{w}_j\|$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）
- **方向角 (Direction Angle)**: $\alpha = \operatorname{atan2}(v_2, v_1)$，向量与 $x$ 轴正方向的夹角（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）
- **Sigmoid 与 Softmax（Step 7、AI 拓展）**: $\sigma(z) = 1/(1 + e^{-z})$（[Problem 18](./18-dot-product-in-a-single-neuron.md)）；$p_j = e^{z_j}/\sum_k e^{z_k}$，温度 $\tau$ 时为 $e^{z_j/\tau}/\sum_k e^{z_k/\tau}$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md)）

---

## 实践练习 (Problem 24)

### 比较两个点积，选出较大者 (Compare Two Dot Products and Choose Larger)

**难度等级**: Beginner (初学者)  
**核心概念**: 用点积比较不同神经元对同一个输入的响应 (Using dot products to compare how well different neurons respond to the same input)

#### 问题描述 (Problem Statement)

输入 $\mathbf{x} = [3, 5]$ 同时送进两个神经元。神经元 A 的权重为 $\mathbf{w}_A = [0.6, 0.4]$，神经元 B 的权重为 $\mathbf{w}_B = [-0.2, 0.9]$。分别计算 $\mathbf{x}\cdot\mathbf{w}_A$ 与 $\mathbf{x}\cdot\mathbf{w}_B$，并判断哪个神经元的响应更强。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 3 \\ 5 \end{bmatrix}, \qquad \mathbf{w}_A = \begin{bmatrix} 0.6 \\ 0.4 \end{bmatrix}, \qquad \mathbf{w}_B = \begin{bmatrix} -0.2 \\ 0.9 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “同一个输入送进两个神经元” | 一层两个神经元：$\mathbf{z} = \mathbf{W}\mathbf{x}$ | 分别做两次点积（Step 1–2） |
| “哪个神经元响应更强” | 这里指预激活值 $z_A$ 与 $z_B$ 谁大 | 比较大小，或看 $\mathbf{d}\cdot\mathbf{x}$ 的符号（Step 3） |
| “为什么是它” | 每一项对差距的贡献 | 逐项对比两个点积（Step 4） |
| 题目没有问、但容易混淆的 | “点积更大”是否等于“方向更一致”；加上偏置与激活后是否还成立 | 余弦对比（Step 5）、分界线（Step 6）、偏置与激活（Step 7） |

#### 计算示意图 (Computation Diagram)

```text
             W (2 x 2)            x          z = Wx
          +--------------+     +-----+     +-----+
   w_A    |  0.6    0.4  |     |  3  |     | 3.8 |   神经元 A：第 1 行 · x
   w_B    | -0.2    0.9  |  @  |  5  |  =  | 3.9 |   神经元 B：第 2 行 · x
          +--------------+     +-----+     +-----+
```

#### 方向角示意图 (Direction Angles)

各向量与 $x$ 轴正方向的夹角（逆时针为正）：

```text
  0 deg        33.69 deg         57.99  59.04            102.53 deg        180 deg
  |---------------*------------------|-----*------------------*-----------------|
                 w_A           boundary    x                 w_B
```

* $\mathbf{x}$ 的方向角 $59.04^\circ$ 离 $\mathbf{w}_A$（$33.69^\circ$）只差 $25.35^\circ$，离 $\mathbf{w}_B$（$102.53^\circ$）差 $43.49^\circ$：**从方向上看，$\mathbf{x}$ 更靠近 A**（Step 5）。
* `boundary` 是 A、B 两个神经元的分界线 $x_2 = 1.6\,x_1$，方向角 $57.99^\circ$。方向角大于它的输入（直到 $237.99^\circ$）归 B，小于它的归 A。$\mathbf{x}$ 只比分界线多出 $1.05^\circ$，勉强落在 B 的一侧（Step 6）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 神经元 A 的点积**

$$z_A = \mathbf{x}\cdot\mathbf{w}_A = 3 \times 0.6 + 5 \times 0.4 = 1.8 + 2.0 = 3.8$$

**Step 2: 神经元 B 的点积**

$$z_B = \mathbf{x}\cdot\mathbf{w}_B = 3 \times (-0.2) + 5 \times 0.9 = -0.6 + 4.5 = 3.9$$

**Step 3: 比较，并用差向量复核**

$$z_B - z_A = 3.9 - 3.8 = 0.1 > 0$$

所以按预激活值比较，**神经元 B 的响应更强**，但只领先 $0.1$。用概念入门 §2 的差向量复核，只需一次点积：

$$\mathbf{d} = \mathbf{w}_B - \mathbf{w}_A = [-0.2 - 0.6,\ 0.9 - 0.4] = [-0.8,\ 0.5], \qquad \mathbf{d}\cdot\mathbf{x} = -0.8 \times 3 + 0.5 \times 5 = -2.4 + 2.5 = 0.1 \;\checkmark$$

**Step 4: 逐项看——B 赢在第二个特征**

| | 第 1 项 $x_1w_{j1}$ | 第 2 项 $x_2w_{j2}$ | 点积 $z_j$ |
| --- | --- | --- | --- |
| 神经元 A | $3 \times 0.6 = 1.8$ | $5 \times 0.4 = 2.0$ | $3.8$ |
| 神经元 B | $3 \times (-0.2) = -0.6$ | $5 \times 0.9 = 4.5$ | $3.9$ |
| B 减 A | $-2.4$ | $+2.5$ | $+0.1$ |

* **第 1 个特征上 A 领先 $2.4$**：B 的第一个权重为负，$x_1 = 3$ 为正，这一项把 $z_B$ 拉低（[Problem 21](./21-dot-product-with-negative-weights.md) 概念入门 §1）。
* **第 2 个特征上 B 领先 $2.5$**：B 对 $x_2$ 的权重 $0.9$ 是 A 的 $0.4$ 的两倍多。权重就是灵敏度：$x_2$ 每增加 $1$，$z_B$ 增加 $0.9$，$z_A$ 只增加 $0.4$。
* **净结果**：$2.5$ 只比 $2.4$ 多一点，B 以 $0.1$ 胜出。两者几乎抵消，说明这次胜负很“险”：只要 $x_2$ 小一点，或 $x_1$ 大一点，A 就会反超（Step 6）。

**Step 5（补充）: 谁的方向与 $\mathbf{x}$ 更一致？**

先算长度：

$$\|\mathbf{x}\| = \sqrt{9 + 25} = \sqrt{34} \approx 5.831, \qquad \|\mathbf{w}_A\| = \sqrt{0.36 + 0.16} = \sqrt{0.52} \approx 0.7211, \qquad \|\mathbf{w}_B\| = \sqrt{0.04 + 0.81} = \sqrt{0.85} \approx 0.9220$$

| 神经元 | 点积 $z_j$ | $\lVert\mathbf{w}_j\rVert$ | $\cos\theta_j$ | 夹角 $\theta_j$ | $\mathbf{w}_j$ 在 $\hat{\mathbf{x}}$ 上的投影 $z_j/\lVert\mathbf{x}\rVert$ | 归一化权重后 $\hat{\mathbf{w}}_j\cdot\mathbf{x}$ |
| --- | --- | --- | --- | --- | --- | --- |
| A | $3.8$ | $0.7211$ | $0.9037$ | $25.35^\circ$ | $0.6517$ | $5.270$ |
| B | $3.9$ | $0.9220$ | $0.7255$ | $43.49^\circ$ | $0.6688$ | $4.230$ |

以 A 为例：$\cos\theta_A = 3.8/(5.831 \times 0.7211) = 3.8/4.205 \approx 0.9037$。

* **方向上 A 明显更一致**：$\cos\theta_A = 0.904 > \cos\theta_B = 0.725$，夹角 $25.35^\circ$ 对 $43.49^\circ$。
* **B 胜出靠的是权重更长**：$\|\mathbf{w}_B\|^2 = 0.85$，比 $\|\mathbf{w}_A\|^2 = 0.52$ 大约 $63\%$。按概念入门 §3，比较点积就是比较投影 $\|\mathbf{w}_j\|\cos\theta_j$：A 是 $0.7211 \times 0.9037 \approx 0.652$，B 是 $0.9220 \times 0.7255 \approx 0.669$。B 的方向差一些，但长度弥补了回来。
* **把权重归一化，赢家就换了**：两个权重都缩放到长度 $1$ 后，$\hat{\mathbf{w}}_A\cdot\mathbf{x} \approx 5.270$，$\hat{\mathbf{w}}_B\cdot\mathbf{x} \approx 4.230$，A 以明显优势胜出。所以“点积最大的神经元，就是权重与输入最匹配的神经元”这句话，只在各个权重长度相同时才成立。

**Step 6（补充）: 赢家取决于输入的方向——分界线 $x_2 = 1.6\,x_1$**

由概念入门 §2，A、B 的分界线是 $\mathbf{d}\cdot\mathbf{x} = -0.8\,x_1 + 0.5\,x_2 = 0$，即 $x_2 = 1.6\,x_1$。在第一象限里：$x_2 > 1.6\,x_1$（输入更“偏向”第二个特征）归 B，$x_2 < 1.6\,x_1$ 归 A。本题 $5 > 1.6 \times 3 = 4.8$，只多出 $0.2$。

| 输入 $\mathbf{x}$ | $z_A$ | $z_B$ | $\mathbf{d}\cdot\mathbf{x}$ | 赢家 | 说明 |
| --- | --- | --- | --- | --- | --- |
| $[3, 5]$ | $3.8$ | $3.9$ | $0.1$ | B | 本题 |
| $[3, 4.8]$ | $3.72$ | $3.72$ | $0$ | 平 | 恰好落在分界线上 |
| $[3, 4]$ | $3.4$ | $3.0$ | $-0.4$ | A | $x_2$ 只小了 $1$ |
| $[5, 3]$ | $4.2$ | $1.7$ | $-2.5$ | A | 两个特征对调 |
| $[0, 1]$ | $0.4$ | $0.9$ | $0.5$ | B | 只有第二个特征 |
| $[1, 0]$ | $0.6$ | $-0.2$ | $-0.8$ | A | 只有第一个特征 |
| $[6, 10]$ | $7.6$ | $7.8$ | $0.2$ | B | $\mathbf{x}$ 放大 $2$ 倍：赢家不变，差距也翻倍 |
| $[-3, -5]$ | $-3.8$ | $-3.9$ | $-0.1$ | A | $\mathbf{x}$ 取反：赢家对调 |

* **赢家只由方向决定**：$[3, 5]$ 与 $[6, 10]$ 方向相同，赢家相同；$[3, 5]$ 与 $[-3, -5]$ 方向相反，赢家对调。
* **离分界线很近**：$\mathbf{x}$ 到分界线的距离为 $\mathbf{d}\cdot\mathbf{x}/\|\mathbf{d}\| = 0.1/\sqrt{0.64 + 0.25} = 0.1/0.9434 \approx 0.106$，而 $\mathbf{x}$ 本身长约 $5.83$。

**Step 7（补充）: 加上偏置与激活函数，结论还成立吗？**

题目只比较了点积。真实的神经元还有偏置和激活函数（[Problem 18](./18-dot-product-in-a-single-neuron.md)）：

* **偏置可以直接改变赢家**：若 $b_A = 0.5$、$b_B = 0$，则 $z_A = 3.8 + 0.5 = 4.3 > z_B = 3.9$，A 反超。一般地，有偏置时 B 赢的条件是 $\mathbf{d}\cdot\mathbf{x} + (b_B - b_A) > 0$；本题只要 $b_A - b_B > 0.1$，A 就会胜出。分界线也不再过原点，而是平移成 $\mathbf{d}\cdot\mathbf{x} = b_A - b_B$。
* **Sigmoid 把差距压得更小**：$\sigma(3.8) \approx 0.9781$，$\sigma(3.9) \approx 0.9802$，只差 $0.0020$。两个输出都已进入饱和区（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §2），几乎分不出高下。单调递增的激活函数不会改变谁大谁小，但会改变“大多少”。
* **ReLU 保持原样**：两个点积都为正，$\operatorname{ReLU}(3.8) = 3.8$，$\operatorname{ReLU}(3.9) = 3.9$。
* **当作两类的 logit 送进 Softmax**：$p_B = e^{3.9}/(e^{3.8} + e^{3.9}) = 1/(1 + e^{-0.1}) \approx 0.525$，$p_A \approx 0.475$，几乎是五五开。若温度降到 $\tau = 0.1$（分数除以 $0.1$），$p_B \approx 0.731$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 一层神经元、分类器与 argmax：比较的永远是差值

本题的“选出点积较大的神经元”在网络中随处可见：

* **分类器的输出层**：每个类别 $j$ 有一个权重向量 $\mathbf{w}_j$，logit 为 $z_j = \mathbf{w}_j\cdot\mathbf{h} + b_j$（$\mathbf{h}$ 是最后的隐藏向量），预测类别是 **argmax**，即 logit 最大的那一个。语言模型从 unembedding 矩阵中选下一个词，做的也是这件事（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §1）。
* **只有差值起作用**：给每个 $\mathbf{w}_j$ 都加上同一个向量 $\mathbf{v}$，每个 logit 都加上同一个 $\mathbf{v}\cdot\mathbf{x}$，argmax 和 Softmax 概率都不变（Softmax 只看分数之间的差，[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2）。所以两类情形下，真正起作用的只有 $\mathbf{d} = \mathbf{w}_B - \mathbf{w}_A$ 与 $b_B - b_A$。
* **两类 Softmax 就是逻辑回归**：$p_B = \dfrac{e^{z_B}}{e^{z_A} + e^{z_B}} = \dfrac{1}{1 + e^{-(z_B - z_A)}} = \sigma(\mathbf{d}\cdot\mathbf{x} + b_B - b_A)$。本题 $\sigma(0.1) \approx 0.525$，与 Step 7 一致。这正是 [Problem 18](./18-dot-product-in-a-single-neuron.md) 的单个 Sigmoid 神经元，权重为差向量 $\mathbf{d}$。
* **赢者通吃 (Winner-Take-All)**：只保留响应最大的单元、把其余单元置零的机制，见于混合专家模型的 Top-$k$ 路由（只把 token 交给得分最高的 $k$ 个专家）和经典的竞争学习 (Competitive Learning)。只要得分用点积计算，它们的第一步就是本题的“比较若干个点积”。

### 2. 权重长度会“偷偷”影响谁赢：长尾分类与余弦分类器

Step 5 说明，长度更大的权重向量在比较中天然占便宜。这在实际模型中会造成可观察的偏差：

* **类别不平衡时，常见类的权重更长**：Kang 等人 (2020) 在长尾分类（少数类别样本很多、多数类别样本很少）中观察到，联合训练得到的分类器中，各类权重向量的长度与该类的训练样本数明显正相关。于是 argmax 偏向常见类，哪怕输入在方向上更接近某个罕见类。他们提出的 $\tau$-normalization 就是在训练后把各类权重按长度重新缩放，直接针对本题揭示的这个效应。
* **余弦分类器 (Cosine Classifier)**：把隐藏向量和每个类别的权重都归一化，用 $s\cos\theta_j$ 作 logit（如 NormFace、CosFace、ArcFace 等人脸识别方法）。这样排序只看方向，相当于 Step 5 的最后一列；代价是余弦只在 $[-1, 1]$ 中，需要乘以缩放系数 $s$（或除以温度 $\tau$）才能给出有把握的概率（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。
* **混合专家 (Mixture of Experts, MoE) 的路由**：路由器为每个专家 $e$ 学一个向量 $\mathbf{w}_e$，token 的隐藏向量 $\mathbf{h}$ 与各个 $\mathbf{w}_e$ 做点积，选出得分最高的专家。某个专家的路由向量变长，就会在比较中占优、吸走更多 token，这是负载不均衡的来源之一；常见对策是加入负载均衡损失，也有工作改用归一化后的余弦打分。
* **这不等于点积“错了”**：权重的长度可以携带有用的信息，例如常见类的先验概率本来就更高。要不要归一化，取决于你希望比较的是“方向是否匹配”，还是“方向与幅度共同决定的得分”。

### 3. “专门化的特征检测器”是怎么学出来的

不同的权重会对同一个输入给出不同的响应，这是线性代数的事实；但神经元**变得**专门化，靠的是训练。以本题为例，把 $z_A, z_B$ 当作两类的 logit，假设正确类别是 A，用交叉熵损失 $L = -\ln p_A$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。可以证明，它对每个权重向量的梯度为

$$\nabla_{\mathbf{w}_j}L = (p_j - y_j)\,\mathbf{x}, \qquad y_A = 1,\ y_B = 0$$

代入 $p_A \approx 0.475$、$p_B \approx 0.525$：

$$\nabla_{\mathbf{w}_A}L = (0.475 - 1)\,[3, 5] \approx [-1.575,\ -2.625], \qquad \nabla_{\mathbf{w}_B}L = (0.525 - 0)\,[3, 5] \approx [1.575,\ 2.625]$$

学习率 $\eta = 0.1$ 时走一步梯度下降：

$$\mathbf{w}_A \leftarrow [0.6, 0.4] + 0.1 \times [1.575, 2.625] \approx [0.7575,\ 0.6625], \qquad \mathbf{w}_B \leftarrow [-0.2, 0.9] - 0.1 \times [1.575, 2.625] \approx [-0.3575,\ 0.6375]$$

新的点积为 $z_A \approx 5.585$、$z_B \approx 2.115$，A 以很大优势胜出。

* **正确类的权重被拉向输入，其他类被推离输入**：$\mathbf{w}_A$ 沿 $+\mathbf{x}$ 方向移动，$\mathbf{w}_B$ 沿 $-\mathbf{x}$ 方向移动。每个点积的变化量恰好是 $\eta \times 0.525 \times \|\mathbf{x}\|^2 = 0.1 \times 0.525 \times 34 \approx 1.785$：$3.8 + 1.785 = 5.585$，$3.9 - 1.785 = 2.115$。
* **专门化来自“竞争 + 梯度”**：Softmax 让各个类别争夺同一份概率，梯度把每个权重向量拉向“它应当赢下的那些输入”的方向。经过大量样本，每个 $\mathbf{w}_j$ 逐渐对准自己负责的一类模式，这才是“特征检测器”的由来。
* **隐藏层的神经元不一定这么“专一”**：没有类别标签直接监督时，深层神经元常常是多义的，对多种互不相关的输入都有强响应（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §1）。“一个神经元检测一种特征”是有用的直觉，不是普遍事实。

### 4. 胜负有多稳：间隔与扰动

Step 6 算出 $\mathbf{x}$ 离分界线只有约 $0.106$。这个距离称为**间隔 (Margin)**，它决定了预测对扰动有多敏感：

* **小扰动就可能翻转**：给 $\mathbf{x}$ 的每个分量加上标准差为 $0.1$ 的独立高斯噪声，差值 $\mathbf{d}\cdot\mathbf{x}$ 的标准差为 $0.1 \times \|\mathbf{d}\| \approx 0.0943$，而均值只有 $0.1$。按正态分布计算，约 $14.5\%$ 的情况下 A 会反超；用 $10^5$ 次模拟得到 $14.6\%$。
* **最坏情况的扰动**：沿 $-\hat{\mathbf{d}}$ 方向移动 $0.106$，就恰好落在分界线上（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §2 中“与系数向量对齐的扰动最有效”）。对抗样本 (Adversarial Example) 利用的正是这种小间隔。
* **大间隔的思想**：支持向量机 (Support Vector Machine, SVM) 在所有能分开数据的边界中选间隔最大的一个；上文的 CosFace、ArcFace 则在余弦 logit 上额外减去一个间隔，逼迫正确类在方向上明显领先，而不是险胜。
* **0.1 在浮点数中**：`3.9 - 3.8` 得到 `0.10000000000000009`，`x @ d` 得到 `0.09999999999999964`。差值越接近 $0$，舍入误差占的比例越大；分数几乎相等时，不同的实现可能选出不同的赢家（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。

### 5. 代码实现与数值细节

```python
import numpy as np

x = np.array([3.0, 5.0])
W = np.array([[0.6, 0.4],
              [-0.2, 0.9]])            # 第 0 行 w_A，第 1 行 w_B

z = W @ x                              # 一次矩阵乘向量，得到两个点积
print(z, z.argmax())                   # [3.8 3.9] 1：按点积，B 胜
print(z[1] - z[0])                     # 0.10000000000000009
d = W[1] - W[0]
print(d, x @ d)                        # [-0.8  0.5] 0.09999999999999964

norms = np.linalg.norm(W, axis=1)
cos = z / (norms * np.linalg.norm(x))
print(cos, cos.argmax())               # [0.90373784 0.7254637 ] 0：按余弦，A 胜
W_hat = W / norms[:, None]             # 每行归一化
print(W_hat @ x)                       # [5.26965186 4.23014393]

def softmax(s):
    s = s - s.max()                    # 减去最大值，防止 exp 溢出，结果不变
    p = np.exp(s)
    return p / p.sum()

print(softmax(z))                      # [0.47502081 0.52497919]
print(1 / (1 + np.exp(-(x @ d))))      # 0.5249791874789399：两类 Softmax = Sigmoid(d·x)
print(softmax(z / 0.1))                # [0.26894142 0.73105858]：温度 0.1

b = np.array([0.5, 0.0])
print(W @ x + b, (W @ x + b).argmax()) # [4.3 3.9] 0：偏置让 A 反超
```

* **`W @ x` 与 `x @ W` 不同**：`W` 按行存放神经元时，`W @ x` 才是每个神经元的点积。`x @ W` 计算的是 $\mathbf{x}^T\mathbf{W}$，即 $\mathbf{x}$ 与 `W` 的每一**列**做点积，得到 $[3 \times 0.6 + 5 \times (-0.2),\ 3 \times 0.4 + 5 \times 0.9] = [0.8, 5.7]$，没有意义。$2 \times 2$ 的方阵不会报错（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。PyTorch 的 `nn.Linear` 把权重存成 `(out_features, in_features)`，每行一个神经元，内部计算的是 `x @ W.T`。
* **`argmax` 遇到相等时返回第一个**：`np.argmax([3.72, 3.72])` 返回 `0`。分数相等或差值处于浮点误差量级时，“谁赢”取决于实现细节，不应当被解读为模型的真实偏好。
* **Softmax 先减最大值**：数学上结果不变（只有差值起作用，§1），但能避免 logit 很大时 `np.exp` 溢出。

### 6. 常见误区 (Common Pitfalls)

* **以为点积最大的神经元，权重方向与输入最一致**：本题按点积 B 胜，按余弦 A 胜（$0.904 > 0.725$）。点积比较的是 $\|\mathbf{w}_j\|\cos\theta_j$，只有权重长度相同时才等于比较方向（Step 5）。
* **以为输入的长度会影响哪个神经元胜出**：所有点积按同一比例缩放，赢家只由输入方向决定；会影响胜负的是各个**权重**的长度（概念入门 §1–§2，Step 6）。
* **以为有负权重的神经元一定吃亏**：负权重只拉低它自己那一项；B 在第二项上的优势足以弥补（Step 4）。
* **把预激活值的比较当成神经元输出的比较**：偏置可以直接改变赢家，Sigmoid 会把 $0.1$ 的差距压缩到 $0.002$（Step 7）。
* **把 $0.1$ 的领先当作明确的偏好**：$\mathbf{x}$ 离分界线只有 $0.106$，约 $14.5\%$ 的小噪声就能让结果翻转（§4）。
* **以为“不同权重给出不同响应”就足以产生专门化的特征检测器**：专门化来自训练中的竞争与梯度更新，深层神经元也常常是多义的（§3）。
* **写成 `x @ W`**：按行存放神经元时应写 `W @ x`（或对批量写 `X @ W.T`）（§5）。

### 7. 术语加油站 (Terminology Glossary)

* **差向量 (Difference Vector)**：$\mathbf{d} = \mathbf{w}_B - \mathbf{w}_A$；$z_B - z_A = \mathbf{d}\cdot\mathbf{x}$，比较两个点积只需这一次点积。
* **决策边界 (Decision Boundary)**：两个神经元得分相等的输入集合 $\mathbf{d}\cdot\mathbf{x} = b_A - b_B$，本题为直线 $x_2 = 1.6\,x_1$。
* **argmax**：返回一组数中最大值所在的下标；分类时取 logit 最大的类别作为预测。
* **赢者通吃 (Winner-Take-All)**：只保留响应最大的单元，其余置零或抑制，如 MoE 的 Top-$k$ 路由。
* **间隔 (Margin)**：两个得分之差，或输入到决策边界的有符号距离 $\mathbf{d}\cdot\mathbf{x}/\|\mathbf{d}\|$；间隔越小，预测越容易被扰动翻转。
* **余弦分类器 (Cosine Classifier)**：把特征和各类权重都归一化，以 $s\cos\theta_j$ 作 logit，消除权重长度对排序的影响。
* **混合专家 (Mixture of Experts, MoE)**：由路由器按 token 与各专家路由向量的点积，只选出少数几个专家来处理该 token。
* **长尾分类 (Long-Tailed Classification)**：少数类别样本很多、多数类别样本很少的分类问题；常见类的权重往往更长，argmax 因而偏向它们。

---

> **核心要点 (Key Takeaway)**:  
> **同一个输入 $\mathbf{x} = [3, 5]$ 送进两个神经元：$\mathbf{x}\cdot\mathbf{w}_A = 1.8 + 2.0 = 3.8$，$\mathbf{x}\cdot\mathbf{w}_B = -0.6 + 4.5 = 3.9$，按点积神经元 B 以 $0.1$ 的优势胜出，等价于 $\mathbf{x}$ 与差向量 $\mathbf{d} = \mathbf{w}_B - \mathbf{w}_A = [-0.8, 0.5]$ 的点积为 $0.1 > 0$。但从方向上看，$\mathbf{x}$ 与 $\mathbf{w}_A$ 更一致（余弦 $0.904$ 对 $0.725$）；B 胜出是因为它的权重更长（$\lVert\mathbf{w}_B\rVert^2 = 0.85$ 对 $0.52$），把两个权重归一化后，A 反而以 $5.27$ 对 $4.23$ 胜出。**
>
> 一层神经元 $\mathbf{z} = \mathbf{W}\mathbf{x}$、分类器的 argmax、MoE 的路由，都是在比较同一个输入与多个权重向量的点积。比较的结果只由输入的方向决定，却会受到各个权重长度的影响，所以长尾分类中常见类会占便宜，余弦分类器要把权重归一化。真实神经元的响应还取决于偏置和激活函数，$0.1$ 这样的微小差距也容易被噪声翻转。不同的权重对同一个输入给出不同的响应，这只是起点；神经元之所以会变成专门化的特征检测器，是训练中 Softmax 的竞争和梯度把每个权重拉向它应当赢下的那些输入。
