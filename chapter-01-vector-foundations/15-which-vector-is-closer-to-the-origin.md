# 到原点的距离：L1/L2 范数、数值分布的“均匀度”与权重初始化 (Distance to the Origin: L1/L2 Norms, Spread of Magnitude, and Weight Initialization)

在 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) 中我们学会了用 L2 范数衡量向量的长度，在 [Problem 9](./09-comparing-l1-and-l2-norms.md) 中又看到 L1 与 L2 会把权重引向“稀疏”或“均匀”两种截然不同的分布。本章把这两件事合在一起，回答一个很实际的问题：**手里有两个候选权重向量，哪一个“离原点更近”？这个“近”和“远”对网络意味着什么？**

答案会把我们引向深度学习里一个不起眼却至关重要的环节：**权重初始化 (Weight Initialization)**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 到原点的距离，就是向量的范数
* **生活例子**：问“你家离市中心多远”，可以回答“直线 3 公里”，也可以回答“沿街区要走 5 个路口”。两个答案对应两种不同的“量法”，描述的是同一段位置关系。
* **数学表述**：由 [Problem 3](./03-vector-subtraction-measuring-displacement.md)，两点之间的位移向量是 $\mathbf{p} - \mathbf{q}$，两点距离就是它的范数 $d(\mathbf{p}, \mathbf{q}) = \|\mathbf{p} - \mathbf{q}\|$。当 $\mathbf{q}$ 取原点 $\mathbf{0}$ 时：

  $$d(\mathbf{x}, \mathbf{0}) = \|\mathbf{x} - \mathbf{0}\| = \|\mathbf{x}\|$$

  所以“离原点有多近”和“向量的范数有多小”是**同一件事**。换一种范数，就得到一种不同的**距离度量 (Distance Metric)**：
  * **L2（欧几里得）**：$\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$，直线距离；
  * **L1（曼哈顿）**：$\|\mathbf{x}\|_1 = \sum_i |x_i|$，沿坐标轴走的距离。

### 2. 为什么要关心“权重向量离原点多远”？
由 [Problem 12](./12-linear-combination-neuron-input.md)，神经元的预激活值是 $z = \mathbf{w}\cdot\mathbf{x} + b$；由 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)，点积可以写成 $\mathbf{w}\cdot\mathbf{x} = \|\mathbf{w}\|\,\|\mathbf{x}\|\cos\theta$。在输入和方向相同的情况下，$\|\mathbf{w}\|$ 越大，输出越大：**权重向量离原点的距离，直接决定了信号被放大还是被缩小。** 层层叠加之后，这种放大或缩小会像 [Problem 14](./14-add-three-input-feature-vectors.md) 里的连乘那样呈指数变化。

### 3. “更近”取决于用哪种度量
本题的两种度量会给出一致的结论，但这**并非必然**：存在 L1 认为 A 更近、L2 却认为 B 更近的例子（见 AI 拓展 §1）。因此比较大小时，必须在**同一种度量**下进行。

---

## 数学符号说明 (Notation)

- **候选权重向量 (Candidate Weight Vectors)**: $\mathbf{u}, \mathbf{v} \in \mathbb{R}^n$，本题 $n = 4$
- **L1 / L2 范数 (L1 / L2 Norm)**: $\|\mathbf{x}\|_1 = \sum_i |x_i|$，$\|\mathbf{x}\|_2 = \sqrt{\sum_i x_i^2}$
- **L∞ 范数 (L∞ Norm / Max Norm)**: $\|\mathbf{x}\|_\infty = \max_i |x_i|$，各分量绝对值的最大值
- **到原点的距离 (Distance to the Origin)**: $d(\mathbf{x}, \mathbf{0}) = \|\mathbf{x}\|$
- **L1/L2 比值 (L1/L2 Ratio)**: $\rho(\mathbf{x}) = \|\mathbf{x}\|_1 / \|\mathbf{x}\|_2$，本章用它量化数值分布的“均匀度”
- **扇入 (fan-in)**: $n_{\text{in}}$，一个神经元接收的输入个数，即其权重向量的维度
- **权重方差 (Weight Variance)**: $\sigma^2$，初始化时每个权重分量的方差

---

## 实践练习 (Problem 15)

### 哪个向量离原点更近？(Which Vector Is Closer to the Origin?)

**难度等级**: Beginner (初学者)  
**核心概念**: 用距离度量比较向量的大小 (Using distance metrics to compare vector magnitudes)

#### 问题描述 (Problem Statement)

有两个候选权重向量：$\mathbf{u} = [2, -1, 2, 0]$ 与 $\mathbf{v} = [1, 1, 1, 1]$。

哪一个离原点更近？请分别计算它们的 L2 距离与 L1 距离。

#### 给定数值 (Given Values)

$$\mathbf{u} = \begin{bmatrix} 2 \\ -1 \\ 2 \\ 0 \end{bmatrix}, \qquad \mathbf{v} = \begin{bmatrix} 1 \\ 1 \\ 1 \\ 1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “Two candidate weight vectors” | 两个 $4$ 维权重向量，比较它们的“大小” | 对 $\mathbf{u}$、$\mathbf{v}$ 各算范数 |
| “closer to the origin” | $d(\mathbf{x}, \mathbf{0}) = \lVert\mathbf{x}\rVert$ 更小者更近 | 数值小者胜出 |
| “Compute L2 and L1 distances for both” | 在两种度量下各比较一次 | 共 $4$ 个数值：$\lVert\mathbf{u}\rVert_2$、$\lVert\mathbf{v}\rVert_2$、$\lVert\mathbf{u}\rVert_1$、$\lVert\mathbf{v}\rVert_1$ |
| 原解答 Step 6 “v distributes magnitude evenly; u concentrates it” | $\mathbf{v}$ 四个分量大小相同，$\mathbf{u}$ 的分量大小不一且含 $0$ | 用 L1/L2 比值量化，见 Step 7 |
| Key Takeaway 中的权重初始化 | 范数决定输出的放大倍数 | 见 AI 拓展 §2–3 |

原解答的 Step 1 到 5 是计算与结论；Step 6 给出了定性的观察，但没有说明依据；Key Takeaway 则直接跳到了 Xavier 与 He 初始化。下面补上这两处的数学依据（Step 7、Step 8 与 AI 拓展）。

#### 各分量大小示意图 (Component Magnitude Diagram)

下图按绝对值画出每个分量（每个 `##` 代表绝对值 $1$）：

```text
  u = [ 2, -1,  2,  0]
    dim 1 | ####     2
    dim 2 | ##       1     (value is -1, bar shows |-1|)
    dim 3 | ####     2
    dim 4 |          0
            L1 = 2+1+2+0 = 5        L2 = sqrt(9) = 3

  v = [ 1,  1,  1,  1]
    dim 1 | ##       1
    dim 2 | ##       1
    dim 3 | ##       1
    dim 4 | ##       1
            L1 = 1+1+1+1 = 4        L2 = sqrt(4) = 2
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算 $\mathbf{u}$ 的 L2 距离**

$$\|\mathbf{u}\|_2 = \sqrt{2^2 + (-1)^2 + 2^2 + 0^2} = \sqrt{4 + 1 + 4 + 0} = \sqrt{9} = 3.0$$

**Step 2: 计算 $\mathbf{v}$ 的 L2 距离**

$$\|\mathbf{v}\|_2 = \sqrt{1^2 + 1^2 + 1^2 + 1^2} = \sqrt{1 + 1 + 1 + 1} = \sqrt{4} = 2.0$$

按 L2 比较：$2.0 < 3.0$，**$\mathbf{v}$ 更近**。

**Step 3: 计算 $\mathbf{u}$ 的 L1 距离**

$$\|\mathbf{u}\|_1 = |2| + |-1| + |2| + |0| = 2 + 1 + 2 + 0 = 5$$

**Step 4: 计算 $\mathbf{v}$ 的 L1 距离**

$$\|\mathbf{v}\|_1 = |1| + |1| + |1| + |1| = 1 + 1 + 1 + 1 = 4$$

按 L1 比较：$4 < 5$，**$\mathbf{v}$ 同样更近**。

**Step 5: 综合结论**

$\mathbf{v} = [1, 1, 1, 1]$ 在 L2 与 L1 两种度量下**都**比 $\mathbf{u}$ 更靠近原点 $\checkmark$。

**Step 6: 观察数值分布**

$\mathbf{v}$ 把“大小”**均匀**地摊在四个维度上；$\mathbf{u}$ 的分量大小不一（两个 $2$、一个 $1$、一个 $0$），数值更**集中**在少数维度上。

**Step 7（补充）: 用 L1/L2 比值量化“均匀”与“集中”**

对任意 $n$ 维向量，有如下夹逼不等式：

$$\|\mathbf{x}\|_2 \;\le\; \|\mathbf{x}\|_1 \;\le\; \sqrt{n}\,\|\mathbf{x}\|_2 \quad\Longrightarrow\quad 1 \le \rho(\mathbf{x}) = \frac{\|\mathbf{x}\|_1}{\|\mathbf{x}\|_2} \le \sqrt{n}$$

代入本题（$n = 4$，$\sqrt{n} = 2$）：

| 向量 | $\lVert\mathbf{x}\rVert_2 \le \lVert\mathbf{x}\rVert_1 \le \sqrt{n}\lVert\mathbf{x}\rVert_2$ | $\rho$ |
| --- | --- | --- |
| $\mathbf{u}$ | $3 \le 5 \le 6$ | $5/3 \approx 1.667$ |
| $\mathbf{v}$ | $2 \le 4 \le 4$ | $4/2 = 2$ |

* **右侧不等式**来自柯西-施瓦茨不等式：$\|\mathbf{x}\|_1 = \sum_i |x_i|\cdot 1 \le \|\mathbf{x}\|_2\cdot\|\mathbf{1}\|_2 = \sqrt{n}\,\|\mathbf{x}\|_2$，**等号当且仅当所有 $|x_i|$ 相等**。$\mathbf{v}$ 恰好取到等号（$\rho = 2 = \sqrt{4}$），这就是“完全均匀”的精确含义。
* **左侧不等式**：$\|\mathbf{x}\|_1^2 = \sum_i x_i^2 + (\text{非负交叉项}) \ge \|\mathbf{x}\|_2^2$，**等号当且仅当至多一个分量非零**（$\rho = 1$，最“集中”）。
* $\mathbf{u}$ 的 $\rho \approx 1.667$ 介于两者之间：它比 $\mathbf{v}$ 集中，但还不是只有一个非零分量的极端情形。所以“$\mathbf{u}$ 更集中”是**相对于 $\mathbf{v}$ 而言**的。

**Step 8（补充）: 距离只回答“多大”，方向要看夹角**

$$\mathbf{u}\cdot\mathbf{v} = 2\cdot 1 + (-1)\cdot 1 + 2\cdot 1 + 0\cdot 1 = 3, \qquad \cos\theta = \frac{3}{\|\mathbf{u}\|_2\,\|\mathbf{v}\|_2} = \frac{3}{3 \times 2} = 0.5 \;\Rightarrow\; \theta = 60^\circ$$

两个向量的夹角是 $60^\circ$（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。“离原点的远近”和“朝向哪里”是两个互相独立的信息。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. “更近”取决于度量：L1 与 L2 并不总是一致

再引入两个向量：$\mathbf{a} = [3, 0, 0, 0]$（只有一个非零分量）和 $\mathbf{b} = [2, 2, 0, 0]$。并补充两个常见的度量：**L∞ 范数**（最大的绝对分量）与 **L0“范数”**（非零分量的个数）。

| 向量 | L0（非零个数） | L1 | L2 | L∞ |
| --- | --- | --- | --- | --- |
| $\mathbf{u} = [2, -1, 2, 0]$ | $3$ | $5$ | $3$ | $2$ |
| $\mathbf{v} = [1, 1, 1, 1]$ | $4$ | $4$ | $2$ | $1$ |
| $\mathbf{a} = [3, 0, 0, 0]$ | $1$ | $3$ | $3$ | $3$ |
| $\mathbf{b} = [2, 2, 0, 0]$ | $2$ | $4$ | $2.83$ | $2$ |

* **$\mathbf{a}$ 与 $\mathbf{b}$ 是一个分歧的例子**：按 L1，$\mathbf{a}$ 更近（$3 < 4$）；按 L2，$\mathbf{b}$ 更近（$2.83 < 3$）；按 L∞ 也是 $\mathbf{b}$ 更近（$2 < 3$）。
* **$\mathbf{u}$ 与 $\mathbf{v}$ 在 L0 下也有分歧**：L0 认为 $\mathbf{u}$ 更“小”（$3 < 4$，更稀疏），而 L1、L2、L∞ 都认为 $\mathbf{v}$ 更近。注意 L0 并不是严格意义上的范数（它不满足 $\|c\mathbf{x}\| = |c|\,\|\mathbf{x}\|$），通常只是借用这个说法来数非零个数。
* **规律**：L2 对大分量更敏感，因为平方会放大它，所以倾向于认为“均匀”的向量更近；L1 对数值如何分布不敏感，只看总量。精确的表述是：**在 L1 距离相同的向量中，越均匀 L2 距离越小**。例如 $\mathbf{b}$ 与 $\mathbf{v}$ 的 L1 都是 $4$，但 $\|\mathbf{v}\|_2 = 2 < \|\mathbf{b}\|_2 \approx 2.83$。这与 [Problem 9](./09-comparing-l1-and-l2-norms.md) 中 L2 倾向“小而均匀”的权重、L1 倾向稀疏权重的结论一致。

### 2. $\|\mathbf{w}\|_2^2$ 恰好是信号方差的放大倍数

**预备：期望与方差 (Expectation & Variance)**。把输入的每个分量看作随机变量 $X$：**期望** $\mathbb{E}[X]$ 是它的理论平均值（[Problem 8](./08-feature-space-data-points-as-vectors.md) 中的样本均值就是它的估计）；**方差** $\operatorname{Var}(X) = \mathbb{E}\big[(X - \mathbb{E}[X])^2\big]$ 衡量它偏离平均值的程度。下面的推导只用到两条性质：

* **常数倍**：$\operatorname{Var}(cX) = c^2\operatorname{Var}(X)$；
* **独立可加**：若 $X$、$Y$ 相互独立（更一般地，只要不相关），则 $\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y)$。

设输入 $\mathbf{x}$ 的各分量相互独立、均值为 $0$、方差为 $1$，则对固定的 $\mathbf{w}$：

$$\operatorname{Var}(z) = \operatorname{Var}\Big(\sum_i w_i x_i\Big) = \sum_i w_i^2 \operatorname{Var}(x_i) = \|\mathbf{w}\|_2^2$$

也就是说**权重向量的 L2 距离的平方，就是这个神经元把输入方差放大的倍数**。对本题：$\mathbf{u}$ 把方差放大 $\|\mathbf{u}\|_2^2 = 9$ 倍，$\mathbf{v}$ 放大 $4$ 倍。

把每层近似成“方差乘以 $g = \|\mathbf{w}\|_2^2$”的理想模型，经过 $10$ 层之后方差被放大或缩小 $g^{10}$ 倍：

| 每层的 $g = \lVert\mathbf{w}\rVert_2^2$ | $10$ 层后的倍数 $g^{10}$ | 现象 |
| --- | --- | --- |
| $9$（类似 $\mathbf{u}$） | $\approx 3.5 \times 10^{9}$ | 激活爆炸 |
| $4$（类似 $\mathbf{v}$） | $\approx 1.0 \times 10^{6}$ | 仍然爆炸，只是慢一些 |
| $1$ | $1$ | 保持稳定 |
| $0.25$ | $\approx 9.5 \times 10^{-7}$ | 信号消失 |

这就是原文说的“离零太远，激活会爆炸；离零太近，信号会消失”的数学含义。反向传播的梯度也有类似的逐层累乘效应（见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) 的梯度爆炸）。

> **限定说明**：这是一个理想化的模型，假设每层输入近似独立、且不考虑激活函数的影响。它的价值在于说明**为什么范数必须被控制在一个合适的量级**，而不是精确预测真实网络的数值。

**同一个公式解释注意力中的 $1/\sqrt{d_k}$。** [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)、[Problem 8](./08-feature-space-data-points-as-vectors.md)、[Problem 11](./11-vector-projection-decomposing-signals.md) 都提到注意力分数要除以 $\sqrt{d_k}$，现在可以说明原因。设 Query、Key 的各分量相互独立、均值为 $0$、方差为 $1$，则每一项 $q_i k_i$ 的均值为 $0$、方差为 $\mathbb{E}[q_i^2]\,\mathbb{E}[k_i^2] = 1$，于是

$$\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = \sum_{i=1}^{d_k}\operatorname{Var}(q_i k_i) = d_k$$

点积的标准差随 $\sqrt{d_k}$ 增长：$d_k = 64$ 时标准差为 $8$。而 Softmax（$\operatorname{softmax}(\mathbf{s})_i = e^{s_i}/\sum_j e^{s_j}$）对分数的差距非常敏感：两个分数为 $[8, 0]$ 时，输出约为 $[0.99966,\ 0.00034]$，几乎是 One-Hot，进入梯度极小的饱和区；除以 $\sqrt{64} = 8$ 后变为 $[1, 0]$，输出约为 $[0.731,\ 0.269]$，分布平滑得多。所以缩放点积 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$ 的作用，就是把分数的方差拉回 $1$，防止 Softmax 饱和（Vaswani et al., 2017）。

### 3. Xavier 与 He 初始化：让权重落在“合适的距离”上

设一个神经元有 $n_{\text{in}}$ 个输入，权重各分量独立、均值为 $0$、方差为 $\sigma^2$，则它的权重向量满足

$$\mathbb{E}\big[\|\mathbf{w}\|_2^2\big] = n_{\text{in}}\,\sigma^2$$

由 §2，只要让这个量接近目标值，每层就能保持信号方差稳定：

* **线性或近似线性的激活（如 tanh 在零点附近）**：目标是 $\mathbb{E}\|\mathbf{w}\|^2 \approx 1$，即 $\sigma^2 = 1/n_{\text{in}}$。**Xavier（Glorot）初始化**取 $\sigma^2 = 2/(n_{\text{in}} + n_{\text{out}})$，在前向传播（需要 $1/n_{\text{in}}$）与反向传播（需要 $1/n_{\text{out}}$）之间折中；当 $n_{\text{in}} = n_{\text{out}}$ 时，两者相同。
* **ReLU 激活**：ReLU 会把负半轴截成 $0$，对关于零对称的 $z$，只保留一半的二阶矩：$\mathbb{E}[\operatorname{ReLU}(z)^2] = \tfrac{1}{2}\mathbb{E}[z^2]$。为了补偿，需要把方差翻倍，$\sigma^2 = 2/n_{\text{in}}$，此时 $\mathbb{E}\|\mathbf{w}\|^2 \approx 2$。这就是 **He（Kaiming）初始化**。

我们做了一次数值模拟来验证（$10$ 层 ReLU 网络，宽度 $200$，输入各分量为标准正态）：

| 初始化方差 | $10$ 层后激活的平均平方值（初始为 $1$） | 理论预期 |
| --- | --- | --- |
| $\sigma^2 = 1/n_{\text{in}}$ | $\approx 0.001$ | 每层减半，$2^{-10} \approx 0.00098$ |
| $\sigma^2 = 2/n_{\text{in}}$（He） | $\approx 0.8$（有限宽度的随机波动） | 保持在 $1$ 附近 |

把它和本题联系起来：当 $n_{\text{in}} = 4$ 时，He 初始化的典型权重向量满足 $\|\mathbf{w}\|_2^2 \approx 2$（$\|\mathbf{w}\|_2 \approx 1.41$），而候选向量 $\mathbf{u}$、$\mathbf{v}$ 的平方 L2 距离分别是 $9$ 和 $4$，**都远大于这个量级**。$\mathbf{v}$ 更近，所以更接近合理的初始化尺度，但它依然偏大。

> **注意——目标是“合适的距离”，不是“越近越好”**：
> * 目标值是 $1$ 或 $2$ 这样的量级，而不是 $0$。
> * 如果把权重全部初始化为精确的 $0$，同一层的所有神经元会输出完全相同的值、收到完全相同的梯度，永远无法分化，这称为**对称性问题 (Symmetry Problem)**；需要用随机初始化来**打破对称性 (Symmetry Breaking)**。
> * 各向量的范数随维度增长：全为 $1$ 的 $n$ 维向量，L2 范数是 $\sqrt{n}$（$n = 4$ 时为 $2$，$n = 100$ 时为 $10$）。所以初始化的方差必须依赖 $n_{\text{in}}$（分母里的 $n_{\text{in}}$ 正是为了抵消这一点）。

### 4. 初始化之后：权重衰减与归一化层

* **初始化决定起点，权重衰减控制漂移**：初始化把权重放在合适的距离上；训练中的 **L2 权重衰减**（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)、[Problem 9](./09-comparing-l1-and-l2-norms.md)）通过惩罚 $\|\mathbf{w}\|_2^2$，阻止它们漂得太远。
* **归一化层降低对尺度的敏感**：Batch Normalization 或 Layer Normalization（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）会对线性层的输出重新做标准化，因此把该线性层的权重整体乘以常数 $c$ 带来的放大会被抵消，输出不再受其影响。这也是现代网络对初始化尺度比早期网络宽容的原因之一，但合理的初始化依然是最简单有效的第一道保险。

### 5. 常见误区 (Common Pitfalls)

* **不同度量的数值不能互相比较**：$\|\mathbf{u}\|_1 = 5$ 与 $\|\mathbf{u}\|_2 = 3$ 描述的是同一个向量，不能说“$5 > 3$ 所以 L1 更远”。要比较，就在**同一种度量**下比较两个向量。
* **“更近”不等于“更好”**：初始化追求的是合适的量级，而不是零。
* **距离不含方向**：$\mathbf{u}$、$\mathbf{v}$ 的距离都能算出，但它们之间的夹角（$60^\circ$）要用点积另行计算。
* **范数大小还取决于输入尺度**：权重范数是否“合适”，要结合输入特征的数值范围来判断，这也是做 [Problem 8](./08-feature-space-data-points-as-vectors.md) 中特征缩放的原因。

### 6. 术语加油站 (Terminology Glossary)

* **距离度量 (Distance Metric)**：衡量两点远近的函数；由范数诱导的距离为 $d(\mathbf{p}, \mathbf{q}) = \|\mathbf{p} - \mathbf{q}\|$。
* **权重初始化 (Weight Initialization)**：训练开始前为权重赋予的初值；初值的尺度直接决定信号逐层是被放大还是被缩小。
* **fan-in**：一个神经元接收的输入个数，即其权重向量的维度 $n_{\text{in}}$。
* **柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality)**：$|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|_2\|\mathbf{b}\|_2$，本章用它证明 $\|\mathbf{x}\|_1 \le \sqrt{n}\,\|\mathbf{x}\|_2$。
* **对称性破缺 (Symmetry Breaking)**：用随机初始化让同层神经元从一开始就彼此不同，使它们能学到不同的特征。

---

> **核心要点 (Key Takeaway)**:  
> **“离原点多近”就是向量范数的大小：$\mathbf{v} = [1,1,1,1]$ 在 L2（$2 < 3$）和 L1（$4 < 5$）下都比 $\mathbf{u} = [2,-1,2,0]$ 更近，因为它把数值均匀地分布在各个维度上。**
>
> 但不同度量并不总是一致，比较必须在同一种度量下进行。更重要的是，权重向量的范数直接决定神经元对信号的放大倍数：在“输入方差为 $1$”的假设下，$\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \|\mathbf{w}\|_2^2$。离原点太远，激活会逐层爆炸；太近，信号会逐层消失。**Xavier 与 He 初始化**正是通过设定权重方差（使 $\mathbb{E}\|\mathbf{w}\|^2$ 约为 $1$ 或 $2$），把初始权重放在“合适的距离”上，而不是简单地越靠近零越好。
