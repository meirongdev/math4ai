# 给线性层加上偏置：把决策边界移离原点 (Add a Bias Term to a Linear Layer: Moving the Decision Boundary off the Origin)

[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) 的 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 中，偏置只是最后加上的一个数。本题比较带偏置与不带偏置的两种线性层，看 $\mathbf{b}$ 在几何上做了什么：取 $\mathbf{W} = [1, -1]$，$b$ 从 $0$ 变成 $1$，决策边界 $z = 0$ 从经过原点的直线 $x_2 = x_1$ 平移成 $x_2 = x_1 + 1$。

为什么需要偏置，[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 概念入门 §2 与 [神经元为什么这样计算](../ai-primers/neuron-forward-pass.md) §2 已经从单个神经元讲过。本题把平移量算准（沿坐标轴是 $1$，沿法向只有 $1/\sqrt{2}$），再看三个工程问题：多层网络能否弥补没有偏置，许多大模型为什么可以去掉偏置，以及偏置该怎样初始化、要不要做权重衰减。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 偏置把边界平移多远：沿法向找最近点

决策边界 $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} + b = 0\}$ 以 $\mathbf{w}$ 为法向量；$\mathbf{w}$ 不变、只改 $b$ 时，边界只做平行移动，$\mathbf{w}$、$b$ 同乘一个正数则边界不变（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3）。本题要算的是平移量：从原点出发沿 $\mathbf{w}$ 方向走，点 $\mathbf{x} = t\,\mathbf{w}$ 落在边界上的条件是

$$t\,\lVert\mathbf{w}\rVert^2 + b = 0 \;\Rightarrow\; t = -\frac{b}{\lVert\mathbf{w}\rVert^2}, \qquad \mathbf{x}_0 = -\frac{b}{\lVert\mathbf{w}\rVert^2}\,\mathbf{w}, \qquad \lVert\mathbf{x}_0\rVert = \frac{\lvert b\rvert}{\lVert\mathbf{w}\rVert}$$

$\mathbf{x}_0$ 是边界上离原点最近的点，$\lvert b\rvert/\lVert\mathbf{w}\rVert$ 是原点到边界的距离，所以平移距离不是 $b$，还要除以 $\lVert\mathbf{w}\rVert$。$b > 0$ 时 $\mathbf{x}_0$ 在 $-\mathbf{w}$ 方向上，原点满足 $z(\mathbf{0}) = b > 0$，落在正的一侧。

---

## 数学符号说明 (Notation)

- **输入向量 (Input Vector)**: $\mathbf{x} = [x_1, x_2]^T \in \mathbb{R}^2$
- **权重 (Weight)**: $\mathbf{W} = [1, -1] \in \mathbb{R}^{1 \times 2}$，只有一个输出，记它的唯一一行为 $\mathbf{w} = [1, -1]$
- **偏置 (Bias)**: $b$，本题取 $0$（不带偏置）或 $1$（带偏置）
- **预激活值 (Pre-activation)**: $z = \mathbf{w}\cdot\mathbf{x} + b$
- **决策边界 (Decision Boundary)**: $\{\mathbf{x} : z = 0\}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）
- **边界上离原点最近的点**: $\mathbf{x}_0 = -b\,\mathbf{w}/\lVert\mathbf{w}\rVert^2$，原点到边界的距离为 $\lvert b\rvert/\lVert\mathbf{w}\rVert$（概念入门 §1）
- **先验概率 (Prior)**: $\pi$，正类在数据中所占的比例（AI 拓展 §3）

---

## 实践练习 (Problem 48)

### 给线性层加上偏置 (Add Bias Term to a Linear Layer)

**难度等级**: Beginner (初学者)  
**核心概念**: 偏置让决策边界离开原点 (Why Bias Is Necessary to Shift the Decision Boundary away from the Origin)

#### 问题描述 (Problem Statement)

比较不带偏置的线性层 $z = \mathbf{W}\mathbf{x}$ 与带偏置的线性层 $z = \mathbf{W}\mathbf{x} + b$。取 $\mathbf{W} = [1, -1]$、$b = 1$，说明加上偏置后，决策边界 $z = 0$ 怎样变化。

#### 给定数值 (Given Values)

$$\mathbf{W} = \begin{bmatrix} 1 & -1 \end{bmatrix}, \qquad b = 1 \text{（带偏置）} \quad\text{或}\quad b = 0 \text{（不带偏置）}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “不带偏置 vs. 带偏置” | 分别求 $b = 0$ 与 $b = 1$ 时的 $\{\mathbf{x} : z = 0\}$ | Step 1–2 |
| “决策边界怎样变化” | 平移的方向与距离，以及哪些点的判断随之改变 | Step 3–4 |
| 为什么需要偏置 | 没有偏置时，什么样的点永远分不开 | Step 5 |

#### 决策边界示意图 (Decision Boundary Diagram)

```text
            ^x2     /B  /A
            |     /   /
            |   /   /
            | / P /
            /   /
          * | /
--------/---O-----------> x1
      /   / |
    /   /   |
  /   /     |
/   /       |
```

* 横轴为 $x_1$、纵轴为 $x_2$，$1$ 个单位横向占 $4$ 个字符、纵向占 $2$ 行，`O` 为原点；
* `A`：不带偏置的边界 $x_2 = x_1$，经过原点；
* `B`：$b = 1$ 时的边界 $x_2 = x_1 + 1$，与 `A` 平行，交 $x_2$ 轴于 $(0, 1)$、交 $x_1$ 轴于 $(-1, 0)$；
* `*`：`B` 上离原点最近的点 $(-0.5, 0.5)$（Step 3）；`P`：点 $(1, 1.5)$，位于两条边界之间（Step 4）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 不带偏置的边界**

$$z = 1 \cdot x_1 + (-1) \cdot x_2 = x_1 - x_2$$

$z = 0 \iff x_2 = x_1$。原点满足 $z(\mathbf{0}) = 0$，所以这条边界必过原点；$z > 0$ 的一侧是 $x_1 > x_2$，即直线的右下方。

**Step 2: 带偏置的边界**

$$z = x_1 - x_2 + 1$$

$z = 0 \iff x_2 = x_1 + 1$（等价地 $x_1 = x_2 - 1$）。两个截距：令 $x_1 = 0$ 得 $x_2 = 1$，令 $x_2 = 0$ 得 $x_1 = -1$。原点处 $z(\mathbf{0}) = 1 \ne 0$，边界不再经过原点，原点落在 $z > 0$ 的一侧。

**Step 3: 平移了多少**

两条边界斜率都是 $1$，互相平行。“平移了 $1$ 个单位”要说明方向：

* 沿 $x_2$ 方向：同一个 $x_1$ 处，边界从 $x_2 = x_1$ 升到 $x_1 + 1$，移动 $+1$；
* 沿 $x_1$ 方向：同一个 $x_2$ 处，边界从 $x_1 = x_2$ 移到 $x_2 - 1$，移动 $-1$；
* 沿法向（两条平行线之间的真实距离）：$\lVert\mathbf{w}\rVert = \sqrt{1^2 + (-1)^2} = \sqrt{2}$，

$$\text{距离} = \frac{\lvert b\rvert}{\lVert\mathbf{w}\rVert} = \frac{1}{\sqrt{2}} \approx 0.7071, \qquad \mathbf{x}_0 = -\frac{1}{2}\begin{bmatrix} 1 \\ -1 \end{bmatrix} = \begin{bmatrix} -0.5 \\ 0.5 \end{bmatrix}$$

验算：$z(\mathbf{x}_0) = -0.5 - 0.5 + 1 = 0$ ✓，$\lVert\mathbf{x}_0\rVert = \sqrt{0.25 + 0.25} \approx 0.7071$ ✓。边界朝 $-\mathbf{w}$ 方向（左上方）移动。

**Step 4: 哪些点的判断变了**

加上 $b = 1$ 后，每个点的 $z$ 都恰好增加 $1$：

| 点 | 不带偏置 $z = x_1 - x_2$ | 带偏置 $z = x_1 - x_2 + 1$ | 判断 |
| --- | --- | --- | --- |
| $O = (0, 0)$ | $0$（在边界上） | $1$ | 变为正 |
| $P = (1, 1.5)$ | $-0.5$ | $0.5$ | 负 → 正 |
| $Q = (2, 1)$ | $1$ | $2$ | 都为正 |
| $R = (0, 2)$ | $-2$ | $-1$ | 都为负 |

判断改变的只有满足 $-1 < x_1 - x_2 \le 0$ 的点，即 `A`、`B` 之间的带状区域（含 `A` 本身，不含 `B`）。

**Step 5: 同一条射线上的两个点**

取 $P = (1, 1.5)$ 与 $3P = (3, 4.5)$，它们在从原点出发的同一条射线上。

* 带偏置：$z(P) = 1 - 1.5 + 1 = 0.5 > 0$，$z(3P) = 3 - 4.5 + 1 = -0.5 < 0$，两点被分到两侧；
* 不带偏置：无论 $\mathbf{w}$ 取什么，$z(3P) = \mathbf{w}\cdot(3P) = 3\,z(P)$，两者同号（本题 $\mathbf{w}$ 下为 $-0.5$ 与 $-1.5$）。

一般地，没有偏置时 $z(\alpha\mathbf{x}) = \alpha\,z(\mathbf{x})$（$\alpha > 0$），同一条射线上的点只能得到同样的判断（[神经元为什么这样计算](../ai-primers/neuron-forward-pass.md) §2.2 用两位学生的成绩举过例子）。所以没有偏置的单层线性分类器，无论怎样训练权重，都不能把 $P$ 与 $3P$ 分开，也表达不了“$x_1 > 5$”这种对输入大小设门槛的规则。（无偏置可分的精确凸包判据见 [Problem 54](./54-linear-layer-without-bias-center-constraint.md) 概念入门 §2）

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 多层网络能弥补没有偏置吗？看激活函数在 0 处的值

设网络每一层都不带偏置，激活函数为 $f$：

* **$f(0) = 0$ 时（ReLU、tanh、GELU、SiLU）**：输入 $\mathbf{x} = \mathbf{0}$ 时，每一层的 $\mathbf{z}$ 都是 $\mathbf{0}$，激活也都是 $\mathbf{0}$，最终输出为 $0$。层数再多，输出层的决策边界仍然经过原点。
* **ReLU 还是正齐次的**：$\operatorname{ReLU}(\alpha z) = \alpha\operatorname{ReLU}(z)$（$\alpha > 0$，[Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §3），所以整个无偏置 ReLU 网络满足
  $$F(\alpha\mathbf{x}) = \mathbf{W}_3\operatorname{ReLU}\!\big(\mathbf{W}_2\operatorname{ReLU}(\mathbf{W}_1\,\alpha\mathbf{x})\big) = \alpha\,F(\mathbf{x})$$
  Step 5 的限制原样保留：深层无偏置 ReLU 网络对同一条射线上的点仍给出同号的输出，学不会对输入大小设门槛。tanh、GELU 不是正齐次的，原点仍在边界上，但同一射线上远近不同的点可以得到不同判断。
* **$f(0) \ne 0$ 时（如 Sigmoid，$\sigma(0) = 0.5$）**：隐藏层在输入为 $\mathbf{0}$ 时输出常数 $0.5$，下一层把它当作常数输入，效果相当于偏置，限制随之消失。

### 2. 偏置还可以从哪里来：为什么许多大模型去掉了偏置

偏置的作用是给每个输出提供一个与输入无关的常数项。只要网络中别处能提供这个常数，单个线性层不带偏置并不受限：

* **常数输入特征**：把 $\mathbf{x}$ 增广为 $[x_1, x_2, 1]$、权重取 $[1, -1, 1]$，不带偏置的层就算出了 $x_1 - x_2 + 1$（Bias Trick，[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5）。
* **归一化层的平移参数**：LayerNorm、BatchNorm 的平移 $\beta$ 就是下一层看到的常数项（BatchNorm 前的偏置为何多余，见 [Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §2）。LayerNorm 一般不抵消各通道偏置之差，见 [Problem 54](./54-linear-layer-without-bias-center-constraint.md) AI 拓展 §2。
* **可学习的输入**：语言模型的输入是可学习的词嵌入，所有词的嵌入可以共有一个分量，作用与常数特征相同。

LLaMA 系列的线性层都不设偏置，所用的 RMSNorm 也只有缩放、没有平移；它的输入不是固定的原始特征，而是由训练决定位置的词嵌入。Step 5 那种限制，主要出现在直接处理原始特征、又没有其他常数来源的小模型上。

### 3. 偏置的初始化：让初始输出等于先验

训练开始时权重很小，$\mathbf{w}\cdot\mathbf{x}$ 对输出的贡献也小，输出层的预测主要由偏置决定：$z \approx b$。二分类中正类比例为 $\pi$ 时，把偏置初始化为先验的 log-odds：

$$b = \ln\frac{\pi}{1 - \pi} \;\Rightarrow\; \sigma(b) = \pi$$

以 $\pi = 0.01$（$100$ 个样本中 $1$ 个正类）为例，$b = \ln(0.01/0.99) \approx -4.5951$。初始的平均二元交叉熵 (Binary Cross-Entropy, BCE)：

* $b = 0$：所有预测都是 $0.5$，每个样本的损失都是 $-\ln 0.5 \approx 0.6931$；
* $b = -4.5951$：正类损失 $-\ln 0.01 \approx 4.6052$，负类损失 $-\ln 0.99 \approx 0.01005$，平均为 $0.01 \times 4.6052 + 0.99 \times 0.01005 \approx 0.0560$。

$0.0560$ 是不看输入、只输出一个常数时能达到的最低损失，即这个先验的熵。从这里开始训练，前几步不必花在“学会正类很少”上，占 $99\%$ 的负类也不会在一开始产生过大的损失与梯度。RetinaNet（2017）在类别极不均衡的目标检测中，正是把分类输出层的偏置初始化为 $b = -\ln\big((1 - \pi)/\pi\big)$，$\pi = 0.01$，与上式相同。回归任务中，常把输出层偏置初始化为目标的均值，初始均方误差就等于目标的方差。

### 4. 偏置通常不做权重衰减

权重衰减把参数往 $0$ 拉（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §1）。对偏置这样做，等于偏好离原点近的边界（距离 $\lvert b\rvert/\lVert\mathbf{w}\rVert$），而原点在哪里取决于输入怎样中心化，并不是数据本身的性质；偏置的数量又只占参数的很小一部分（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §3），对过拟合影响不大。所以常见做法是只对权重矩阵做衰减，偏置与归一化层的参数不做，如 BERT 的参考实现把名字中含 `bias` 与 `LayerNorm` 的参数排除在权重衰减之外。PyTorch 中常按张量维度分组，见 AI 拓展 §5 的第二段代码。

### 5. 代码实现与数值细节

```python
import numpy as np

w = np.array([1.0, -1.0])
pts = {"O": [0, 0], "P": [1, 1.5], "Q": [2, 1], "R": [0, 2]}

# Step 4：每个点的 z 恰好增加 b = 1
for name, p in pts.items():
    p = np.array(p, float)
    print(name, w @ p, w @ p + 1.0)
# O 0.0 1.0
# P -0.5 0.5
# Q 1.0 2.0
# R -2.0 -1.0

# Step 3：边界上离原点最近的点与距离
b = 1.0
x0 = -b * w / (w @ w)
print(x0, round(abs(b) / np.linalg.norm(w), 4))   # [-0.5  0.5] 0.7071

# Step 5 与 AI 拓展 §1：无偏置的 ReLU 网络满足 F(3x) = 3F(x)
rng = np.random.default_rng(0)
W1, W2, W3 = rng.standard_normal((8, 2)), rng.standard_normal((8, 8)), rng.standard_normal((1, 8))
F = lambda x: W3 @ np.maximum(W2 @ np.maximum(W1 @ x, 0), 0)
P = np.array([1.0, 1.5])
print(np.allclose(F(3 * P), 3 * F(P)), F(np.zeros(2)))   # True [0.]

# AI 拓展 §3：偏置初始化为先验的 log-odds
pi = 0.01
b0 = np.log(pi / (1 - pi))
print(round(b0, 4), round(1 / (1 + np.exp(-b0)), 4))     # -4.5951 0.01
print(round(-np.log(0.5), 4), round(-(pi * np.log(pi) + (1 - pi) * np.log(1 - pi)), 4))   # 0.6931 0.056
```

在 PyTorch 中按维度分组，只对二维以上的权重做衰减：

```python
import torch
import torch.nn as nn

model = nn.Sequential(nn.Linear(2, 8), nn.ReLU(), nn.Linear(8, 1))
decay = [p for p in model.parameters() if p.ndim >= 2]      # 权重矩阵
no_decay = [p for p in model.parameters() if p.ndim < 2]    # 偏置（以及 LayerNorm 等的一维参数）
optimizer = torch.optim.AdamW([
    {"params": decay, "weight_decay": 0.1},
    {"params": no_decay, "weight_decay": 0.0},
], lr=1e-3)
print(len(decay), len(no_decay))                            # 2 2
```

### 6. 常见误区 (Common Pitfalls)

* **以为有了偏置，一条直线就能分开任何数据**：偏置只平移边界，不改变它是一条直线（超平面）这一事实。XOR 这类问题无论怎样平移都分不开，需要多层与非线性激活（[神经元为什么这样计算](../ai-primers/neuron-forward-pass.md) §4.1）。
* **加上常数特征后再做 Z-score 标准化**：常数列的标准差为 $0$，scikit-learn 的 `StandardScaler` 此时把缩放系数设为 $1$，减去均值后整列变成 $0$，Bias Trick 提供的偏置随之消失（Z-score 见 [Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md) AI 拓展 §1）。应先标准化原始特征，再拼接常数列，或直接使用层自带的偏置。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{W} = [1, -1]$ 时，不带偏置的边界 $x_2 = x_1$ 必过原点；加上 $b = 1$ 后变为 $x_2 = x_1 + 1$，与原边界平行，沿坐标轴各移 $1$ 个单位，沿法向只移 $\lvert b\rvert/\lVert\mathbf{w}\rVert = 1/\sqrt{2} \approx 0.7071$，原点落到 $z = 1 > 0$ 的一侧。**
>
> 权重决定边界的方向，偏置决定它的位置。没有偏置时，同一条射线上的点只能同号（$P$ 与 $3P$），只用 ReLU 等 $f(0) = 0$ 的激活函数，堆再多层也改变不了。实际网络中，常数项也可以来自常数特征、归一化层的平移或可学习的嵌入，所以许多大模型去掉了偏置；输出层的偏置常初始化为先验的 log-odds，且一般不做权重衰减。
