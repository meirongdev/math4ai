# 无偏置线性层的原点约束 (Linear Layer Without Bias: The Origin Constraint)

[Problem 48](./48-add-bias-term-to-a-linear-layer.md) 用 $\mathbf{w} = [1, -1]$ 与 $b = 1$ 算出了偏置把决策边界沿坐标轴移动 $1$ 个单位、沿法向移动 $1/\sqrt{2}$ 的几何距离，并讨论了深层无偏置网络的缩放规律。本题回到同一组数值，专门追问**把偏置拿掉时究竟卡在哪里**：分界线被钉死在原点 $(0, 0)$ 上，这到底限制了哪些分类任务？

常见说法是“只要数据不关于原点对称，无偏置层就分不开”——这是不准确的。哪怕两类点全挤在第一象限、离原点远近悬殊，只要它们能被某条**过原点的直线**分别放进两侧，无偏置层一样能分开；真正让无偏置层束手无策的，是两类点在原点周围的角度互相交叠（即原点落进两类点拼成的特定凸包里）。下面把这个几何判据算清楚，再检验“先做数据去中心化”与“归一化层之前省掉偏置”在什么条件下成立。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 原点约束的几何本质：只按“方向半空间”划分

去掉偏置后，单输出线性层只算 $z = \mathbf{w}\cdot\mathbf{x} = \lVert\mathbf{w}\rVert\,\lVert\mathbf{x}\rVert\cos\theta$。对任意非零输入，$z$ 的正负号只取决于夹角余弦 $\cos\theta$：

* 分界线 $\{\mathbf{x} : \mathbf{w}\cdot\mathbf{x} = 0\}$ 是一条**经过原点**的超平面（二维中是过原点的直线），法向量 $\mathbf{w}$ 只决定它的朝向（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3）；
* 因为平面只有朝向自由度而没有平移自由度，从原点出发的同一条射线 $\alpha\mathbf{x}$（$\alpha > 0$）上所有点永远同号（[Problem 48](./48-add-bias-term-to-a-linear-layer.md) Step 5）。

加上偏置 $b$ 后，分界线变成 $\mathbf{w}\cdot\mathbf{x} + b = 0$，它可以在保持法向 $\mathbf{w}$ 不变的前提下沿法向平行移动 $\lvert b\rvert/\lVert\mathbf{w}\rVert$（[Problem 48](./48-add-bias-term-to-a-linear-layer.md) 概念入门 §1），从而脱离原点的锚定。

### 2. “不关于原点对称就分不开”为什么不对？精准的凸包判据

假设正类点集为 $\mathcal{C}_+$、负类点集为 $\mathcal{C}_-$。想要存在**某个**无偏置权重 $\mathbf{w}$ 把它们严格分开，即对所有 $\mathbf{x} \in \mathcal{C}_+$ 有 $\mathbf{w}\cdot\mathbf{x} > 0$，对所有 $\mathbf{x} \in \mathcal{C}_-$ 有 $\mathbf{w}\cdot\mathbf{x} < 0$（等价于 $\mathbf{w}\cdot(-\mathbf{x}) > 0$）。

把 $\mathcal{C}_+$ 和取反后的 $-\mathcal{C}_-$ 合并成集合 $S = \mathcal{C}_+ \cup (-\mathcal{C}_-)$，则条件等价于“所有 $\mathbf{s} \in S$ 都满足 $\mathbf{w}\cdot\mathbf{s} > 0$”。由超平面分离定理，对于有限点集，这样的 $\mathbf{w}$ 存在**当且仅当**：

$$\mathbf{0} \notin \operatorname{conv}\bigl(\mathcal{C}_+ \cup (-\mathcal{C}_-)\bigr)$$

这里 $\operatorname{conv}(S)$ 是 $S$ 的**凸包 (Convex Hull)**，即 $S$ 中所有点做非负且系数和为 $1$ 的加权平均（[Problem 27](../chapter-02-dot-product/27-weighted-voting-3-inputs-3-weights.md)）所覆盖的区域。这条判据直接解释了两件反直觉的事：

1. **完全不关于原点对称的数据，无偏置也能分开**：只要正、负两类各自张成的锥被某条过原点的直线隔开，$\mathbf{0}$ 就不在 $\operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$ 中；
2. **哪怕没有任何两点落在同一条射线上，无偏置也可能彻底失效**：只要能从 $\mathcal{C}_+$ 与 $-\mathcal{C}_-$ 里各凑出几个点做凸组合恰好得到 $\mathbf{0}$，那么**无论怎么调权重 $\mathbf{w}$**，无偏置单层都分不开它们（Step 4）。

---

## 数学符号说明 (Notation)

- **输入向量与权重向量 (Input & Weight Vectors)**: $\mathbf{x} = [x_1, x_2]^T \in \mathbb{R}^2$，$\mathbf{w} = [1, -1]^T \in \mathbb{R}^2$
- **偏置与预激活值 (Bias & Pre-activation)**: $b \in \{0, 1\}$，$z = \mathbf{w}\cdot\mathbf{x} + b$
- **正类、负类与凸包 (Classes & Convex Hull)**: $\mathcal{C}_+,\ \mathcal{C}_- \subset \mathbb{R}^2$，$\operatorname{conv}(S) = \{\sum_k \lambda_k\mathbf{s}_k : \lambda_k \ge 0,\ \sum_k \lambda_k = 1\}$
- **样本均值与归一化 (Centroid & Normalization)**: $\boldsymbol{\mu}$ 为数据均值向量；BatchNorm 沿批维度减均值，LayerNorm 沿特征维度减均值（AI 拓展 §1–§2）

---

## 实践练习 (Problem 54)

### 无偏置线性层的原点约束 (Linear Layer Without Bias — Center Constraint)

**难度等级**: Intermediate (中等)  
**核心概念**: 去掉偏置时线性层受到的几何约束 (Geometric Constraint When Bias Is Removed)

#### 问题描述 (Problem Statement)

对于一个 $2$ 输入、$1$ 输出且权重为 $\mathbf{w} = [1, -1]$ 的线性层，画出不带偏置（$b = 0$）时的决策边界；然后加上偏置 $b = 1$，说明边界如何移动，并分析无偏置层在什么几何条件下无法分开两类数据以及工程上的处理惯例。

#### 给定数值 (Given Values)

$$\mathbf{w} = \begin{bmatrix} 1 & -1 \end{bmatrix}, \qquad b = 0 \text{（无偏置）} \quad\text{与}\quad b = 1 \text{（带偏置）}$$

#### 题意解读 (Reading the Problem)

| 题目中的问题 | 数学与几何含义 | 对应步骤 |
| --- | --- | --- |
| “画出无偏置与带偏置的边界” | 比较 $x_1 - x_2 = 0$ 与 $x_1 - x_2 + 1 = 0$ | Step 1–3 |
| “原点约束何时导致分不开” | 检验 $\mathbf{0} \notin \operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$ | Step 4 |
| “工程上什么时候不加偏置” | 区分 BatchNorm、大模型 `bias=False` 等场景 | Step 5 |

#### 决策边界与可分性示意图 (Decision Boundary & Separability Diagram)

```text
                ^ x2  B   A
                |     /   /
                Q1  /   /
                | / P1/
                /   /
              * | /
--------Q2--/---O--------------> x1
          / P2/ |
        /   /   |
```

* 横轴为 $x_1$、纵轴为 $x_2$，横向 $4$ 字符、纵向 $2$ 行各代表 $1$ 个单位，`O` 为原点 $(0, 0)$；
* `A`：无偏置边界 $x_2 = x_1$，穿过原点 `O`；`B`：加上 $b = 1$ 后的边界 $x_2 = x_1 + 1$，与 `A` 平行，`*` 为 `B` 上离原点最近的点 $(-0.5, 0.5)$；
* `P1 = (1, 1.5)`、`P2 = (-1, -0.5)`（正类）落在 `A`、`B` 之间，`Q1 = (0, 2)`、`Q2 = (-2, 0)`（负类）落在 `B` 的左上方——`B` 把两类分开，而过原点的 `A`（以及任何旋转后的过原点直线）都做不到（Step 4）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 无偏置时的决策边界（$b = 0$）**

$$z = \mathbf{w}\cdot\mathbf{x} = x_1 - x_2$$

令 $z = 0$ 得 $x_2 = x_1$，即过原点 $(0, 0)$、斜率为 $1$ 的对角线。点 $(1, 1)$、$(-1, -1)$ 在边界上，右下方 $x_1 > x_2$ 为正侧（$z > 0$），左上方 $x_1 < x_2$ 为负侧（$z < 0$）。

**Step 2: 加上 $b = 1$ 后的决策边界**

$$z = x_1 - x_2 + 1$$

令 $z = 0$ 得 $x_1 = x_2 - 1$（即 $x_2 = x_1 + 1$）。边界交 $x_2$ 轴于 $(0, 1)$、交 $x_1$ 轴于 $(-1, 0)$：沿 $+x_2$ 方向上移了 $1$ 个单位（沿 $+x_1$ 方向左移了 $1$ 个单位），两条边界之间的实际垂直（法向）距离为 $\lvert b\rvert/\lVert\mathbf{w}\rVert = 1/\sqrt{2} \approx 0.7071$，最近点为 $(-0.5, 0.5)$（推导见 [Problem 48](./48-add-bias-term-to-a-linear-layer.md) Step 3）。

**Step 3: 偏置只平移，不改变斜率**

两道方程中 $x_1$ 与 $x_2$ 的系数比都是 $1 : (-1)$，法向量始终为 $\mathbf{w} = [1, -1]$、直线斜率始终为 $1$。权重 $\mathbf{w}$ 决定分界线的**朝向**，偏置 $b$ 只负责在保持平行的前提下平移它的**位置**。

**Step 4: 用数值检验“关于原点不对称”与“原点约束真正失败”的区别**

* **反例（不关于原点对称，但无偏置仍可分开）**：取 $\mathcal{C}_+ = \{(1, 0),\ (10, 1)\}$、$\mathcal{C}_- = \{(0, 1),\ (1, 10)\}$。两类全部位于第一象限，长度从 $1$ 到 $\sqrt{101}$、完全不关于原点对称，但代入 $z = x_1 - x_2$ 分别得 $+1, +9 > 0$ 与 $-1, -9 < 0$，无偏置就能完美分开。
* **正例（带偏置 $b = 1$ 可分，任何无偏置 $\mathbf{w}$ 都不可分）**：取示意图中的四点 $\mathcal{C}_+ = \{P_1 = (1, 1.5),\ P_2 = (-1, -0.5)\}$ 与 $\mathcal{C}_- = \{Q_1 = (0, 2),\ Q_2 = (-2, 0)\}$：
  1. **带 $b = 1$ 时轻松分开**：代入 $z = x_1 - x_2 + 1$，正类 $z(P_1) = 1 - 1.5 + 1 = +0.5$、$z(P_2) = -1 + 0.5 + 1 = +0.5$；负类 $z(Q_1) = 0 - 2 + 1 = -1$、$z(Q_2) = -2 - 0 + 1 = -1$。
  2. **去掉偏置后无解**（哪怕四点不在同一条射线上）：注意 $P_1 + P_2 = (0, 1) = \frac{1}{2}Q_1$，两边同乘 $0.4$ 得
     $$0.4\,P_1 + 0.4\,P_2 + 0.2\,(-Q_1) = \mathbf{0}$$
     因此 $\mathbf{0} \in \operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$。对**任意** $\mathbf{w}$，若 $\mathbf{w}\cdot P_1 > 0$ 且 $\mathbf{w}\cdot P_2 > 0$，则必有 $\mathbf{w}\cdot Q_1 = 2\,\mathbf{w}\cdot(P_1 + P_2) > 0$，不可能让 $Q_1$ 为负。

**Step 5: 工程上什么时候可以不加偏置**

每增加一个输出神经元，偏置只多占 $1$ 个标量参数（相比 $n_{\text{in}}$ 个权重几乎可忽略），所以处理原始特征的常规网络大多保留偏置。真正省略偏置主要有三类情形：

1. **紧接在 Batch Normalization 之前**：BatchNorm 沿批维度减去通道均值，会把前一层任何逐通道偏置 $b_c$ 抵消（而它自带的平移参数 $\beta_c$ 会接管偏置的作用，AI 拓展 §2）。
2. **大语言模型中的注意力与 FFN 线性层**：以 LLaMA 系列为例，各线性层均设 `bias=False`，同时配合前面来自词嵌入与归一化层的常数分量，在精简参数与优化器状态的同时不丢表达力（[Problem 48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §2）。
3. **刻意保持零输入不动或正齐次的结构**：例如需要严格满足 $F(\mathbf{0}) = \mathbf{0}$ 的残差分支或等变层。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 数据去中心化（减去均值）能代替偏置吗？

一种常见的补救想法是：既然无偏置把直线钉在原点，那把数据先做**中心化 (Centering)** $\tilde{\mathbf{x}} = \mathbf{x} - \boldsymbol{\mu}$（[Problem 3](../chapter-01-vector-foundations/03-vector-subtraction-measuring-displacement.md)），不就能分开吗？算一下就知道，中心化其实是把边界从 $(0, 0)$ 改钉到了**数据重心** $\boldsymbol{\mu}$ 上：

$$z = \mathbf{w}\cdot(\mathbf{x} - \boldsymbol{\mu}) = \mathbf{w}\cdot\mathbf{x} - \mathbf{w}\cdot\boldsymbol{\mu}$$

这相当于强行把偏置固定成 $b = -\mathbf{w}\cdot\boldsymbol{\mu}$。当最佳分界线恰好从两类重心的中间穿过时（比如样本均衡、对称的两团点），中心化有效；但只要一类点多、离得远或者带有偏斜点把 $\boldsymbol{\mu}$ 拉进另一类的凸包里，中心化同样无解。

用 Step 4 的点集验证：保持 $\mathcal{C}_+ = \{(1, 1.5),\ (-1, -0.5)\}$ 不变，把负类扩充为 $\mathcal{C}_- = \{(0, 2),\ (-2, 0),\ (-1, 4),\ (-3, 2)\}$。

* 带偏置 $b = 1$（$\mathbf{w} = [1, -1]$）：正类得 $[+0.5, +0.5]$，负类四个点分别得 $[-1, -1, -4, -4]$，仍然全部分开；
* 先做全样本均值中心化：这 $6$ 个点的均值恰好是 $\boldsymbol{\mu} = (-1, 1.5)$，而
  $$\frac{5}{12}(0, 2) + \frac{5}{12}(-2, 0) + \frac{2}{12}(-1, 4) = \bigl(-\frac{12}{12},\ \frac{18}{12}\bigr) = (-1, 1.5) = \boldsymbol{\mu}$$
  也就是说，中心化后的新原点 $\mathbf{0}$ 严格落在负类三个点围成的三角形内部（$\mathbf{0} \in \operatorname{conv}(\mathcal{C}_- - \boldsymbol{\mu})$）！因此不管选什么 $\mathbf{w}$，中心化后依然没有任何过新原点的直线能把两类分开。

### 2. 为什么 BatchNorm 前的偏置多余，而 LayerNorm 前的偏置一般不多余？

工程上常有人把“归一化层之前的线性层不需要偏置”推广到 LayerNorm，但两者的求均值方向不同，对偏置 $\mathbf{b} = [b_1, \dots, b_m]^T$ 的影响也完全不同：

| 归一化层 | 求均值的轴 | 对 $\mathbf{z} = \mathbf{u} + \mathbf{b}$ 减均值后的结果 | 前一层的偏置是否抵消 |
| --- | --- | --- | --- |
| **BatchNorm** | 沿批维度（跨样本，同一通道 $c$） | $(u_{n,c} + b_c) - (\bar{u}_c + b_c) = u_{n,c} - \bar{u}_c$ | **完全抵消**（不同样本同一通道加的是同一个 $b_c$） |
| **LayerNorm** | 沿特征维度（单样本内，跨通道） | $(u_{n,i} + b_i) - (\bar{u}_n + \bar{b}) = (u_{n,i} - \bar{u}_n) + (b_i - \bar{b})$ | **不抵消**（只消掉所有分量共同的均值 $\bar{b}$） |

只有当偏置所有分量碰巧相等（$b_1 = \dots = b_m$）时，LayerNorm 才把它完全消掉；只要各神经元偏置不同，相对差 $b_i - \bar{b}$ 会保留下来。所以 GPT-2 等使用 LayerNorm 的模型仍然保留了线性层偏置（[Problem 50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §2），而 LLaMA 去掉偏置是架构设计选择（[Problem 48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §2），不是因为“被归一化自动消掉了”。（RMSNorm 连减均值都没有，更不会抵消偏置。）

### 3. 拓展到多输出层：无偏置把特征空间切成“角锥”

当输出不止 $1$ 维、而是 $K$ 类 Softmax 分类层 $\mathbf{z} = \mathbf{W}\mathbf{x} \in \mathbb{R}^K$ 时，类别 $i$ 与 $j$ 的分界是 $z_i = z_j$，即

$$(\mathbf{W}_{i,:} - \mathbf{W}_{j,:})\cdot\mathbf{x} = 0$$

如果全层无偏置，所有两两类别之间的边界**全都经过原点**，整个 $\mathbb{R}^d$ 空间被切成若干个从原点辐射出去的**角锥 (Cones)**（对任意 $\alpha > 0$，$\arg\max_k (\mathbf{W}(\alpha\mathbf{x}))_k = \arg\max_k (\mathbf{W}\mathbf{x})_k$）：没有一个类别能占有“离原点较近的封闭区域”（比如圆盘或长方体盒子）。加上偏置 $\mathbf{b}$ 后，边界变成 $(\mathbf{W}_{i,:} - \mathbf{W}_{j,:})\cdot\mathbf{x} + (b_i - b_j) = 0$，各角锥可以自由平移，才能围出封闭的凸多面体决策区。

### 4. 代码实现与数值细节

```python
import numpy as np

w = np.array([1.0, -1.0])
b = 1.0

# Step 4a：不关于原点对称，但无偏置即可分开
C_pos_A = np.array([[1.0, 0.0], [10.0, 1.0]])
C_neg_A = np.array([[0.0, 1.0], [1.0, 10.0]])
print(C_pos_A @ w, C_neg_A @ w)                              # [1. 9.] [-1. -9.]

# Step 4b：带偏置 b=1 可分，任意无偏置 w 都不可分
C_pos_B = np.array([[1.0, 1.5], [-1.0, -0.5]])
C_neg_B = np.array([[0.0, 2.0], [-2.0, 0.0]])
print(C_pos_B @ w + b, C_neg_B @ w + b)                      # [0.5 0.5] [-1. -1.]

thetas = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
W_scan = np.column_stack([np.cos(thetas), np.sin(thetas)])
sep_B = np.all(C_pos_B @ W_scan.T > 0, axis=0) & np.all(C_neg_B @ W_scan.T < 0, axis=0)
print(bool(np.any(sep_B)))                                   # False

# AI 拓展 §1：中心化后均值落在负类凸包内，依然无解
C_neg_C = np.array([[0.0, 2.0], [-2.0, 0.0], [-1.0, 4.0], [-3.0, 2.0]])
mu = np.vstack([C_pos_B, C_neg_C]).mean(axis=0)
sep_C = np.all((C_pos_B - mu) @ W_scan.T > 0, axis=0) & np.all((C_neg_C - mu) @ W_scan.T < 0, axis=0)
print(mu.tolist(), bool(np.any(sep_C)))                      # [-1.0, 1.5] False

# AI 拓展 §2：BatchNorm 抵消偏置 vs. LayerNorm 不抵消偏置
U = np.array([[1.0, 2.0], [3.0, 0.0], [5.0, 4.0]])
b_vec = np.array([0.5, -1.5])
bn_diff = ((U + b_vec) - (U + b_vec).mean(axis=0, keepdims=True)) - (U - U.mean(axis=0, keepdims=True))
ln_diff = ((U + b_vec) - (U + b_vec).mean(axis=1, keepdims=True)) - (U - U.mean(axis=1, keepdims=True))
print(np.allclose(bn_diff, 0), ln_diff[0].tolist())          # True [1.0, -1.0]
```

在 PyTorch 中对照有偏置与无偏置线性层的参数，以及 BatchNorm 前通常设 `bias=False` 的写法：

```python
import torch
import torch.nn as nn

lin_no_bias = nn.Linear(2, 1, bias=False)
lin_with_bias = nn.Linear(2, 1, bias=True)
print(lin_no_bias.bias, lin_with_bias.bias.shape)   # None torch.Size([1])

block = nn.Sequential(
    nn.Linear(4, 8, bias=False),                    # 紧接 BatchNorm1d 时偏置多余
    nn.BatchNorm1d(8),
    nn.ReLU(),
)
```

### 5. 常见误区 (Common Pitfalls)

* **误以为“数据不关于原点对称，无偏置就一定分不开”**：如 Step 4a 所示，全在第一象限的 $[1, 0], [10, 1]$ 与 $[0, 1], [1, 10]$ 并不关于原点对称，但仍能被 $x_1 - x_2 = 0$ 完美分开。真正决定无偏置可分性的，是 $\mathbf{0} \notin \operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$。
* **误以为“做完特征减均值，就一定不再需要偏置”**：中心化只是把锚点从 $(0, 0)$ 换到了数据重心 $\boldsymbol{\mu}$；当数据重心被偏斜样本或类别不平衡拉进其中一类的凸包时，无偏置层仍然无解（AI 拓展 §1）。
* **误以为“LayerNorm 也会像 BatchNorm 一样把前一层偏置完全抵消”**：BatchNorm 跨样本对每个通道独立减均值，确实完全抵消逐通道偏置；LayerNorm 在单样本内部跨特征减均值，只抵消偏置的均值 $\bar{b}$，各分量之差 $b_i - \bar{b}$ 依然有效（AI 拓展 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **对 $\mathbf{w} = [1, -1]$，无偏置时决策边界 $x_2 = x_1$ 被钉死在原点 $(0, 0)$；加上 $b = 1$ 后边界平行移至 $x_2 = x_1 + 1$（斜率仍为 $1$、沿法向移动 $1/\sqrt{2}$），从而分开诸如 $\{(1, 1.5), (-1, -0.5)\}$ 与 $\{(0, 2), (-2, 0)\}$ 这类任何无偏置权重都无法分开的点集。**
>
> 无偏置层只按过原点的方向半空间（多分类中为从原点出发的角锥）划分输入，可分的充要条件是 $\mathbf{0} \notin \operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$，而不是“数据关于原点对称”；特征中心化只是把锚点改到数据重心 $\boldsymbol{\mu}$，仍可能失效。工程上 BatchNorm 之前常设 `bias=False`（因跨样本减均值会抵消 $b_c$），而 LayerNorm 一般不会抵消各通道偏置之差，大模型去掉偏置依靠的是嵌入、归一化自身参数或整体架构冗余。
