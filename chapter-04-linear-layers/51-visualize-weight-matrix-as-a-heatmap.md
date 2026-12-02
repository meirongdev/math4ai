# 把权重矩阵画成热图 (Visualize a Weight Matrix as a Heatmap)

前几题都在算线性层：数参数、做前向、看偏置与叠加。本题换一种方式读它：把 $3 \times 4$ 的权重矩阵画成**热图 (Heatmap)**，用颜色表示每个 $W_{ij}$ 的正负与大小，从图上找出最强的连接、抑制性的连接和几乎不起作用的连接。

读热图要先弄清三件事：行和列各代表什么，颜色怎样对应到数值，以及图上的“强弱”到底说明了什么。后两件事最容易出错：色标的上下限不对称时，白色并不代表 $0$；权重的大小也只在输入尺度相同时才能比较，而且它表示的是灵敏度，不是某个样本上的实际贡献。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 热图的行与列：一行是一个输出神经元的权重

$\mathbf{W} \in \mathbb{R}^{3 \times 4}$ 有 $3$ 行、$4$ 列：每行对应一个输出神经元，每列对应一个输入特征，$W_{ij}$ 是从输入 $x_j$ 连向输出 $z_i$ 的权重（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §1）。这个 $\mathbf{W}$ 连同 $3$ 个偏置就是一个线性层 `nn.Linear(4, 3)`，一行权重加一个偏置是一个输出神经元（示意图中的层与代码中的层怎样对应，见 [卷积神经网络入门](../ai-primers/convolutional-neural-networks.md) §1.2）。

* **横着读一行**：输出 $z_i$ 对 $4$ 个输入各给多大的权重，即这个神经元“在听”哪些输入；
* **竖着读一列**：输入 $x_j$ 怎样同时影响 $3$ 个输出。

线性层的 $W_{ij}$ 恰好等于 $\partial z_i/\partial x_j$（[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1），所以权重热图也是一张灵敏度图：格子的颜色说明 $x_j$ 增加 $1$ 时 $z_i$ 变化多少、朝哪个方向变化。

### 2. 发散色图：颜色怎样对应到数值

热图先把每个数值 $w$ 换算成色图上的位置

$$t(w) = \frac{w - v_{\min}}{v_{\max} - v_{\min}} \in [0, 1]$$

再按位置取颜色。**发散色图 (Diverging Colormap)**（如蓝–白–红）在 $t = 0.5$ 处是白色，往两端分别加深成蓝色与红色。白色要代表 $0$，就必须让 $t(0) = 0.5$，即上下限关于 $0$ 对称：$v_{\min} = -v_{\max}$，通常取 $v_{\max} = \max_{ij}\lvert W_{ij}\rvert$。

亮度单调变化的**顺序色图 (Sequential Colormap)**（如 viridis）适合非负数据；用它画有正有负的权重时，$0$ 只是中间某个不起眼的颜色，正负一眼看不出来。

### 3. “一层学到了什么”：训练把 $\mathbf{W}$ 从随机初值推开

$\mathbf{W}$ 的数值不是人填的，而是训练调出来的。训练前，框架从随机分布中抽取初值：PyTorch `nn.Linear` 默认在 $n_{\text{in}} = 4$ 时取 $U(-0.5, 0.5)$（上下界 $1/\sqrt{4} = 0.5$，[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §1），这时的热图只是一片没有结构的噪声。训练的每一步，对一个样本按

$$\Delta W_{ij} = -\eta\,\delta_i\,x_j, \qquad \delta_i = \frac{\partial L}{\partial z_i}$$

更新每条连接（一批样本、损失取平均时，用各样本 $\delta_i x_j$ 的平均；推导见 [反向传播入门](../ai-primers/backpropagation.md) §3）：只有输入 $x_j$ 有信号、输出 $z_i$ 又有误差时，$W_{ij}$ 才会改变。成千上万步之后留下的数值，记录了在训练数据上哪个输入应当推高或压低哪个输出，这就是“学到的”权重。

假如本题的层用默认初始化，绝对值超过 $0.5$ 的 $5$ 个权重（$0.8$、$-0.6$、$0.9$、$-0.7$、$0.6$）都不可能是初值，只能是训练移动出来的。更直接的办法是画训练前后的差 $\Delta\mathbf{W} = \mathbf{W}_{\text{训练后}} - \mathbf{W}_{\text{初始}}$：它去掉了初值留下的随机成分，只显示训练改了什么。

“学到”只说明这些数值能降低训练损失，不说明模型理解了什么：训练数据中的虚假相关同样会被写进权重。形状 $3 \times 4$、学习率这类超参数，以及每个输入现算的 $\mathbf{z}$，都不是学到的（[Problem 1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) 概念入门 §3）。

---

## 数学符号说明 (Notation)

- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{3 \times 4}$，$W_{ij}$ 为从输入 $x_j$ 连向输出 $z_i$ 的权重，下标从 $1$ 开始（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md)）
- **色标位置 (Colormap Position)**: $t(w) = (w - v_{\min})/(v_{\max} - v_{\min})$；对称色标取 $v_{\max} = -v_{\min} = m = \max_{ij}\lvert W_{ij}\rvert$（概念入门 §2）
- **行范数与列范数 (Row & Column Norms)**: $\lVert\mathbf{W}_{i,:}\rVert$ 为第 $i$ 个输出的权重长度，$\lVert\mathbf{W}_{:,j}\rVert$ 为第 $j$ 个输入连出的权重长度（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）
- **输入标准差 (Input Standard Deviation)**: $\sigma_j$，第 $j$ 个输入特征在数据中的标准差（AI 拓展 §2）
- **误差信号与学习率 (Error Signal & Learning Rate)**: $\delta_i = \partial L/\partial z_i$（$L$ 为损失），$\eta$ 为学习率；$\Delta W_{ij}$ 为一步更新中 $W_{ij}$ 的变化量（概念入门 §3）

---

## 实践练习 (Problem 51)

### 把权重矩阵画成热图 (Visualize Weight Matrix as a Heatmap)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过可视化读出一层学到了什么 (Reading Weight Matrices Visually to Understand What a Layer Has Learned)

#### 问题描述 (Problem Statement)

给定 $3 \times 4$ 的权重矩阵 $\mathbf{W}$，画出它的热图，找出幅值最大（最强）的输入–输出连接，以及取负值（抑制性）的连接。

#### 给定数值 (Given Values)

$$\mathbf{W} = \begin{bmatrix} 0.8 & -0.3 & 0.5 & 0.1 \\ -0.6 & 0.9 & -0.2 & 0.4 \\ 0.3 & -0.7 & 0.6 & -0.5 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “$3 \times 4$ 的权重矩阵” | $3$ 个输出（行）、$4$ 个输入（列） | Step 1 |
| “最强的连接” | $\lvert W_{ij}\rvert$ 最大的元素 | Step 2，Step 7 |
| “抑制性（负）连接” | $W_{ij} < 0$：$x_j$ 增大时 $z_i$ 减小 | Step 3，AI 拓展 §1 |
| “画出热图” | 用对称的发散色图编码数值 | Step 5，Step 8 |

#### 热图示意图 (Heatmap Diagram)

```text
             in1      in2      in3      in4
          +--------+--------+--------+--------+
  out1    |  +0.8  |  -0.3  |  +0.5  |  +0.1  |
          |  +++   |   -    |   ++   |   .    |
          +--------+--------+--------+--------+
  out2    |  -0.6  |  +0.9  |  -0.2  |  +0.4  |
          |   --   |  +++   |   .    |   +    |
          +--------+--------+--------+--------+
  out3    |  +0.3  |  -0.7  |  +0.6  |  -0.5  |
          |   +    |  ---   |   ++   |   --   |
          +--------+--------+--------+--------+
```

* 用符号代替颜色：`+` 代表红色（正），`-` 代表蓝色（负），符号越多颜色越深；
* `+++` / `---`：$\lvert w\rvert \ge 0.7$；`++` / `--`：$0.45 \le \lvert w\rvert < 0.7$；`+` / `-`：$0.25 \le \lvert w\rvert < 0.45$；`.`：$\lvert w\rvert < 0.25$，接近白色。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 读懂形状与下标**

$\mathbf{W}$ 有 $3$ 行、$4$ 列：$3$ 个输出神经元，$4$ 个输入特征。$W_{ij}$ 位于第 $i$ 行第 $j$ 列，表示输入 $j$ 对输出 $i$ 的权重。

**Step 2: 最强的兴奋性连接**

最大的元素是 $W_{22} = 0.9$（第 $2$ 行第 $2$ 列）：输入 $2$ 增大时，输出 $2$ 增大得最多。它也是全表绝对值最大的元素，在热图上是最深的红色。

**Step 3: 最强的抑制性连接**

负元素有 $W_{32} = -0.7$、$W_{21} = -0.6$、$W_{34} = -0.5$、$W_{12} = -0.3$、$W_{23} = -0.2$。最小的是 $W_{32} = -0.7$，位于第 $3$ 行第 $2$ 列：输入 $2$ 增大时，输出 $3$ 减小得最多，在热图上是最深的蓝色。注意它是 $W_{32}$ 而不是 $W_{23}$：后者是第 $2$ 行第 $3$ 列的 $-0.2$。

**Step 4: 最弱的连接**

绝对值最小的是 $W_{14} = 0.1$，位于第 $1$ 行第 $4$ 列：输入 $4$ 几乎不影响输出 $1$，在热图上接近白色。

**Step 5: 颜色约定**

取对称色标 $m = \max\lvert W_{ij}\rvert = 0.9$，$v_{\min} = -0.9$、$v_{\max} = 0.9$：

$$t(w) = \frac{w + 0.9}{1.8}, \qquad t(0.9) = 1, \quad t(0) = 0.5, \quad t(0.1) \approx 0.5556, \quad t(-0.7) \approx 0.1111$$

$t = 1$ 是最深的红色，$t = 0.5$ 是白色，$t$ 接近 $0$ 是深蓝色。所以 $W_{22}$ 最红、$W_{32}$ 很蓝、$W_{14}$ 几乎是白色。

**Step 6: 按行、按列读出每个神经元在响应什么**

* **输出 1**：主要由输入 $1$（$+0.8$）与输入 $3$（$+0.5$）推高，对输入 $2$、$4$ 不敏感；
* **输出 2**：输入 $2$ 推高（$+0.9$）、输入 $1$ 压低（$-0.6$），即“输入 $2$ 大而输入 $1$ 小”时最强；
* **输出 3**：输入 $3$ 推高（$+0.6$），输入 $2$（$-0.7$）与输入 $4$（$-0.5$）压低。

按列看，输入 $2$ 对输出 $2$ 是 $+0.9$、对输出 $3$ 是 $-0.7$，它把这两个输出推向相反的方向。

**Step 7（补充）: 排序与行、列范数**

按绝对值从大到小：$0.9\ (W_{22})$，$0.8\ (W_{11})$，$0.7\ (W_{32})$，$0.6\ (W_{21}, W_{33})$，$0.5\ (W_{13}, W_{34})$，$0.4\ (W_{24})$，$0.3\ (W_{12}, W_{31})$，$0.2\ (W_{23})$，$0.1\ (W_{14})$。

把一行或一列的权重合成一个数，可以用它们的 L2 范数：

| | 平方和 | 范数 |
| --- | --- | --- |
| 行 1（输出 1） | $0.64 + 0.09 + 0.25 + 0.01 = 0.99$ | $\approx 0.9950$ |
| 行 2（输出 2） | $0.36 + 0.81 + 0.04 + 0.16 = 1.37$ | $\approx 1.1705$ |
| 行 3（输出 3） | $0.09 + 0.49 + 0.36 + 0.25 = 1.19$ | $\approx 1.0909$ |
| 列 1（输入 1） | $0.64 + 0.36 + 0.09 = 1.09$ | $\approx 1.0440$ |
| 列 2（输入 2） | $0.09 + 0.81 + 0.49 = 1.39$ | $\approx 1.1790$ |
| 列 3（输入 3） | $0.25 + 0.04 + 0.36 = 0.65$ | $\approx 0.8062$ |
| 列 4（输入 4） | $0.01 + 0.16 + 0.25 = 0.42$ | $\approx 0.6481$ |

行范数衡量一个输出对输入整体有多敏感（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）；列范数衡量一个输入对这一层整体有多大影响。本层中输入 $2$ 的影响最大，输入 $4$ 最小；结构化剪枝删除整列（输入特征）或整行（神经元）时，范数大小是常用的排序依据之一（结构化剪枝见 [Problem 44](../chapter-03-matrix-multiplication/44-sparse-matrix-zero-weights.md)）。

**Step 8（补充）: 色标不对称时会看错**

若不指定上下限，许多绘图库（如 matplotlib 的 `imshow`）默认用数据的最小值与最大值：$v_{\min} = -0.7$、$v_{\max} = 0.9$。此时

$$t(w) = \frac{w + 0.7}{1.6}, \qquad t(0.1) = 0.5, \qquad t(0) = \frac{0.7}{1.6} = 0.4375$$

白色落在 $0.1$ 上：$W_{14} = 0.1$ 显示为纯白，真正的 $0$ 反而是浅蓝色。画权重时应固定 $v_{\min} = -v_{\max}$，或使用以 $0$ 为中心的归一化（AI 拓展 §4）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 热图画的是灵敏度，不是贡献

权重热图显示的是 $\partial z_i/\partial x_j$。对某个具体输入，第 $j$ 个输入对 $z_i$ 的实际贡献是 $W_{ij}x_j$，它还取决于 $x_j$ 的正负与大小。取 $\mathbf{x} = [1, -1, 1, 1]$：

$$\mathbf{W} \odot \begin{bmatrix} 1 & -1 & 1 & 1 \end{bmatrix} = \begin{bmatrix} 0.8 & 0.3 & 0.5 & 0.1 \\ -0.6 & -0.9 & -0.2 & 0.4 \\ 0.3 & 0.7 & 0.6 & -0.5 \end{bmatrix}, \qquad \mathbf{z} = \mathbf{W}\mathbf{x} = \begin{bmatrix} 1.7 \\ -1.3 \\ 1.1 \end{bmatrix}$$

（每行乘以同一个 $\mathbf{x}$，再按行求和。）因为 $x_2 = -1$，“最强的抑制性连接” $W_{32}$ 对 $z_3$ 的贡献是 $+0.7$，“最强的兴奋性连接” $W_{22}$ 对 $z_2$ 的贡献反而是 $-0.9$。负权重只在输入非负时才总是起抑制作用（[Problem 21](../chapter-02-dot-product/21-dot-product-with-negative-weights.md) AI 拓展 §1）。

这张“权重乘输入”的贡献图就是“梯度 × 输入 (Gradient × Input)”归因在线性层上的形式。深层网络的 $\partial\text{输出}/\partial\text{输入}$ 随输入变化，没有一张固定的权重图可看，只能对每个样本单独计算，即显著性图 (Saliency Map)。

### 2. 幅值只在输入尺度相同时可比

“$\lvert W_{22}\rvert = 0.9$ 是最强的连接”默认 $4$ 个输入的尺度相同（[Problem 41](../chapter-03-matrix-multiplication/41-matrix-multiplication-as-feature-mixing.md) 概念入门 §3）。若输入 $4$ 的标准差是 $10$、其余为 $1$，输入波动一个标准差带来的变化是 $W_{ij}\sigma_j$，第 $4$ 列变成

$$[0.1, 0.4, -0.5] \times 10 = [1.0, 4.0, -5.0]$$

最强的连接变成 $W_{34}$，原来几乎是白色的 $W_{14}$ 也与 $W_{22}$ 相当。所以比较权重之前，先对输入做按列标准化，或者画 $W_{ij}\sigma_j$ 而不是 $W_{ij}$。

### 3. 热图能发现什么，不能说明什么

**容易读出含义的情形**：输出的行有固定含义、输入尺度相同时，热图最好读。MNIST 上的 Softmax 回归只有一个线性层，正好满足：$\mathbf{W}$ 为 $10 \times 784$，每行对应一个数字类别（输出层的行序由标签固定，不受下面说的置换对称影响），输入都是同一尺度的像素。把一行恢复成 $28 \times 28$ 的图像，红色区域大致呈现这个数字的形状：这些像素亮起会推高该类别的分数，蓝色区域则压低它。CNN 第一层的卷积核也能这样看（[卷积神经网络入门](../ai-primers/convolutional-neural-networks.md) §8.2）。

**能可靠发现的问题**：

* **几行完全相同**：同层神经元学到了一样的东西，常见原因是用同一个常数初始化，对称性没有被打破（[Problem 37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) AI 拓展 §1）；
* **整行或整列为 0**：对应的输出神经元或输入特征不起作用，可能是被剪枝，或从未得到梯度；
* **个别数值极大、出现 `NaN`**：训练可能已经发散。

**不能单凭热图下结论的情形**：

* **隐藏层的行序是任意的**：交换两个隐藏神经元，即同时置换第一层权重的行、偏置，以及下一层权重的列（$\mathbf{P}\mathbf{W}_1$、$\mathbf{P}\mathbf{b}_1$、$\mathbf{W}_2\mathbf{P}^T$，$\mathbf{P}$ 为置换矩阵），网络的输出完全不变。$h$ 个隐藏神经元有 $h!$ 种排列都表示同一个函数，训练出的行序只是其中之一，热图看上去杂乱是正常的，要先排序或聚类才可能看出结构。
* **特征不一定对应单个神经元**：一个特征常由多个神经元共同表示（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3），单看一行难以解释。

所以“看起来随机的权重说明欠拟合或初始化不当”并不可靠。大矩阵也画不全：$4096 \times 4096$ 的层约有 $1678$ 万个元素，比屏幕的像素还多。诊断训练问题时，跟踪每层权重的范数、更新量与权重之比、激活与梯度的统计量，比直接看权重热图更有效。

### 4. 代码实现与数值细节

```python
import numpy as np

W = np.array([[0.8, -0.3, 0.5, 0.1],
              [-0.6, 0.9, -0.2, 0.4],
              [0.3, -0.7, 0.6, -0.5]])
pos = lambda k: tuple(int(v) + 1 for v in np.unravel_index(k, W.shape))   # 下标从 1 开始

# Step 2-4：最大、最小、绝对值最小
print(pos(W.argmax()), pos(W.argmin()), pos(np.abs(W).argmin()))   # (2, 2) (3, 2) (1, 4)

# Step 7：行范数与列范数
print([round(float(v), 4) for v in np.linalg.norm(W, axis=1)])    # [0.995, 1.1705, 1.0909]
print([round(float(v), 4) for v in np.linalg.norm(W, axis=0)])    # [1.044, 1.179, 0.8062, 0.6481]

# Step 8：上下限取数据的最小值与最大值时，白色落在哪里
vmin, vmax = W.min(), W.max()
print(round(float((vmin + vmax) / 2), 4), round(float(-vmin / (vmax - vmin)), 4))   # 0.1 0.4375

# AI 拓展 §1：对 x = [1, -1, 1, 1] 的贡献 W_ij * x_j
x = np.array([1.0, -1.0, 1.0, 1.0])
print((W * x)[2].tolist(), (W @ x).round(1).tolist())   # [0.3, 0.7, 0.6, -0.5] [1.7, -1.3, 1.1]

# AI 拓展 §2：输入 4 的标准差为 10 时，第 4 列的 W_ij * sigma_j
print((W * np.array([1.0, 1.0, 1.0, 10.0]))[:, 3].tolist())       # [1.0, 4.0, -5.0]

# AI 拓展 §3：交换隐藏神经元 1 和 3，网络输出不变
b1 = np.array([0.1, -0.2, 0.05])
W2 = np.array([[1.0, -1.0, 0.5], [0.2, 0.3, -0.4]])
P = np.eye(3)[[2, 1, 0]]
net = lambda A, c, B, v: B @ np.maximum(A @ v + c, 0)
v = np.array([0.5, -1.0, 2.0, 0.3])
print(np.allclose(net(W, b1, W2, v), net(P @ W, P @ b1, W2 @ P.T, v)))   # True
```

用 matplotlib 画热图时，用 `CenteredNorm` 把白色固定在 $0$、上下限取对称：

```python
import matplotlib.pyplot as plt
from matplotlib.colors import CenteredNorm

fig, ax = plt.subplots()
im = ax.imshow(W, cmap="RdBu_r", norm=CenteredNorm(vcenter=0))   # 负为蓝、正为红
ax.set_xticks(range(4), [f"in{j}" for j in range(1, 5)])
ax.set_yticks(range(3), [f"out{i}" for i in range(1, 4)])
for (i, j), w in np.ndenumerate(W):
    ax.text(j, i, f"{w:+.1f}", ha="center", va="center",
            color="white" if abs(w) > 0.6 else "black")       # 深色格子上用白字
fig.colorbar(im)
```

### 5. 常见误区 (Common Pitfalls)

* **把 Keras 的 `kernel` 直接画成热图**：`kernel` 是 $\mathbf{W}^T$，形状为 `(in, out)`，画出来行是输入、列是输出，按本文的方式读会把输入和输出读反（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）。PyTorch 的 `weight` 就是 $\mathbf{W}$，可以直接画。
* **用顺序色图画有正有负的权重**：viridis 把 $-0.7$ 画成最暗、$0.9$ 画成最亮，$0$ 落在中间的青绿色，看不出哪些连接是负的（概念入门 §2）。
* **把注意力热图当成权重热图**：Transformer 中常见的注意力热图，画的是注意力权重 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})$（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) 概念入门 §2）。名字里也有“权重”，但它每个输入算一次，是随输入变化的激活值；权重热图画的是训练后固定的参数 $\mathbf{W}$，与输入无关。

---

> **核心要点 (Key Takeaway)**:  
> **$3 \times 4$ 的 $\mathbf{W}$ 中，行是 $3$ 个输出、列是 $4$ 个输入：最强的兴奋性连接是 $W_{22} = 0.9$（输入 $2 \to$ 输出 $2$），最强的抑制性连接是 $W_{32} = -0.7$（输入 $2 \to$ 输出 $3$），最弱的是 $W_{14} = 0.1$（输入 $4 \to$ 输出 $1$）。**
>
> 用以 $0$ 为中心、上下限对称（$\pm 0.9$）的发散色图，白色才代表 $0$。热图画的是灵敏度 $\partial z_i/\partial x_j$：实际贡献还要乘上输入，幅值也只在输入尺度相同时才能比较。热图能发现相同的行、全零的行列这类明确的问题，但隐藏层神经元的顺序是任意的，看上去随机并不说明欠拟合。
