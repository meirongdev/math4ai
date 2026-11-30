# 两个二维向量的点积：对应相乘，再求和 (Compute the Dot Product of Two 2D Vectors: Multiply, Then Sum)

第 1 章已经多次用到点积 (Dot Product)：[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) 用它定义夹角与余弦相似度，[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 用它计算投影，[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 用它写出神经元的加权求和 $z = \mathbf{w}\cdot\mathbf{x} + b$。但在那些地方，它都只是一个辅助工具。从本章开始，点积成为主角。

点积值得单独用一章来讲，因为它是神经网络中**最基本、执行次数最多的运算**。每个神经元的加权求和、注意力机制里 Query 与 Key 的打分、卷积核在图像上每一次滑动得到的响应，归根结底都是同一个计算：**把对应分量相乘，再把乘积加起来**。本章会依次手算点积、从几何上把它理解为相似度的度量、把它放进神经元，最后看它如何驱动 Transformer 的注意力机制。

本章的核心公式：

$$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1b_1 + a_2b_2 + \cdots + a_nb_n = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$$

中间的求和是**代数定义**，告诉我们怎么算；最右边是**几何意义**，告诉我们算出来的数代表什么。本篇先用一个最小的例子把代数定义算熟，再证明这两种写法为什么相等。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 代数定义：对应分量相乘，再求和

* **生活例子**：在超市买了 $3$ 瓶牛奶和 $1$ 袋面包，单价分别是 $1$ 元和 $2$ 元，总价是 $3\times 1 + 1\times 2 = 5$ 元。“数量向量” $[3, 1]$ 与“单价向量” $[1, 2]$ 的点积，就是总价。牛奶的数量只能乘牛奶的单价，不能乘面包的单价，所以要**按位置配对**。
* **数学表述**：两个**同维度**向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$ 的点积，是把第 $i$ 个分量与第 $i$ 个分量相乘，再把这 $n$ 个乘积相加：

  $$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i$$

  其中求和符号 $\sum_{i=1}^{n}$ 表示“让 $i$ 从 $1$ 取到 $n$，把每一项加起来”。
* **四个要点**：
  * **结果是一个标量，不是向量**。因此点积也叫**标量积 (Scalar Product)**；在线性代数中，它是 $\mathbb{R}^n$ 上的标准**内积 (Inner Product)**。
  * **维度必须相同**：$[3, 1]$ 与 $[1, 2, 5]$ 无法逐一配对，不能做点积。
  * **位置的含义必须对齐**：第 $i$ 个分量在两个向量中要描述同一件事，比如同一个特征、同一个商品。如果把其中一个向量的分量顺序打乱，算出的数就没有意义了（与 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) 中向量相加要求的“位置语义对齐”是同一个道理）。
  * **与逐元素乘法的关系**：先做 [Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) 中的逐元素乘法（Hadamard 积）$\mathbf{a}\odot\mathbf{b} = [a_1b_1, \ldots, a_nb_n]$，再把各分量加起来，就是点积：$\mathbf{a}\cdot\mathbf{b} = \sum_i (\mathbf{a}\odot\mathbf{b})_i$。逐元素乘法的结果仍是向量，点积多做了一步求和，把向量压缩成一个数。按 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 的转置记号，点积也可以写成 $\mathbf{a}^T\mathbf{b}$。

### 2. 几何意义：$\|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$ 从哪里来？

[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) 直接使用了 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，并把它的推导留到了本章。下面给出两种推导。

**推导一（二维情形，用极坐标）**：由 [Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)，二维向量可以写成“长度 + 方向角”的极坐标形式。设 $\mathbf{a}$、$\mathbf{b}$ 与 $x$ 轴正方向的夹角（方向角）分别为 $\alpha$、$\beta$：

$$\mathbf{a} = \|\mathbf{a}\|\,[\cos\alpha,\ \sin\alpha], \qquad \mathbf{b} = \|\mathbf{b}\|\,[\cos\beta,\ \sin\beta]$$

代入代数定义：

$$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\,(\cos\alpha\cos\beta + \sin\alpha\sin\beta) = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos(\beta - \alpha)$$

最后一步用的是余弦差角公式 $\cos(\beta - \alpha) = \cos\beta\cos\alpha + \sin\beta\sin\alpha$。差角 $\beta - \alpha$ 可能是负数，也可能大于 $180^\circ$，但它的余弦总是等于两个向量夹角 $\theta \in [0^\circ, 180^\circ]$ 的余弦（例如差角为 $-45^\circ$ 或 $315^\circ$ 时，夹角都是 $45^\circ$）。所以 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$。

**推导二（任意维度，用余弦定理）**：以 $\mathbf{a}$、$\mathbf{b}$ 为两边，它们的差 $\mathbf{a} - \mathbf{b}$（[Problem 3](../chapter-01-vector-foundations/03-vector-subtraction-measuring-displacement.md) 中的位移向量）为第三边，构成一个三角形。

* 几何上，**余弦定理 (Law of Cosines)** 给出：$\|\mathbf{a} - \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\,\|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$；
* 代数上，按点积的定义展开（即 [Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) 中的距离–余弦关系）：$\|\mathbf{a} - \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\,\mathbf{a}\cdot\mathbf{b}$。

两式左边相同，比较右边即得 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$。在高维空间中，两个不共线的向量张成一个过原点的平面（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)），这个三角形就落在该平面内，所以余弦定理照样成立。两个向量共线时三角形退化为线段，此时 $\theta = 0^\circ$ 或 $180^\circ$，可以直接验证等式仍然成立。若其中一个是零向量，点积为 $0$，夹角则没有定义。

### 3. 点积的符号说明了什么

对非零向量，$\|\mathbf{a}\|$ 与 $\|\mathbf{b}\|$ 都是正数，所以**点积的正负号完全由夹角决定**：

| 点积 | 夹角 $\theta$ | 几何关系 | 放到神经元里（$\mathbf{w}\cdot\mathbf{x}$） |
| --- | --- | --- | --- |
| $> 0$ | $< 90^\circ$（锐角） | 大致同向 | 输入与权重方向一致，推高预激活值 |
| $= 0$ | $= 90^\circ$ | 正交 | 输入在权重方向上没有分量，贡献为 $0$ |
| $< 0$ | $> 90^\circ$（钝角） | 大致反向 | 输入与权重方向相反，拉低预激活值 |

本题的点积是 $5 > 0$，所以 $\mathbf{a}$ 与 $\mathbf{b}$ 的夹角一定是锐角（Step 4 会算出它恰好是 $45^\circ$）。如何不计算就判断点积的符号，并据此给向量对按相似度排序，见 [Problem 17](./17-interpret-dot-product-as-similarity.md)。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$，本题 $n = 2$；$a_i, b_i$ 为它们的第 $i$ 个分量
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i$，也写作 $\mathbf{a}^T\mathbf{b}$
- **求和符号 (Summation)**: $\sum_{i=1}^{n}$，把 $i = 1, 2, \ldots, n$ 对应的各项加起来
- **模长 (Magnitude / L2 Norm)**: $\|\mathbf{a}\| = \sqrt{\mathbf{a}\cdot\mathbf{a}}$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）
- **夹角 (Angle)**: $\theta \in [0^\circ, 180^\circ]$，两个非零向量之间的夹角
- **方向角 (Direction Angle)**: $\alpha, \beta$，向量与 $x$ 轴正方向的夹角，用 $\operatorname{atan2}(y, x)$ 计算（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）
- **逐元素乘法 (Hadamard Product)**: $\mathbf{a}\odot\mathbf{b} = [a_1b_1, \ldots, a_nb_n]$
- **标量投影 (Scalar Projection)**: $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \mathbf{a}\cdot\mathbf{b}/\|\mathbf{b}\|$（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）

---

## 实践练习 (Problem 16)

### 计算两个二维向量的点积 (Compute Dot Product of Two 2D Vectors)

**难度等级**: Beginner (初学者)  
**核心概念**: 逐元素相乘，再求和 (Element-wise multiplication followed by summation)

#### 问题描述 (Problem Statement)

给定两个二维向量 $\mathbf{a} = [3, 1]$ 与 $\mathbf{b} = [1, 2]$，把对应分量相乘再求和，计算点积 $\mathbf{a}\cdot\mathbf{b}$。

#### 给定数值 (Given Values)

$$\mathbf{a} = \begin{bmatrix} 3 \\ 1 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 1 \\ 2 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “把对应分量相乘再求和” | 先逐元素相乘（Hadamard 积），再把乘积加成一个数 | 按位置配对相乘、求和（概念入门 §1，Step 1–3） |
| “计算点积 $\mathbf{a}\cdot\mathbf{b}$” | 结果是一个标量；代数定义 $\sum a_ib_i$ 与几何形式 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$ 给出同一个数 | 算出点积，再用几何形式验证（概念入门 §2，Step 4） |

#### 计算示意图 (Computation Diagram)

```text
  a = [ 3 ,  1 ]
        *    *          <- 第 i 个分量与第 i 个分量配对相乘
  b = [ 1 ,  2 ]
        |    |
        v    v
        3  + 2  = 5     <- 把乘积加起来，得到一个标量
```

#### 几何示意图 (Geometry Diagram)

```text
  y
2 +       b..
  |      /   '-.
  |     /       ''-..
  |    /             '-.
1 +   /                .''a
  |  /            .---'
  | /      ...--''
  |/  .--''
  O-''----+-------+-------+----> x
  0       1       2       3
```

* 从原点 $O$ 出发的陡线 `/` 是 $\mathbf{b} = [1, 2]$，下方较平的线是 $\mathbf{a} = [3, 1]$，两者的夹角是 $45^\circ$（Step 4）。
* 上方从 $\mathbf{b}$ 的终点连到 $\mathbf{a}$ 的终点的线段是 $\mathbf{a} - \mathbf{b} = [2, -1]$。它恰好与 $\mathbf{b}$ 垂直，所以从 $\mathbf{a}$ 向 $\mathbf{b}$ 所在直线作垂线，垂足正好落在 $\mathbf{b}$ 的终点（Step 5）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 第一个分量相乘**

$$a_1 \times b_1 = 3 \times 1 = 3$$

**Step 2: 第二个分量相乘**

$$a_2 \times b_2 = 1 \times 2 = 2$$

**Step 3: 把乘积相加**

$$\mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2 = 3 + 2 = 5$$

点积的结果是一个标量 $5$ $\checkmark$。

**Step 4（补充）: 用几何形式 $\|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$ 验证**

先求两个向量的模长：

$$\|\mathbf{a}\| = \sqrt{3^2 + 1^2} = \sqrt{10} \approx 3.1623, \qquad \|\mathbf{b}\| = \sqrt{1^2 + 2^2} = \sqrt{5} \approx 2.2361$$

由点积反推夹角：

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \frac{5}{\sqrt{10}\cdot\sqrt{5}} = \frac{5}{\sqrt{50}} = \frac{5}{5\sqrt{2}} = \frac{1}{\sqrt{2}} \approx 0.7071 \quad\Longrightarrow\quad \theta = 45^\circ$$

再用方向角独立地验证这个夹角（推导一）：

$$\alpha = \operatorname{atan2}(1, 3) \approx 18.43^\circ, \qquad \beta = \operatorname{atan2}(2, 1) \approx 63.43^\circ, \qquad \beta - \alpha = 45.00^\circ \;\checkmark$$

两个向量都在第一象限（$x > 0$），所以这里用 $\arctan(y/x)$ 也能得到同样的结果；一般情形下应使用 $\operatorname{atan2}$（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）。最后代回几何形式：

$$\|\mathbf{a}\|\,\|\mathbf{b}\|\cos 45^\circ = \sqrt{50}\cdot\frac{\sqrt{2}}{2} = \frac{\sqrt{100}}{2} = 5 \;\checkmark$$

代数定义与几何形式给出了同一个数。

**Step 5（补充）: 用投影理解“5”这个数**

由 [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)，$\mathbf{a}$ 在 $\mathbf{b}$ 方向上的标量投影为 $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \mathbf{a}\cdot\mathbf{b}/\|\mathbf{b}\|$，移项即得：

$$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{b}\| \times \operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \sqrt{5} \times \frac{5}{\sqrt{5}} = \sqrt{5} \times \sqrt{5} = 5$$

也就是说，**点积 = 一个向量的长度 × 另一个向量在它方向上的投影长度**。本题有一个巧合：$\mathbf{a}$ 在 $\mathbf{b}$ 方向上的投影长度 $\sqrt{5}$ 恰好等于 $\|\mathbf{b}\|$，所以向量投影 $\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \frac{5}{5}\,\mathbf{b} = \mathbf{b}$，残差 $\mathbf{a} - \mathbf{b} = [2, -1]$ 与 $\mathbf{b}$ 正交：

$$(\mathbf{a} - \mathbf{b})\cdot\mathbf{b} = 2 \times 1 + (-1) \times 2 = 0 \;\checkmark$$

这正是几何示意图中的直角：$O$、$\mathbf{b}$ 的终点、$\mathbf{a}$ 的终点构成一个直角三角形，直角在 $\mathbf{b}$ 的终点处。又因为 $\theta = 45^\circ$，它还是等腰直角三角形：两条直角边 $\|\mathbf{b}\| = \|\mathbf{a} - \mathbf{b}\| = \sqrt{5}$，斜边 $\|\mathbf{a}\| = \sqrt{10} = \sqrt{2}\cdot\sqrt{5}$ $\checkmark$。

反过来投影也成立：$\operatorname{comp}_{\mathbf{a}}(\mathbf{b}) = 5/\sqrt{10} \approx 1.581$，而 $\|\mathbf{a}\| \times 1.581 \approx 3.1623 \times 1.581 \approx 5$。两种看法得到同一个点积，这也体现了交换律。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 同一次点积，在网络中的不同角色

把 $[3, 1]$ 与 $[1, 2]$ 放进不同的场景，同样的“$3 + 2 = 5$”有不同的含义：

| 场景 | 第一个向量 | 第二个向量 | 点积的含义 | 出处 |
| --- | --- | --- | --- | --- |
| 神经元 | 输入 $\mathbf{x} = [3, 1]$ | 权重 $\mathbf{w} = [1, 2]$ | 预激活值中的加权求和部分，加上偏置得 $z = 5 + b$ | [P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) |
| 注意力 | Query $\mathbf{q}$ | Key $\mathbf{k}$ | 相关性分数；实际使用缩放点积 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$，$d_k = 2$ 时为 $5/\sqrt{2} \approx 3.536$ | [P7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)、[P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) |
| 卷积 | 图像局部窗口展开成的像素向量 | 卷积核权重 | 特征图 (Feature Map) 上该位置的值 | [P10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)、[CNN 入门](../ai-primers/convolutional-neural-networks.md) |
| 语言模型输出层 | 最后一层的隐藏向量 $\mathbf{h}$ | unembedding 矩阵中某个词对应的那一行 | 该词的 logit，经 Softmax 变为下一个词的概率 | [P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) |

常说点积“决定神经元的激活强度 (activation strength)”，更准确地说，需要分清两步：

* **点积（加偏置）给出预激活值**：取 $b = 0$，则 $z = \mathbf{w}\cdot\mathbf{x} = 5$；
* **激活函数给出激活值**：ReLU 输出 $\max(0, 5) = 5$，Sigmoid 输出 $1/(1 + e^{-5}) \approx 0.9933$。

点积决定了 $z$ 的大小与正负，激活函数再把 $z$ 变成最终的激活强度。没有激活函数，层层堆叠的点积只会坍塌成一个线性变换（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 的“线性坍塌”）。完整的“点积 → 加偏置 → 激活”计算见 [Problem 18](./18-dot-product-in-a-single-neuron.md)。

### 2. 从一次点积到矩阵乘法：GPU 在算什么

* **一次 $n$ 维点积**需要 $n$ 次乘法和 $n - 1$ 次加法。硬件上通常写成 $n$ 次**乘加 (Multiply-Accumulate, MAC)**：$s \leftarrow s + a_i b_i$。统计算力时，1 次乘加一般计为 2 次浮点运算 (FLOPs)。
* **矩阵乘向量**（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）：输出的每个分量是矩阵的一行与输入向量的点积。
* **矩阵乘矩阵**：$\mathbf{C} = \mathbf{A}\mathbf{B}$ 的每个元素 $C_{ij}$ 是 $\mathbf{A}$ 的第 $i$ 行与 $\mathbf{B}$ 的第 $j$ 列的点积。$(m \times n)$ 矩阵乘以 $(n \times p)$ 矩阵，要做 $m \cdot p$ 次长度为 $n$ 的点积（手算一个 $2 \times 2$ 的完整例子见 [Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)）。
* **规模感**：在隐藏维度为 $4096$ 的模型中（如 LLaMA-7B），一个 $4096 \times 4096$ 的线性层每处理一个 token，就要做 $4096$ 次 $4096$ 维的点积，共 $4096^2 \approx 1678$ 万次乘加。

大模型在训练与推理中，绝大部分计算都花在这类矩阵乘法上。GPU 的 Tensor Core 等专用单元，就是为大规模并行地执行乘加而设计的。为什么要把很多个样本凑成一批再算，见 [Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §1。本题这次 $2$ 维点积，就是这一切计算的最小单位。

### 3. 点积会丢失信息：神经元“看不见”某些方向

点积把 $n$ 个数压缩成 $1$ 个数，必然丢失信息。仍以 $\mathbf{w} = [1, 2]$ 为权重，看几个不同的输入：

| 输入 $\mathbf{x}$ | $\mathbf{w}\cdot\mathbf{x}$ |
| --- | --- |
| $[3, 1]$（本题的 $\mathbf{a}$） | $3 + 2 = 5$ |
| $[5, 0]$ | $5 + 0 = 5$ |
| $[1, 2]$ | $1 + 4 = 5$ |
| $[-1, 3]$ | $-1 + 6 = 5$ |

四个不同的输入得到完全相同的 $5$，因为它们都落在直线 $x_1 + 2x_2 = 5$ 上。任意两个输入之差都与 $\mathbf{w}$ 正交，例如 $[5, 0] - [3, 1] = [2, -1]$，而 $[2, -1]\cdot[1, 2] = 0$。

* **结论**：一个神经元只“看得见”输入沿权重方向 $\mathbf{w}$ 的分量（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 的投影），与 $\mathbf{w}$ 垂直的变化完全被忽略。使 $\mathbf{w}\cdot\mathbf{x}$ 取同一个值的所有输入构成一条**等值线 (Level Set)**，在 $n$ 维中是一个超平面。[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 中的决策边界 $\mathbf{w}\cdot\mathbf{x} + b = 0$ 就是其中 $z = 0$ 的那一条。
* **为什么网络需要很多神经元**：一个神经元只看一个方向。一层 $m$ 个神经元的权重向量（权重矩阵的 $m$ 行）提供 $m$ 个观察方向，再配合非线性激活层层组合，网络才能区分复杂的输入。
* **消去律不成立**：$\mathbf{w}\cdot\mathbf{x} = \mathbf{w}\cdot\mathbf{x}'$ 推不出 $\mathbf{x} = \mathbf{x}'$，只能推出 $\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}') = 0$，即两者之差与 $\mathbf{w}$ 正交。

### 4. 点积同时度量方向与长度

从几何形式 $\|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$ 可以看出，点积大，可能是因为方向接近，也可能只是因为向量长。用 $\mathbf{a} = [3, 1]$ 与三个候选向量比较：

| 候选向量 | 与 $\mathbf{a}$ 的点积 | 与 $\mathbf{a}$ 的余弦相似度 |
| --- | --- | --- |
| $\mathbf{b} = [1, 2]$ | $5$ | $0.7071$（$45^\circ$） |
| $\mathbf{a} = [3, 1]$（自身） | $10$ | $1$（$0^\circ$） |
| $4\mathbf{b} = [4, 8]$ | $20$ | $0.7071$（$45^\circ$） |

$4\mathbf{b}$ 的点积最大，但它与 $\mathbf{a}$ 的方向一致程度不如 $\mathbf{a}$ 自身。所以“点积越大越相似”只有在长度受控时才成立。工程上的对应做法：

* **向量检索**：先对嵌入做 L2 归一化，此时内积等于余弦相似度（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）；
* **注意力**：除以 $\sqrt{d_k}$ 是为了抑制点积的方差随维度 $d_k$ 增长，避免 Softmax 饱和（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）；它不消除各个向量之间的长度差异。若要控制 $\mathbf{q}$、$\mathbf{k}$ 的长度，需要 QK-Norm 这类对 Query、Key 本身做归一化的方法。

不归一化时，长度也参与打分。是否要把长度从相似度中剥离，取决于任务。

### 5. 代数性质与代码实现

点积的几条性质都可以用本题的数验证：

| 性质 | 公式 | 本题验证 |
| --- | --- | --- |
| 交换律 | $\mathbf{a}\cdot\mathbf{b} = \mathbf{b}\cdot\mathbf{a}$ | $\mathbf{b}\cdot\mathbf{a} = 1 \times 3 + 2 \times 1 = 5$ |
| 数乘可提出 | $(c\,\mathbf{a})\cdot\mathbf{b} = c\,(\mathbf{a}\cdot\mathbf{b})$ | $(2\mathbf{a})\cdot\mathbf{b} = [6, 2]\cdot[1, 2] = 10 = 2 \times 5$ |
| 对加法的分配律 | $\mathbf{a}\cdot(\mathbf{b} + \mathbf{c}) = \mathbf{a}\cdot\mathbf{b} + \mathbf{a}\cdot\mathbf{c}$ | 取 $\mathbf{c} = \hat{\mathbf{e}}_1 = [1, 0]$：$\mathbf{a}\cdot[2, 2] = 8 = 5 + 3$ |
| 与自身的点积 | $\mathbf{a}\cdot\mathbf{a} = \lVert\mathbf{a}\rVert^2$ | $3^2 + 1^2 = 10 = (\sqrt{10})^2$ |

* 分配律那一行顺便说明：与标准基向量做点积，就是读出对应坐标，$\mathbf{a}\cdot\hat{\mathbf{e}}_1 = 3 = a_1$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）。
* “数乘可提出”与“分配律”两条合起来称为**线性**：固定一个向量，点积对另一个向量是线性的。再由交换律，两个参数都如此，所以点积是**双线性 (Bilinear)** 的。后面讲梯度时会用到它：$z = \mathbf{w}\cdot\mathbf{x}$ 对 $\mathbf{w}$ 的梯度恰好就是 $\mathbf{x}$（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §4 用数值演示了这一点）。
* **点积没有结合律**：$(\mathbf{a}\cdot\mathbf{b})\,\mathbf{c}$ 是标量乘向量，结果是向量；$\mathbf{a}\cdot(\mathbf{b}\cdot\mathbf{c})$ 则是向量与标量做点积，没有定义。因此 $\mathbf{a}\cdot\mathbf{b}\cdot\mathbf{c}$ 这种写法有歧义，不要使用。

在 NumPy 中：

```python
import numpy as np

a = np.array([3, 1])
b = np.array([1, 2])

np.dot(a, b)     # 5
a @ b            # 5    @ 是矩阵乘法运算符，作用于两个一维数组时就是点积
(a * b).sum()    # 5    先逐元素相乘，再求和
a * b            # array([3, 2])  这是逐元素乘法（Hadamard 积），不是点积！
```

PyTorch 中的 `torch.dot(x, y)` 只接受一维张量；批量计算时一般用 `x @ y` 或 `torch.matmul`。

### 6. 常见误区 (Common Pitfalls)

* **把逐元素乘法当成点积**：`a * b` 得到的是向量 $[3, 2]$，还差一步求和。
* **维度不一致**：二维向量不能与三维向量做点积，代码会直接报形状不匹配的错误。
* **点积大不等于更相似**：长度会放大点积（§4）。比较方向时应使用余弦相似度，或先做归一化。
* **点积为 $0$ 的含义**：对非零向量，它意味着夹角为 $90^\circ$；但零向量与任何向量的点积都是 $0$，此时没有夹角可言。
* **由点积相等推出向量相等**：§3 中四个不同的输入与同一个权重的点积都是 $5$。

### 7. 术语加油站 (Terminology Glossary)

* **点积 / 内积 / 标量积 (Dot Product / Inner Product / Scalar Product)**：$\mathbf{a}\cdot\mathbf{b} = \sum_i a_ib_i$，结果是标量。严格地说，内积是更一般的概念，点积是 $\mathbb{R}^n$ 上的标准内积。
* **余弦定理 (Law of Cosines)**：三角形中 $c^2 = a^2 + b^2 - 2ab\cos\theta$，$\theta$ 是边 $a$、$b$ 的夹角；本章用它证明点积的几何形式。
* **乘加 (Multiply-Accumulate, MAC)**：$s \leftarrow s + a_ib_i$，点积与矩阵乘法在硬件中的基本操作。
* **双线性 (Bilinearity)**：对两个参数分别都是线性的，点积就具有这一性质。
* **等值线 (Level Set)**：使 $\mathbf{w}\cdot\mathbf{x}$ 取同一个值的所有输入；二维中是一条与 $\mathbf{w}$ 垂直的直线，$n$ 维中是一个超平面。
* **unembedding**：语言模型输出层的矩阵 $\mathbf{W}_U \in \mathbb{R}^{V \times d}$（$V$ 为词表大小），它的第 $k$ 行与最后的隐藏向量的点积就是第 $k$ 个词的 logit。

---

> **核心要点 (Key Takeaway)**:  
> **点积就是对应分量相乘、再求和：$\mathbf{a}\cdot\mathbf{b} = 3 \times 1 + 1 \times 2 = 5$。它把两个向量压缩成一个标量，这个标量同时反映了方向的一致程度和两个向量的长度：$5 = \sqrt{10}\cdot\sqrt{5}\cdot\cos 45^\circ$。**
>
> 点积是每个人工神经元的核心运算：输入与权重的点积再加上偏置，得到预激活值 $z$，$z$ 经过激活函数后才成为神经元的激活强度。同一个运算还给出注意力分数、卷积响应和语言模型输出层的 logits。把成千上万次点积并行起来就是矩阵乘法，这也是 GPU 在训练与推理中做得最多的工作。
