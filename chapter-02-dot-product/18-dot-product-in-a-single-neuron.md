# 单个神经元中的点积：一次完整的前向计算 (Dot Product in a Single Neuron: A Full Forward Pass)

[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 把神经元的加权求和写成 $z = \mathbf{w}\cdot\mathbf{x} + b$，算出预激活值 $z$ 就停了；[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 把点积本身算熟，并说明了它的几何意义。本篇把两者接起来，完整地走一遍单个神经元的**前向计算 (Forward Pass)**：

$$\underbrace{\mathbf{w}\cdot\mathbf{x}}_{\text{① 点积}} \;\longrightarrow\; \underbrace{z = \mathbf{w}\cdot\mathbf{x} + b}_{\text{② 加偏置}} \;\longrightarrow\; \underbrace{a = \sigma(z)}_{\text{③ 激活}}$$

全连接层、卷积层里的每个神经元都在重复这三步。本题的数值与 Problem 12 很像，点积也同为 $-0.7$，这并不是巧合（AI 拓展 §1 会解释）。与 Problem 12 不同的是，本题会把第 ③ 步 Sigmoid 激活真正算出来，并说明输出 $a \approx 0.45$ 代表什么。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 神经元的前向计算：三步走

* **生活例子**：判断一封邮件是不是垃圾邮件。先把“链接个数”“感叹号个数”“发件人是否在通讯录里”等特征分别乘以各自的权重再求和（点积），加上一个基准分（偏置），最后把这个可正可负、没有上下限的分数压缩成 $0$ 到 $1$ 之间的“垃圾邮件程度”（激活函数）。
* **前向传播 (Forward Pass)**：数据从输入出发，逐层往输出方向计算的过程（[Problem 1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) 中提到过这个词）。与之相对的是**反向传播 (Backward Pass / Backpropagation)**：从输出往回计算每个参数该怎样调整（梯度）。导数与链式法则将在后续章节系统讲解，AI 拓展 §4 会先用数值做一个直观演示。
* **三步各自的作用**：
  * **① 点积** $\mathbf{w}\cdot\mathbf{x}$：衡量输入与权重的“对齐程度”，把 $n$ 个输入压缩成一个数（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）；
  * **② 加偏置** $z = \mathbf{w}\cdot\mathbf{x} + b$：平移判定的门槛，得到预激活值，也就是 logit（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）；
  * **③ 激活** $a = \sigma(z)$：施加非线性，没有这一步，多层网络会坍塌成一层线性变换（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 的“线性坍塌”）。
  * 为什么神经元恰好由这三步组成、缺一不可，见 [AI 背景知识：神经元为什么这样计算](../ai-primers/neuron-forward-pass.md)。

### 2. 指数函数与 Sigmoid (Exponential Function & Sigmoid)

Sigmoid 的公式 $\sigma(z) = \dfrac{1}{1 + e^{-z}}$ 中出现了 $e^{-z}$，先补充需要的背景。

**指数函数 (Exponential Function)**。$e \approx 2.71828$ 是**自然常数**，$e^t$ 表示 $e$ 的 $t$ 次方。本篇只用到它的五条性质：

| 性质 | 公式 | 例子 |
| --- | --- | --- |
| 零次方为 $1$ | $e^0 = 1$ | |
| 永远为正 | 对任意 $t$，$e^t > 0$ | $e^{-10} \approx 0.0000454$，很小但仍大于 $0$ |
| 负指数是倒数 | $e^{-t} = 1/e^t$ | $e^{-0.2} = 1/e^{0.2} \approx 1/1.2214 \approx 0.8187$ |
| 单调递增，且增长极快 | $t$ 越大，$e^t$ 越大 | $e^{5} \approx 148.4$，$e^{10} \approx 22026$ |
| $t$ 很小时近似线性 | $e^t \approx 1 + t$ | $e^{0.2} \approx 1.2214 \approx 1.2$ |

它的反函数是**自然对数 (Natural Logarithm)** $\ln$：$\ln(e^t) = t$，例如 $\ln(0.8187) \approx -0.2$。AI 拓展 §3 会用到它。

**Sigmoid 的性质**都可以从上面几条推出来：

* **输出在 $(0, 1)$ 之间**：$e^{-z} > 0$，所以分母 $1 + e^{-z} > 1$，于是 $0 < \sigma(z) < 1$。
* **$\sigma(0) = \tfrac{1}{2}$**：$e^0 = 1$，$\sigma(0) = 1/(1 + 1) = 0.5$。
* **单调递增**：$z$ 越大，$e^{-z}$ 越小，分母越小，$\sigma(z)$ 越大。因此 **$z > 0 \iff \sigma(z) > 0.5$**，$z$ 的正负号决定输出落在 $0.5$ 的哪一侧。
* **对称性** $\sigma(-z) = 1 - \sigma(z)$：
  $$1 - \sigma(z) = \frac{e^{-z}}{1 + e^{-z}} \overset{\text{分子分母同乘 } e^{z}}{=} \frac{1}{e^{z} + 1} = \sigma(-z)$$
* **零点附近近似线性** $\sigma(z) \approx \tfrac{1}{2} + \tfrac{z}{4}$：$|z|$ 很小时 $e^{-z} \approx 1 - z$，所以 $\sigma(z) \approx \dfrac{1}{2 - z}$；又因为 $\left(\tfrac{1}{2} + \tfrac{z}{4}\right)(2 - z) = 1 - \tfrac{z^2}{4} \approx 1$（$z = -0.2$ 时 $z^2/4$ 只有 $0.01$），所以 $\dfrac{1}{2 - z} \approx \tfrac{1}{2} + \tfrac{z}{4}$。

| $z$ | $-4$ | $-2$ | $-1$ | $-0.2$ | $0$ | $1$ | $2$ | $4$ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| $\sigma(z)$ | $0.0180$ | $0.1192$ | $0.2689$ | $0.4502$ | $0.5$ | $0.7311$ | $0.8808$ | $0.9820$ |
| 线性近似 $\tfrac{1}{2} + \tfrac{z}{4}$ | $-0.5$ | $0$ | $0.25$ | $0.45$ | $0.5$ | $0.75$ | $1.0$ | $1.5$ |

$z = -0.2$ 时线性近似 $0.45$ 与真实值 $0.4502$ 几乎相同；$|z| \ge 2$ 时近似已经明显失效，甚至跑出 $(0, 1)$ 的范围。

#### Sigmoid 曲线示意图 (Sigmoid Curve)

```text
 1.0 +                        |           *************
 0.9 +                        |      *****
 0.8 +                        |    **
 0.7 +                        |  **
 0.6 +                        |**
 0.5 +                        *
 0.4 +                      *o|   <- 本题：z = -0.2，a ≈ 0.45
 0.3 +                    **  |
 0.2 +                  **    |
 0.1 +             *****      |
 0.0 +*************           |
     +-------------------------------------------------
      -6      -4      -2      0       2       4       6     z
```

* **中间一段**（约 $|z| \le 1$）接近一条斜率为 $\tfrac{1}{4}$ 的直线：$z$ 的变化几乎按比例传到输出。
* **两端**（约 $|z| \ge 4$）几乎水平，称为**饱和区 (Saturation)**：$z$ 再怎么变，输出也几乎不动。AI 拓展 §4 会说明饱和为什么会让训练变慢。
* 本题的 $z = -0.2$ 落在曲线最陡的位置附近。

### 3. 点积在神经元里做什么：与“模板”比对

由 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)，点积可以写成

$$\mathbf{w}\cdot\mathbf{x} = \|\mathbf{w}\|\,\|\mathbf{x}\|\cos\theta = \|\mathbf{w}\| \times \operatorname{comp}_{\mathbf{w}}(\mathbf{x})$$

* **权重向量是神经元要找的“模板”**：由柯西-施瓦茨不等式（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）$|\mathbf{w}\cdot\mathbf{x}| \le \|\mathbf{w}\|\,\|\mathbf{x}\|$，在输入长度固定时，$\mathbf{x}$ 与 $\mathbf{w}$ 同向（$\theta = 0^\circ$）时点积最大，反向（$\theta = 180^\circ$）时最小，垂直时为 $0$（等号条件的证明，以及长度不固定时为什么不成立，见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md)）。所以 $\cos\theta$ 就是“输入有多像模板”。这种看法叫**模板匹配 (Template Matching)**，CNN 的卷积核就是在图像的每个位置做这样的比对（[CNN 入门](../ai-primers/convolutional-neural-networks.md)）。
* **神经元只看沿 $\mathbf{w}$ 方向的分量**：与 $\mathbf{w}$ 垂直的变化不影响点积（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §3）。
* **偏置决定门槛**：
  $$a > 0.5 \iff z > 0 \iff \mathbf{w}\cdot\mathbf{x} > -b \iff \operatorname{comp}_{\mathbf{w}}(\mathbf{x}) > -\frac{b}{\|\mathbf{w}\|}$$
  也就是说，输入在模板方向上的投影超过门槛 $-b/\|\mathbf{w}\|$ 时，输出才大于 $0.5$。$b > 0$ 时门槛为负，神经元更容易被“打开”；$b < 0$ 时门槛为正，需要更强的证据。$z = 0$ 的所有输入构成 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 中的决策边界（超平面）。

---

## 数学符号说明 (Notation)

- **输入向量 (Input Vector)**: $\mathbf{x} = [x_1, \ldots, x_n]^T \in \mathbb{R}^n$，本题 $n = 3$
- **权重向量 (Weight Vector)**: $\mathbf{w} = [w_1, \ldots, w_n]^T \in \mathbb{R}^n$
- **偏置 (Bias)**: $b \in \mathbb{R}$
- **点积 (Dot Product)**: $\mathbf{w}\cdot\mathbf{x} = \sum_{i=1}^{n} w_i x_i$；由交换律 $\mathbf{x}\cdot\mathbf{w} = \mathbf{w}\cdot\mathbf{x}$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **预激活值 / logit (Pre-activation)**: $z = \mathbf{w}\cdot\mathbf{x} + b$
- **Sigmoid 激活函数**: $\sigma(z) = \dfrac{1}{1 + e^{-z}}$；**激活值 (Activation)**: $a = \sigma(z)$
- **Sigmoid 的斜率 (Slope)**: $\sigma'(z) = \sigma(z)\,(1 - \sigma(z))$，即 $z$ 变化一点点时，$a$ 变化的倍数（推导见后续微积分章节）
- **自然常数与指数函数**: $e \approx 2.71828$，$e^t$；**自然对数**: $\ln t$，满足 $\ln(e^t) = t$
- **模长、夹角、标量投影**: $\|\mathbf{x}\|$、$\theta$、$\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) = \mathbf{w}\cdot\mathbf{x}/\|\mathbf{w}\|$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)、[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)、[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **增广向量 (Augmented Vectors)**: $\tilde{\mathbf{x}} = [\mathbf{x};\, 1]$，$\tilde{\mathbf{w}} = [\mathbf{w};\, b]$，在末尾各追加一个分量
- **批量输入矩阵 (Batch Input Matrix)**: $\mathbf{X} \in \mathbb{R}^{N \times n}$，每一行是一个输入样本

---

## 实践练习 (Problem 18)

### 单个神经元中的点积 (Dot Product in a Single Neuron)

**难度等级**: Beginner (初学者)  
**核心概念**: 用点积完成单个神经元的完整前向计算 (Computing the full forward pass of one neuron using the dot product)

#### 问题描述 (Problem Statement)

一个神经元的输入为 $\mathbf{x} = [2, 3, -1]$，权重为 $\mathbf{w} = [0.5, -0.3, 0.8]$，偏置为 $b = 0.5$。计算预激活值 $z = \mathbf{x}\cdot\mathbf{w} + b$，再施加 Sigmoid 激活 $\sigma(z) = \dfrac{1}{1 + e^{-z}}$，得到神经元的输出。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 2 \\ 3 \\ -1 \end{bmatrix}, \quad \mathbf{w} = \begin{bmatrix} 0.5 \\ -0.3 \\ 0.8 \end{bmatrix}, \quad b = 0.5$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “预激活值 $z = \mathbf{x}\cdot\mathbf{w} + b$” | 点积满足交换律，$\mathbf{x}\cdot\mathbf{w} = \mathbf{w}\cdot\mathbf{x}$，与 Problem 12 的写法 $z = \mathbf{w}\cdot\mathbf{x} + b$ 相同 | 逐项相乘、求和、加偏置（Step 1–3） |
| “施加 Sigmoid 激活” | $a = \sigma(z) = 1/(1 + e^{-z})$ | 注意 $-z$ 的符号和分母中的 $1$（Step 4） |
| “神经元的输出” | 连续值 $a \in (0, 1)$，不是严格的“开/关”；$0.5$ 对应 $z = 0$（决策边界） | 判断 $a$ 落在 $0.5$ 的哪一侧、离边界多远（Step 5，AI 拓展 §3） |

#### 计算示意图 (Computation Diagram)

```text
   输入 x          权重 w            乘积 x_i·w_i
   x1 =  2  ---( × w1 =  0.5 )--->  +1.0 \
                                          \
   x2 =  3  ---( × w2 = -0.3 )--->  -0.9 --+--> Σ = -0.7 --( + b )--> z = -0.2 --[ σ ]--> a ≈ 0.4502
                                          /                  ^
   x3 = -1  ---( × w3 =  0.8 )--->  -0.8 /                   |
                                                         b = +0.5
```

* 左半部分（三路相乘再汇总到 $\Sigma$）是**① 点积**；
* `( + b )` 是**② 加偏置**，得到预激活值 $z$；
* `[ σ ]` 是**③ 激活**，得到神经元的输出 $a$，它会作为下一层的一个输入分量。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 对应分量相乘**

$$x_1w_1 = 2 \times 0.5 = 1.0, \qquad x_2w_2 = 3 \times (-0.3) = -0.9, \qquad x_3w_3 = (-1) \times 0.8 = -0.8$$

**Step 2: 把乘积相加，得到点积**

$$\mathbf{x}\cdot\mathbf{w} = 1.0 + (-0.9) + (-0.8) = -0.7$$

**Step 3: 加上偏置，得到预激活值**

$$z = \mathbf{x}\cdot\mathbf{w} + b = -0.7 + 0.5 = -0.2$$

**Step 4: 施加 Sigmoid 激活**

先处理指数里的符号：$z = -0.2$，所以 $-z = +0.2$：

$$\sigma(-0.2) = \frac{1}{1 + e^{-(-0.2)}} = \frac{1}{1 + e^{0.2}} = \frac{1}{1 + 1.2214} = \frac{1}{2.2214} \approx 0.4502$$

* **注意分母里的 $1$**：如果漏掉 $1 +$，会算成 $1/1.2214 \approx 0.8187$。它大于 $0.5$，与“$z < 0$ 时输出应小于 $0.5$”矛盾，用这一点可以快速发现错误。
* **注意指数的符号**：如果误算成 $e^{-0.2}$，会得到 $1/(1 + 0.8187) \approx 0.5498$，恰好是 $\sigma(+0.2)$，即 $1$ 减去正确答案（对称性）。

**Step 5: 输出及其含义**

$$a = \sigma(z) \approx 0.4502 \approx 0.45$$

两个快速验证（概念入门 §2）：

* **线性近似**：$\tfrac{1}{2} + \tfrac{z}{4} = 0.5 + \tfrac{-0.2}{4} = 0.45$ $\checkmark$；
* **对称性**：$\sigma(0.2) = 1/(1 + 0.8187) \approx 0.5498$，而 $1 - 0.4502 = 0.5498$ $\checkmark$。

$z$ 略小于 $0$，所以 $a$ 略小于 $0.5$：输入落在决策边界的负侧，但离边界很近。如果这是二分类模型的输出，它会以很低的把握预测为负类（AI 拓展 §3）。

**Step 6（补充）: 从几何上看 $-0.7$ 这个点积**

先求两个向量的模长。注意 $0.98 = 0.49 \times 2$，所以 $\|\mathbf{w}\|$ 可以化简：

$$\|\mathbf{x}\| = \sqrt{2^2 + 3^2 + (-1)^2} = \sqrt{14} \approx 3.7417, \qquad \|\mathbf{w}\| = \sqrt{0.25 + 0.09 + 0.64} = \sqrt{0.98} = 0.7\sqrt{2} \approx 0.9899$$

夹角：

$$\cos\theta = \frac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|} = \frac{-0.7}{\sqrt{14}\cdot 0.7\sqrt{2}} = -\frac{1}{\sqrt{28}} = -\frac{1}{2\sqrt{7}} \approx -0.1890 \quad\Longrightarrow\quad \theta \approx 100.89^\circ$$

夹角是略大于 $90^\circ$ 的钝角，所以点积为负（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 概念入门 §3、[Problem 17](./17-interpret-dot-product-as-similarity.md)）：输入与权重模板“几乎垂直、略微反向”。

$\mathbf{x}$ 在 $\mathbf{w}$ 方向上的标量投影，与门槛 $-b/\|\mathbf{w}\|$ 比较（概念入门 §3）：

$$\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) = \frac{-0.7}{0.7\sqrt{2}} = -\frac{1}{\sqrt{2}} \approx -0.7071, \qquad -\frac{b}{\|\mathbf{w}\|} = -\frac{0.5}{0.9899} \approx -0.5051$$

投影 $-0.7071$ 没有越过门槛 $-0.5051$，所以 $z < 0$、$a < 0.5$ $\checkmark$。两者相差 $-0.7071 - (-0.5051) = -0.2020$，正好是输入到决策边界的有符号距离 $z/\|\mathbf{w}\| = -0.2/0.9899 \approx -0.2020$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）$\checkmark$。

最后用柯西-施瓦茨不等式看这个神经元的输出范围：在所有长度为 $\sqrt{14}$ 的输入中，

| 输入方向 | 点积 | $z$ | $a = \sigma(z)$ |
| --- | --- | --- | --- |
| 与 $\mathbf{w}$ 同向（$\theta = 0^\circ$） | $+\lVert\mathbf{w}\rVert\,\lVert\mathbf{x}\rVert = \sqrt{13.72} \approx 3.7041$ | $4.2041$ | $\approx 0.9853$ |
| 本题的 $\mathbf{x}$（$\theta \approx 100.89^\circ$） | $-0.7$ | $-0.2$ | $\approx 0.4502$ |
| 与 $\mathbf{w}$ 反向（$\theta = 180^\circ$） | $-3.7041$ | $-3.2041$ | $\approx 0.0390$ |

本题的点积只用到了最大可能值的 $0.7/3.7041 \approx 18.9\%$，这个比例就是 $|\cos\theta|$。所以输出落在中间、靠近 $0.5$ 的位置。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 每一项的贡献，以及与 Problem 12 的对比

| 来源 | 贡献 | 解读 |
| --- | --- | --- |
| $x_1w_1$ | $+1.0$ | 正输入 × 正权重：推高 $z$ |
| $x_2w_2$ | $-0.9$ | 最大的输入 $x_2 = 3$ 遇上负权重，变成一个较强的抑制项 |
| $x_3w_3$ | $-0.8$ | 负输入 × 正权重：拉低 $z$ |
| $b$ | $+0.5$ | 抬高基准线 |
| **合计** $z$ | $-0.2$ | 抑制项 $-1.7$ 比推高项 $+1.5$ 多出 $0.2$ |

这里的“推高”“抑制”只描述每一项对 $z$ 的作用方向：负的贡献既可以来自“正输入 × 负权重”（$x_2w_2$），也可以来自“负输入 × 正权重”（$x_3w_3$）。负权重在什么条件下才真正起“抑制”作用，见 [Problem 21](./21-dot-product-with-negative-weights.md) AI 拓展 §1。

**还差多少才能越过边界？** 要让 $z$ 从 $-0.2$ 升到 $0$，需要 $+0.2$。输入 $x_i$ 变化 $\Delta$ 时，$z$ 变化 $w_i\Delta$，所以权重越大的输入，杠杆越大：

| 改动 | $z$ 的变化 | 新的 $z$ |
| --- | --- | --- |
| $x_1$：$2 \to 2.4$ | $0.5 \times 0.4 = +0.2$ | $0$ |
| $x_2$：$3 \to 7/3 \approx 2.333$ | $(-0.3) \times (-2/3) = +0.2$ | $0$ |
| $x_3$：$-1 \to -0.75$ | $0.8 \times 0.25 = +0.2$ | $0$ |
| $b$：$0.5 \to 0.7$ | $+0.2$ | $0$ |

$|w_3| = 0.8$ 最大，所以 $x_3$ 只需改变 $0.25$，这个神经元对 $x_3$ 最敏感。“$z$ 对 $x_i$ 的变化率是 $w_i$”，§4 会看到它的另一半：“$z$ 对 $w_i$ 的变化率是 $x_i$”。

**与 Problem 12 的对比**。Problem 12 的数据是 $\mathbf{x} = [2, -1, 3]$、$\mathbf{w} = [0.5, 0.8, -0.3]$、$b = 0.4$。把两个向量的第 2、3 个分量**同时**对调，就得到本题的 $\mathbf{x}$ 与 $\mathbf{w}$：

* **点积不变**：配对没有变，仍是 $2 \times 0.5$、$3 \times (-0.3)$、$(-1) \times 0.8$ 三项，只是求和的顺序不同，所以点积同为 $-0.7$。两题只有偏置不同，$z$ 分别为 $-0.3$ 与 $-0.2$，Sigmoid 输出分别约为 $0.4256$ 与 $0.4502$。
* **只对调一个向量就完全不同**：本题的 $\mathbf{x} = [2, 3, -1]$ 配上 Problem 12 的 $\mathbf{w} = [0.5, 0.8, -0.3]$，点积变成 $1.0 + 2.4 + 0.3 = 3.7$。
* **工程含义**：这就是 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 强调的“位置的含义必须对齐”。推理时输入特征的顺序必须与训练时完全一致，例如特征表的列顺序。如果只打乱了输入、没有相应地打乱权重，模型不会报错，只会悄悄地给出错误结果。

### 2. 同一个 $z$，不同的激活函数

前两步（点积、加偏置）与激活函数的选择无关，$z = -0.2$ 不变；不同的激活函数只改变第三步：

| 激活函数 | 公式 | $z = -0.2$ 时的输出 | 常见用途 |
| --- | --- | --- | --- |
| Sigmoid | $\dfrac{1}{1 + e^{-z}}$ | $\approx 0.4502$ | 二分类的输出层；LSTM、GRU 中的门控 |
| tanh | $\dfrac{e^{z} - e^{-z}}{e^{z} + e^{-z}} = 2\sigma(2z) - 1$ | $\approx -0.1974$ | 输出在 $(-1, 1)$，以 $0$ 为中心 |
| ReLU | $\max(0, z)$ | $0$ | CNN 等网络的标准配置 |
| GELU | $z\,\Phi(z)$ | $\approx -0.0841$ | BERT、GPT 系列 |
| SiLU (Swish) | $z\,\sigma(z)$ | $\approx -0.0900$ | LLaMA 等模型的 SwiGLU 前馈层 |

* **tanh 与 Sigmoid 只差一次缩放和平移**：$\sigma(-0.4) \approx 0.4013$，$2 \times 0.4013 - 1 \approx -0.1974$ $\checkmark$。
* **GELU 中的 $\Phi(z)$** 是标准正态分布的累积分布函数，可以理解为“一个标准正态随机数小于 $z$ 的概率”，$\Phi(-0.2) \approx 0.4207$，所以 $\text{GELU}(-0.2) \approx -0.2 \times 0.4207 \approx -0.0841$。
* **ReLU 对这个输入“不给反馈”**：$z < 0$ 时输出恒为 $0$，权重稍微变化，输出也不变，这个样本就不会给该神经元的权重带来任何更新。若一个 ReLU 神经元对**所有**训练样本都有 $z < 0$，它就永远学不动了，这称为**死亡 ReLU (Dying ReLU)**。Sigmoid 在这里仍有 $0.2475$ 的斜率（§4）。
* **为什么隐藏层很少再用 Sigmoid**：它的输出恒为正、不以 $0$ 为中心；最大斜率只有 $\tfrac{1}{4}$，梯度每反向经过一个 Sigmoid，最多只剩原来的 $\tfrac{1}{4}$（还要再乘以权重），层数一多就迅速变小；两端还会饱和。Sigmoid 如今主要出现在二分类的输出层、门控结构，以及 SiLU（$z\,\sigma(z)$）这类以它为部件的激活函数中。

### 3. Sigmoid 输出的含义：概率、几率与 log-odds

当这个神经元就是二分类模型的输出层时，模型即**逻辑回归 (Logistic Regression)**，$a$ 被解释为模型估计的“属于正类的概率”：$a \approx 0.4502$。

* **几率 (Odds)**：正类与负类的可能性之比，
  $$\frac{a}{1 - a} = \frac{0.4502}{0.5498} \approx 0.8187 = e^{-0.2} = e^{z}$$
  这对任意 $z$ 都成立：$\dfrac{\sigma(z)}{1 - \sigma(z)} = \dfrac{\sigma(z)}{\sigma(-z)} = \dfrac{1 + e^{z}}{1 + e^{-z}} = e^{z}$（最后一步把分子写成 $e^{z}(e^{-z} + 1)$）。漏掉分母中的 $1$ 时算出的 $1/e^{0.2} \approx 0.8187$，恰好就是这个几率，而不是概率。
* **对数几率 (Log-odds)**：两边取自然对数，
  $$z = \ln\frac{a}{1 - a} = \ln 0.8187 \approx -0.2 \;\checkmark$$
  所以预激活值 $z$ 就是对数几率。函数 $\ln\frac{p}{1 - p}$ 名叫 logit 函数，它是 Sigmoid 的反函数，深度学习中把送入 Sigmoid 或 Softmax 之前的分数称为 logit，名字就来源于此（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）。$z$ 每增加 $1$，几率就乘以 $e \approx 2.718$。
* **“略低于 $0.5$”意味着什么**：按常用的 $0.5$ 阈值，$a < 0.5$ 判为负类，等价于 $z < 0$，即输入落在超平面 $\mathbf{w}\cdot\mathbf{x} + b = 0$ 的负侧。本题输入到边界的有符号距离只有 $-0.202$（Step 6），所以这是一个把握很低的负类判断。阈值 $0.5$ 只是惯例，可以按任务调整，例如疾病筛查为了少漏诊，常把阈值调低。
* **隐藏层的 Sigmoid 输出不是概率**：它只是被压缩到 $(0, 1)$ 的信号，要交给下一层继续计算。只有经过训练、并作为输出层使用时，才按概率来解释。

### 4. 训练会怎样调整这个神经元：微调权重，看输出怎么变

还没有学导数，也可以用“轻轻改一下、看看变化多少”来理解训练。把 $w_1$ 从 $0.5$ 改成 $0.51$：

$$\Delta z = x_1 \times 0.01 = 2 \times 0.01 = 0.02, \qquad z: -0.2 \to -0.18, \qquad a: 0.4502 \to \sigma(-0.18) \approx 0.4551$$

输出增加了约 $0.00496$。从中可以读出两件事：

* **$z$ 对 $w_i$ 的变化率就是 $x_i$**：$w_i$ 变化 $\Delta$，$z$ 恰好变化 $x_i\Delta$，因为 $z$ 对 $\mathbf{w}$ 是线性的（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 的双线性）。所以 $z$ 对 $\mathbf{w}$ 的梯度就是输入 $\mathbf{x}$ 本身：$|x_i|$ 越大，$w_i$ 在这个样本上得到的调整越大；若 $x_i = 0$，$w_i$ 就得不到调整。
* **$a$ 的变化 ≈ Sigmoid 的斜率 × $z$ 的变化**：$0.2475 \times 0.02 = 0.00495$，与实际的 $0.00496$ 吻合。其中 $0.2475 = \sigma(z)(1 - \sigma(z)) = 0.4502 \times 0.5498$ 是 Sigmoid 在 $z = -0.2$ 处的斜率。

把两者连起来，$\Delta a \approx \sigma'(z)\cdot x_i\cdot\Delta w_i$，这就是反向传播中链式法则的一个最小实例。导数与链式法则将在后续章节系统讲解。

Sigmoid 的斜率随 $|z|$ 迅速变小：

| $z$ | $0$ | $\pm 0.2$ | $\pm 1$ | $\pm 2$ | $\pm 4$ | $\pm 6$ |
| --- | --- | --- | --- | --- | --- | --- |
| 斜率 $\sigma(z)(1 - \sigma(z))$ | $0.25$ | $0.2475$ | $0.1966$ | $0.1050$ | $0.0177$ | $0.0025$ |

本题的 $z = -0.2$ 几乎处在斜率最大的位置，权重的微小调整能有效地改变输出。如果 $z = -6$，同样的调整只能让输出变化原来的约 $1\%$（$0.0025/0.2475$），训练几乎停滞，这就是**饱和导致的梯度消失**。这也是 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) 要控制初始化尺度的原因之一：$\operatorname{Var}(z) \approx \|\mathbf{w}\|^2$，权重太大时，$z$ 一开始就容易落进饱和区。

### 5. 把偏置也写进点积 (Bias Trick)

在输入末尾追加一个恒为 $1$ 的分量，在权重末尾追加 $b$：

$$\tilde{\mathbf{x}} = \begin{bmatrix} 2 \\ 3 \\ -1 \\ 1 \end{bmatrix}, \quad \tilde{\mathbf{w}} = \begin{bmatrix} 0.5 \\ -0.3 \\ 0.8 \\ 0.5 \end{bmatrix}, \quad \tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}} = 1.0 - 0.9 - 0.8 + 0.5 \times 1 = -0.2 = z \;\checkmark$$

* **意义**：$3$ 维中的仿射变换 $\mathbf{w}\cdot\mathbf{x} + b$，变成了 $4$ 维中纯粹的点积（线性变换）。推导公式时只需处理一种运算，偏置也可以当作一个普通权重来更新。
* **几何上**：原来不过原点的决策边界，在增广后的 $4$ 维空间里变成一个过原点的超平面，$\tilde{\mathbf{w}}$ 是它的法向量。
* **实践中**：框架通常把 $b$ 单独存放（如 PyTorch 的 `nn.Linear(in_features, out_features, bias=True)`），数学上与增广写法等价。
* **并非每个神经元都有偏置**：
  * 卷积层后面紧跟 Batch Normalization 时，BN 会减去均值，偏置被抵消，而 BN 自带可学习的平移参数，所以这种卷积层通常设 `bias=False`；
  * PaLM 论文报告，去掉所有线性层与 LayerNorm 中的偏置能提高大模型的训练稳定性；LLaMA 等模型的线性层也不使用偏置。

### 6. 从一个神经元到一批输入、一层神经元

**一批输入 (Batch)**：把 $N$ 个输入样本按行叠成矩阵 $\mathbf{X} \in \mathbb{R}^{N \times n}$，一次矩阵乘向量就算出全部 $N$ 个点积（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 的“每一行与向量做点积”；用同一个权重处理 $4$ 个输入的完整例子，以及批中样本在什么意义上互不影响，见 [Problem 22](./22-batch-dot-product-across-four-inputs.md)）：

$$\mathbf{X} = \begin{bmatrix} 2 & 3 & -1 \\ 2 & -1 & 3 \\ 0 & 0 & 0 \end{bmatrix}, \quad \mathbf{z} = \mathbf{X}\mathbf{w} + b = \begin{bmatrix} -0.7 \\ 3.7 \\ 0 \end{bmatrix} + 0.5 = \begin{bmatrix} -0.2 \\ 4.2 \\ 0.5 \end{bmatrix}, \quad \mathbf{a} = \sigma(\mathbf{z}) \approx \begin{bmatrix} 0.4502 \\ 0.9852 \\ 0.6225 \end{bmatrix}$$

* 第 1 行是本题的输入；第 2 行是 Problem 12 的输入 $[2, -1, 3]$，它与本题的权重配对后点积为 $3.7$（§1 的“只对调一个向量”）；
* 第 3 行是零向量：点积为 $0$，输出 $\sigma(b) = \sigma(0.5) \approx 0.6225$。没有任何输入时，偏置单独决定了神经元的默认输出；
* $+\,b$ 把一个标量加到向量的每个分量上，这在代码中称为**广播 (Broadcasting)**；$\sigma$ 也逐元素作用在每个分量上。

**一层神经元**：$m$ 个神经元的权重向量按行叠成 $\mathbf{W} \in \mathbb{R}^{m \times n}$，一批输入的整层输出为 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{b}$（形状 $N \times m$）。PyTorch 的 `nn.Linear` 正是这样存储与计算的：权重形状为 `(out_features, in_features)`，计算 `x @ W.T + b`。

**规模感**：以 LLaMA-7B 为例（隐藏维度 $4096$，前馈层维度 $11008$，$32$ 层，词表 $32000$），不计与上下文长度有关的注意力分数，每处理一个 token：

* 每层的 Q、K、V、O 四个投影共 $4 \times 4096$ 次点积，前馈层共 $2 \times 11008 + 4096$ 次，合计每层 $42{,}496$ 次；
* $32$ 层再加上输出层的 $32{,}000$ 次，约 **$140$ 万次点积**，每次长度为 $4096$ 或 $11008$；
* 换算成乘加约 **$66$ 亿次**，与参数量大致相当，因为每个权重参与一次乘加。

每一次都和本题的 Step 1–2 一样：对应相乘，再求和。

**代码实现**：

```python
import numpy as np

x = np.array([2.0, 3.0, -1.0])
w = np.array([0.5, -0.3, 0.8])
b = 0.5

z = x @ w + b                  # ≈ -0.2（浮点结果为 -0.19999999999999996）
a = 1 / (1 + np.exp(-z))       # ≈ 0.4502

X = np.array([[2.0,  3.0, -1.0],
              [2.0, -1.0,  3.0],
              [0.0,  0.0,  0.0]])
Z = X @ w + b                  # array([-0.2,  4.2,  0.5])
A = 1 / (1 + np.exp(-Z))       # array([0.4502, 0.9852, 0.6225])
```

**数值稳定性**：

* 上面直接按公式写的 Sigmoid，在 $z = -1000$ 时 `np.exp(1000)` 会溢出为 `inf` 并发出 `RuntimeWarning`。结果 `0.0` 勉强可用，但若接着计算 `np.log(a)`，就会得到 `-inf`，损失变成无穷大或 NaN。
* 半精度 (float16) 能表示的最大值约为 $65504$，$e^{t}$ 在 $t > \ln 65504 \approx 11.09$ 时就会溢出，混合精度训练中尤其要注意。
* 实践中应使用库函数：`scipy.special.expit`、`torch.sigmoid`。训练二分类模型时，把 logits 直接交给 `torch.nn.BCEWithLogitsLoss`，而不是先算 Sigmoid 再交给 `BCELoss`：前者把两步合并，并用 log-sum-exp 技巧保证数值稳定。交叉熵损失将在后续章节讲解。

### 7. 常见误区 (Common Pitfalls)

* **漏掉分母中的 $1$**：$1/e^{0.2} \approx 0.8187$ 是几率，不是 $\sigma(-0.2)$。快速检查：$z < 0$ 时输出必须小于 $0.5$。
* **弄错 $e^{-z}$ 的符号**：$z = -0.2$ 时 $-z = +0.2$。算成 $e^{-0.2}$ 会得到 $0.5498$，恰好是 $1$ 减去正确答案。
* **把偏置加了 $n$ 次**：偏置只加一次，$z = \sum_i x_iw_i + b$。写成 $\sum_i (x_iw_i + b)$ 会得到 $-0.7 + 3 \times 0.5 = 0.8$。
* **只调换了一个向量的分量顺序**：输入与权重必须按同一顺序对齐，否则点积从 $-0.7$ 变成 $3.7$（§1）。
* **把 $0.45$ 当成“关”**：Sigmoid 的输出是连续的，在隐藏层中 $0.45$ 就是一个正常传给下一层的信号。只有作为二分类输出、并约定阈值 $0.5$ 时，它才对应“预测为负类”。
* **把隐藏层的 Sigmoid 输出当成概率**：落在 $(0, 1)$ 之间不等于它是概率（§3）。

### 8. 术语加油站 (Terminology Glossary)

* **前向传播 (Forward Pass)**：数据从输入逐层流向输出的计算过程；单个神经元的前向计算就是“点积 → 加偏置 → 激活”。
* **指数函数 (Exponential Function)**：$e^t$，$e \approx 2.71828$ 为自然常数；恒为正、单调递增，$e^{-t} = 1/e^t$。其反函数为**自然对数 (Natural Logarithm)** $\ln$。
* **饱和 (Saturation)**：激活函数在 $|z|$ 很大时几乎水平，输出对 $z$ 的变化不再敏感，斜率趋近于 $0$，导致梯度消失。
* **模板匹配 (Template Matching)**：把权重向量看作要寻找的模式，输入与它方向越一致，点积越大。
* **逻辑回归 (Logistic Regression)**：单个 Sigmoid 神经元构成的二分类模型，$a = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$ 被解释为属于正类的概率。
* **几率 (Odds) / 对数几率 (Log-odds)**：几率 $a/(1 - a)$ 是正负两类的可能性之比；对数几率 $\ln\frac{a}{1 - a}$ 恰好等于 $z$。
* **死亡 ReLU (Dying ReLU)**：对所有训练样本都有 $z < 0$ 的 ReLU 神经元，输出恒为 $0$、得不到任何更新。
* **Bias Trick / 增广向量 (Augmented Vector)**：在输入末尾追加常数 $1$、在权重末尾追加 $b$，把偏置并入点积：$\tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}} = \mathbf{w}\cdot\mathbf{x} + b$。
* **广播 (Broadcasting)**：代码中把标量（或较小的数组）自动扩展到与较大数组同形状再逐元素运算，如 `X @ w + b`。

---

> **核心要点 (Key Takeaway)**:  
> **单个神经元的前向计算只有三步：点积 → 加偏置 → 激活。本题 $\mathbf{w}\cdot\mathbf{x} = 1.0 - 0.9 - 0.8 = -0.7$，$z = -0.7 + 0.5 = -0.2$，$a = \sigma(-0.2) = 1/(1 + e^{0.2}) = 1/2.2214 \approx 0.4502$。**
>
> 点积衡量输入与权重“模板”的一致程度（本题夹角约 $100.9^\circ$，几乎垂直、略微反向），偏置平移判定的门槛，激活函数把 $z$ 变成输出：$z$ 略小于 $0$，所以 $a$ 略小于 $0.5$，输入落在决策边界的负侧且离边界很近。把这三步同时作用于一批输入、一层神经元，就是矩阵乘法。以 LLaMA-7B 为例，每处理一个 token 要做约 $140$ 万次这样的点积，合计约 $66$ 亿次乘加。
