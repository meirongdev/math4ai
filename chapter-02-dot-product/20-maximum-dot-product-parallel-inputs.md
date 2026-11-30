# 点积最大：同向平行与柯西-施瓦茨不等式 (Maximum Dot Product: Parallel Vectors and the Cauchy–Schwarz Inequality)

[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 讨论了点积刻度的中点 $0$，也就是正交。本篇讨论刻度的一端：两个向量方向完全相同时，点积等于两者长度之积 $\|\mathbf{a}\|\,\|\mathbf{b}\|$，而且这是长度固定时点积能取到的**最大值**。保证这一点的是**柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality)** $|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$。第 1 章已经多次用到它（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)、[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)），但没有证明。本篇只用点积的展开式给出证明，并说明等号在什么时候成立。

AI 关心这个最大值，是因为“长度固定时，哪个方向让点积最大”是许多机制背后的同一个问题：神经元对什么样的输入反应最强（[Problem 18](./18-dot-product-in-a-single-neuron.md) 的模板匹配 (Template Matching)），参数往哪个方向走损失 (Loss) 下降最快，多小的扰动 (Perturbation) 能最大限度地改变模型的输出，以及归一化 (Normalization) 之后的余弦 logit 为什么还要乘以一个缩放系数。答案都是**与系数向量同向**。但“最大”有一个容易被忽略的前提：长度必须固定。否则，一个方向没那么一致、但更长的向量，点积反而更大。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 平行、同向与反向

* **共线 (Collinear)**：两个非零向量满足 $\mathbf{b} = c\,\mathbf{a}$（$c \ne 0$），即两者落在过原点的同一条直线上，中文常说“平行 (Parallel)”。按 $c$ 的符号分为两种：
  * $c > 0$：**同向 (Same Direction)**，夹角 $\theta = 0^\circ$；
  * $c < 0$：**反向 (Opposite Direction)**，夹角 $\theta = 180^\circ$，英文常称 antiparallel。
* **“平行”要看上下文**：有时只指同向，有时同向、反向都算。本篇说“平行”时一律注明是同向还是反向。点积最大对应的是**同向**；反向同样是平行，点积却最小。
* **零向量 (Zero Vector)**：$\mathbf{0} = 0\cdot\mathbf{a}$，按定义它与任何向量都共线，但它没有方向，谈不上同向或反向（与 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 概念入门 §3 中零向量与正交的情形类似）。
* **三种判断方法**：
  1. **找比例**：各分量之比相同，如 $[5, 0] = \tfrac{5}{3}[3, 0]$、$[3, 4] = \tfrac{5}{3}[1.8, 2.4]$。比例为正是同向，为负是反向。
  2. **二维中用行列式 (Determinant)**：$\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$，它为 $0$ 当且仅当 (if and only if) 两者共线（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3）。行列式只能判断是否共线，再看点积的符号区分同向与反向。
  3. **任意维度用单位向量 (Unit Vector)**：$\hat{\mathbf{a}} = \hat{\mathbf{b}}$ 是同向，$\hat{\mathbf{a}} = -\hat{\mathbf{b}}$ 是反向，分别对应 $\cos\theta = 1$ 与 $\cos\theta = -1$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。

### 2. 柯西-施瓦茨不等式：点积的上限与下限

**为什么需要证明**。在二维、三维中，$\cos\theta \le 1$ 像是几何常识。但 768 维的嵌入空间 (Embedding Space) 里画不出夹角，[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) 是反过来用点积**定义**夹角的：$\theta = \arccos\big(\mathbf{a}\cdot\mathbf{b}/(\|\mathbf{a}\|\,\|\mathbf{b}\|)\big)$。这个定义要成立，必须先知道这个比值一定落在 $[-1, 1]$ 中，否则 $\arccos$ 没有意义。所以需要一个只用点积的代数定义、不依赖“夹角”的证明。

**证明**。设 $\mathbf{a}$、$\mathbf{b}$ 都不是零向量，先归一化为长度为 $1$ 的 $\hat{\mathbf{a}}$、$\hat{\mathbf{b}}$。平方长度不可能为负，再用 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 概念入门 §2 的展开式：

$$0 \le \|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 = \|\hat{\mathbf{a}}\|^2 - 2\,\hat{\mathbf{a}}\cdot\hat{\mathbf{b}} + \|\hat{\mathbf{b}}\|^2 = 2 - 2\,\hat{\mathbf{a}}\cdot\hat{\mathbf{b}} \quad\Longrightarrow\quad \hat{\mathbf{a}}\cdot\hat{\mathbf{b}} \le 1$$

$$0 \le \|\hat{\mathbf{a}} + \hat{\mathbf{b}}\|^2 = 2 + 2\,\hat{\mathbf{a}}\cdot\hat{\mathbf{b}} \quad\Longrightarrow\quad \hat{\mathbf{a}}\cdot\hat{\mathbf{b}} \ge -1$$

由点积的双线性 (Bilinearity)（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5），$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\,(\hat{\mathbf{a}}\cdot\hat{\mathbf{b}})$。把上面两式同乘以正数 $\|\mathbf{a}\|\,\|\mathbf{b}\|$：

$$-\|\mathbf{a}\|\,\|\mathbf{b}\| \;\le\; \mathbf{a}\cdot\mathbf{b} \;\le\; \|\mathbf{a}\|\,\|\mathbf{b}\|, \qquad\text{即}\qquad |\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$$

若其中有零向量，两边都是 $0$，不等式同样成立。证明中没有用到维度，所以它在任意维度中都成立。

**等号何时成立**。上界取等号，要求 $\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\| = 0$，即 $\hat{\mathbf{a}} = \hat{\mathbf{b}}$：两者**同向**。下界取等号，要求 $\hat{\mathbf{a}} = -\hat{\mathbf{b}}$：两者**反向**。几何上，$\hat{\mathbf{a}}$、$\hat{\mathbf{b}}$ 是单位圆 (Unit Circle)（高维中是单位球面，Unit Sphere）上的两个点，$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|$ 是两点之间的距离，距离为 $0$ 就是两点重合。顺带得到 $\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 = 2 - 2\cos\theta$：对单位向量，余弦越大，距离越近（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) 概念入门 §2）。这个距离与夹角的直接关系见概念入门 §4。

**同一个结论的“最优化”说法**。固定非零向量 $\mathbf{w}$，在所有长度为 $1$ 的向量 $\mathbf{u}$ 中（记作 $\max_{\|\mathbf{u}\| = 1}$）：

$$\max_{\|\mathbf{u}\| = 1}\ \mathbf{w}\cdot\mathbf{u} = \|\mathbf{w}\|\ \text{，当且仅当}\ \mathbf{u} = \hat{\mathbf{w}}; \qquad \min_{\|\mathbf{u}\| = 1}\ \mathbf{w}\cdot\mathbf{u} = -\|\mathbf{w}\|\ \text{，当且仅当}\ \mathbf{u} = -\hat{\mathbf{w}}$$

AI 拓展的每一节都在用这句话：**在单位球面上，$\mathbf{w}\cdot\mathbf{u}$ 在 $\hat{\mathbf{w}}$ 处最大，在 $-\hat{\mathbf{w}}$ 处最小**。若不限制 $\mathbf{u}$ 的长度，$\mathbf{w}\cdot(t\hat{\mathbf{w}}) = t\|\mathbf{w}\|$ 随 $t$ 无限增大，根本没有最大值。

**二维中的捷径**。[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3 的恒等式 $(\mathbf{a}\cdot\mathbf{b})^2 + \det(\mathbf{a}, \mathbf{b})^2 = \|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$ 直接给出 $(\mathbf{a}\cdot\mathbf{b})^2 \le \|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$，等号当且仅当 $\det = 0$，即两者共线。

### 3. 等号情形的两个推论：投影与三角不等式

**投影的上限**。由 [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)，$\mathbf{a}$ 在 $\mathbf{b}$ 方向上的标量投影 (Scalar Projection) 为

$$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{b}\|} = \|\mathbf{a}\|\cos\theta \in \big[-\|\mathbf{a}\|,\ \|\mathbf{a}\|\big]$$

上限当且仅当同向时取到：$\mathbf{a}$ 全部落在 $\mathbf{b}$ 的方向上，投影就是 $\mathbf{a}$ 本身，残差 (Residual) 为 $\mathbf{0}$。正交时投影为 $0$（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)），恰好在区间的正中间。

**三角不等式与它的等号**。把柯西-施瓦茨不等式代入展开式：

$$\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2 \;\le\; \|\mathbf{a}\|^2 + 2\,\|\mathbf{a}\|\,\|\mathbf{b}\| + \|\mathbf{b}\|^2 = \big(\|\mathbf{a}\| + \|\mathbf{b}\|\big)^2$$

两边开方，得到 [Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)、[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) 用过的**三角不等式 (Triangle Inequality)** $\|\mathbf{a}+\mathbf{b}\| \le \|\mathbf{a}\| + \|\mathbf{b}\|$。推导中唯一放大的一步，是把 $\mathbf{a}\cdot\mathbf{b}$ 换成 $\|\mathbf{a}\|\,\|\mathbf{b}\|$，所以等号当且仅当两者同向：**长度可以直接相加，当且仅当两个向量同向**。同理，用下界 $\mathbf{a}\cdot\mathbf{b} \ge -\|\mathbf{a}\|\,\|\mathbf{b}\|$ 得到 $\|\mathbf{a}+\mathbf{b}\| \ge \big|\|\mathbf{a}\| - \|\mathbf{b}\|\big|$，等号当且仅当两者反向。

### 4. 单位向量之间的距离：弦长与半角

概念入门 §2 的证明用到了 $\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|$，AI 拓展 §5 的数值技巧也依赖它。它与夹角之间还有一个更直接的关系，只用直角三角形就能推出来。

设 $\hat{\mathbf{u}}$、$\hat{\mathbf{v}}$ 是夹角为 $\theta$ 的两个单位向量。以它们为两边作平行四边形 (Parallelogram)，四条边都是 $1$，所以它是**菱形 (Rhombus)**。它的两条对角线 (Diagonal) 是 $\hat{\mathbf{u}} + \hat{\mathbf{v}}$（从原点出发）与 $\hat{\mathbf{u}} - \hat{\mathbf{v}}$（连接两个向量的终点）：

* **两条对角线互相垂直**：$(\hat{\mathbf{u}} + \hat{\mathbf{v}})\cdot(\hat{\mathbf{u}} - \hat{\mathbf{v}}) = \|\hat{\mathbf{u}}\|^2 - \|\hat{\mathbf{v}}\|^2 = 1 - 1 = 0$。
* **互相平分**：两条对角线的中点都是 $\tfrac{1}{2}(\hat{\mathbf{u}} + \hat{\mathbf{v}})$。
* **$\hat{\mathbf{u}} + \hat{\mathbf{v}}$ 平分夹角**：菱形关于这条对角线对称，所以它与 $\hat{\mathbf{u}}$、$\hat{\mathbf{v}}$ 的夹角都是 $\theta/2$。

于是原点、对角线的交点 $\tfrac{1}{2}(\hat{\mathbf{u}} + \hat{\mathbf{v}})$、$\hat{\mathbf{u}}$ 的终点构成一个直角三角形：斜边是 $\hat{\mathbf{u}}$，长为 $1$；原点处的角是 $\theta/2$；两条直角边分别是两条对角线的一半。由直角三角形中余弦、正弦的定义：

$$\Big\|\tfrac{1}{2}(\hat{\mathbf{u}} + \hat{\mathbf{v}})\Big\| = \cos\frac{\theta}{2}, \quad \Big\|\tfrac{1}{2}(\hat{\mathbf{u}} - \hat{\mathbf{v}})\Big\| = \sin\frac{\theta}{2} \quad\Longrightarrow\quad \|\hat{\mathbf{u}} + \hat{\mathbf{v}}\| = 2\cos\frac{\theta}{2}, \quad \|\hat{\mathbf{u}} - \hat{\mathbf{v}}\| = 2\sin\frac{\theta}{2}$$

以 $\theta = 60^\circ$ 验证：$\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\| = 2\sin 30^\circ = 1$，$\|\hat{\mathbf{u}} + \hat{\mathbf{v}}\| = 2\cos 30^\circ = \sqrt{3} \approx 1.732$，与概念入门 §2 的 $\sqrt{2 - 2\cos 60^\circ} = 1$、$\sqrt{2 + 2\cos 60^\circ} = \sqrt{3}$ 一致。

* **弦长 (Chord Length)**：$\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|$ 是单位圆上连接两点的弦。$\theta = 0^\circ$ 时弦长为 $0$（同向，本题），$\theta = 180^\circ$ 时为 $2$（反向，弦就是直径）。
* **半角公式 (Half-Angle Formula)**：代入 $\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|^2 = 2 - 2\cos\theta$，得 $4\sin^2(\theta/2) = 2 - 2\cos\theta$，即 $1 - \cos\theta = 2\sin^2(\theta/2)$；同理 $1 + \cos\theta = 2\cos^2(\theta/2)$。
* **小角度近似 (Small-Angle Approximation)**：用弧度 (Radian) 计量时，单位圆上张角为 $\theta$ 的圆弧长度就是 $\theta$（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）。$\theta$ 很小时，弦几乎与圆弧重合，所以 $2\sin(\theta/2) \approx \theta$，代入半角公式得 $1 - \cos\theta \approx \theta^2/2$。例如 $\theta = 0.01$ 弧度时，$1 - \cos\theta \approx 0.0000499996$，与 $0.01^2/2 = 0.00005$ 几乎相等。
* **这对计算意味着什么**：夹角很小时，弦长约等于 $\theta$，与夹角同一量级；$1 - \cos\theta$ 却只有 $\theta^2/2$，小得多。$\theta = 10^{-8}$ 弧度时，余弦与 $1$ 只差 $5 \times 10^{-17}$，比 float64 在 $1$ 附近能分辨的间隔还小。所以用余弦求很小的夹角会失真，用弦长则不会（AI 拓展 §5）。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$；$\mathbf{a}', \mathbf{b}'$ 为 Step 5 中不沿坐标轴的一对同向向量
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2 = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **模长 (Magnitude)**: $\|\mathbf{a}\| = \sqrt{\mathbf{a}\cdot\mathbf{a}}$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）
- **夹角 (Angle)**: $\theta \in [0^\circ, 180^\circ]$；同向为 $0^\circ$，反向为 $180^\circ$
- **单位向量 (Unit Vector)**: $\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）
- **共线 / 同向 / 反向 (Collinear / Same / Opposite Direction)**: $\mathbf{b} = c\,\mathbf{a}$；$c > 0$ 为同向，$c < 0$ 为反向
- **柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality)**: $|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$
- **行列式 (Determinant)**: $\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$（[Problem 17](./17-interpret-dot-product-as-similarity.md)）
- **标量投影 (Scalar Projection)**: $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \mathbf{a}\cdot\mathbf{b}/\|\mathbf{b}\|$（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **神经元 (Neuron)（AI 拓展 §1–§2）**: 权重 (Weight) $\mathbf{w}$、输入 (Input) $\mathbf{x}$、偏置 (Bias) $b$（标量，不是向量 $\mathbf{b}$），$z = \mathbf{w}\cdot\mathbf{x} + b$（[Problem 18](./18-dot-product-in-a-single-neuron.md)）
- **符号函数 (Sign Function)**: $\operatorname{sign}(t)$ 在 $t > 0$、$t = 0$、$t < 0$ 时分别为 $1$、$0$、$-1$；$\operatorname{sign}(\mathbf{w})$ 表示逐分量取符号
- **L1 与 L∞ 范数**: $\|\mathbf{w}\|_1 = \sum_i |w_i|$，$\|\boldsymbol{\delta}\|_\infty = \max_i |\delta_i|$（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）
- **梯度 (Gradient)**: $\nabla L$ 为损失 $L$ 对参数的梯度（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)），$\nabla_{\mathbf{x}}L$ 为损失对输入 $\mathbf{x}$ 的梯度（AI 拓展 §2）
- **步长、学习率与参数（AI 拓展 §2）**: $h$ 为一步移动的长度；梯度下降 (Gradient Descent) 中 $\eta$ 为学习率 (Learning Rate)（[Problem 1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md)），$\mathbf{p}$ 为参数向量（不用 $\theta$，以免与夹角混淆）
- **扰动 (Perturbation)**: $\boldsymbol{\delta}$，其大小上限为 $\varepsilon$（AI 拓展 §2）
- **缩放系数与温度 (Scale & Temperature)**: Softmax 之前把余弦乘以 $s$，或等价地除以温度 $\tau = 1/s$（AI 拓展 §3）
- **Softmax 与交叉熵（AI 拓展 §3）**: $p_j = e^{z_j}/\sum_k e^{z_k}$（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）；交叉熵损失 (Cross-Entropy Loss) 为 $-\ln p_{\text{正确类}}$
- **相关系数 (Correlation Coefficient)**: $\operatorname{corr}$，即中心化 (Centering) 之后的余弦相似度 (Cosine Similarity)（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）

---

## 实践练习 (Problem 20)

### 点积最大：平行的输入 (Maximum Dot Product: Parallel Inputs)

**难度等级**: Beginner (初学者)  
**核心概念**: 理解点积何时取得最大值 (Understanding when the dot product is maximized)

#### 问题描述 (Problem Statement)

给定向量 $\mathbf{a} = [3, 0]$ 与 $\mathbf{b} = [5, 0]$，二者平行且方向相同。计算 $\mathbf{a}\cdot\mathbf{b}$，并验证它等于 $\|\mathbf{a}\| \times \|\mathbf{b}\| \times \cos 0^\circ$。

#### 给定数值 (Given Values)

$$\mathbf{a} = \begin{bmatrix} 3 \\ 0 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 5 \\ 0 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “平行且方向相同” | $\mathbf{b} = c\,\mathbf{a}$ 且 $c > 0$，夹角 $\theta = 0^\circ$ | 找出比例 $c$，再用方向角 (Direction Angle) 和行列式复核（Step 2） |
| “计算 $\mathbf{a}\cdot\mathbf{b}$” | 对应分量相乘，再求和 | Step 1 |
| “验证等于 $\lVert\mathbf{a}\rVert \times \lVert\mathbf{b}\rVert \times \cos 0^\circ$” | 几何形式在 $\theta = 0^\circ$ 的特例：$\cos 0^\circ = 1$，点积等于两者长度之积 | Step 3 |
| 核心概念“点积何时最大” | 长度固定时，$\mathbf{a}\cdot\mathbf{b}$ 在哪个方向取最大值，为什么不能更大 | 旋转 $\mathbf{b}$ 观察（Step 4），一般的证明见概念入门 §2；不沿坐标轴的例子见 Step 5 |

#### 几何示意图 (Geometry Diagram)

```text
   y
   ^
   |
   O----------------->                  a = (3, 0)
   O----------------------------->      b = (5, 0)
   +-----+-----+-----+-----+-----+--> x
   0     1     2     3     4     5
```

* 两个箭头都从原点 $O$ 出发、沿 $x$ 轴正方向，实际上重叠在同一条直线上，图中上下错开只是为了看清。
* $\mathbf{a}$ 停在 $x = 3$，$\mathbf{b}$ 停在 $x = 5$：方向完全相同，只有长度不同，$\mathbf{b} = \tfrac{5}{3}\mathbf{a}$。
* 两者之间没有张开任何角度，以它们为两边的平行四边形退化 (Degenerate) 成一条线段，面积为 $0$（Step 2 的行列式）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算点积**

$$\mathbf{a}\cdot\mathbf{b} = 3 \times 5 + 0 \times 0 = 15 + 0 = 15$$

两个向量都只有 $x$ 分量，第二项为 $0$，点积只剩一项 $3 \times 5$。

**Step 2: 求长度，确认两者同向**

* **长度**：
  $$\|\mathbf{a}\| = \sqrt{3^2 + 0^2} = 3, \qquad \|\mathbf{b}\| = \sqrt{5^2 + 0^2} = 5$$
* **找比例**：$\mathbf{b} = \tfrac{5}{3}\,\mathbf{a}$，比例 $c = \tfrac{5}{3} > 0$，所以两者同向（概念入门 §1）。
* **用方向角 (Direction Angle) 复核**：$\operatorname{atan2}(0, 3) = 0^\circ$，$\operatorname{atan2}(0, 5) = 0^\circ$（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)），两者都指向 $x$ 轴正方向，夹角 $\theta = 0^\circ$。
* **用行列式复核**（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3）：
  $$\det(\mathbf{a}, \mathbf{b}) = 3 \times 0 - 0 \times 5 = 0 \quad\Longrightarrow\quad \sin\theta = 0$$
  所以 $\theta$ 是 $0^\circ$ 或 $180^\circ$；点积 $15 > 0$，排除 $180^\circ$。有符号夹角 (Signed Angle) $\operatorname{atan2}(0, 15) = 0^\circ$，结论相同。检查恒等式：$(\mathbf{a}\cdot\mathbf{b})^2 + \det^2 = 225 + 0 = 9 \times 25 = \|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$ $\checkmark$。右边全部由点积贡献，与 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) Step 2 全部由行列式贡献正好相反。

**Step 3: 验证几何形式**

$$\|\mathbf{a}\| \times \|\mathbf{b}\| \times \cos 0^\circ = 3 \times 5 \times 1 = 15 = \mathbf{a}\cdot\mathbf{b} \;\checkmark$$

反过来由点积求余弦：$\cos\theta = \dfrac{15}{3 \times 5} = 1$，$\theta = 0^\circ$。两个方向的计算一致。

本题沿坐标轴，所以“点积等于长度之积”几乎是自动的：点积只剩一项 $3 \times 5$，而 $3$ 和 $5$ 恰好就是两者的长度。Step 5 换成不沿坐标轴的例子，结论就不再显然。

**Step 4（补充）: 为什么 $15$ 是最大值**

保持 $\|\mathbf{a}\| = 3$、$\|\mathbf{b}\| = 5$ 不变，只让 $\mathbf{b}$ 绕原点旋转，即 $\mathbf{b} = 5\,[\cos\theta,\ \sin\theta]$。此时 $\mathbf{a}\cdot\mathbf{b} = 3 \times 5\cos\theta = 15\cos\theta$，而 $\|\mathbf{a}+\mathbf{b}\|^2 = 9 + 25 + 2 \times 15\cos\theta = 34 + 30\cos\theta$：

| $\theta$ | $\mathbf{b}$ | $\mathbf{a}\cdot\mathbf{b}$ | $\lVert\mathbf{a}+\mathbf{b}\rVert$ | 说明 |
| --- | --- | --- | --- | --- |
| $0^\circ$ | $[5,\ 0]$ | $15$ | $8$ | 同向：点积最大，长度直接相加 $3 + 5$（本题） |
| $60^\circ$ | $[2.5,\ 4.330]$ | $7.5$ | $7$ | |
| $90^\circ$ | $[0,\ 5]$ | $0$ | $5.831$ | 正交：$\sqrt{9 + 25}$，勾股定理（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)） |
| $120^\circ$ | $[-2.5,\ 4.330]$ | $-7.5$ | $4.359$ | |
| $180^\circ$ | $[-5,\ 0]$ | $-15$ | $2$ | 反向：点积最小，长度相减 $5 - 3$ |

其中 $4.330 \approx 5 \times \tfrac{\sqrt{3}}{2}$。以 $60^\circ$ 一行验证：$\mathbf{a} + \mathbf{b} = [5.5,\ 4.330]$，$5.5^2 + 4.330^2 = 30.25 + 18.75 = 49 = 7^2$ $\checkmark$。

* **点积只能在 $[-15, 15]$ 中取值**：因为 $-1 \le \cos\theta \le 1$。最大值 $15$ 只在 $\theta = 0^\circ$ 取到，最小值 $-15$ 只在 $\theta = 180^\circ$ 取到，与概念入门 §2 的等号条件一致。
* **两端都是“平行”**：同向与反向的两个 $\mathbf{b}$ 都与 $\mathbf{a}$ 共线，点积却一个最大、一个最小。所以“点积最大”对应的是**同向**，不是笼统的平行。
* **上限 $15$ 依赖长度**：把 $\mathbf{b}$ 换成同方向、长度为 $10$ 的 $[10, 0]$，点积就变成 $30$。只有固定长度，谈“最大”才有意义（概念入门 §2）。

**Step 5（补充）: 不沿坐标轴的同向向量**

取单位方向 $\hat{\mathbf{q}} = [0.6, 0.8]$（与 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) Step 5 的 $\hat{\mathbf{q}}_1$ 相同），令两个向量都沿这个方向：

$$\mathbf{a}' = 3\hat{\mathbf{q}} = [1.8,\ 2.4], \qquad \mathbf{b}' = 5\hat{\mathbf{q}} = [3,\ 4]$$

* **点积**：$\mathbf{a}'\cdot\mathbf{b}' = 1.8 \times 3 + 2.4 \times 4 = 5.4 + 9.6 = 15 = 3 \times 5$ $\checkmark$。这一次两项都不为 $0$，单看哪一项都不是 $15$，相加之后才恰好等于长度之积。
* **比例**：$3/1.8 = 4/2.4 = 5/3$，所以 $\mathbf{b}' = \tfrac{5}{3}\mathbf{a}'$，仍是同向。
* **行列式**：$\det(\mathbf{a}', \mathbf{b}') = 1.8 \times 4 - 2.4 \times 3 = 7.2 - 7.2 = 0$ $\checkmark$。
* **反向的情形**：$\mathbf{b}'' = -\mathbf{b}' = [-3,\ -4]$，$\mathbf{a}'\cdot\mathbf{b}'' = -5.4 - 9.6 = -15$，取到最小值。

旋转保持长度和点积不变（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4），所以这就是把本题的 $\mathbf{a}$、$\mathbf{b}$ 一起逆时针旋转约 $53.13^\circ$ 的结果。

**Step 6（补充）: 同向带来的两个等号，以及余弦看不出的差别**

* **投影等于自身**（概念入门 §3）：
  $$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{15}{5} = 3 = \|\mathbf{a}\|, \qquad \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \frac{15}{25}\,[5,\ 0] = [3,\ 0] = \mathbf{a}, \qquad \text{残差} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = [0,\ 0]$$
  $\mathbf{a}$ 完全落在 $\mathbf{b}$ 的方向上。[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 是另一个极端：投影为 $0$，$\mathbf{a}$ 完全落在残差里。
* **三角不等式取等号**：$\mathbf{a} + \mathbf{b} = [8, 0]$，$\|\mathbf{a}+\mathbf{b}\| = 8 = 3 + 5$ $\checkmark$；$\mathbf{a} - \mathbf{b} = [-2, 0]$，$\|\mathbf{a}-\mathbf{b}\| = 2 = 5 - 3$。对比 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 的正交情形，$5 < 4 + 3 = 7$。
* **余弦为 $1$，但两个向量并不相等**：$\hat{\mathbf{a}} = [3, 0]/3 = [1, 0]$，$\hat{\mathbf{b}} = [5, 0]/5 = [1, 0]$，归一化之后完全相同。余弦相似度 (Cosine Similarity) 只比较方向（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §1），看不出 $\mathbf{a}$、$\mathbf{b}$ 在长度上的差别；点积 $15$ 则同时包含了方向和长度。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 神经元何时“最兴奋”：先固定输入的长度

[Problem 18](./18-dot-product-in-a-single-neuron.md) 把神经元写成 $z = \mathbf{w}\cdot\mathbf{x} + b$，再经过激活函数 (Activation Function)。把本题的 $\mathbf{a}$ 当作权重：$\mathbf{w} = [3, 0]$。

* **长度固定时，答案是 $r\hat{\mathbf{w}}$**：由概念入门 §2，在所有长度为 $r$ 的输入中，$\mathbf{w}\cdot\mathbf{x}$ 的最大值是 $r\|\mathbf{w}\|$，当且仅当 $\mathbf{x} = r\hat{\mathbf{w}}$ 时取到。ReLU、Sigmoid、tanh 都随 $z$ 单调不减，所以 $z$ 最大时激活也最大。取 $r = 5$，$\mathbf{x} = 5\hat{\mathbf{w}} = [5, 0]$，正是本题的 $\mathbf{b}$。注意它是 $[5, 0]$，不是 $\mathbf{w} = [3, 0]$ 本身：“与模板完全匹配”指的是**方向一致**，不是数值相等。
* **长度不固定时，结论不成立**：

| 输入 $\mathbf{x}$ | $\lVert\mathbf{x}\rVert$ | 与 $\mathbf{w}$ 的余弦 | $\mathbf{w}\cdot\mathbf{x}$ |
| --- | --- | --- | --- |
| $[5, 0]$（本题的 $\mathbf{b}$） | $5$ | $1$ | $15$ |
| $[3, 4]$ | $5$ | $0.6$ | $9$ |
| $[6, 8]$ | $10$ | $0.6$ | $18$ |

$[6, 8]$ 的方向远不如 $[5, 0]$ 一致，但它的长度是两倍，点积 $18$ 反而更大。所以“输入与权重完全匹配时激活最强”只在比较**长度相同**的输入时成立（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §4）。经典图像处理中的模板匹配也有同样的问题：一块对比度 (Contrast) 很高、形状不太像的图像块 (Image Patch)，得分可能超过对比度低、形状完全一致的图像块。所以常用**归一化互相关 (Normalized Cross-Correlation, NCC)**：把图像块（通常先减去均值）和模板都除以各自的长度，相当于改用余弦相似度。开源计算机视觉库 OpenCV 的 `matchTemplate` 函数中，`TM_CCORR_NORMED` 和先减均值的 `TM_CCOEFF_NORMED` 就是这样计算的。
* **激活最大化 (Activation Maximization)**：可解释性 (Interpretability) 研究中，常在限定输入长度的条件下，寻找让某个单元 (Unit，即一个神经元或一个卷积通道) 输出最大的输入（Erhan et al., 2009）。对直接作用在像素上的第一层单元，由柯西-施瓦茨不等式，答案就是 $r\hat{\mathbf{w}}$：把权重向量本身画成图像，就是最能激活这个单元的输入。所以第一层的权重可以直接拿来看：AlexNet（Krizhevsky et al., 2012 提出的图像分类 CNN）第一层的 $96$ 个 $11 \times 11 \times 3$ 卷积核 (Kernel)，画出来是各种朝向的边缘、条纹与色块（卷积是滑动的点积，见 [CNN 入门](../ai-primers/convolutional-neural-networks.md)）。更深的单元不再是“输入与一个固定向量的点积”，没有这样的闭式解 (Closed-form Solution，即能直接写成公式的答案)，只能用梯度上升 (Gradient Ascent，沿梯度方向反复小步调整输入，使输出变大) 并加上正则化 (Regularization) 去近似。
* **“特征检测器 (Feature Detector)”是一种理想化**：把神经元看作检测某种模式的探测器，是有用的直觉，第一层的边缘检测器大体符合。但深层神经元常常是**多义的 (Polysemantic)**：同一个神经元对几种互不相关的输入都有强响应。例如 Olah et al. (2020, *Zoom In*) 在图像分类网络 InceptionV1（又称 GoogLeNet）中发现了同时响应猫脸、汽车前脸和猫腿的神经元。superposition 假说（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §5）认为，特征对应激活空间 (Activation Space，即神经元输出组成的向量空间) 中的方向，而这些方向不一定与单个神经元的坐标轴对齐。

### 2. 增长最快的方向：最速下降与最坏情况的扰动

对线性函数 $z = \mathbf{w}\cdot\mathbf{x}$，从 $\mathbf{x}$ 移动 $\boldsymbol{\delta}$，由分配律，$\mathbf{w}\cdot(\mathbf{x} + \boldsymbol{\delta}) = \mathbf{w}\cdot\mathbf{x} + \mathbf{w}\cdot\boldsymbol{\delta}$：变化量恰好是 $\mathbf{w}\cdot\boldsymbol{\delta}$，与出发点无关。固定一步的长度为 $h$，由概念入门 §2，变化量最大为 $h\|\mathbf{w}\|$，方向为 $\hat{\mathbf{w}}$；沿 $-\hat{\mathbf{w}}$ 变化 $-h\|\mathbf{w}\|$；与 $\mathbf{w}$ 垂直则不变（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §3 的等值线 (Level Set)）。以 $\mathbf{w} = [3, 0]$、步长 $h = 1$ 为例：

| 移动方向 $\mathbf{u}$ | $\mathbf{w}\cdot\mathbf{u}$ |
| --- | --- |
| $[1, 0] = \hat{\mathbf{w}}$ | $3 = \lVert\mathbf{w}\rVert$（最大） |
| $[0.6, 0.8]$ | $1.8$ |
| $[0, 1]$ | $0$ |
| $[-1, 0] = -\hat{\mathbf{w}}$ | $-3$（最小） |

* **梯度下降为什么沿负梯度走**：$z = \mathbf{w}\cdot\mathbf{x}$ 对 $\mathbf{x}$ 的梯度就是 $\mathbf{w}$（与 [Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §4 中“对 $\mathbf{w}$ 的梯度是 $\mathbf{x}$”对称）。一般的损失函数 (Loss Function) $L$ 只要可微 (Differentiable)，在很小的范围内就近似是线性的，梯度 $\nabla L$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）扮演 $\mathbf{w}$ 的角色：参数移动 $\boldsymbol{\delta}$，损失约变化 $\nabla L\cdot\boldsymbol{\delta}$。所以在长度相同的小步中，沿 $\nabla L$ 方向损失增长最快，沿 $-\nabla L$ 方向下降最快，每单位步长下降约 $\|\nabla L\|$。这就是**最速下降 (Steepest Descent)**，梯度下降的更新 $\mathbf{p} \leftarrow \mathbf{p} - \eta\nabla L$ 由此而来。其中 $\mathbf{p}$ 是参数向量（不用 $\theta$，以免与夹角混淆），$\eta$ 是学习率 (Learning Rate)，这一步移动的长度是 $\eta\|\nabla L\|$。导数将在后续章节系统讲解。注意“最快”是按 L2 长度衡量步长得到的；换一种度量，最陡的方向也会变，下一条就是例子。
* **对抗样本 (Adversarial Example)**：攻击者想用“看不出来”的扰动 (Perturbation) $\boldsymbol{\delta}$，最大限度地改变打分 $\mathbf{w}\cdot\mathbf{x}$。变化量就是 $\mathbf{w}\cdot\boldsymbol{\delta}$，最坏的扰动取决于怎样限制 $\boldsymbol{\delta}$。以 $\mathbf{w} = [1, -2, 2]$（$\|\mathbf{w}\|_2 = 3$，$\|\mathbf{w}\|_1 = 5$）、$\varepsilon = 0.1$ 为例：

| 扰动的限制 | 最坏的 $\boldsymbol{\delta}$ | 打分的变化 $\mathbf{w}\cdot\boldsymbol{\delta}$ |
| --- | --- | --- |
| 总长度 $\lVert\boldsymbol{\delta}\rVert_2 \le 0.1$ | $0.1\,\hat{\mathbf{w}} \approx [0.0333, -0.0667, 0.0667]$：与 $\mathbf{w}$ 同向 | $0.1 \times \lVert\mathbf{w}\rVert_2 = 0.3$ |
| 每个分量 $\lVert\boldsymbol{\delta}\rVert_\infty \le 0.1$ | $0.1\operatorname{sign}(\mathbf{w}) = [0.1, -0.1, 0.1]$：每个分量都推到上限 | $0.1 \times \lVert\mathbf{w}\rVert_1 = 0.5$ |

图像攻击通常采用第二种限制：每个像素的改动都不超过 $\varepsilon$，肉眼看不出。此时每个分量都朝 $w_i$ 的符号方向推满，变化量为 $\varepsilon\|\mathbf{w}\|_1$。Goodfellow et al. (2015) 指出，若 $\mathbf{w}$ 有 $n$ 个分量、平均绝对值为 $m$，变化量就是 $\varepsilon m n$，随维度线性增长：每个像素只改一点点，但 $224 \times 224 \times 3 = 150528$ 个分量的改动全部朝同一个方向累加，足以改变预测。他们据此提出 **FGSM** (Fast Gradient Sign Method)：$\boldsymbol{\delta} = \varepsilon\operatorname{sign}(\nabla_{\mathbf{x}}L)$，其中 $\nabla_{\mathbf{x}}L$ 是损失对输入的梯度。它就是上一条“沿梯度走”在 L∞ 限制下的版本。$\operatorname{sign}(\mathbf{w})$ 只有在所有 $|w_i|$ 相等时才与 $\mathbf{w}$ 同向，这正是 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) Step 7 中 $\|\mathbf{w}\|_1 \le \sqrt{n}\,\|\mathbf{w}\|_2$ 取等号的条件（本例 $5 < \sqrt{3} \times 3 \approx 5.196$）。
* **$\|\mathbf{w}\|$ 是敏感度的上限**：$|\mathbf{w}\cdot\mathbf{x} - \mathbf{w}\cdot\mathbf{x}'| = |\mathbf{w}\cdot(\mathbf{x} - \mathbf{x}')| \le \|\mathbf{w}\|\,\|\mathbf{x} - \mathbf{x}'\|$：输入改变多少，打分最多改变 $\|\mathbf{w}\|$ 倍，两个输入之差与 $\mathbf{w}$ 共线时取到。$\|\mathbf{w}\|$ 就是这个线性打分的**利普希茨常数 (Lipschitz Constant)**。限制权重的大小，就限制了模型对输入扰动的敏感程度；谱归一化 (Spectral Normalization, Miyato et al., 2018) 把同样的想法推广到权重矩阵：把每层的权重矩阵除以它对向量长度的最大放大倍数（称为谱范数，Spectral Norm），用来约束生成对抗网络 (Generative Adversarial Network, GAN) 中的判别器 (Discriminator)，即负责区分真实样本与生成样本的那个网络。

### 3. 余弦有上限：归一化之后的 logit 需要缩放

许多模型在做点积之前，先把两边的向量都归一化到单位长度：图文对比学习 (Contrastive Learning) 模型 CLIP 的图像与文本嵌入、人脸识别 (Face Recognition) 中的特征与类别权重（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)）。由柯西-施瓦茨不等式，此时点积就是 $\cos\theta \in [-1, 1]$。好处是打分不会因为某个向量变长而失控；代价是这个范围对 Softmax 来说太窄。

设有 $n$ 个类别，第 $j$ 类的 logit 为 $z_j = s\cos\theta_j$，Softmax 把它们变成概率 $p_j = e^{z_j}/\sum_k e^{z_k}$（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）。最理想的情况是正确类的余弦取到最大值 $1$、其余类都取到最小值 $-1$，此时正确类的概率为

$$p \le \frac{e^{s}}{e^{s} + (n-1)\,e^{-s}} = \frac{1}{1 + (n-1)\,e^{-2s}}$$

但 $1000$ 个类向量不可能都与同一个方向相反：$k$ 个单位向量两两之间的余弦至少是 $-1/(k-1)$（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §4）。即使类向量排布得最分散（两两余弦都为 $-1/999$，至少需要 $999$ 维），一个与自己的类向量完全对齐的样本，与其余类的余弦也都是 $-1/999 \approx 0$。取 $n = 1000$：

| 缩放系数 $s$ | 理论上限（其余余弦都为 $-1$） | 最优排布（其余余弦为 $-1/999$） |
| --- | --- | --- |
| $1$（不缩放） | $0.0073$ | $0.0027$ |
| $5$ | $0.9566$ | $0.1299$ |
| $10$ | $0.999998$ | $0.9570$ |
| $1/0.07 \approx 14.3$ | $\approx 1 - 4 \times 10^{-10}$ | $0.9994$ |

* **不缩放时，即使完全分类正确，Softmax 也给不出有把握的概率**：$s = 1$ 时正确类的概率最多 $0.0073$。分类训练最常用的**交叉熵损失 (Cross-Entropy Loss)** 对一个样本等于 $-\ln p_{\text{正确类}}$：正确类的概率为 $1$ 时损失为 $0$，概率越小损失越大。这里它至少为 $-\ln 0.0073 \approx 4.91$，而给 $1000$ 个类平均分配概率的随机猜测，损失也只有 $-\ln(1/1000) = \ln 1000 \approx 6.91$。无论向量怎样排布，损失都降不下去。人脸识别方法 NormFace (Wang et al., 2017) 分析了这个问题，并引入缩放系数 $s$；ArcFace (Deng et al., 2019) 取 $s = 64$。CLIP (Radford et al., 2021) 把余弦除以可学习的温度 $\tau$，初始值相当于 $\tau = 0.07$（$s \approx 14.3$），并把 $s$ 限制在 $100$ 以内，以免训练不稳定。
* **反过来，有上限正是归一化的目的**：由 $|\mathbf{q}\cdot\mathbf{k}| \le \|\mathbf{q}\|\,\|\mathbf{k}\|$，只要控制住 Query、Key 的长度，注意力 (Attention) logit 就不会失控增长。ViT-22B（约 $220$ 亿参数的 Vision Transformer，Dehghani et al., 2023）发现注意力 logit 过大会导致训练发散 (Training Divergence，损失突然暴涨、无法继续下降)，于是在点积之前对 $\mathbf{q}$、$\mathbf{k}$ 做 LayerNorm，这就是 QK-Norm（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §4）。

### 4. 平行意味着冗余：共线的样本与共线的特征

**样本向量共线：只差长度**。一篇文档的词频向量 (Term-Frequency Vector，每个分量是某个词在文档中出现的次数) 为 $[1, 1, 0]$，把这篇文档原样重复一遍，词频变成 $[2, 2, 0]$。两者同向，余弦为 $1$，L2 归一化后完全相同（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。这通常正是想要的：文章长短不应改变它的主题。但如果长度本身带有信息（如物品的热门程度、模型的置信程度），归一化就把它丢掉了，这时应按与训练一致的方式使用原始内积（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §1）。本题的 $\mathbf{a}$、$\mathbf{b}$ 同理：余弦完全区分不了二者。

**特征列共线：同一个信息出现两次**。例如同一个身高，分别以米和厘米记录为两列：$\mathbf{x}_{\text{cm}} = 100\,\mathbf{x}_{\text{m}}$。两列同向，中心化 (Centering，即减去各列的均值) 之后仍然同向，相关系数为 $1$。

* **$|\operatorname{corr}| \le 1$ 就是柯西-施瓦茨不等式**：相关系数是中心化之后的余弦相似度（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §2），所以它落在 $[-1, 1]$ 中。等号当且仅当中心化后的两列共线，即 $\mathbf{y} = c\,\mathbf{x} + d\,\mathbf{1}$ 精确成立（$c > 0$ 时为 $1$，$c < 0$ 时为 $-1$）。相关系数为 $1$ 的确切含义是存在精确的线性关系，而不是“非常相似”。
* **完全多重共线性 (Perfect Multicollinearity)：权重无法确定**：$w_1\mathbf{x}_{\text{m}} + w_2\mathbf{x}_{\text{cm}} = (w_1 + 100\,w_2)\,\mathbf{x}_{\text{m}}$。若真实关系是 $\mathbf{y} = 2\,\mathbf{x}_{\text{m}}$，那么 $[2, 0]$、$[0, 0.02]$、$[102, -1]$ 以及所有满足 $w_1 + 100\,w_2 = 2$ 的权重都给出完全相同的预测，数据无法决定怎样在两列之间分配。这是 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §4 中多重共线性的极端情形。
* **最小范数解又是一次“同向”**：约束 $w_1 + 100\,w_2 = 2$ 可以写成 $\mathbf{w}\cdot\mathbf{v} = 2$，其中 $\mathbf{v} = [1, 100]$。由柯西-施瓦茨不等式，$2 = \mathbf{w}\cdot\mathbf{v} \le \|\mathbf{w}\|\,\|\mathbf{v}\|$，所以 $\|\mathbf{w}\| \ge 2/\|\mathbf{v}\|$，等号当且仅当 $\mathbf{w}$ 与 $\mathbf{v}$ 同向。满足约束、长度最小的权重是
  $$\mathbf{w}^* = \frac{2\,\mathbf{v}}{\|\mathbf{v}\|^2} = \frac{2}{10001}\,[1,\ 100] \approx [0.0002,\ 0.0200]$$
  最小二乘 (Least Squares) 求解函数 `np.linalg.lstsq` 在列共线时返回的正是这个**最小范数解 (Minimum-Norm Solution)**，正则化系数很小的岭回归 (Ridge Regression，即带 L2 权重衰减 (Weight Decay) 的线性回归，见 [Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)) 也给出同样的结果。几乎全部权重落在厘米那一列上：L2 惩罚不具有尺度不变性 (Scale Invariance)，厘米列只需要 $1/100$ 的权重就能起到同样的作用，惩罚更“便宜”。先做 Z-score 标准化（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)），两列变得完全相同，最小范数解就把权重平分给两列。所以对带正则化的模型，逐列的特征缩放会改变得到的解，它和 L2 权重衰减是两件不同的事。

### 5. 代码实现与数值细节

```python
import numpy as np

a = np.array([3.0, 0.0])
b = np.array([5.0, 0.0])
print(a @ b, np.linalg.norm(a) * np.linalg.norm(b))   # 15.0 15.0

a2 = 3 * np.array([0.6, 0.8])                          # [1.8, 2.4]
b2 = 5 * np.array([0.6, 0.8])                          # [3.0, 4.0]
print(a2 @ b2)                                         # 15.0
print(a2[0] * b2[1] - a2[1] * b2[0])                   # -1.7763568394002505e-15，不是精确的 0

def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))

x = np.array([0.1, 0.7])
y = np.array([0.1, 0.2, 0.3])
print(cosine(x, 3 * x), np.arccos(cosine(x, 3 * x)))  # 1.0000000000000002 nan
print(cosine(y, 3 * y), np.arccos(cosine(y, 3 * y)))  # 0.9999999999999999 1.4901161193847656e-08

def angle(u, v):
    u = u / np.linalg.norm(u)
    v = v / np.linalg.norm(v)
    return 2 * np.arctan2(np.linalg.norm(u - v), np.linalg.norm(u + v))

print(angle(x, 3 * x), angle(y, 3 * y))                # 1.1443916996305594e-16 0.0
```

* **同向向量算出的余弦不一定恰好是 $1$**：$x$ 与 $3x$ 数学上同向，但舍入误差 (Rounding Error) 让余弦变成 $1.0000000000000002$，`np.arccos` 返回 NaN (Not a Number，表示无效的计算结果)；$y$ 与 $3y$ 得到 $0.9999999999999999$，`arccos` 给出一个并不存在的夹角 $1.49 \times 10^{-8}$ 弧度。先截断 (Clipping) 到 $[-1, 1]$（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §5）只能消除 NaN，消除不了这个虚假的夹角。
* **余弦在 $1$ 附近分辨不出小夹角**：由概念入门 §4 的小角度近似，$1 - \cos\theta \approx \theta^2/2$。float64（双精度浮点数）中紧挨着 $1$ 的下一个数是 $1 - 1.1 \times 10^{-16}$，对应的夹角约为 $\sqrt{2 \times 1.1 \times 10^{-16}} \approx 1.5 \times 10^{-8}$ 弧度，上面那个虚假的夹角正是它。比它更小的夹角，float64 的余弦无法区分；float32（单精度浮点数）中这个界限约为 $3.5 \times 10^{-4}$ 弧度。
* **任意维度的稳健公式**：由概念入门 §4，对单位向量有 $\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\| = 2\sin(\theta/2)$、$\|\hat{\mathbf{u}} + \hat{\mathbf{v}}\| = 2\cos(\theta/2)$，所以
  $$\theta = 2\operatorname{atan2}\big(\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|,\ \|\hat{\mathbf{u}} + \hat{\mathbf{v}}\|\big)$$
  它直接计算两个单位向量之差的长度，不经过 $1 - \cos\theta$ 这一步相减，小夹角的相对精度得以保留，这就是代码中的 `angle`（这个公式通常归功于数值分析学者 W. Kahan）。它把 [Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3 的二维公式 $\operatorname{atan2}(\det, \text{点积})$ 推广到了任意维度。在 $768$ 维中构造夹角为 $10^{-9}$ 弧度的两个向量实测：`np.arccos(np.clip(cos, -1, 1))` 得到 $0$，`angle` 得到 $1.0000000015 \times 10^{-9}$。
* **判断是否平行，要用容差 (Tolerance)**：$\mathbf{a}'$、$\mathbf{b}'$ 数学上的行列式为 $0$，算出来却是 $-1.8 \times 10^{-15}$。不要用 `cos == 1` 或 `det == 0` 判断；可以检查 $\min(\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|,\ \|\hat{\mathbf{u}} + \hat{\mathbf{v}}\|)$ 是否小于容差，前者接近 $0$ 是同向，后者接近 $0$ 是反向。与 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §6 判断正交一样，先归一化，判断才与长度无关。

### 6. 常见误区 (Common Pitfalls)

* **以为“平行”就是点积最大**：反向也是平行（共线），点积却最小，为 $-15$（Step 4）。最大值对应的是同向。
* **忘记“最大”需要固定长度**：不限制长度，点积没有最大值；方向较差但更长的 $[6, 8]$ 与 $\mathbf{w} = [3, 0]$ 的点积 $18$，超过同向的 $[5, 0]$ 的 $15$（AI 拓展 §1）。
* **把“完全匹配”理解成相等**：长度为 $r$ 的输入中，让 $\mathbf{w}\cdot\mathbf{x}$ 最大的是 $r\hat{\mathbf{w}}$，不是 $\mathbf{w}$ 本身。
* **以为余弦为 $1$ 的两个向量相等**：$[3, 0]$ 与 $[5, 0]$ 的余弦为 $1$，长度却不同（Step 6）。
* **以为高维中 $\cos\theta \le 1$ 是显然的几何事实**：高维中的夹角本来就是用点积定义的，是柯西-施瓦茨不等式保证了这个定义合法（概念入门 §2）。
* **以为长度总可以直接相加**：$\|\mathbf{a}+\mathbf{b}\| = \|\mathbf{a}\| + \|\mathbf{b}\|$ 当且仅当两者同向；正交时相加的是平方长度（概念入门 §3）。
* **把神经元一律看成单一特征的检测器**：深层神经元常常是多义的，“特征检测器”只是理想化的直觉（AI 拓展 §1）。
* **以为最陡的方向总是 $\mathbf{w}$ 本身**：按 L2 衡量步长时是 $\hat{\mathbf{w}}$；按 L∞ 限制每个分量时是 $\operatorname{sign}(\mathbf{w})$（AI 拓展 §2）。
* **直接用余弦做 logit**：$\cos\theta$ 只在 $[-1, 1]$ 中，不乘以缩放系数，Softmax 给不出有把握的概率（AI 拓展 §3）。
* **用 `cos == 1`、`det == 0` 或 `arccos` 判断平行、求小夹角**：应使用容差和 $2\operatorname{atan2}(\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|, \|\hat{\mathbf{u}} + \hat{\mathbf{v}}\|)$（AI 拓展 §5）。

### 7. 术语加油站 (Terminology Glossary)

* **共线 / 同向 / 反向 (Collinear / Same Direction / Opposite Direction)**：$\mathbf{b} = c\,\mathbf{a}$（$c \ne 0$）；$c > 0$ 为同向（$\theta = 0^\circ$），$c < 0$ 为反向（$\theta = 180^\circ$）。
* **柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality)**：$|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$；上界的等号当且仅当同向，下界的等号当且仅当反向。
* **三角不等式 (Triangle Inequality)**：$\|\mathbf{a}+\mathbf{b}\| \le \|\mathbf{a}\| + \|\mathbf{b}\|$，等号当且仅当同向。
* **弦长与半角公式 (Chord Length & Half-Angle Formula)**：夹角为 $\theta$ 的单位向量满足 $\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\| = 2\sin(\theta/2)$，由此 $1 - \cos\theta = 2\sin^2(\theta/2)$。
* **小角度近似 (Small-Angle Approximation)**：$\theta$（弧度）很小时 $1 - \cos\theta \approx \theta^2/2$。
* **激活最大化 (Activation Maximization)**：在限定输入长度等条件下，寻找使某个单元输出最大的输入；对第一层单元，答案与权重向量同向。
* **多义神经元 (Polysemantic Neuron)**：对多种互不相关的输入都有强响应的神经元。
* **归一化互相关 (Normalized Cross-Correlation, NCC)**：把图像块与模板都除以各自的长度后再做点积，消除对比度（长度）的影响。
* **最速下降 (Steepest Descent)**：在长度相同的小步中，沿 $-\nabla L$ 方向损失下降最快，这是梯度下降的依据。
* **对抗样本 (Adversarial Example)**：对输入施加人眼难以察觉、但方向经过精心选择的扰动，使模型输出错误。
* **FGSM (Fast Gradient Sign Method)**：$\boldsymbol{\delta} = \varepsilon\operatorname{sign}(\nabla_{\mathbf{x}}L)$，在每个分量改动不超过 $\varepsilon$ 的限制下沿梯度方向攻击。
* **谱归一化 (Spectral Normalization)**：把权重矩阵除以它对向量长度的最大放大倍数（谱范数），限制网络对输入扰动的敏感度。
* **利普希茨常数 (Lipschitz Constant)**：输出变化与输入变化之比的上限；对 $\mathbf{w}\cdot\mathbf{x}$ 而言就是 $\|\mathbf{w}\|$。
* **交叉熵损失 (Cross-Entropy Loss)**：对一个样本等于 $-\ln p_{\text{正确类}}$，正确类的概率越接近 $1$，损失越接近 $0$。
* **温度 (Temperature)**：Softmax 之前把 logit 除以 $\tau$（等价于乘以 $s = 1/\tau$），$\tau$ 越小，输出越接近 One-Hot。
* **最小范数解 (Minimum-Norm Solution)**：满足约束的所有权重中长度最小的一个；在特征列共线时，它与约束的系数向量同向。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{a}\cdot\mathbf{b} = 3 \times 5 + 0 \times 0 = 15 = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos 0^\circ = 3 \times 5 \times 1$。由柯西-施瓦茨不等式 $|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$，长度分别为 $3$ 和 $5$ 的两个向量，点积只能在 $[-15, 15]$ 中取值：最大值 $15$ 当且仅当两者同向时取到，最小值 $-15$ 当且仅当两者反向时取到。反向同样是平行，所以“点积最大”对应的是同向，而不是笼统的平行。**
>
> 同一句话“单位球面上 $\mathbf{w}\cdot\mathbf{u}$ 在 $\hat{\mathbf{w}}$ 处最大”贯穿了许多机制：在长度相同的输入中，与权重同向的输入让神经元响应最强（模板匹配）；负梯度是损失下降最快的方向；与权重对齐的微小扰动最能改变输出（对抗样本）；归一化后的余弦 logit 有上限，必须乘以缩放系数。它的前提是长度固定：不固定时，更长但方向较差的 $[6, 8]$ 得分 $18$，超过完全同向的 $[5, 0]$；余弦为 $1$ 也只说明方向相同，看不出 $[3, 0]$ 与 $[5, 0]$ 的长度差别。“神经元是特征检测器”是有用的直觉，但深层神经元常常是多义的，不能当作定律。
