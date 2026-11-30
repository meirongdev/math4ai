# 负权重下的点积：钝角、补角与“抑制” (Dot Product with Negative Weights: Obtuse Angles, Supplementary Angles and "Inhibition")

[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) 讨论了点积刻度的中点 $0$（正交），[Problem 20](./20-maximum-dot-product-parallel-inputs.md) 讨论了刻度的上端（同向），并顺带指出：两个向量反向时，点积取到下端 $-\|\mathbf{a}\|\,\|\mathbf{b}\|$。本篇讨论刻度的负半边：点积什么时候为负，负到什么程度，以及负的点积放进神经元意味着什么。本题的输入全为正、权重全为负，点积为 $-8$，夹角约 $172.87^\circ$，两者几乎反向。

负权重在神经网络中和正权重一样常见：随机初始化时，权重关于 $0$ 对称分布，大约一半是负数（AI 拓展 §6）。人们常把负权重称为“抑制性连接 (Inhibitory Connection)”。这个说法借自生物学，只在一定条件下成立：负权重只决定它自己那一项的符号，这一项最终是推高还是拉低预激活值，还要看输入的符号；点积为负之后神经元输出什么，又取决于偏置和激活函数。本篇把这些条件逐一说清，再看负点积在边缘检测和多任务训练中的作用。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 逐项看符号：负权重改变的是它自己那一项

点积是逐项乘积之和（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）。每一项 $x_iw_i$ 的符号由两个因子的符号共同决定：

| $x_i$ | $w_i$ | $x_iw_i$ | 对点积的作用 |
| --- | --- | --- | --- |
| 正 | 正 | 正 | 推高 |
| 正 | 负 | 负 | 拉低 |
| 负 | 正 | 负 | 拉低 |
| 负 | 负 | 正 | 推高 |

* **负权重只决定一半**：同一个负权重，遇到正输入时拉低点积，遇到负输入时推高点积。把某个 $w_i$ 换成大小相同的负数，翻转的只是 $x_iw_i$ 这一项；总和的符号取决于所有项相加的结果（Step 5）。
* **输入非负时，每一项的符号就是权重的符号**：ReLU 之后的激活值、像素强度、词频计数都不会是负数。这时正权重只能推高，负权重只能拉低。可以把权重拆成**正部 (Positive Part)** 与**负部 (Negative Part)**，$\max$ 逐分量计算：
  $$\mathbf{w}^{+} = \max(\mathbf{w}, 0), \qquad \mathbf{w}^{-} = \max(-\mathbf{w}, 0), \qquad \mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$$
  两者的分量都不小于 $0$，而且同一个位置上至多一个不为 $0$。由分配律：
  $$\mathbf{w}\cdot\mathbf{x} = \underbrace{\mathbf{w}^{+}\cdot\mathbf{x}}_{\text{推高的总量}} - \underbrace{\mathbf{w}^{-}\cdot\mathbf{x}}_{\text{拉低的总量}}$$
  输入非负时，两个部分都不小于 $0$。例如 $\mathbf{w} = [1.5, -0.5, -1]$、$\mathbf{x} = [2, 1, 3]$：$\mathbf{w}^{+} = [1.5, 0, 0]$，$\mathbf{w}^{-} = [0, 0.5, 1]$，推高 $1.5 \times 2 = 3$，拉低 $0.5 \times 1 + 1 \times 3 = 3.5$，点积为 $3 - 3.5 = -0.5$。直接计算：$3 - 0.5 - 3 = -0.5$ $\checkmark$。
* **两种可以直接断定符号的情形**：输入与权重的分量都不小于 $0$ 时，点积 $\ge 0$（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §2 末尾的推广）；输入的分量都不小于 $0$、权重的分量都不大于 $0$ 时，点积 $\le 0$。本题属于后一种。在二维中，这就是象限法则：一个向量在第一象限、另一个在第三象限，两项都为负。

### 2. 整体取反：$-\mathbf{w}$ 与补角

* **整体取反，点积恰好变号**：数乘可以从点积中提出（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5 的双线性），所以 $\mathbf{x}\cdot(-\mathbf{w}) = -(\mathbf{x}\cdot\mathbf{w})$。只有把**所有**权重一起取反，才能保证点积变号。
* **夹角变成补角**：$-\mathbf{w}$ 是 $\mathbf{w}$ 绕原点旋转 $180^\circ$ 的结果。若 $\mathbf{x}$ 与 $\mathbf{w}$ 的夹角为 $\theta$，则 $\mathbf{x}$ 与 $-\mathbf{w}$ 的夹角为 $180^\circ - \theta$，称为 $\theta$ 的**补角 (Supplementary Angle)**。在单位圆上，角 $180^\circ - \theta$ 对应的点 $(-\cos\theta, \sin\theta)$ 是角 $\theta$ 对应的点 $(\cos\theta, \sin\theta)$ 关于 $y$ 轴的镜像，所以
  $$\cos(180^\circ - \theta) = -\cos\theta$$
  这与 $\mathbf{x}\cdot(-\mathbf{w}) = -(\mathbf{x}\cdot\mathbf{w})$ 说的是同一件事：“$\mathbf{x}$ 与 $\mathbf{w}$ 接近反向”和“$\mathbf{x}$ 与 $-\mathbf{w}$ 接近同向”是同一个判断。
* **只翻转部分分量则不同**：把 $\mathbf{w}$ 的一个分量变号，相当于关于一条坐标轴做镜像。点积怎样变化，要看各项的大小，可能变号，也可能不变号（Step 5）。

### 3. 点积为负有多“负”：离反向还有多远

* **符号只区分锐角与钝角**：对非零向量，$\mathbf{x}\cdot\mathbf{w} < 0$ 当且仅当 $\theta > 90^\circ$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 概念入门 §3）。这包括 $90^\circ < \theta < 180^\circ$ 的**钝角 (Obtuse Angle)**，以及 $\theta = 180^\circ$ 的反向。$100^\circ$ 与 $175^\circ$ 的点积都为负，几何关系却很不同。
* **下限由柯西-施瓦茨不等式给出**：$\mathbf{x}\cdot\mathbf{w} \ge -\|\mathbf{x}\|\,\|\mathbf{w}\|$，等号当且仅当两者反向（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §2）。所以 $\cos\theta = \dfrac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|}$ 为负时，$|\cos\theta|$ 就是点积达到这个下限的比例：越接近 $-1$，两者越接近反向。
* **用投影看**：$\mathbf{x}$ 在 $\mathbf{w}$ 方向上的标量投影 $\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) = \|\mathbf{x}\|\cos\theta$ 为负，表示 $\mathbf{x}$ 的“影子”落在 $-\mathbf{w}$ 一侧（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）。把 $\mathbf{x}$ 分解为沿 $\mathbf{w}$ 的投影与残差 (Residual) $\mathbf{r}$，两者正交，由勾股定理（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）：
  $$\|\mathbf{x}\|^2 = \operatorname{comp}_{\mathbf{w}}(\mathbf{x})^2 + \|\mathbf{r}\|^2, \qquad \|\mathbf{r}\| = \|\mathbf{x}\|\sin\theta$$
  接近反向，就是投影接近 $-\|\mathbf{x}\|$、残差接近 $\mathbf{0}$。
* **二维中还可以看行列式**：$(\mathbf{x}\cdot\mathbf{w})^2 + \det(\mathbf{x}, \mathbf{w})^2 = \|\mathbf{x}\|^2\,\|\mathbf{w}\|^2$（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3）。行列式相对于点积越小，两者越接近共线，再由点积的符号区分同向与反向。

---

## 数学符号说明 (Notation)

- **输入与权重 (Input & Weight)**: $\mathbf{x}, \mathbf{w} \in \mathbb{R}^2$；AI 拓展中也用于更高的维度
- **点积 (Dot Product)**: $\mathbf{x}\cdot\mathbf{w} = x_1w_1 + x_2w_2 = \|\mathbf{x}\|\,\|\mathbf{w}\|\cos\theta$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **模长 (Magnitude)**: $\|\mathbf{x}\| = \sqrt{\mathbf{x}\cdot\mathbf{x}}$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）
- **夹角 (Angle)**: $\theta \in [0^\circ, 180^\circ]$；$\theta > 90^\circ$ 时点积为负
- **补角 (Supplementary Angle)**: $180^\circ - \theta$，即 $\mathbf{x}$ 与 $-\mathbf{w}$ 的夹角
- **正部与负部 (Positive & Negative Part)**: $\mathbf{w}^{+} = \max(\mathbf{w}, 0)$，$\mathbf{w}^{-} = \max(-\mathbf{w}, 0)$，逐分量计算，$\mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$
- **单位向量 (Unit Vector)**: $\hat{\mathbf{x}} = \mathbf{x}/\|\mathbf{x}\|$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）
- **行列式 (Determinant)**: $\det(\mathbf{x}, \mathbf{w}) = x_1w_2 - x_2w_1 = \|\mathbf{x}\|\,\|\mathbf{w}\|\sin\theta$（[Problem 17](./17-interpret-dot-product-as-similarity.md)）
- **投影与残差 (Projection & Residual)**: $\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) = \mathbf{x}\cdot\mathbf{w}/\|\mathbf{w}\|$，$\operatorname{proj}_{\mathbf{w}}(\mathbf{x}) = \dfrac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{w}\|^2}\,\mathbf{w}$，$\mathbf{r} = \mathbf{x} - \operatorname{proj}_{\mathbf{w}}(\mathbf{x})$（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **神经元 (Neuron)**: 偏置 (Bias) $b$，预激活值 $z = \mathbf{w}\cdot\mathbf{x} + b$，激活值 $a$（[Problem 18](./18-dot-product-in-a-single-neuron.md)）
- **全 1 向量 (All-Ones Vector)**: $\mathbf{1} = [1, 1, \ldots, 1]$（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）
- **两个任务的梯度（AI 拓展 §5）**: $\mathbf{g}_1, \mathbf{g}_2$ 为损失 $L_1, L_2$ 对共享参数的梯度，$\eta$ 为学习率（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §2）

---

## 实践练习 (Problem 21)

### 负权重下的点积 (Dot Product with Negative Weights)

**难度等级**: Intermediate (中级)  
**核心概念**: 负权重如何改变各项贡献与点积的符号 (How negative weights change the sign of each contribution and of the dot product)

#### 问题描述 (Problem Statement)

给定输入 $\mathbf{x} = [3, 2]$ 与权重 $\mathbf{w} = [-2, -1]$。计算 $\mathbf{x}\cdot\mathbf{w}$，判断两者的夹角是否大于 $90^\circ$，并说明这在神经网络中意味着什么。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 3 \\ 2 \end{bmatrix}, \quad \mathbf{w} = \begin{bmatrix} -2 \\ -1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “计算 $\mathbf{x}\cdot\mathbf{w}$” | 对应分量相乘，再求和 | 先用象限法则预判符号，再计算（Step 1） |
| “夹角是否大于 $90^\circ$” | 点积的符号与夹角是锐角还是钝角一一对应 | 由符号判断（Step 2），再求出具体角度（Step 3） |
| 核心概念“负权重如何改变点积的符号” | 负权重改变的是哪一项，总和何时变号 | 逐项分析（概念入门 §1–§2），换几组符号对比（Step 5） |
| “在神经网络中意味着什么” | 把 $\mathbf{x}\cdot\mathbf{w}$ 放进 $z = \mathbf{w}\cdot\mathbf{x} + b$，再经过激活函数 | 分别看输入的符号、偏置、激活函数起什么作用（AI 拓展 §1–§3） |

#### 几何示意图 (Geometry Diagram)

```text
                          y
                          ^
                        2 +           *  x = (3, 2)
                          |        /
                        1 +     / o  -w = (2, 1)
                          |  /
                --+---+---O---+---+---+---> x
                      /   |
    w = (-2, -1)  *    -1 +
                 -2  -1   0   1   2   3
```

* $\mathbf{x}$ 在第一象限，$\mathbf{w}$ 在第三象限，两个箭头几乎指向相反的方向。
* 标记为 `o` 的点是 $-\mathbf{w} = (2, 1)$，$\mathbf{x}$ 的方向与它只差约 $7.13^\circ$（Step 4）。$\mathbf{x}$ 与 $\mathbf{w}$ 接近反向，等价于 $\mathbf{x}$ 与 $-\mathbf{w}$ 接近同向（概念入门 §2）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算点积**

先预判：$\mathbf{x}$ 的两个分量都为正，$\mathbf{w}$ 的两个分量都为负，两者分别在第一、第三象限，每一项都是“正 × 负”，所以点积一定为负（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §2 的象限法则）。再计算：

$$\mathbf{x}\cdot\mathbf{w} = 3 \times (-2) + 2 \times (-1) = -6 + (-2) = -8$$

两项都为负，没有任何一项在推高点积。第一项 $-6$ 占了总量的 $75\%$：$x_1 = 3$ 更大，$|w_1| = 2$ 也更大。

**Step 2: 判断夹角是否大于 $90^\circ$**

$\mathbf{x}$、$\mathbf{w}$ 都不是零向量，长度都是正数，所以 $\cos\theta = \dfrac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|}$ 与点积同号：

$$\mathbf{x}\cdot\mathbf{w} = -8 < 0 \quad\Longrightarrow\quad \cos\theta < 0 \quad\Longrightarrow\quad \theta > 90^\circ$$

所以夹角大于 $90^\circ$。不过，单凭符号只知道 $\theta$ 落在 $(90^\circ, 180^\circ]$ 中，不知道具体是多少（概念入门 §3）。

**Step 3: 求余弦与夹角**

* **长度**：
  $$\|\mathbf{x}\| = \sqrt{3^2 + 2^2} = \sqrt{13} \approx 3.606, \qquad \|\mathbf{w}\| = \sqrt{(-2)^2 + (-1)^2} = \sqrt{5} \approx 2.236$$
* **余弦与夹角**：
  $$\cos\theta = \frac{-8}{\sqrt{13} \times \sqrt{5}} = \frac{-8}{\sqrt{65}} \approx \frac{-8}{8.062} \approx -0.99228, \qquad \theta = \arccos(-0.99228) \approx 172.87^\circ$$
* **用方向角复核**（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）：$\operatorname{atan2}(2, 3) \approx 33.69^\circ$，$\operatorname{atan2}(-1, -2) \approx -153.43^\circ$，即 $206.57^\circ$。两者相差 $206.57^\circ - 33.69^\circ = 172.87^\circ$ $\checkmark$。注意 $\mathbf{w}$ 在第三象限：用 $\arctan\big((-1)/(-2)\big) = \arctan 0.5 \approx 26.57^\circ$ 会把它错放到第一象限，那其实是 $-\mathbf{w}$ 的方向。
* **用行列式复核**（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3）：
  $$\det(\mathbf{x}, \mathbf{w}) = 3 \times (-1) - 2 \times (-2) = -3 + 4 = 1$$
  有符号夹角 $\operatorname{atan2}(1, -8) \approx 172.87^\circ$，为正，表示从 $\mathbf{x}$ 逆时针转 $172.87^\circ$ 到达 $\mathbf{w}$（$33.69^\circ + 172.87^\circ = 206.57^\circ$ $\checkmark$）。检查恒等式：$(-8)^2 + 1^2 = 65 = 13 \times 5$ $\checkmark$。$65$ 中有 $64$ 来自点积，只有 $1$ 来自行列式，所以两者几乎共线，又因为点积为负，几乎反向。
* **余弦要保留足够的位数**：若先把余弦四舍五入为 $-0.992$，$\arccos(-0.992) \approx 172.75^\circ$，比准确值小约 $0.13^\circ$。夹角接近 $180^\circ$ 时余弦变化很慢：在本题附近，余弦变化 $0.001$，夹角就变化约 $0.46^\circ$（AI 拓展 §6）。所以要么保留更多位数，要么像上面一样用 $\operatorname{atan2}$。

**Step 4（补充）: 离完全反向有多近**

* **与下限比较**：由柯西-施瓦茨不等式，长度为 $\sqrt{13}$ 与 $\sqrt{5}$ 的两个向量，点积不会小于 $-\sqrt{65} \approx -8.062$，当且仅当两者反向时取到（概念入门 §3）。本题的 $-8$ 已经达到这个下限的 $8/8.062 \approx 99.2\%$，这个比例正是 $|\cos\theta|$。
* **投影与残差**：
  $$\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) = \frac{-8}{\sqrt{5}} \approx -3.578, \qquad \operatorname{proj}_{\mathbf{w}}(\mathbf{x}) = \frac{-8}{5}\,[-2,\ -1] = [3.2,\ 1.6], \qquad \mathbf{r} = [3,\ 2] - [3.2,\ 1.6] = [-0.2,\ 0.4]$$
  * **投影为负**：$\mathbf{x}$ 的影子落在 $-\mathbf{w}$ 一侧；向量投影 $[3.2, 1.6] = 1.6 \times [2, 1]$ 沿 $-\mathbf{w}$ 的方向。
  * **残差与 $\mathbf{w}$ 正交**：$(-0.2) \times (-2) + 0.4 \times (-1) = 0.4 - 0.4 = 0$ $\checkmark$。
  * **勾股定理**：$(-8/\sqrt{5})^2 + \|\mathbf{r}\|^2 = 12.8 + 0.2 = 13 = \|\mathbf{x}\|^2$ $\checkmark$。$\mathbf{x}$ 的平方长度有 $12.8/13 \approx 98.5\%$ 落在 $\mathbf{w}$ 所在的直线上（方向与 $\mathbf{w}$ 相反），残差只有 $\|\mathbf{r}\| = \sqrt{0.2} \approx 0.447 = \sqrt{13}\,\sin\theta$。
* **与 $-\mathbf{w}$ 的夹角是补角**（概念入门 §2）：$\mathbf{x}\cdot(-\mathbf{w}) = 6 + 2 = 8$，余弦为 $8/\sqrt{65} \approx 0.99228$，夹角为 $180^\circ - 172.87^\circ = 7.13^\circ$。在二维中也可以直接算：$\det(\mathbf{x}, -\mathbf{w}) = 3 \times 1 - 2 \times 2 = -1$，$\operatorname{atan2}(-1, 8) \approx -7.13^\circ$，即 $-\mathbf{w}$ 在 $\mathbf{x}$ 顺时针方向 $7.13^\circ$ 处，与示意图一致。

**Step 5（补充）: 负权重不一定让点积为负**

固定输入 $\mathbf{x} = [3, 2]$，只改变权重的符号：

| $\mathbf{w}$ | 两项 | 点积 | 说明 |
| --- | --- | --- | --- |
| $[-2, -1]$ | $-6,\ -2$ | $-8$ | 本题：两项都为负 |
| $[2, 1] = -\mathbf{w}$ | $6,\ 2$ | $8$ | 整体取反：点积恰好变号（概念入门 §2） |
| $[-2, 1]$ | $-6,\ 2$ | $-4$ | 只翻转第二个权重：仍为负，但大小减半 |
| $[2, -1]$ | $6,\ -2$ | $4$ | 只翻转第一个权重：变为正 |
| $[-2, 4]$ | $-6,\ 8$ | $2$ | 含有负权重，点积却为正 |

固定权重 $\mathbf{w} = [-2, -1]$，只改变输入：

| $\mathbf{x}$ | 两项 | 点积 | 说明 |
| --- | --- | --- | --- |
| $[3, 2]$ | $-6,\ -2$ | $-8$ | 本题 |
| $[1, 4]$ | $-2,\ -4$ | $-6$ | 输入非负：无论大小如何，两项都为负 |
| $[3, -2]$ | $-6,\ 2$ | $-4$ | 负输入 × 负权重，第二项变为正 |
| $[-3, -2]$ | $6,\ 2$ | $8$ | 输入整体取反：同样的负权重给出正的点积 |

* **“负权重让点积为负”需要条件**：本题点积为负，是因为输入全非负、权重全非正这两个条件同时成立。缺少任何一个，点积的符号都要算了才知道。
* **只有整体取反才精确地翻转符号**：$\mathbf{w} \to -\mathbf{w}$ 或 $\mathbf{x} \to -\mathbf{x}$ 都让 $-8$ 变成 $8$；只翻转部分分量，结果可正可负。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 负权重何时才是“抑制”：输入的符号说了算

把 $\mathbf{w}$ 看作一个神经元的权重、$\mathbf{x}$ 看作它的输入（[Problem 18](./18-dot-product-in-a-single-neuron.md)）。$x_i$ 每增加 $1$，$z$ 就变化 $w_i$（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §1），所以负权重的准确含义是：**这个输入越大，$z$ 越小**。本题中 $x_1$ 每增加 $1$，$z$ 下降 $2$；$x_2$ 每增加 $1$，$z$ 下降 $1$。

这个含义总是成立的；能不能称为“抑制”，要看输入的符号：

* **输入非负时，负权重就是抑制**：ReLU 之后的激活值、像素强度、词频都不小于 $0$。由概念入门 §1，$z = \mathbf{w}^{+}\cdot\mathbf{x} - \mathbf{w}^{-}\cdot\mathbf{x} + b$：正权重所连的输入只能推高 $z$（兴奋），负权重所连的输入只能拉低 $z$（抑制）。在 CNN 这类 ReLU 网络中，卷积层的输入通常是上一层 ReLU 的输出，满足这个条件。
* **输入可正可负时，负权重不一定是抑制**：Z-score 标准化之后的特征（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）以 $0$ 为中心。设某个特征的权重为 $-2$：取值高于平均（$x_i = 1.5$）时贡献 $-3$，拉低 $z$；低于平均（$x_i = -1.5$）时贡献 $+3$，推高 $z$。此时负权重以平均值为界双向起作用。tanh 和 LayerNorm 的输出也有正有负，Transformer 中线性层的输入常常是这样的。
* **生物学类比到哪里为止**：生物神经元的放电频率 (Firing Rate) 不会是负数，相当于“输入非负”自动成立，所以兴奋性突触与抑制性突触的区分很清楚。生物神经元还大体遵循**戴尔原则 (Dale's Principle)**：一个神经元在它所有的突触上释放相同的神经递质 (Neurotransmitter)，因此它对下游的作用大体全是兴奋性的，或全是抑制性的；大脑皮层中约 $80\%$ 的神经元是兴奋性的，约 $20\%$ 是抑制性的。人工神经元没有这些限制：同一个神经元连向下一层的权重（下一层权重矩阵中对应的一列）可以有正有负，训练中权重也会穿过 $0$ 变号。所以在人工网络中，“抑制性连接”描述的是**某个权重对非负输入的作用**，不是连接的固定类型。也有研究让人工网络遵守戴尔原则（如 Cornford et al., 2021），直接给权重加上符号约束的网络往往更难训练，需要专门设计结构。

### 2. 点积为负之后：偏置与激活函数决定神经元输出什么

点积 $-8$ 只是第一步，神经元还要加上偏置、再经过激活函数（[Problem 18](./18-dot-product-in-a-single-neuron.md)）。

**偏置决定门槛**。$z = -8 + b$：

| 偏置 $b$ | $z$ | ReLU | Sigmoid |
| --- | --- | --- | --- |
| $0$ | $-8$ | $0$ | $0.000335$ |
| $5$ | $-3$ | $0$ | $0.0474$ |
| $8$ | $0$ | $0$ | $0.5$ |
| $10$ | $2$ | $2$ | $0.8808$ |

由 [Problem 18](./18-dot-product-in-a-single-neuron.md) 概念入门 §3 的门槛，$z > 0$ 当且仅当 $\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) > -b/\|\mathbf{w}\|$。本题投影为 $-3.578$，需要 $b > 3.578 \times 2.236 = 8$。所以点积为负，不等于神经元一定不激活。

**激活函数决定“负”变成什么**。取 $b = 0$，即 $z = -8$：

| 激活函数 | 输出 | 斜率 | 解读 |
| --- | --- | --- | --- |
| ReLU | $0$ | $0$ | 完全沉默，这个样本也不会更新它的权重（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §2） |
| Leaky ReLU（负半轴斜率 $0.01$） | $-0.08$ | $0.01$ | 保留一点负信号，梯度也能传回 |
| GELU | $\approx -5 \times 10^{-15}$ | $\approx 0$ | 与 ReLU 几乎相同 |
| Sigmoid | $0.000335$ | $0.000335$ | 接近 $0$ 且已饱和，斜率只有最大值 $\tfrac{1}{4}$ 的约 $1/746$ |
| tanh | $-0.99999977$ | $4.5 \times 10^{-7}$ | 不是“被压低”，而是接近 $-1$ 的最强负信号 |

* **“输出被压低”只对一部分激活函数成立**：ReLU、GELU、Sigmoid 的输出接近 $0$；tanh 的输出接近 $-1$，下一层照样会使用它。若下一层对它的权重为负，它就变成一个很大的正贡献（概念入门 §1 中的“负 × 负”）。
* **在输出层，$z = -8$ 是很有把握的“否”**：二分类时 $\sigma(-8) \approx 0.000335$，几率 $e^{-8} \approx 1/2981$（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §3）。模型不是“没有反应”，而是根据输入给出了强烈的反向判断。多分类时，Softmax 只看相对大小（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2）：三个 logit 为 $-8$、$-10$、$-12$ 时，概率约为 $0.867$、$0.117$、$0.016$，logit 为 $-8$ 的类别反而胜出。
* **ReLU 丢掉的那一半，网络会用“镜像”神经元补回来**：ReLU 把 $z < 0$ 全部截成 $0$，这个神经元区分不了 $z = -8$ 和 $z = -1$。若另一个神经元的权重恰好是 $-\mathbf{w}$，它的 $z$ 就是 $+8$（概念入门 §2），正好接住这一半信息；两者的 ReLU 之差 $\operatorname{ReLU}(z) - \operatorname{ReLU}(-z) = z$，什么也没有丢。Shang et al. (2016) 观察到，AlexNet 等 CNN 低层的卷积核中，许多都能找到一个与自己余弦接近 $-1$ 的“对手”，网络等于用两个神经元学了同一个方向的两半。他们据此提出 CReLU：同时输出 $\operatorname{ReLU}(z)$ 与 $\operatorname{ReLU}(-z)$。

### 3. 负权重不是“忽略”：零权重才是

* **忽略对应的是零权重**：$w_i = 0$ 时，$x_i$ 怎么变，$z$ 都不变，这个输入被完全忽略。更一般地，与 $\mathbf{w}$ 正交的输入变化都不影响 $z$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §3）。负权重则相反：本题中 $z$ 对 $x_1$ 的敏感程度是对 $x_2$ 的两倍。负权重是在**使用**这个输入，把它当作反向的证据。
* **让模型忽略特征的是 L1 正则化**：它倾向于把不重要的权重压成恰好为 $0$（[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)）。一个绝对值很大的负权重，说明这个特征很重要，只是作用方向是拉低 $z$。例如在一个垃圾邮件分类器中（$z > 0$ 判为垃圾邮件），若特征“发件人在收件人的通讯录中”学到了很大的负权重，说明它是“不是垃圾邮件”的有力证据。
* **比较权重的大小，先统一特征的尺度**：同一个身高，以米为单位时的权重是以厘米为单位时的 $100$ 倍（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §4）。先对每一列做 Z-score 标准化（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)），$|w_i|$ 才能在特征之间比较。这是逐列的特征缩放，与把每个样本缩放到单位长度的 L2 归一化、惩罚 $\|\mathbf{w}\|^2$ 的 L2 权重衰减都是不同的操作。
* **特征相关时，权重的符号也不可靠**：[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §4 中，身高以米、厘米各记录一列，真实关系为 $\mathbf{y} = 2\,\mathbf{x}_{\text{m}}$。权重 $[102, -1]$ 给出完全正确的预测：$102\,\mathbf{x}_{\text{m}} - \mathbf{x}_{\text{cm}} = 102\,\mathbf{x}_{\text{m}} - 100\,\mathbf{x}_{\text{m}} = 2\,\mathbf{x}_{\text{m}}$。厘米这一列的权重为负，可身高越高，$\mathbf{y}$ 越大。所以“权重为负，说明这个特征起负面作用”，只在特征之间没有强相关时才可靠（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §4）。

### 4. 只靠正权重做不到的事：检测“变化”

像素强度都不小于 $0$。取三个相邻像素组成的图像块，比较全为正的核 $[1, 1, 1]$ 与含负权重的核 $[-1, 0, 1]$：

| 图像块 | 描述 | $[1, 1, 1]$ | $[-1, 0, 1]$ |
| --- | --- | --- | --- |
| $[0.2, 0.2, 0.2]$ | 均匀的暗区 | $0.6$ | $0$ |
| $[0.9, 0.9, 0.9]$ | 均匀的亮区 | $2.7$ | $0$ |
| $[0, 0.5, 1]$ | 由暗到亮 | $1.5$ | $1$ |
| $[1, 0.5, 0]$ | 由亮到暗 | $1.5$ | $-1$ |
| $[0.2, 0.3, 0.4]$ | 平缓变亮 | $0.9$ | $0.2$ |
| $[0.7, 0.8, 0.9]$ | 同样平缓变亮，整体更亮 | $2.4$ | $0.2$ |

* **全为正的核只能度量“有多亮”**：它分不清由暗到亮和由亮到暗（都是 $1.5$），而且整体更亮的图像块得分总是更高。
* **含负权重的核度量“变化”**：右边减左边，方向相反的边缘得到相反的符号，均匀区域得 $0$；最后两行只差整体亮度，得分相同。
* **原因是权重之和为 $0$**：$[-1, 0, 1]\cdot\mathbf{1} = 0$，即核与全 $1$ 向量正交。所有像素同时加上 $c$，响应变化 $c\,(\mathbf{w}\cdot\mathbf{1}) = 0$：与 $\mathbf{w}$ 正交的方向，神经元看不见（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §3）。权重全不小于 $0$ 且不全为 $0$ 的核满足 $\mathbf{w}\cdot\mathbf{1} > 0$，不可能与 $\mathbf{1}$ 正交，必然对整体亮度有响应。所以**要做到只对变化敏感、对整体亮度不敏感，必须有负权重**。经典的 Sobel 边缘检测算子 $\begin{bmatrix} -1 & 0 & 1 \\ -2 & 0 & 2 \\ -1 & 0 & 1 \end{bmatrix}$ 就是二维的**零和卷积核 (Zero-Sum Kernel)**；CNN 第一层学到的边缘、条纹检测器（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §1）同样由相邻的正、负区域组成（卷积是滑动的点积，见 [CNN 入门](../ai-primers/convolutional-neural-networks.md)）。
* **这里的“抑制”名副其实**：像素非负，满足 AI 拓展 §1 的条件。视网膜中的许多神经节细胞具有**中心-周边感受野 (Center-Surround Receptive Field)**：中心区域的光起兴奋作用，周边区域的光起抑制作用，对均匀的光照几乎没有反应，与零和卷积核是同一个思路。
* **反过来，禁止负数会得到“部件”**：**非负矩阵分解 (Non-negative Matrix Factorization, NMF)** 要求成分与组合系数都不为负，数据只能由成分相加得到，成分之间不能相互抵消。Lee & Seung (1999) 用它分解人脸图像，得到的成分是眼睛、鼻子、嘴这样的局部“部件”。负权重给了模型相减、对比、抵消的能力；禁止负数，表示就只能是叠加。

### 5. 两个梯度的点积为负：多任务学习中的梯度冲突

负点积不只出现在神经元里。**多任务学习 (Multi-Task Learning)** 用同一组共享参数同时优化两个损失 $L_1$、$L_2$，设它们的梯度分别为 $\mathbf{g}_1$、$\mathbf{g}_2$。由 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §2，参数移动一小步 $\boldsymbol{\delta}$，$L_k$ 约变化 $\mathbf{g}_k\cdot\boldsymbol{\delta}$。借用本题的数值，取 $\mathbf{g}_1 = [3, 2]$、$\mathbf{g}_2 = [-2, -1]$，学习率为 $\eta$：

| 更新 $\boldsymbol{\delta}$ | $L_1$ 的变化 $\approx \mathbf{g}_1\cdot\boldsymbol{\delta}$ | $L_2$ 的变化 $\approx \mathbf{g}_2\cdot\boldsymbol{\delta}$ |
| --- | --- | --- |
| 只顾任务 1：$-\eta\,\mathbf{g}_1$ | $-13\eta$ | $+8\eta$ |
| 两个梯度相加：$-\eta\,(\mathbf{g}_1 + \mathbf{g}_2) = -\eta\,[1, 1]$ | $-5\eta$ | $+3\eta$ |
| PCGrad：$-\eta\,[-0.354,\ 0.631]$ | $-0.2\eta$ | $-0.077\eta$ |

* **梯度冲突 (Gradient Conflict)**：$\mathbf{g}_1\cdot\mathbf{g}_2 = -8 < 0$，夹角 $172.87^\circ$。沿任何一个任务的负梯度走一小步，另一个任务的损失都会上升。直接把两个梯度相加，总损失确实在下降（$-5\eta + 3\eta = -2\eta$），但这是用 $L_2$ 上升 $3\eta$ 换来的：较长的梯度主导了更新方向。
* **PCGrad 的做法**（Yu et al., 2020）：若 $\mathbf{g}_i\cdot\mathbf{g}_j < 0$，就从 $\mathbf{g}_i$ 中减去它在 $\mathbf{g}_j$ 方向上的投影，只保留与 $\mathbf{g}_j$ 正交的残差（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）：
  $$\mathbf{g}_1' = \mathbf{g}_1 - \frac{\mathbf{g}_1\cdot\mathbf{g}_2}{\|\mathbf{g}_2\|^2}\,\mathbf{g}_2 = [3,\ 2] - \frac{-8}{5}\,[-2,\ -1] = [-0.2,\ 0.4], \qquad \mathbf{g}_2' = [-2,\ -1] - \frac{-8}{13}\,[3,\ 2] \approx [-0.154,\ 0.231]$$
  $\mathbf{g}_1'$ 正是 Step 4 的残差 $\mathbf{r}$。更新方向取 $\mathbf{g}_1' + \mathbf{g}_2' \approx [-0.354, 0.631]$，它与 $\mathbf{g}_1$、$\mathbf{g}_2$ 的点积分别为 $0.2$ 与 $1/13 \approx 0.077$，都为正，所以沿它的反方向走，两个损失都下降。
* **代价**：两个梯度接近反向时，残差的长度只有原梯度的 $\sin\theta \approx 12.4\%$（概念入门 §3），每一步的进展很小。这反映的是两个任务之间真实的取舍：两个梯度几乎反向时，不存在让两个损失都大幅下降的方向。类似的想法也用于持续学习 (Continual Learning)：GEM（Lopez-Paz & Ranzato, 2017）要求新任务的梯度与旧任务记忆样本上的梯度点积不为负，违反时就投影到满足约束的最近方向，以免遗忘旧任务。

### 6. 代码实现与数值细节

```python
import numpy as np

x = np.array([3.0, 2.0])
w = np.array([-2.0, -1.0])

print(x * w, x @ w)                                    # [-6. -2.] -8.0
cos = x @ w / (np.linalg.norm(x) * np.linalg.norm(w))
print(cos, np.degrees(np.arccos(cos)))                 # -0.9922778767136677 172.87498365109823
print(np.degrees(np.arccos(-0.992)))                   # 172.74775313494058，余弦先舍入到 3 位小数
det = x[0] * w[1] - x[1] * w[0]
print(det, np.degrees(np.arctan2(det, x @ w)))         # 1.0 172.8749836510982

w_pos, w_neg = np.maximum(w, 0), np.maximum(-w, 0)     # 正部与负部
print(w_pos, w_neg, x @ w_pos - x @ w_neg)             # [0. 0.] [2. 1.] -8.0

def pcgrad(g1, g2):
    """两个任务的 PCGrad：只在点积为负时，去掉与对方冲突的分量。"""
    out = []
    for gi, gj in ((g1, g2), (g2, g1)):
        if gi @ gj < 0:
            gi = gi - (gi @ gj) / (gj @ gj) * gj
        out.append(gi)
    return out[0] + out[1]

d = pcgrad(x, w)
print(d, d @ x, d @ w)                                 # [-0.35384615  0.63076923] 0.19999999999999973 0.0769230769230771

rng = np.random.default_rng(0)
W = rng.normal(0.0, np.sqrt(2 / 512), size=(512, 512)) # He 初始化
print((W < 0).mean())                                  # 0.4999580383300781
```

* **接近 $180^\circ$ 时，$\arccos$ 放大余弦的误差**：设 $\varphi = 180^\circ - \theta$（以弧度计），由 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §4 的小角度近似，$\cos\theta = -\cos\varphi \approx -1 + \varphi^2/2$。本题 $\varphi \approx 0.1244$，$\varphi^2/2 \approx 0.0077$，与 $1 - 0.99228$ 一致。$\varphi^2/2$ 变化 $\Delta$ 时，$\varphi$ 约变化 $\Delta/\varphi \approx 8\Delta$：余弦的误差被放大约 $8$ 倍。舍入带来的 $0.00028$ 因此变成约 $0.0023$ 弧度，即 $0.13^\circ$。这与 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §5 中夹角接近 $0^\circ$ 的情形对称，越接近反向越严重，float64 也会失真。二维中用 $\operatorname{atan2}(\det, \text{点积})$；任意维度中用 $2\operatorname{atan2}(\|\hat{\mathbf{u}} - \hat{\mathbf{v}}\|,\ \|\hat{\mathbf{u}} + \hat{\mathbf{v}}\|)$，接近反向时很小的 $\|\hat{\mathbf{u}} + \hat{\mathbf{v}}\|$ 是直接算出来的，精度得以保留。
* **判断是否反向，要用容差**：检查 $\|\hat{\mathbf{u}} + \hat{\mathbf{v}}\|$ 是否小于容差（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §5）。本题 $\|\hat{\mathbf{x}} + \hat{\mathbf{w}}\| \approx 0.124 = 2\cos(\theta/2)$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §4）：接近反向，但还不是反向。
* **负权重约占一半**：He 初始化从以 $0$ 为中心的正态分布中抽取权重（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)），代码中 $512 \times 512$ 个权重有 $49.996\%$ 为负。训练会改变这个比例，但网络中通常仍有大量负权重。负权重不是特殊的结构，而是每个神经元的常态。
* **PCGrad 的实现细节**：代码只演示两个任务；原方法对多个任务按随机顺序逐一投影。只在点积为负时才投影：点积为正说明两个任务方向一致，不需要处理。`np.maximum(w, 0)` 就是对权重逐分量取 ReLU，得到正部。

### 7. 常见误区 (Common Pitfalls)

* **以为负权重一定让点积为负**：$\mathbf{w} = [-2, 4]$ 含有负权重，与 $[3, 2]$ 的点积却为 $2$；同样的 $\mathbf{w} = [-2, -1]$ 遇上 $[-3, -2]$，点积为 $8$（Step 5）。
* **以为翻转一部分权重就会翻转点积**：只有整体取反 $\mathbf{w} \to -\mathbf{w}$ 才精确地翻转符号（概念入门 §2）。
* **以为负权重总是“抑制”**：只在输入非负时成立；Z-score 标准化之后，低于平均的特征遇到负权重，反而推高 $z$（AI 拓展 §1）。
* **以为点积为负，神经元就“沉默”**：偏置 $b > 8$ 时本题的 $z > 0$；tanh 的输出接近 $-1$，是很强的信号；输出层的 $z = -8$ 是有把握的“否”（AI 拓展 §2）。
* **把负权重理解为“忽略”**：忽略对应的是零权重；负权重是在把输入当作反向证据（AI 拓展 §3）。
* **直接按权重的符号和大小解读特征**：特征尺度不同时，大小不可比；特征相关时，符号也可能与直觉相反，如 $[102, -1]$（AI 拓展 §3）。
* **以为钝角就是反向**：点积为负只说明 $\theta > 90^\circ$；本题是 $\cos\theta \approx -0.992$ 才说明两者接近反向（概念入门 §3）。
* **用舍入后的余弦求接近 $180^\circ$ 的夹角**：$\arccos(-0.992) \approx 172.75^\circ$，准确值是 $172.87^\circ$（Step 3，AI 拓展 §6）。
* **用 $\arctan(w_2/w_1)$ 求第三象限向量的方向角**：$\arctan\big((-1)/(-2)\big) \approx 26.57^\circ$，那是 $-\mathbf{w}$ 的方向；应使用 $\operatorname{atan2}$（Step 3）。
* **以为把多个任务的梯度相加，每个任务都会进步**：梯度冲突时，相加后的方向可能让梯度较短的任务变差（AI 拓展 §5）。

### 8. 术语加油站 (Terminology Glossary)

* **正部与负部 (Positive & Negative Part)**：$\mathbf{w}^{+} = \max(\mathbf{w}, 0)$，$\mathbf{w}^{-} = \max(-\mathbf{w}, 0)$，$\mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$；输入非负时，$\mathbf{w}\cdot\mathbf{x}$ 等于推高的总量减去拉低的总量。
* **补角 (Supplementary Angle)**：$180^\circ - \theta$；$\cos(180^\circ - \theta) = -\cos\theta$，$\mathbf{x}$ 与 $-\mathbf{w}$ 的夹角是 $\mathbf{x}$ 与 $\mathbf{w}$ 夹角的补角。
* **钝角 (Obtuse Angle)**：大于 $90^\circ$、小于 $180^\circ$ 的角；夹角为钝角或 $180^\circ$ 时，点积为负。
* **兴奋性 / 抑制性连接 (Excitatory / Inhibitory Connection)**：使下游神经元更容易 / 更难被激活的连接；在人工网络中，正 / 负权重只在输入非负时才总是起这种作用。
* **戴尔原则 (Dale's Principle)**：生物神经元在所有突触上释放相同的神经递质，因此它对下游的作用大体全是兴奋性的或全是抑制性的；人工神经元不受此限。
* **Leaky ReLU**：$z \ge 0$ 时输出 $z$，$z < 0$ 时输出 $\alpha z$（如 $\alpha = 0.01$），在负半轴保留少量信号与梯度。
* **CReLU (Concatenated ReLU)**：同时输出 $\operatorname{ReLU}(z)$ 与 $\operatorname{ReLU}(-z)$，保留 $z$ 的正负两半。
* **零和卷积核 (Zero-Sum Kernel)**：权重之和为 $0$，即与全 $1$ 向量正交；对整体亮度不敏感，只对变化敏感，如 $[-1, 0, 1]$ 与 Sobel 算子。
* **中心-周边感受野 (Center-Surround Receptive Field)**：中心兴奋、周边抑制的感受野，对均匀的光照几乎没有反应。
* **非负矩阵分解 (Non-negative Matrix Factorization, NMF)**：把非负数据分解为非负成分的非负组合；只能相加、不能抵消，因而倾向于学到局部的“部件”。
* **多任务学习 (Multi-Task Learning)**：用同一组共享参数同时优化多个任务的损失。
* **梯度冲突 (Gradient Conflict)**：两个任务的梯度点积为负，沿一个任务的负梯度走一小步，另一个任务的损失就会上升。
* **PCGrad (Projecting Conflicting Gradients)**：梯度冲突时，从每个任务的梯度中减去它在对方梯度方向上的投影，只保留正交的残差。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{x}\cdot\mathbf{w} = 3 \times (-2) + 2 \times (-1) = -6 - 2 = -8 < 0$，所以两者的夹角大于 $90^\circ$：$\cos\theta = -8/\sqrt{65} \approx -0.99228$，$\theta \approx 172.87^\circ$，点积已达到柯西-施瓦茨下限 $-\sqrt{65} \approx -8.062$ 的 $99.2\%$，两者接近反向。点积为负，是因为输入全为正、权重全为负，每一项都为负。单个负权重只翻转它自己那一项；只有把整个 $\mathbf{w}$ 取反，点积才恰好变号（$\mathbf{x}\cdot(-\mathbf{w}) = 8$，夹角变为补角 $7.13^\circ$）。**
>
> 放到神经元中，负权重的准确含义是“这个输入越大，$z$ 越小”。只有输入非负时（ReLU 之后的激活值、像素强度），它才总是起“抑制”作用；神经元最终输出什么，还取决于偏置与激活函数：$b > 8$ 时 $z$ 为正，ReLU 输出 $0$，tanh 输出接近 $-1$ 的强信号，输出层的 $z = -8$ 则是很有把握的“否”。负权重也不是“忽略”：忽略对应的是零权重，负权重是在把输入当作反向证据，也正是负权重让卷积核能够只对明暗变化作出响应。“抑制性连接”是借自生物学的类比：人工神经元的权重可以有正有负，训练中也会变号，并不遵循生物神经元的戴尔原则。
