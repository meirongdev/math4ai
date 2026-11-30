# 点积为零：正交与勾股定理 (Zero Dot Product: Orthogonality and the Pythagorean Theorem)

[Problem 17](./17-interpret-dot-product-as-similarity.md) 把点积为 $0$ 的情形归为“正交”，它位于相似度刻度的正中间。本篇专门讨论这个特殊的值：点积什么时候恰好等于 $0$，它在几何上意味着什么，以及它带来的一个重要结论，即**勾股定理 (Pythagorean Theorem)**：两个向量正交时，和向量长度的平方等于各自长度的平方之和。

AI 关心正交，是因为正交的方向**互不干扰**。两路信号沿正交方向相加后，下游仍能把它们分别读出来（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)）；长度的平方（能量、方差）可以按方向拆开计算，PCA 的“解释了多少方差”、权重初始化中把方差逐项相加，都建立在这一点上。不过“正交”也经常被说过头。点积为 $0$ 只说明两个向量没有**线性**的重叠，并不等于两个特征在统计上独立。本篇会把这几层意思分开讲清楚。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 勾股定理：直角三角形的三条边

* **定理**：直角三角形的两条直角边为 $p$、$q$，斜边为 $c$，则 $p^2 + q^2 = c^2$。最常见的例子是边长为 $3$、$4$、$5$ 的三角形：$9 + 16 = 25$。
* **逆定理也成立**：如果三角形的三条边满足 $p^2 + q^2 = c^2$，那么 $c$ 所对的角一定是直角。
* **L2 范数本身就是勾股定理**：[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) 的 $\|\mathbf{x}\| = \sqrt{x_1^2 + x_2^2}$ 可以这样理解：从原点沿 $x$ 轴走 $x_1$，再沿 $y$ 轴走 $x_2$，两段互相垂直，所以起点到终点的直线距离是 $\sqrt{x_1^2 + x_2^2}$。三维中先在底面用一次，得到 $\sqrt{x_1^2 + x_2^2}$，再与竖直方向的 $x_3$ 用一次，得到 $\sqrt{x_1^2 + x_2^2 + x_3^2}$。$n$ 维同理。**L2 范数就是沿互相垂直的坐标轴，反复使用勾股定理。**

### 2. 展开 $\|\mathbf{a} + \mathbf{b}\|^2$：交叉项 $2\,\mathbf{a}\cdot\mathbf{b}$

利用“与自身的点积等于平方模长” $\|\mathbf{v}\|^2 = \mathbf{v}\cdot\mathbf{v}$，以及点积的分配律与交换律（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5）：

$$\|\mathbf{a}+\mathbf{b}\|^2 = (\mathbf{a}+\mathbf{b})\cdot(\mathbf{a}+\mathbf{b}) = \mathbf{a}\cdot\mathbf{a} + \mathbf{a}\cdot\mathbf{b} + \mathbf{b}\cdot\mathbf{a} + \mathbf{b}\cdot\mathbf{b} = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2$$

它与代数中的 $(p + q)^2 = p^2 + 2pq + q^2$ 形式完全相同。中间一项 $2\,\mathbf{a}\cdot\mathbf{b}$ 称为**交叉项 (Cross Term)**，$\|\mathbf{a}+\mathbf{b}\|^2$ 与 $\|\mathbf{a}\|^2 + \|\mathbf{b}\|^2$ 之间只差这一项。所以：

$$\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 \quad\iff\quad \mathbf{a}\cdot\mathbf{b} = 0$$

两个方向都成立：从右往左是勾股定理，从左往右是它的逆定理。这个推导没有用到维度，所以**勾股定理在任意维度中都成立**。

**几何含义**：按 [Problem 2](../chapter-01-vector-foundations/02-vector-addition-combining-signals.md) 的首尾相接法则，先画 $\mathbf{a}$，再把 $\mathbf{b}$ 的起点接到 $\mathbf{a}$ 的终点，$\mathbf{a} + \mathbf{b}$ 就是闭合这个三角形的第三条边。$\mathbf{a} \perp \mathbf{b}$ 时，两条边在接点处成直角，$\mathbf{a} + \mathbf{b}$ 是斜边。

**交叉项的符号**：由 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，交叉项的正负由夹角决定，与 [Problem 17](./17-interpret-dot-product-as-similarity.md) 的三种情形一一对应：

| 夹角 $\theta$ | 交叉项 $2\,\mathbf{a}\cdot\mathbf{b}$ | $\lVert\mathbf{a}+\mathbf{b}\rVert^2$ 与 $\lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2$ 相比 |
| --- | --- | --- |
| 锐角 | $> 0$ | 更大：两者有同向的部分，相互加强 |
| $90^\circ$ | $= 0$ | 相等：勾股定理 |
| 钝角 | $< 0$ | 更小：两者有反向的部分，相互抵消 |

[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §4 中 $\|\mathbf{m}\|^2 = 65 - 20 = 45$ 的 $-20$，就是三个向量之间的交叉项。

**另一种看法：矩形的两条对角线等长**。把 $\mathbf{b}$ 换成 $-\mathbf{b}$，得到 $\|\mathbf{a}-\mathbf{b}\|^2 = \|\mathbf{a}\|^2 - 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2$，这就是 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 推导二中用到的余弦定理。两式相减：

$$\|\mathbf{a}+\mathbf{b}\|^2 - \|\mathbf{a}-\mathbf{b}\|^2 = 4\,\mathbf{a}\cdot\mathbf{b} \quad\Longrightarrow\quad \mathbf{a}\cdot\mathbf{b} = \tfrac{1}{4}\left(\|\mathbf{a}+\mathbf{b}\|^2 - \|\mathbf{a}-\mathbf{b}\|^2\right)$$

* $\mathbf{a} + \mathbf{b}$ 与 $\mathbf{a} - \mathbf{b}$ 是以 $\mathbf{a}$、$\mathbf{b}$ 为两边的平行四边形的两条对角线。所以**点积为 $0$ 当且仅当两条对角线等长**，也就是这个平行四边形是矩形。
* 右边的公式称为**极化恒等式 (Polarization Identity)**：只用长度就能算出点积。由此可知，任何保持长度不变的线性变换，也一定保持点积不变，从而保持夹角与正交关系。这正是 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4 中正交矩阵（旋转、反射）同时保持长度与夹角的原因。

### 3. 正交意味着什么：彼此方向上的投影为 $0$

* **没有沿对方方向的分量**：由 [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 的标量投影，$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \mathbf{a}\cdot\mathbf{b}/\|\mathbf{b}\| = 0$，$\operatorname{comp}_{\mathbf{a}}(\mathbf{b}) = 0$。$\mathbf{a}$ 在 $\mathbf{b}$ 的方向上没有分量，反过来也一样。注意，这**不是**说两个向量“没有共同的非零坐标”：Step 5 中的 $[2.4, 3.2]$ 与 $[-2.4, 1.8]$ 在 $x$、$y$ 两个坐标上都不为 $0$，但它们正交。
* **读数互不干扰**：设 $\mathbf{m} = \mathbf{a} + \mathbf{b}$，$\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|$。由分配律，$\mathbf{m}\cdot\hat{\mathbf{a}} = \mathbf{a}\cdot\hat{\mathbf{a}} + \mathbf{b}\cdot\hat{\mathbf{a}} = \|\mathbf{a}\| + 0$：沿 $\mathbf{a}$ 的方向读数时，$\mathbf{b}$ 的贡献恰好为 $0$。[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 用点积读坐标、[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) 从相加后的向量中读出各路信号，依靠的都是这一点。
* **与正交分解互为逆过程**：[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 把 $[4, 3]$ 拆成投影 $[4, 0]$ 与残差 $[0, 3]$，两者正交，所以 $25 = 16 + 9$。本题反过来，把这两个正交的部分拼起来。
* **零向量**：$\mathbf{0}\cdot\mathbf{v} = 0$ 对任何 $\mathbf{v}$ 都成立，所以按定义，零向量与所有向量都正交。但零向量没有方向，谈不上“夹角 $90^\circ$”。说“垂直”时，要求两个向量都不是零向量（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）。

### 4. 推广到多个向量

若 $\mathbf{v}_1, \ldots, \mathbf{v}_k$ **两两正交**，展开 $\|\sum_i\mathbf{v}_i\|^2$ 时所有交叉项 $2\,\mathbf{v}_i\cdot\mathbf{v}_j$（$i < j$）都为 $0$（展开式见 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §4）：

$$\Big\|\sum_{i=1}^{k}\mathbf{v}_i\Big\|^2 = \sum_{i=1}^{k}\|\mathbf{v}_i\|^2$$

* **特例**：$\mathbf{x} = \sum_i x_i\hat{\mathbf{e}}_i$，各标准基向量两两正交，于是 $\|\mathbf{x}\|^2 = \sum_i x_i^2$，这就是 §1 中“L2 范数是反复使用勾股定理”。
* **三个及以上的向量，逆命题不成立**：等式只要求所有交叉项**加起来**为 $0$，并不要求每一项都为 $0$。例如 $[1, 0]$、$[0, 1]$、$[1, -1]$ 的三个两两点积分别为 $0$、$1$、$-1$，和为 $0$，于是 $\|[2, 0]\|^2 = 4 = 1 + 1 + 2$，但后两个向量并不正交。只有两个向量时，交叉项只有一项，逆命题才成立。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$；$\mathbf{a}', \mathbf{b}'$ 为 Step 5 中把 $\mathbf{a}$、$\mathbf{b}$ 一起旋转后的向量
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2 = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **模长与平方模长 (Magnitude & Squared Magnitude)**: $\|\mathbf{a}\| = \sqrt{\mathbf{a}\cdot\mathbf{a}}$，$\|\mathbf{a}\|^2 = \mathbf{a}\cdot\mathbf{a}$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）
- **正交 (Orthogonal)**: $\mathbf{a} \perp \mathbf{b} \iff \mathbf{a}\cdot\mathbf{b} = 0$
- **交叉项 (Cross Term)**: $\|\mathbf{a}+\mathbf{b}\|^2$ 展开式中的 $2\,\mathbf{a}\cdot\mathbf{b}$
- **夹角 (Angle)**: $\theta \in [0^\circ, 180^\circ]$
- **单位向量与标量投影**: $\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)），$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \mathbf{a}\cdot\mathbf{b}/\|\mathbf{b}\|$（[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **标准基向量 (Standard Basis Vectors)**: $\hat{\mathbf{e}}_1 = [1, 0]$，$\hat{\mathbf{e}}_2 = [0, 1]$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **行列式 (Determinant)**: $\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$（[Problem 17](./17-interpret-dot-product-as-similarity.md)）
- **统计量（AI 拓展 §2–§3）**: 特征列 $\mathbf{x}, \mathbf{y} \in \mathbb{R}^N$（$N$ 个样本），均值 $\bar{x}$，全 $1$ 向量 $\mathbf{1} = [1, \ldots, 1]$；协方差 $\operatorname{Cov}$、方差 $\operatorname{Var}$、相关系数 $\operatorname{corr}$（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)、[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）

---

## 实践练习 (Problem 19)

### 点积为零：正交的输入 (Zero Dot Product: Orthogonal Inputs)

**难度等级**: Beginner (初学者)  
**核心概念**: 理解点积何时等于零及其几何意义 (Understanding when the dot product equals zero and its geometric meaning)

#### 问题描述 (Problem Statement)

给定向量 $\mathbf{a} = [4, 0]$ 与 $\mathbf{b} = [0, 3]$。计算它们的点积，并解释两者的几何关系；然后验证勾股定理 $\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2$ 成立。

#### 给定数值 (Given Values)

$$\mathbf{a} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “计算点积” | $\mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2$ | 对应相乘、再求和（Step 1） |
| “解释几何关系” | 两个非零向量的点积为 $0$，说明夹角为 $90^\circ$，彼此方向上的投影为 $0$ | 由余弦、投影和行列式三方面说明（Step 2） |
| “验证勾股定理” | 展开式 $\lVert\mathbf{a}\rVert^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \lVert\mathbf{b}\rVert^2$ 中的交叉项是否为 $0$ | 分别算出三个平方模长再比较（Step 3–4）；不沿坐标轴的例子见 Step 5，不正交时等式不成立见 Step 6 |
| “正交的输入” | 正交描述的是两个向量之间的几何关系 | 它与“两个特征在统计上独立”不是一回事（AI 拓展 §2） |

#### 几何示意图 (Geometry Diagram)

```text
   y
   ^
 3 b - - - - - - - - - - - +  a + b = (4, 3)
   |                   /   |
 2 +               /       |
   |           /           |  b：平移到 a 的终点
 1 +       /   a + b       |
   |   /                   |
 0 O-----------------------a---> x
   0     1     2     3     4
```

* **底边**是 $\mathbf{a} = (4, 0)$，**左边**是 $\mathbf{b} = (0, 3)$，两者在原点 $O$ 处成直角。
* **右边**是把 $\mathbf{b}$ 平移到 $\mathbf{a}$ 的终点后的样子（首尾相接）；**上边**是另一种顺序：先走 $\mathbf{b}$ 再走 $\mathbf{a}$。两种顺序围成一个 $4 \times 3$ 的矩形。
* **对角线**是 $\mathbf{a} + \mathbf{b} = (4, 3)$。三角形 $O$、$\mathbf{a}$、$\mathbf{a} + \mathbf{b}$ 在顶点 $\mathbf{a}$ 处是直角，两条直角边长 $4$ 与 $3$，斜边就是 $\|\mathbf{a}+\mathbf{b}\|$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算点积**

$$\mathbf{a}\cdot\mathbf{b} = 4 \times 0 + 0 \times 3 = 0 + 0 = 0$$

本题的两项**各自**为 $0$：$\mathbf{a}$ 只有 $x$ 分量，$\mathbf{b}$ 只有 $y$ 分量，同一位置上总有一个因子是 $0$（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §2 中“分别落在两条坐标轴上”的情形）。一般的正交向量则是靠正负**抵消**得到 $0$，例如 Step 5 和 Problem 17 的 Pair 2。

**Step 2: 解释几何关系**

* **夹角为 $90^\circ$**：两个向量都不是零向量（$\|\mathbf{a}\| = 4$，$\|\mathbf{b}\| = 3$），所以
  $$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \frac{0}{4 \times 3} = 0 \quad\Longrightarrow\quad \theta = 90^\circ$$
  $\mathbf{a}$ 与 $\mathbf{b}$ 互相垂直，即**正交 (Orthogonal)**。具体地说，$\mathbf{a} = 4\hat{\mathbf{e}}_1$ 沿 $x$ 轴，$\mathbf{b} = 3\hat{\mathbf{e}}_2$ 沿 $y$ 轴（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）。
* **彼此方向上的投影为 $0$**：
  $$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{b}\|} = \frac{0}{3} = 0, \qquad \operatorname{comp}_{\mathbf{a}}(\mathbf{b}) = \frac{0}{4} = 0$$
  $\mathbf{a}$ 在 $\mathbf{b}$ 的方向上没有任何分量，反过来也一样。
* **用行列式复核**（[Problem 17](./17-interpret-dot-product-as-similarity.md) 概念入门 §3）：
  $$\det(\mathbf{a}, \mathbf{b}) = 4 \times 3 - 0 \times 0 = 12 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta \quad\Longrightarrow\quad \sin\theta = \frac{12}{12} = 1$$
  有符号夹角为 $+90^\circ$：$\mathbf{b}$ 在 $\mathbf{a}$ 的逆时针方向。$|\det| = 12$ 正是示意图中 $4 \times 3$ 矩形的面积。检查公式 $(\mathbf{a}\cdot\mathbf{b})^2 + \det^2 = 0 + 144 = 16 \times 9 = \|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$ $\checkmark$。点积为 $0$ 时，右边的 $\|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$ 全部由行列式贡献：$\mathbf{b}$ 完全落在 $\mathbf{a}$ 的垂直方向上。

**Step 3: 计算三个平方模长**

$$\|\mathbf{a}\|^2 = 4^2 + 0^2 = 16, \qquad \|\mathbf{b}\|^2 = 0^2 + 3^2 = 9$$

$$\mathbf{a} + \mathbf{b} = \begin{bmatrix} 4 + 0 \\ 0 + 3 \end{bmatrix} = \begin{bmatrix} 4 \\ 3 \end{bmatrix}, \qquad \|\mathbf{a}+\mathbf{b}\|^2 = 4^2 + 3^2 = 25, \qquad \|\mathbf{a}+\mathbf{b}\| = 5$$

**Step 4: 验证勾股定理**

$$\|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 = 16 + 9 = 25 = \|\mathbf{a}+\mathbf{b}\|^2 \;\checkmark$$

用概念入门 §2 的展开式看，$\|\mathbf{a}+\mathbf{b}\|^2 = 16 + 2 \times 0 + 9 = 25$：等式成立，是因为交叉项为 $0$。三角形 $O$、$\mathbf{a}$、$\mathbf{a}+\mathbf{b}$ 就是边长为 $3$、$4$、$5$ 的直角三角形。

* **相加的是平方，不是长度**：$\|\mathbf{a}+\mathbf{b}\| = 5$，而 $\|\mathbf{a}\| + \|\mathbf{b}\| = 7$。只有两个向量同向时，长度才能直接相加（三角不等式，[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)；等号条件的证明见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §3）。
* **两条对角线等长**：$\mathbf{a} - \mathbf{b} = [4, -3]$，$\|\mathbf{a}-\mathbf{b}\|^2 = 16 + 9 = 25 = \|\mathbf{a}+\mathbf{b}\|^2$，符合概念入门 §2 中“点积为 $0$ 当且仅当平行四边形是矩形”。
* **为什么还要看 Step 5**：本题的两个向量恰好沿坐标轴，$\|[4, 3]\|^2 = 4^2 + 3^2$ 本身就是 L2 范数的定义（概念入门 §1），验证几乎是自动成立的。Step 5 把整个图形旋转，验证就不再显然。

**Step 5（补充）: 不沿坐标轴的正交向量**

把整个图形逆时针旋转约 $53.13^\circ$：用一对两两正交的单位方向 $\hat{\mathbf{q}}_1 = [0.6, 0.8]$、$\hat{\mathbf{q}}_2 = [-0.8, 0.6]$ 代替 $\hat{\mathbf{e}}_1$、$\hat{\mathbf{e}}_2$（与 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §5 例 2 的两个方向相同，只是去掉了恒为 $0$ 的第三个分量）：

$$\mathbf{a}' = 4\hat{\mathbf{q}}_1 = [2.4,\ 3.2], \qquad \mathbf{b}' = 3\hat{\mathbf{q}}_2 = [-2.4,\ 1.8]$$

* **点积**：$\mathbf{a}'\cdot\mathbf{b}' = 2.4 \times (-2.4) + 3.2 \times 1.8 = -5.76 + 5.76 = 0$。这一次两项都不为 $0$，是正负抵消得到的 $0$。
* **平方模长**：$\|\mathbf{a}'\|^2 = 5.76 + 10.24 = 16$，$\|\mathbf{b}'\|^2 = 5.76 + 3.24 = 9$。
* **和向量**：$\mathbf{a}' + \mathbf{b}' = [2.4 - 2.4,\ 3.2 + 1.8] = [0,\ 5]$，$\|\mathbf{a}'+\mathbf{b}'\|^2 = 0^2 + 5^2 = 25 = 16 + 9$ $\checkmark$。

$\mathbf{a}'$、$\mathbf{b}'$ 的分量 $2.4$、$3.2$、$-2.4$、$1.8$ 中已经看不出 $4$ 和 $3$，但平方模长仍然满足勾股定理。旋转保持长度和点积不变（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4），所以这仍是同一个 $3$–$4$–$5$ 直角三角形，只是斜边转到了竖直方向。这个例子也说明，正交的两个向量完全可以在同一个坐标上都有非零分量。

**Step 6（补充）: 不正交时会怎样？**

保持 $\|\mathbf{a}\| = 4$、$\|\mathbf{b}\| = 3$ 不变，只改变 $\mathbf{b}$ 与 $\mathbf{a}$ 的夹角 $\theta$，即 $\mathbf{b} = 3\,[\cos\theta,\ \sin\theta]$。由展开式：

$$\|\mathbf{a}+\mathbf{b}\|^2 = 16 + 9 + 2 \times 4 \times 3\cos\theta = 25 + 24\cos\theta$$

| $\theta$ | $\mathbf{b}$ | $\mathbf{a} + \mathbf{b}$ | $\lVert\mathbf{a}+\mathbf{b}\rVert^2$ | $\lVert\mathbf{a}+\mathbf{b}\rVert$ | 与 $16 + 9 = 25$ 相比 |
| --- | --- | --- | --- | --- | --- |
| $0^\circ$ | $[3,\ 0]$ | $[7,\ 0]$ | $49$ | $7$ | 同向：长度直接相加 |
| $60^\circ$ | $[1.5,\ 2.598]$ | $[5.5,\ 2.598]$ | $37$ | $6.083$ | 多出交叉项 $+12$ |
| $90^\circ$ | $[0,\ 3]$ | $[4,\ 3]$ | $25$ | $5$ | 相等（本题） |
| $120^\circ$ | $[-1.5,\ 2.598]$ | $[2.5,\ 2.598]$ | $13$ | $3.606$ | 少了交叉项 $-12$ |
| $180^\circ$ | $[-3,\ 0]$ | $[1,\ 0]$ | $1$ | $1$ | 反向：长度相减 |

其中 $2.598 \approx 3 \times \tfrac{\sqrt{3}}{2}$，以 $60^\circ$ 一行验证：$5.5^2 + 2.598^2 = 30.25 + 6.75 = 37$ $\checkmark$。只有 $\theta = 90^\circ$ 时结果等于 $25$，所以对两个向量来说，**勾股定理成立当且仅当它们正交**。锐角时比 $25$ 大，钝角时比 $25$ 小，与概念入门 §2 的符号表一致。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 平方长度可以按正交方向拆分：“解释了多少”

本题的 $\|\mathbf{a}+\mathbf{b}\|^2 = 25 = 16 + 9$ 可以读成：和向量的平方长度中，$16/25 = 64\%$ 来自 $x$ 方向，$9/25 = 36\%$ 来自 $y$ 方向。这种拆分**只对正交的方向有意义**。Step 6 中 $\theta = 60^\circ$ 时 $37 = 16 + 9 + 12$，多出来的 $12$ 是交叉项，不属于任何一方，无法分给某一个方向。

* **帕塞瓦尔恒等式 (Parseval's Identity)**：若 $\hat{\mathbf{q}}_1, \ldots, \hat{\mathbf{q}}_n$ 是一组标准正交基，则 $\|\mathbf{v}\|^2 = \sum_i (\mathbf{v}\cdot\hat{\mathbf{q}}_i)^2$：在任何一组标准正交基下，平方长度都等于各坐标的平方和。用 Step 5 验证：$[0, 5]\cdot\hat{\mathbf{q}}_1 = 4$，$[0, 5]\cdot\hat{\mathbf{q}}_2 = 3$，$4^2 + 3^2 = 25 = \|[0, 5]\|^2$ $\checkmark$。
* **PCA 的解释方差比例 (Explained Variance Ratio)**：PCA 的主成分是一组标准正交的方向（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4）。正因为它们两两正交，数据的总方差恰好等于沿各主成分的方差之和，“前 $k$ 个主成分解释了 $95\%$ 的方差”这种说法才成立。scikit-learn 中 `PCA` 的 `explained_variance_ratio_` 给出的就是这些占比。
* **去掉一个方向，就去掉它的那一份**：[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 的概念擦除减去某个方向上的投影，留下正交的残差。由勾股定理，$\|\mathbf{v}\|^2 = \|\operatorname{proj}\|^2 + \|\mathbf{r}\|^2$，减掉的平方长度恰好是投影的那一份，残差部分完全不受影响。

### 2. 正交、不相关、独立：三件不同的事

“点积为 $0$，所以两个输入提供完全独立的信息”是一个常见的说法，但并不正确。先要分清是**哪两个向量**在正交：

* **两个样本向量**（数据表中的两行）：例如把本题的 $\mathbf{a}$、$\mathbf{b}$ 看作两个输入样本，正交只说明它们在特征空间中的方向互相垂直，与统计关系无关。
* **两个特征列**（数据表中的两列）：把 $N$ 个样本在第 $j$ 个特征上的取值排成 $\mathbf{x} \in \mathbb{R}^N$。“两个特征是否相关、是否独立”说的是列。

**协方差就是中心化之后的点积**。按 [Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md) 的记号，样本协方差与相关系数为：

$$\operatorname{Cov}(\mathbf{x}, \mathbf{y}) = \frac{1}{N}\,(\mathbf{x} - \bar{x}\mathbf{1})\cdot(\mathbf{y} - \bar{y}\mathbf{1}), \qquad \operatorname{corr}(\mathbf{x}, \mathbf{y}) = \frac{\operatorname{Cov}(\mathbf{x}, \mathbf{y})}{\sigma_x\,\sigma_y}$$

* **相关系数就是中心化之后的余弦相似度**：$\sigma_x = \|\mathbf{x} - \bar{x}\mathbf{1}\|/\sqrt{N}$，代入后 $1/N$ 约掉，$\operatorname{corr}$ 恰好是两个中心化向量夹角的余弦。所以**不相关 (Uncorrelated) 等价于中心化之后正交**。
* **不中心化的“正交”是另一回事**：$\mathbf{x}\cdot\mathbf{y} = N\operatorname{Cov}(\mathbf{x}, \mathbf{y}) + N\bar{x}\bar{y}$。只有当其中一列的均值为 $0$ 时（例如做过 Z-score 标准化），原始点积为 $0$ 才等价于不相关。

**反例一：正交，但完全冗余**。四个样本的类别依次为 A、B、A、B，做 One-Hot 编码（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §2）后得到两列：

$$\mathbf{x}_A = [1, 0, 1, 0], \qquad \mathbf{x}_B = [0, 1, 0, 1], \qquad \mathbf{x}_A\cdot\mathbf{x}_B = 0$$

两列正交，但 $\mathbf{x}_B = \mathbf{1} - \mathbf{x}_A$，知道一列就完全知道另一列。中心化后为 $[0.5, -0.5, 0.5, -0.5]$ 与 $[-0.5, 0.5, -0.5, 0.5]$，方向正好相反，$\operatorname{corr} = -1$。所以带截距的线性回归通常会去掉一个 One-Hot 列：各列之和恰好是截距对应的全 $1$ 列，模型无法区分两者的作用。

**反例二：不相关，但完全依赖**。取 $\mathbf{x} = [-1, 0, 1]$，$\mathbf{y} = \mathbf{x}^2 = [1, 0, 1]$（逐元素平方）。$\bar{x} = 0$，$\bar{y} = 2/3$，中心化后的点积为

$$[-1, 0, 1]\cdot\left[\tfrac{1}{3}, -\tfrac{2}{3}, \tfrac{1}{3}\right] = -\tfrac{1}{3} + 0 + \tfrac{1}{3} = 0$$

两者不相关，但 $\mathbf{y}$ 完全由 $\mathbf{x}$ 决定。相关系数只能捕捉**线性**关系，捕捉不到 $y = x^2$ 这种非线性的依赖。

| 关系 | 定义 | 能推出什么 |
| --- | --- | --- |
| 正交 | $\mathbf{x}\cdot\mathbf{y} = 0$ | 一个在另一个方向上的投影为 $0$。不能推出不相关，除非其中一列均值为 $0$ |
| 不相关 | $(\mathbf{x} - \bar{x}\mathbf{1})\cdot(\mathbf{y} - \bar{y}\mathbf{1}) = 0$ | 没有**线性**关系，但仍可能有非线性的依赖 |
| 统计独立 (Statistical Independence) | 知道一个变量的取值，不会改变另一个变量取各个值的概率 | 能推出不相关（方差有限时），反过来不成立 |

正确的说法是：**正交的两个方向没有线性的重叠**，沿一个方向做线性读数，不受另一个方向的影响（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §5）。这比“独立”弱得多。在嵌入空间中，余弦接近 $0$ 也只是没有线性对齐，不说明语义上无关（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §3）。

### 3. 方差的勾股定理

把 §2 的对应关系推到底，方差的加法公式与 $\|\mathbf{a}+\mathbf{b}\|^2$ 的展开式结构完全相同：

$$\operatorname{Var}(X + Y) = \operatorname{Var}(X) + \operatorname{Var}(Y) + 2\operatorname{Cov}(X, Y) \quad\longleftrightarrow\quad \|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b}$$

| 统计量 | 向量中的对应物 |
| --- | --- |
| 协方差 $\operatorname{Cov}(X, Y)$ | 点积 $\mathbf{a}\cdot\mathbf{b}$ |
| 方差 $\operatorname{Var}(X)$ | 平方长度 $\lVert\mathbf{a}\rVert^2$ |
| 标准差 $\sigma_X$ | 长度 $\lVert\mathbf{a}\rVert$ |
| 相关系数 $\operatorname{corr}(X, Y)$ | 夹角余弦 $\cos\theta$ |
| 不相关 | 正交 |

* **不相关时，方差相加，标准差不相加**：两个不相关的噪声，标准差分别为 $4$ 与 $3$，相加后标准差是 $\sqrt{16 + 9} = 5$，不是 $7$。用 $10^6$ 个独立正态样本模拟，得到 $4.9998$。
* **相关时多出交叉项**：若相关系数为 $0.5$，方差为 $16 + 9 + 2 \times 0.5 \times 4 \times 3 = 37$，标准差约 $6.083$，与 Step 6 中 $\theta = 60^\circ$ 的一行完全相同（$\cos 60^\circ = 0.5$），模拟值为 $6.084$。
* **初始化分析靠的就是它**：[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) 的 $\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \sum_i w_i^2\operatorname{Var}(x_i) = \|\mathbf{w}\|^2$，是把 $n$ 个互不相关的项 $w_ix_i$ 的方差逐项相加，相当于 $n$ 维的勾股定理。注意力中 $\operatorname{Var}(\mathbf{q}\cdot\mathbf{k}) = d_k$、标准差为 $\sqrt{d_k}$，所以要除以 $\sqrt{d_k}$，也是同一个道理。
* **残差流的长度按 $\sqrt{L}$ 增长**：若 $L$ 个模块的输出两两近似不相关、方差相近，累加后的方差约为单个的 $L$ 倍，长度约为 $\sqrt{L}$ 倍，而不是 $L$ 倍（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §4）。
* **模型集成 (Ensemble)**：对 $n$ 个误差互不相关、方差都为 $\sigma^2$ 的模型取平均，平均后误差的方差是 $\sigma^2/n$。误差之间的相关性越高，交叉项越大，平均带来的改善就越小。

### 4. 正交（去相关）的特征在什么意义上“更好”

**确切的好处：权重互不耦合**。用两个特征列拟合目标 $\mathbf{y} \approx w_1\mathbf{x}_1 + w_2\mathbf{x}_2$。先假设可以精确表示，两边同时与 $\mathbf{x}_1$ 做点积：

$$\mathbf{y}\cdot\mathbf{x}_1 = w_1\|\mathbf{x}_1\|^2 + w_2\,(\mathbf{x}_2\cdot\mathbf{x}_1)$$

* **特征列正交时**，交叉项消失，$w_1 = \mathbf{y}\cdot\mathbf{x}_1/\|\mathbf{x}_1\|^2$，就是 [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md) 的投影系数，与 $\mathbf{x}_2$ 无关。把本题的 $\mathbf{a}$、$\mathbf{b}$ 当作两个样本上的两列特征：$\mathbf{x}_1 = [4, 0]$，$\mathbf{x}_2 = [0, 3]$，$\mathbf{y} = [8, 6]$，得到 $w_1 = 32/16 = 2$，$w_2 = 18/9 = 2$。增加或删除一个特征，另一个特征的权重不变。
* **特征列不正交时**，例如把 $\mathbf{x}_2$ 换成 $[1, 3]$（$\mathbf{x}_1\cdot\mathbf{x}_2 = 4$）。逐个投影会得到 $w_1 = 32/16 = 2$、$w_2 = 26/10 = 2.6$，但同时拟合必须解方程组 $16w_1 + 4w_2 = 32$、$4w_1 + 10w_2 = 26$，得到 $w_1 = 1.5$、$w_2 = 2$（验证：$1.5 \times [4, 0] + 2 \times [1, 3] = [8, 6]$ $\checkmark$）。每个权重都取决于还有哪些别的特征。两列特征越接近共线，方程组越接近无解或有无穷多解，权重越不稳定，这称为**多重共线性 (Multicollinearity)**。
* $\mathbf{y}$ 不能被精确表示时，按最小二乘拟合，结论相同（推导留到后续章节）。“每个正交特征提供不重复的信号”的确切含义就在这里：它是**线性**意义下、针对这组特征而言的。

**优化更顺畅**。LeCun 等人在 *Efficient BackProp* (1998) 中建议，输入应当零均值、尺度相近，并在可能时去相关。特征高度相关时，线性模型的损失曲面是一条倾斜而狭长的山谷，梯度下降会来回震荡、收敛变慢。

**但神经网络并不要求特征正交**：

* 真实数据中的特征通常是相关的。图像中相邻像素高度相关，而 CNN 利用的正是这种局部相关性（[CNN 入门](../ai-primers/convolutional-neural-networks.md)）。相关性本身往往就是要学习的结构。
* 常用的 Z-score 标准化（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）只对每一列分别平移、缩放，不做去相关。把特征变成两两不相关、方差为 $1$ 的操作称为**白化 (Whitening)**，例如 PCA 白化。Batch Normalization 的论文 (Ioffe & Szegedy, 2015) 明确指出，对每层输入做完整的白化代价太高，所以只对每个特征单独做标准化。

**网络中刻意使用正交的地方**：正交初始化让信号长度在深度方向上保持稳定（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4）。**正交正则化 (Orthogonal Regularization)** 把各个权重向量两两之间的点积排成格拉姆矩阵（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)），惩罚它偏离单位矩阵的程度；BigGAN (Brock et al., 2019) 使用的是只惩罚非对角元素、即只惩罚“两两不正交”的变体。这些做法约束的是**权重**的几何关系，不是输入数据的统计关系。

### 5. 高维中，“近似正交”是默认状态

[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5 证明过：在 $d$ 维空间中随机取两个单位向量，余弦相似度的均值为 $0$、标准差约为 $1/\sqrt{d}$。$d = 768$ 时约为 $0.036$，模拟 $1000$ 对得到 $0.0364$。

* **勾股定理对随机向量近似成立**：交叉项 $2\,\mathbf{a}\cdot\mathbf{b} = 2\|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，而 $\cos\theta$ 只有约 $\pm 0.036$。两个长度相同的随机向量相加时，$\|\mathbf{a}+\mathbf{b}\|^2$ 与 $\|\mathbf{a}\|^2 + \|\mathbf{b}\|^2$ 通常只差百分之几。这就是 §3 中残差流长度按 $\sqrt{L}$ 增长的几何解释。
* **所以近似正交不是“特别无关”的证据**：高维中两个毫无关系的方向本来就近似正交（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §3）。另一方面，正因为近似正交的方向远多于维度数，residual stream 才能同时容纳很多互不干扰的信号（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §5）。

### 6. 代码实现与数值细节

```python
import numpy as np

a = np.array([4.0, 0.0])
b = np.array([0.0, 3.0])
print(a @ b)                              # 0.0
print((a + b) @ (a + b), a @ a + b @ b)   # 25.0 25.0

a2 = 4 * np.array([0.6, 0.8])             # [2.4, 3.2]
b2 = 3 * np.array([-0.8, 0.6])            # [-2.4, 1.8]
print(a2 @ b2)                            # -8.881784197001252e-16，不是精确的 0

def cosine(u, v):
    return u @ v / (np.linalg.norm(u) * np.linalg.norm(v))

def is_orthogonal(u, v, tol=1e-9):
    return abs(cosine(u, v)) < tol        # 比较余弦，而不是原始点积

Q = np.column_stack([[0.6, 0.8], [-0.8, 0.6]])
print(np.allclose(Q.T @ Q, np.eye(2)))    # True：两列标准正交
```

* **不要用 `== 0` 判断正交**：$\mathbf{a}'$ 与 $\mathbf{b}'$ 数学上正交，但 $0.6$、$0.8$ 等小数无法用二进制浮点数精确表示，算出的点积约为 $-8.9 \times 10^{-16}$。
* **容差要与长度无关**：`np.isclose(dot, 0.0)` 使用固定的绝对容差 $10^{-8}$，结果会受向量长度影响。把 $\mathbf{a}'$、$\mathbf{b}'$ 都放大 $10^5$ 倍，舍入误差让点积变成约 $-1.5 \times 10^{-5}$，`isclose` 判为不正交，但余弦只有约 $10^{-16}$。反过来，$[10^{-5}, 0]$ 与 $[10^{-5}, 10^{-5}]$ 的点积只有 $10^{-10}$，`isclose` 判为正交，实际夹角却是 $45^\circ$。比较余弦（或先归一化）才能得到与长度无关的判断。
* **一组向量是否标准正交**：把它们按列排成矩阵 $\mathbf{Q}$，检查格拉姆矩阵 $\mathbf{Q}^T\mathbf{Q}$ 是否接近单位矩阵（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) Step 4）。对角元素检查长度，非对角元素检查两两正交。

### 7. 常见误区 (Common Pitfalls)

* **把长度直接相加**：$\|\mathbf{a}+\mathbf{b}\| = 5$，不是 $4 + 3 = 7$。正交时相加的是**平方**长度。
* **以为 $\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2$ 总是成立**：一般情况下还有交叉项 $2\,\mathbf{a}\cdot\mathbf{b}$（Step 6）。
* **以为正交必须沿坐标轴，或者必须“没有共同的非零坐标”**：$[2.4, 3.2]$ 与 $[-2.4, 1.8]$ 的分量都不为 $0$，但它们正交（Step 5）。
* **忽略零向量**：零向量与任何向量的点积都是 $0$，但它没有方向，不能说它与别的向量成 $90^\circ$。
* **三个及以上的向量，由平方和相等推出两两正交**：只能推出交叉项之和为 $0$（概念入门 §4）。
* **把正交当成不相关，把不相关当成独立**：One-Hot 的两列正交但相关系数为 $-1$，$y = x^2$ 与 $x$ 不相关但完全依赖（§2）。
* **对不正交的分解计算“占比”**：只有正交分解的平方长度才能按方向分配，否则交叉项无法归属（§1）。
* **用 `== 0` 或固定的绝对容差判断浮点向量是否正交**：应比较余弦（§6）。

### 8. 术语加油站 (Terminology Glossary)

* **正交 (Orthogonal)**：$\mathbf{a}\cdot\mathbf{b} = 0$，记作 $\mathbf{a} \perp \mathbf{b}$；对非零向量即夹角为 $90^\circ$，彼此方向上的投影为 $0$。
* **勾股定理 (Pythagorean Theorem)**：$\mathbf{a} \perp \mathbf{b}$ 时 $\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2$；对两个向量，等式成立当且仅当二者正交。
* **交叉项 (Cross Term)**：$\|\mathbf{a}+\mathbf{b}\|^2$ 展开式中的 $2\,\mathbf{a}\cdot\mathbf{b}$，锐角为正、钝角为负、正交为 $0$。
* **极化恒等式 (Polarization Identity)**：$\mathbf{a}\cdot\mathbf{b} = \tfrac{1}{4}(\|\mathbf{a}+\mathbf{b}\|^2 - \|\mathbf{a}-\mathbf{b}\|^2)$，只用长度就能算出点积。
* **帕塞瓦尔恒等式 (Parseval's Identity)**：在标准正交基 $\{\hat{\mathbf{q}}_i\}$ 下，$\|\mathbf{v}\|^2 = \sum_i (\mathbf{v}\cdot\hat{\mathbf{q}}_i)^2$。
* **解释方差比例 (Explained Variance Ratio)**：沿某个主成分的方差占总方差的比例；因为主成分两两正交，各比例之和为 $1$。
* **协方差 (Covariance)**：$\operatorname{Cov}(\mathbf{x}, \mathbf{y}) = \frac{1}{N}(\mathbf{x} - \bar{x}\mathbf{1})\cdot(\mathbf{y} - \bar{y}\mathbf{1})$，中心化之后的点积除以 $N$。
* **相关系数 (Correlation Coefficient)**：$\operatorname{corr} = \operatorname{Cov}/(\sigma_x\sigma_y) \in [-1, 1]$，即中心化之后的余弦相似度，只度量线性关系。
* **不相关 (Uncorrelated)**：相关系数为 $0$，等价于中心化之后正交。
* **统计独立 (Statistical Independence)**：知道一个变量的取值，不改变另一个变量的概率分布；能推出不相关，反之不成立。
* **多重共线性 (Multicollinearity)**：特征之间（近似）线性相关，使线性模型的权重相互耦合、不稳定。
* **白化 (Whitening)**：把特征变换为两两不相关、方差均为 $1$，例如 PCA 白化。
* **正交正则化 (Orthogonal Regularization)**：惩罚权重向量之间的点积，使它们接近两两正交。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{a}\cdot\mathbf{b} = 4 \times 0 + 0 \times 3 = 0$，两个非零向量的夹角为 $90^\circ$，彼此方向上的投影都是 $0$。由 $\|\mathbf{a}+\mathbf{b}\|^2 = \|\mathbf{a}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \|\mathbf{b}\|^2$，交叉项消失，得到勾股定理 $16 + 9 = 25$。反过来，对两个向量来说，这个等式也只在正交时成立。**
>
> 正交的方向互不干扰：沿一个方向读数时，另一个方向的贡献恰好为 $0$；平方长度和方差可以按正交方向拆开相加，长度和标准差则不能（是 $5$ 而不是 $7$）。PCA 能说“解释了多少方差”、残差流能分别读出各路信号、初始化分析能把方差逐项相加，都是因为这一点。但点积为 $0$ 只表示没有**线性**的重叠：特征列中心化之后正交才是不相关，不相关也不等于独立。神经网络并不要求输入特征正交，去相关的确切好处是让各个权重互不耦合、让优化更顺畅。
