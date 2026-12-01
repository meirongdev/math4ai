# 把点积理解为相似度：符号、夹角与排序 (Interpret Dot Product as Similarity: Sign, Angle and Ranking)

[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 证明了点积的几何形式 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，并指出点积的正负号完全由夹角决定。本篇反过来用它：**看两个向量的方向，判断它们有多相似，并按相似度排序**。

向量检索、推荐打分和 Transformer 的注意力都用点积度量相似度。本题只有三对二维向量，但藏着一个容易犯的错误：**“看起来方向差别很大”的两个向量，可能恰好正交**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 从点积到余弦相似度：把长度剥离

点积同时受方向和长度影响（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §4）。要单独衡量“方向有多一致”，就把长度除掉，得到**余弦相似度 (Cosine Similarity)**（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）：

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} \in [-1, 1]$$

由于 $\|\mathbf{a}\|$、$\|\mathbf{b}\|$ 都是正数，点积与余弦**符号相同**，夹角可以分成五种情形：

| 夹角 $\theta$ | $\cos\theta$ | 点积 | 几何关系 | 常见说法 |
| --- | --- | --- | --- | --- |
| $0^\circ$ | $1$ | $= \lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert$（最大） | 同向 | 完全相似 |
| $0^\circ$–$90^\circ$（锐角） | $(0, 1)$ | $> 0$ | 大致同向 | 相似 |
| $90^\circ$ | $0$ | $= 0$ | 正交 | 没有线性对齐 |
| $90^\circ$–$180^\circ$（钝角） | $(-1, 0)$ | $< 0$ | 大致反向 | 不相似、对立 |
| $180^\circ$ | $-1$ | $= -\lVert\mathbf{a}\rVert\,\lVert\mathbf{b}\rVert$（最小） | 反向 | 完全对立 |

* **符号与长度无关，大小与长度有关**。把 $\mathbf{a}$ 拉长 $10$ 倍，点积也变成 $10$ 倍，但正负号和夹角都不变。所以**判断属于哪一种情形**时，点积和余弦一样好用；**比较相似的程度**时，必须用余弦（或者先把向量归一化）。
* **相似度是一条从 $-1$ 到 $1$ 的连续刻度，“正交”在中间**。钝角的向量对（$\cos\theta < 0$）比正交的向量对（$\cos\theta = 0$）**更不相似**，排序时应该排在正交之后。

### 2. 不计算也能判断符号：二维中的象限法则

二维点积 $a_1b_1 + a_2b_2$ 只有两项，看每一项的符号，常常不用算就能知道结果的正负：

| 两个向量的位置 | 两项 $a_1b_1$、$a_2b_2$ 的符号 | 点积的符号 | 本文例子 |
| --- | --- | --- | --- |
| 在同一象限（两个分量的符号分别相同） | 都为正 | $> 0$，一定是锐角 | Pair 1 |
| 在相对的象限（如第一与第三象限，两个分量的符号都相反） | 都为负 | $< 0$，一定是钝角 | Pair 2′（Step 5） |
| 在相邻的象限（如第一与第二象限，只有一个分量的符号相反） | 一正一负 | **无法目测，必须计算** | Pair 2 |
| 分别落在两条坐标轴上 | 都为 $0$ | $= 0$，正交 | Pair 3 |

还有两个二维中的实用规律：

* **旋转 $90^\circ$ 一定正交**：把 $(a, b)$ 逆时针旋转 $90^\circ$ 得到 $(-b, a)$，顺时针旋转得到 $(b, -a)$。无论 $a$、$b$ 是多少，都有
  $$(a, b)\cdot(-b, a) = -ab + ba = 0$$
  所以**看到“两个分量对调、再给其中一个变号”，就可以立刻断定两者正交**。
* **交换两个分量相当于关于直线 $y = x$ 做镜像**：$(a, b)$ 与 $(b, a)$ 的点积为 $2ab$，余弦为 $2ab/(a^2 + b^2)$。$a$、$b$ 同号且都不为 $0$ 时夹角为锐角，$a$、$b$ 越接近，夹角越小。

象限法则的前两行可以推广到高维：**如果每个位置上的乘积 $a_ib_i$ 都不小于 $0$（例如两个向量的分量都非负），点积一定不小于 $0$**，两者都非零时夹角不超过 $90^\circ$；每一项都不大于 $0$ 时，点积一定不大于 $0$（AI 拓展 §4 用到前一条）。旋转规律没有这么简单的高维版本：高维中与一个向量正交的方向有无穷多个。

### 3. 夹角的另一半信息：行列式与有符号夹角

点积只给出 $\cos\theta$，只能区分“夹角有多大”，不能区分 $\mathbf{b}$ 在 $\mathbf{a}$ 的逆时针方向还是顺时针方向：Pair 2 与 Pair 3 的点积都是 $0$。二维中，[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 的**行列式 (Determinant)** 补上了这一半信息：

$$\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$$

它就是以 $\mathbf{a}$、$\mathbf{b}$ 为两列的 $2 \times 2$ 矩阵的行列式 $ad - bc$：点积是同一位置的分量相乘再相加，行列式是交叉位置的分量相乘再相减。式中的 $\theta$ 是从 $\mathbf{a}$ 转到 $\mathbf{b}$ 的**有符号夹角 (Signed Angle)**，逆时针为正、顺时针为负。以 Pair 1 为例：$\det\big((3, 2), (2, 3)\big) = 3 \times 3 - 2 \times 2 = 5$。

* **绝对值是面积**：$|\det(\mathbf{a}, \mathbf{b})|$ 等于以 $\mathbf{a}$、$\mathbf{b}$ 为两边的平行四边形的面积（底 $\|\mathbf{a}\|$ 乘以高 $\|\mathbf{b}\|\,|\sin\theta|$）。下图取 $\mathbf{a} = (3, 0)$、$\mathbf{b} = (1, 3)$（横向每单位 $4$ 列、纵向每单位 $1$ 行）：底 $3$、高 $3$，面积 $9$，公式给出 $3 \times 3 - 0 \times 1 = 9$ $\checkmark$。两个向量共线时平行四边形被压扁，所以 **$\det = 0$ 当且仅当两个向量共线**（包括有零向量的情形）：点积检测垂直，行列式检测平行。

```text
  y
3 +   b-----------+  a + b
  |  /           /
  | /           /
  |/           /
  O-----------a-----> x
```

* **符号表示方向**：$\det > 0$ 时 $\mathbf{b}$ 在 $\mathbf{a}$ 的逆时针方向（转过的角小于 $180^\circ$），$\det < 0$ 时在顺时针方向。交换顺序会变号：$\det(\mathbf{b}, \mathbf{a}) = -\det(\mathbf{a}, \mathbf{b})$，这一点与满足交换律的点积不同。
* **为什么是 $\sin\theta$**：由 §2 的旋转规律，$\mathbf{a}$ 逆时针旋转 $90^\circ$ 得到 $\mathbf{a}_\perp = (-a_2,\ a_1)$，于是 $\mathbf{a}_\perp\cdot\mathbf{b} = a_1b_2 - a_2b_1 = \det(\mathbf{a}, \mathbf{b})$。$\mathbf{a}_\perp$ 与 $\mathbf{a}$ 等长、方向超前 $90^\circ$，所以 $\mathbf{a}_\perp\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos(\theta - 90^\circ) = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$：点积衡量 $\mathbf{b}$ 沿 $\mathbf{a}$ 方向的分量，行列式衡量 $\mathbf{b}$ 沿 $\mathbf{a}$ 的垂直方向的分量。

**与点积合起来，完全确定夹角**。把 $(\mathbf{a}\cdot\mathbf{b},\ \det)$ 看成平面上的一个点，它就是 $(\cos\theta, \sin\theta)$ 乘以正数 $\|\mathbf{a}\|\,\|\mathbf{b}\|$，所以

$$\theta = \operatorname{atan2}\big(\det(\mathbf{a}, \mathbf{b}),\ \mathbf{a}\cdot\mathbf{b}\big)$$

$\operatorname{atan2}(y, x)$ 根据 $x$、$y$ 的符号判断象限（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）。只要两个向量都不是零向量，这个公式在任何象限都给出正确的有符号夹角，取值在 $(-180^\circ, 180^\circ]$ 中；有零向量时夹角没有定义，`atan2(0, 0)` 返回的 $0$ 只是约定。它在数值上也比 $\arccos$ 可靠（AI 拓展 §5）。两式平方相加，还得到一个检查公式：

$$(\mathbf{a}\cdot\mathbf{b})^2 + \det(\mathbf{a}, \mathbf{b})^2 = \|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$$

Pair 1：$12^2 + 5^2 = 169 = 13 \times 13$ $\checkmark$。$a_1b_2 - a_2b_1$ 这种写法只适用于二维；三维中与它对应的是**叉积 (Cross Product)** $\mathbf{a}\times\mathbf{b}$，它是同时垂直于 $\mathbf{a}$、$\mathbf{b}$ 的向量，长度同样是 $\|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$（$\theta \in [0^\circ, 180^\circ]$）。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$，每一对中的第一个记为 $\mathbf{a}$，第二个记为 $\mathbf{b}$
- **夹角 (Angle)**: $\theta \in [0^\circ, 180^\circ]$；**有符号夹角 (Signed Angle)**: 从 $\mathbf{a}$ 逆时针转到 $\mathbf{b}$ 为正，取值范围 $(-180^\circ, 180^\circ]$
- **余弦相似度 (Cosine Similarity)**: $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）
- **行列式 (Determinant)**: $\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)，概念入门 §3）
- **旋转 $90^\circ$ 后的向量**: $\mathbf{a}_\perp = (-a_2,\ a_1)$，满足 $\mathbf{a}_\perp\cdot\mathbf{b} = \det(\mathbf{a}, \mathbf{b})$
- **方向角 (Direction Angle)**: $\alpha = \operatorname{atan2}(a_2, a_1)$，向量与 $x$ 轴正方向的夹角（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）

---

## 实践练习 (Problem 17)

### 把点积理解为相似度 (Interpret Dot Product as Similarity)

**难度等级**: Beginner (初学者)  
**核心概念**: 理解点积的大小与向量方向一致程度的关系 (Understanding how dot product magnitude relates to vector alignment)

#### 问题描述 (Problem Statement)

给定三对二维向量。请不计算精确数值，利用点积的几何意义，按相似度给它们排序：相似（夹角小）、不同（夹角大）、正交（$90^\circ$）。

#### 给定数值 (Given Values)

$$\text{Pair 1: } (3, 2) \;\&\; (2, 3), \qquad \text{Pair 2: } (-3, 1) \;\&\; (1, 3), \qquad \text{Pair 3: } (3, 0) \;\&\; (0, 3)$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “不计算精确数值” | 不求夹角的具体度数，只判断点积的符号与相对大小 | 先用象限法则和旋转规律目测，再用点积验证（概念入门 §2，Step 1–3） |
| “相似（夹角小）、不同（夹角大）、正交（$90^\circ$）” | 三类分别对应 $\cos\theta > 0$、$\cos\theta < 0$、$\cos\theta = 0$ | 在相似度刻度上，“不同（钝角）”排在“正交”**之后**（概念入门 §1，Step 5） |
| “按相似度排序” | 比较方向的一致程度 $\cos\theta$ | 长度不同时用余弦相似度，而不是原始点积（概念入门 §1，AI 拓展 §1） |

#### 几何示意图 (Geometry Diagram)

```text
      Pair 1                        Pair 2                        Pair 3
:           b                          :     b              b
:          /                           :    /               |
:        //                            :    /               |
:       /        -a                    :   /                |
:     //      ---                      :  /                 |
:    /     ---                         :  /                 |
:   /   ---          a---              : /                  |
:  / ---                 -----         :/                   |
://--                         -------  :/                   |
O------------------  ------------------O------------------  O-----------------a
a = (3, 2)           a = (-3, 1)            b = (1, 3)      a = (3, 0)
b = (2, 3)                                                  b = (0, 3)
```

Pair 2 中 $\mathbf{a}$ 几乎指向左方、$\mathbf{b}$ 接近竖直向上，看上去“差别很大”，夹角却恰好是 $90^\circ$（Step 2）。

#### 方向角示意图 (Direction Angles)

把六个向量的方向角画在同一条 $0^\circ$–$180^\circ$ 的数轴上（刻度单位为度），每一对向量的夹角就是两个刻度之间的距离：

```text
0            33.7      56.3  71.6   90                           161.6  180
+------------+---------+-----+------+----------------------------+------+
(3,0)        (3,2)     (2,3) (1,3)  (0,3)                        (-3,1)
             [== 22.6 =] Pair 1
                             [============ Pair 2: 90 ===========]
[============ Pair 3: 90 ===========]
```

Pair 2 与 Pair 3 的区间一样长，都是 $90^\circ$：**正交与否只看两个方向相差多少，与是否沿坐标轴无关**。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: Pair 1 —— $(3, 2)$ 与 $(2, 3)$**

* **目测**：两个向量都在第一象限，按象限法则点积一定为正，夹角为锐角。而且 $(2, 3)$ 是 $(3, 2)$ 交换两个分量的结果，两者关于直线 $y = x$ 对称，夹角很小。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = 3 \times 2 + 2 \times 3 = 12, \qquad \|\mathbf{a}\| = \|\mathbf{b}\| = \sqrt{3^2 + 2^2} = \sqrt{13} \approx 3.6056$$
  $$\cos\theta = \frac{12}{\sqrt{13}\cdot\sqrt{13}} = \frac{12}{13} \approx 0.9231 \quad\Longrightarrow\quad \theta \approx 22.62^\circ$$
* **用方向角复核**：$\operatorname{atan2}(3, 2) - \operatorname{atan2}(2, 3) \approx 56.31^\circ - 33.69^\circ = 22.62^\circ$ $\checkmark$。

**Step 2: Pair 2 —— $(-3, 1)$ 与 $(1, 3)$**

* **目测**：$(-3, 1)$ 在第二象限，$(1, 3)$ 在第一象限，属于**相邻象限**：两项 $a_1b_1 = -3$ 为负，$a_2b_2 = 3$ 为正，单凭象限无法判断点积的符号。
* **发现规律**：$(1, 3)$ 的两个分量对调、再把新的第一个分量变号，就得到 $(-3, 1)$。按旋转规律，它是 $(1, 3)$ 逆时针旋转 $90^\circ$ 的结果，所以两者必然正交。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = (-3) \times 1 + 1 \times 3 = -3 + 3 = 0 \quad\Longrightarrow\quad \cos\theta = 0, \quad \theta = 90^\circ$$
* **用方向角复核**：$\alpha_{\mathbf{a}} = \operatorname{atan2}(1, -3) \approx 161.57^\circ$，$\alpha_{\mathbf{b}} = \operatorname{atan2}(3, 1) \approx 71.57^\circ$，两者相差 $90.00^\circ$ $\checkmark$。注意 $\mathbf{a}$ 的 $x$ 分量为负，不能用 $\arctan(y/x)$：$\arctan(1/(-3)) \approx -18.43^\circ$ 指向第四象限，是错误的方向。
* **容易误判的地方**：只凭第一印象，很容易觉得 $(-3, 1)$ 与 $(1, 3)$ “方向差别很大、夹角是钝角”，但两者恰好正交。这正是“相邻象限必须计算”的原因。

**Step 3: Pair 3 —— $(3, 0)$ 与 $(0, 3)$**

* **目测**：一个沿 $x$ 轴，一个沿 $y$ 轴，两项乘积都为 $0$。它也符合旋转规律：$(3, 0)$ 逆时针旋转 $90^\circ$ 得到 $(0, 3)$。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = 3 \times 0 + 0 \times 3 = 0 \quad\Longrightarrow\quad \theta = 90^\circ$$

**Step 4: 按相似度排序**

| | 点积 | 模长 | $\cos\theta$ | 夹角 | 情形 |
| --- | --- | --- | --- | --- | --- |
| Pair 1 | $12$ | $\sqrt{13},\ \sqrt{13}$ | $0.9231$ | $22.62^\circ$ | 相似 |
| Pair 2 | $0$ | $\sqrt{10},\ \sqrt{10}$ | $0$ | $90^\circ$ | 正交 |
| Pair 3 | $0$ | $3,\ 3$ | $0$ | $90^\circ$ | 正交 |

$$\textbf{Pair 1} \;>\; \textbf{Pair 2} \;=\; \textbf{Pair 3}$$

三对向量的长度各不相同，但 Pair 2、Pair 3 的点积无论长度是多少都是 $0$，所以这里按点积排序和按余弦排序的结果相同。本题中没有“夹角大（钝角）”的向量对。

**Step 5（补充）: 真正的“夹角大”是什么样？**

把 Pair 2 中的 $(-3, 1)$ 换成 $(-3, -1)$，记为 Pair 2′：$(-3, -1)$ 与 $(1, 3)$。

* **目测**：$(-3, -1)$ 在第三象限，$(1, 3)$ 在第一象限，属于**相对象限**，两项乘积都为负，点积一定为负。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = (-3) \times 1 + (-1) \times 3 = -6, \qquad \cos\theta = \frac{-6}{\sqrt{10}\cdot\sqrt{10}} = -0.6 \quad\Longrightarrow\quad \theta \approx 126.87^\circ$$

加入 Pair 2′ 后，正确的排序是 **Pair 1 > Pair 2 = Pair 3 > Pair 2′**：钝角的向量对比正交的向量对更不相似。在相似度刻度上（`cos` 行是余弦，`deg` 行是对应的夹角，单位为度）：

```text
cos     -1          -0.6                 0                         0.923 1
         +------------+------------------+-----------------------------+-+
deg    180        126.9                 90                          22.6 0
                   Pair 2'            Pair 2                      Pair 1
                                      Pair 3
         <- 越不相似
                                                                 -> 越相似
```

**Step 6（补充）: 用有符号夹角区分“往哪边转”**

按概念入门 §3 的公式 $\theta = \operatorname{atan2}(\det, \text{点积})$：

| | $\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1$ | 点积 | 有符号夹角 | 含义 |
| --- | --- | --- | --- | --- |
| Pair 1 | $3 \times 3 - 2 \times 2 = 5$ | $12$ | $\operatorname{atan2}(5, 12) \approx +22.62^\circ$ | $\mathbf{b}$ 在 $\mathbf{a}$ 的逆时针方向 |
| Pair 2 | $(-3) \times 3 - 1 \times 1 = -10$ | $0$ | $\operatorname{atan2}(-10, 0) = -90^\circ$ | $\mathbf{b}$ 在 $\mathbf{a}$ 的顺时针方向 |
| Pair 3 | $3 \times 3 - 0 \times 0 = 9$ | $0$ | $\operatorname{atan2}(9, 0) = +90^\circ$ | $\mathbf{b}$ 在 $\mathbf{a}$ 的逆时针方向 |
| Pair 2′ | $(-3) \times 3 - (-1) \times 1 = -8$ | $-6$ | $\operatorname{atan2}(-8, -6) \approx -126.87^\circ$ | $\mathbf{b}$ 在 $\mathbf{a}$ 的顺时针方向 |

Pair 1 的 $\cos\theta = 12/13$、$\sin\theta = 5/13$，正好对应 $5$–$12$–$13$ 直角三角形。Pair 2 与 Pair 3 的夹角大小相同、转向相反；点积只看夹角大小，所以把它们判为同样相似。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 按点积排序还是按余弦排序：长度何时会捣乱

本题三对向量的排序不受长度影响，但一般情况并非如此。再加一对 Pair 4：$(10, 0)$ 与 $(5, 5)$。

| | 点积 | $\cos\theta$ | 夹角 |
| --- | --- | --- | --- |
| Pair 1：$(3, 2)$ 与 $(2, 3)$ | $12$ | $0.9231$ | $22.62^\circ$ |
| Pair 4：$(10, 0)$ 与 $(5, 5)$ | $50$ | $0.7071$ | $45^\circ$ |

按点积，Pair 4 远比 Pair 1 “相似”；按余弦，Pair 1 的方向更一致。Pair 4 的向量更长（$10$ 与 $5\sqrt{2}$，而 Pair 1 只有 $\sqrt{13}$），在 $\|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$ 中盖过了方向上的差距。工程上有三种处理方式：

* **先归一化，再做点积**：向量检索 (Vector Search) 的常见做法是把文档嵌入预先做 L2 归一化（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）再入库。对单位向量，内积就是余弦相似度，而且 $\|\mathbf{q} - \mathbf{d}\|^2 = 2 - 2\,\mathbf{q}\cdot\mathbf{d}$，所以按内积从大到小、按余弦从大到小、按欧氏距离从小到大，三种排序完全一致（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）。检索库因此只需实现点积，一批查询与整个库的打分就是一次矩阵乘法。改变排序的是文档一侧的归一化：对同一个查询，除以 $\|\mathbf{q}\|$ 只是把所有分数乘以同一个正数。例如把一篇文档原样重复一遍，词频 (Term Frequency) 向量从 $[1, 1, 0]$ 变成 $[2, 2, 0]$，原始内积翻倍；归一化之后两者完全相同，文章长短不再影响主题匹配。
* **保留长度：最大内积搜索 (Maximum Inner Product Search, MIPS)**：有些模型就是用原始内积训练的，长度本身也带有信息，比如推荐系统中“这个物品整体上有多受欢迎”。这时应按原始内积检索，换成余弦会丢掉长度携带的信息。是否归一化，要与模型训练时的相似度定义保持一致。
* **注意力：控制 Query 与 Key 的长度**：注意力分数 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$ 中，除以 $\sqrt{d_k}$ 抵消的是点积的方差随维度增长（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)），它不消除各个向量之间的长度差异，很长的 $\mathbf{q}$ 或 $\mathbf{k}$ 仍会让分数的绝对值整体变大。由柯西-施瓦茨不等式 $|\mathbf{q}\cdot\mathbf{k}| \le \|\mathbf{q}\|\,\|\mathbf{k}\|$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §2），控制住两者的长度，分数就有上界。**QK-Norm** 在点积之前对 $\mathbf{q}$、$\mathbf{k}$ 各做一次 LayerNorm 或 RMSNorm：ViT-22B (Dehghani et al., 2023) 发现注意力 logit 过大会导致训练发散，加入 QK-Norm 后训练恢复稳定。LayerNorm、RMSNorm 把向量长度归到约 $\sqrt{d_k}$（再乘以可学习的增益），所以点积约为 $d_k\cos\theta$ 再受增益影响，不严格等于余弦；只有 L2 归一化才让点积恰好是余弦。归一化之后的余弦只在 $[-1, 1]$ 中，送入 Softmax 之前还要乘以缩放系数（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。

### 2. 注意力中的相似度：Softmax 只看相对大小

注意力用 Query 与每个 Key 的缩放点积 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$ 打分，再用 Softmax 把分数变成权重（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）。取 $\mathbf{q} = (3, 2)$，以及三个 Key：

| Key | 与 $\mathbf{q}$ 的关系 | 点积 | 除以 $\sqrt{2}$ 后的分数 | 注意力权重 |
| --- | --- | --- | --- | --- |
| $\mathbf{k}_1 = (2, 3)$ | 锐角，同 Pair 1 | $12$ | $8.485$ | $\approx 0.9998$ |
| $\mathbf{k}_2 = (-2, 3)$ | $\mathbf{q}$ 逆时针旋转 $90^\circ$，正交 | $0$ | $0$ | $\approx 0.0002$ |
| $\mathbf{k}_3 = (-3, -2)$ | 与 $\mathbf{q}$ 反向 | $-13$ | $-9.192$ | $\approx 0.00000002$ |

* **点积为 $0$ 不等于权重为 $0$**：Softmax 的输出总是正数，$\mathbf{k}_2$ 之所以几乎拿不到权重，是因为它旁边有一个分数高得多的 $\mathbf{k}_1$。
* **权重是相对的**：如果只有 $\mathbf{k}_2$ 和 $\mathbf{k}_3$ 两个 Key，分数为 $0$ 与 $-9.192$，正交的 $\mathbf{k}_2$ 反而拿走约 $0.9999$ 的权重。“正交 = 被忽略”只在有更相似的竞争者时才成立。
* **负分数不会产生“负注意力”**：反向的 Key 只是权重接近 $0$，不会从输出中被减去。

### 3. 高维中的“正交”是常态

[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5 证明过：$d$ 维空间中随机取两个单位向量，余弦相似度的标准差约为 $1/\sqrt{d}$（$d = 768$ 时约 $0.036$）。在方向均匀分布的空间里，$0$ 是“没有关联”的默认值，$0.2$ 已经远超随机水平。但训练出的嵌入往往挤在一个较窄的锥形区域里，称为**各向异性 (Anisotropy)**：Ethayarajh (2019) 发现，BERT、GPT-2 中随机两个词的上下文表示的余弦也普遍明显大于 $0$，在 GPT-2 的最后一层平均几乎达到 $1$。

* **绝对阈值不能跨模型照搬**：“余弦大于 $0.8$ 才算相似”这类阈值只对特定模型有意义，更可靠的是比较**同一个模型给出的相对排名**。
* **正交不等于无关**：$\cos\theta = 0$ 只说明在这个表示空间中没有线性对齐，并不说明两个对象在统计上独立或在语义上毫无联系（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)、[Problem 19](./19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §2）。

### 4. “负相似”不等于“意思相反”

**反义词通常不是反向向量**。词嵌入从“一个词出现在什么上下文中”学习表示（分布假说，Distributional Hypothesis）。*hot* 与 *cold*、*good* 与 *bad* 出现的上下文非常相似，在 word2vec、GloVe 等嵌入中余弦往往较高，而不是负数：嵌入的相似度反映上下文的相似，不是字面上的同义或反义。

**为什么很多向量不能两两“对立”**。设 $\hat{\mathbf{v}}_1, \ldots, \hat{\mathbf{v}}_k$ 是 $k$ 个单位向量，由点积的分配律展开：

$$0 \le \Big\|\sum_{i=1}^{k}\hat{\mathbf{v}}_i\Big\|^2 = \underbrace{k}_{\hat{\mathbf{v}}_i\cdot\hat{\mathbf{v}}_i \text{ 的 } k \text{ 项}} + 2\sum_{i < j}\hat{\mathbf{v}}_i\cdot\hat{\mathbf{v}}_j \quad\Longrightarrow\quad \bar{c} = \frac{\sum_{i < j}\hat{\mathbf{v}}_i\cdot\hat{\mathbf{v}}_j}{k(k-1)/2} \ge -\frac{1}{k-1}$$

即 $k(k-1)/2$ 对向量的余弦的**平均值** $\bar{c}$ 至少是 $-1/(k-1)$，等号当且仅当 $\sum_i\hat{\mathbf{v}}_i = \mathbf{0}$。它限制的是平均值，不是每一对：$\hat{\mathbf{e}}_1$、$-\hat{\mathbf{e}}_1$、$\hat{\mathbf{e}}_2$ 中有一对的余弦为 $-1$，但三对的平均值是 $(-1 + 0 + 0)/3 = -1/3 \ge -1/2$。若两两余弦都相等，平均值就是这个公共值，于是每一对都满足这个下限：

| 向量个数 $k$ | 平均余弦的下限 $-1/(k-1)$ | 两两余弦都等于下限的例子 |
| --- | --- | --- |
| $2$ | $-1$ | 一对反向向量 |
| $3$ | $-0.5$ | 平面上两两相隔 $120^\circ$ 的三个方向 |
| $4$ | $-1/3$ | 正四面体的四个顶点方向（三维） |
| $1000$ | $-0.001$ | 平均来说几乎只能两两正交 |

个别的向量对可以完全反向，但要让很多个向量“普遍不相似”，平均下来最好也只能接近**两两正交**，所以大规模嵌入中“不相关”的对象落在 $0$ 附近，而不是 $-1$ 附近。对比学习 (Contrastive Learning) 把不匹配的样本互相推开，追求的也是让表示在球面上尽量均匀，而不是两两反向。

**非负向量之间不会出现负相似度**。由概念入门 §2 的推广，经过 ReLU 的激活向量、词频或 TF-IDF 向量这类分量全部非负的向量，余弦只会落在 $[0, 1]$ 中，$0$ 就是最不相似的情形。

### 5. 代码实现与数值细节

```python
import numpy as np

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

pairs = {
    "Pair 1": (np.array([3.0, 2.0]), np.array([2.0, 3.0])),
    "Pair 2": (np.array([-3.0, 1.0]), np.array([1.0, 3.0])),
    "Pair 3": (np.array([3.0, 0.0]), np.array([0.0, 3.0])),
}
for name, (a, b) in pairs.items():
    dot = a @ b
    det = a[0] * b[1] - a[1] * b[0]
    angle = np.degrees(np.arctan2(det, dot))          # 有符号夹角
    print(name, dot, round(cosine(a, b), 4), round(angle, 2))
# Pair 1 12.0 0.9231 22.62
# Pair 2 0.0 0.0 -90.0
# Pair 3 0.0 0.0 90.0
```

* **零向量**：余弦相似度的分母会为 $0$。PyTorch 的 `F.cosine_similarity` 把两个范数分别截断为不小于 $\epsilon$（参数 `eps`，默认 $10^{-8}$），即分母取 $\max(\|\mathbf{a}\|, \epsilon)\cdot\max(\|\mathbf{b}\|, \epsilon)$，于是零向量与任何向量的余弦为 $0$。这只是约定，并不表示二者正交（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。
* **`arccos` 前要截断**：浮点舍入可能让算出的余弦略微超出 $[-1, 1]$，这时 `np.arccos` 会返回 NaN。应写成 `np.arccos(np.clip(cos, -1.0, 1.0))`。
* **小夹角时 `arccos` 不准**：$\theta$ 接近 $0^\circ$ 时 $\cos\theta$ 非常接近 $1$，微小的舍入误差会被放大成很大的角度误差。在 float32 下，夹角为 $10^{-4}$ 弧度的两个向量，`arccos` 给出 $0$，`arctan2(det, dot)` 给出正确的 $10^{-4}$。原因以及适用于任意维度的稳健公式见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §5。

### 6. 常见误区 (Common Pitfalls)

* **把“不同（钝角）”排在“正交”之前**：相似度刻度上，$\cos\theta < 0$ 排在 $\cos\theta = 0$ 之后（Step 5）。
* **把 $0$ 当作“无关”，把负数当作“反义”**：前者只是没有线性对齐（AI 拓展 §3），后者在词嵌入中通常不成立（AI 拓展 §4）。

---

> **核心要点 (Key Takeaway)**:  
> **点积的符号由夹角决定：正为锐角（方向大致相同），$0$ 为正交，负为钝角（方向大致相反）。本题 Pair 1 的点积为 $12$（$\cos\theta \approx 0.923$，$\theta \approx 22.6^\circ$），Pair 2 与 Pair 3 的点积都恰好为 $0$（$\theta = 90^\circ$），所以正确的排序是 Pair 1 > Pair 2 = Pair 3。**
>
> 符号常常可以目测（同一象限为正、相对象限为负、“对调分量再变号”必然正交），但相邻象限必须计算；比较相似的**程度**时，要用余弦相似度把长度剥离。这种相似度驱动着向量检索与注意力打分，但它有边界：注意力中点积为 $0$ 不等于被忽略，嵌入空间中 $0$ 只表示没有线性对齐，负数也不等于语义上的反义。
