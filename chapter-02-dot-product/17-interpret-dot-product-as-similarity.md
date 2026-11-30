# 把点积理解为相似度：符号、夹角与排序 (Interpret Dot Product as Similarity: Sign, Angle and Ranking)

[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 证明了点积的几何形式 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，并指出点积的正负号完全由夹角决定。本篇反过来用这个结论：**看两个向量的方向，判断它们有多相似，并给几对向量按相似度排序**。

这种“用点积度量相似度”的思路贯穿整个现代 AI：向量检索用它找出最相关的文档，推荐系统用它给物品打分，Transformer 的注意力机制用它决定每个 token 该关注谁。本题只有三对二维向量，但其中藏着一个很容易犯的错误：**凭直觉“看起来方向差别很大”的两个向量，可能恰好正交**。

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

两条要点：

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
* **交换两个分量相当于关于直线 $y = x$ 做镜像**：$(a, b)$ 与 $(b, a)$ 的点积为 $2ab$，余弦为 $\dfrac{2ab}{a^2 + b^2}$。$a$、$b$ 同号时两者夹角为锐角，$a$、$b$ 越接近，夹角越小。

这些规律可以推广到高维：**如果两个向量的每个分量都是非负的，它们的点积一定不小于 $0$**，夹角不会超过 $90^\circ$。AI 拓展 §4 会用到这一点。

### 3. 夹角的另一半信息：行列式与有符号夹角

点积只给出 $\cos\theta$，因此只能区分“夹角有多大”，不能区分“$\mathbf{b}$ 在 $\mathbf{a}$ 的逆时针方向还是顺时针方向”。例如 Pair 2 与 Pair 3 的点积都是 $0$，只看点积，无法知道 $\mathbf{b}$ 在 $\mathbf{a}$ 的哪一侧。二维中，[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 的**行列式 (Determinant)** 恰好补上了这一半信息。

**① 怎么算：交叉相乘，再相减**

$$\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1$$

| | 公式 | 怎么配对 | 再做什么 |
| --- | --- | --- | --- |
| 点积 | $a_1b_1 + a_2b_2$ | 同一位置的分量相乘 | 相加 |
| 行列式 | $a_1b_2 - a_2b_1$ | 交叉位置的分量相乘 | 相减 |

以 Pair 1 为例：$\det\big((3, 2), (2, 3)\big) = 3 \times 3 - 2 \times 2 = 9 - 4 = 5$。它就是 Problem 13 中 $2 \times 2$ 矩阵的行列式 $ad - bc$，只是把 $\mathbf{a}$、$\mathbf{b}$ 当作矩阵的两列：

$$\det\begin{bmatrix} a_1 & b_1 \\ a_2 & b_2 \end{bmatrix} = a_1b_2 - b_1a_2$$

**② 绝对值是面积**

$|\det(\mathbf{a}, \mathbf{b})|$ 等于以 $\mathbf{a}$、$\mathbf{b}$ 为两条边的平行四边形的面积。

```text
  y
3 +    b-----------+  a + b
  |   /           /
  |  /           /
  | /           /
  O-----------a        -> x        a = (3, 0), b = (1, 3)（示意，未按比例）
```

* 取 $\mathbf{a} = (3, 0)$、$\mathbf{b} = (1, 3)$：底边长 $3$，高是 $\mathbf{b}$ 的竖直分量 $3$，面积为 $3 \times 3 = 9$；公式给出 $3 \times 3 - 0 \times 1 = 9$ $\checkmark$。把 $\mathbf{b}$ 换成 Pair 3 的 $(0, 3)$，平行四边形变成边长为 $3$ 的正方形，面积仍是 $9$：顶边左右平移，底和高都不变。
* 两个向量共线时，平行四边形被压扁，面积为 $0$。例如 $(1, 2)$ 与 $(2, 4)$：$1 \times 4 - 2 \times 2 = 0$。所以 **$\det = 0$ 当且仅当两个向量共线**（包括其中一个是零向量的情形）。对非零向量，“点积 $= 0$ 当且仅当两个向量垂直”，两者正好是一对：**点积检测垂直，行列式检测平行**。

**③ 正负号表示方向：$\mathbf{b}$ 在 $\mathbf{a}$ 的哪一侧**

* $\det > 0$：从 $\mathbf{a}$ 出发，**逆时针**转一个小于 $180^\circ$ 的角到达 $\mathbf{b}$；
* $\det < 0$：从 $\mathbf{a}$ 出发，**顺时针**转到 $\mathbf{b}$；
* $\det = 0$：两个向量共线，同向或反向。
* **交换顺序会变号**：$\det(\mathbf{b}, \mathbf{a}) = -\det(\mathbf{a}, \mathbf{b})$。这一点与满足交换律的点积不同。例如 $\det\big((2, 3), (3, 2)\big) = 2 \times 2 - 3 \times 3 = -5$：$(2, 3)$ 的方向角约为 $56.3^\circ$，$(3, 2)$ 约为 $33.7^\circ$，从前者到后者确实要顺时针转。

Step 6 会对本题的四对向量逐一计算。

**④ 为什么 $\det(\mathbf{a}, \mathbf{b}) = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$**

这里的 $\theta$ 取从 $\mathbf{a}$ 转到 $\mathbf{b}$ 的**有符号夹角 (Signed Angle)**：逆时针为正，顺时针为负，因此 $\sin\theta$ 与 $\det$ 符号相同。下面给出三种看法：

* **面积 = 底 × 高**：底是 $\|\mathbf{a}\|$；$\mathbf{b}$ 垂直于 $\mathbf{a}$ 的那部分长度为 $\|\mathbf{b}\|\,|\sin\theta|$，这就是高。所以面积 $= \|\mathbf{a}\|\,\|\mathbf{b}\|\,|\sin\theta|$，再由 ③ 补上正负号。
* **极坐标代入**（与 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 推导点积几何形式的方法相同）：设 $\mathbf{a} = \|\mathbf{a}\|\,[\cos\alpha,\ \sin\alpha]$，$\mathbf{b} = \|\mathbf{b}\|\,[\cos\beta,\ \sin\beta]$，用正弦差角公式 $\sin(\beta - \alpha) = \sin\beta\cos\alpha - \cos\beta\sin\alpha$：
  $$a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\,(\cos\alpha\sin\beta - \sin\alpha\cos\beta) = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin(\beta - \alpha)$$
  Problem 16 用同样的代入得到点积 $= \|\mathbf{a}\|\,\|\mathbf{b}\|\cos(\beta - \alpha)$。两个公式成对出现：**点积对应 $\cos$，行列式对应 $\sin$**。差角 $\beta - \alpha$ 就是从 $\mathbf{a}$ 转到 $\mathbf{b}$ 的有符号夹角；它超出 $(-180^\circ, 180^\circ]$ 时加减 $360^\circ$ 即可，正弦值不变。
* **先把 $\mathbf{a}$ 旋转 $90^\circ$，再做点积**：由 §2 的旋转规律，$\mathbf{a}$ 逆时针旋转 $90^\circ$ 得到 $\mathbf{a}_\perp = (-a_2,\ a_1)$，于是
  $$\mathbf{a}_\perp\cdot\mathbf{b} = (-a_2)\,b_1 + a_1\,b_2 = a_1b_2 - a_2b_1 = \det(\mathbf{a}, \mathbf{b})$$
  $\mathbf{a}_\perp$ 与 $\mathbf{a}$ 等长，方向超前 $90^\circ$，从 $\mathbf{a}_\perp$ 转到 $\mathbf{b}$ 的角是 $\theta - 90^\circ$，所以 $\mathbf{a}_\perp\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos(\theta - 90^\circ) = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$。换句话说，点积衡量 $\mathbf{b}$ 沿 $\mathbf{a}$ 方向有多少分量，行列式衡量 $\mathbf{b}$ 沿 $\mathbf{a}$ 的**垂直方向**有多少分量。

**⑤ 与点积合起来，完全确定夹角**

$$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta, \qquad \det(\mathbf{a}, \mathbf{b}) = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$$

把 $(\mathbf{a}\cdot\mathbf{b},\ \det)$ 看成平面上的一个点，它就是 $(\cos\theta, \sin\theta)$ 乘以正数 $\|\mathbf{a}\|\,\|\mathbf{b}\|$，方向角正是 $\theta$。所以

$$\theta = \operatorname{atan2}\big(\det(\mathbf{a}, \mathbf{b}),\ \mathbf{a}\cdot\mathbf{b}\big)$$

$\operatorname{atan2}(y, x)$ 能根据 $x$、$y$ 的符号判断象限（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)），所以这个公式在所有情形下都给出正确的角度。AI 拓展 §5 会说明它在数值上为什么比 $\arccos$ 更可靠。

两式平方相加，由 $\cos^2\theta + \sin^2\theta = 1$ 得到一个检查公式：

$$(\mathbf{a}\cdot\mathbf{b})^2 + \det(\mathbf{a}, \mathbf{b})^2 = \|\mathbf{a}\|^2\,\|\mathbf{b}\|^2$$

Pair 1：$12^2 + 5^2 = 144 + 25 = 169 = 13 \times 13$ $\checkmark$。

**适用范围**：$a_1b_2 - a_2b_1$ 这种写法只适用于二维。三维中与它对应的是**叉积 (Cross Product)** $\mathbf{a}\times\mathbf{b}$，结果是一个同时垂直于 $\mathbf{a}$、$\mathbf{b}$ 的向量，长度同样是 $\|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$（$\theta \in [0^\circ, 180^\circ]$），等于两者张成的平行四边形面积。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$，每一对中的第一个记为 $\mathbf{a}$，第二个记为 $\mathbf{b}$
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **模长 (Magnitude)**: $\|\mathbf{a}\| = \sqrt{a_1^2 + a_2^2}$
- **夹角 (Angle)**: $\theta \in [0^\circ, 180^\circ]$；**有符号夹角 (Signed Angle)**: 从 $\mathbf{a}$ 逆时针转到 $\mathbf{b}$ 为正，取值范围 $(-180^\circ, 180^\circ]$
- **余弦相似度 (Cosine Similarity)**: $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）
- **行列式 (Determinant)**: $\det(\mathbf{a}, \mathbf{b}) = a_1b_2 - a_2b_1 = \|\mathbf{a}\|\,\|\mathbf{b}\|\sin\theta$，交叉相乘再相减；绝对值是平行四边形面积，符号表示 $\mathbf{b}$ 在 $\mathbf{a}$ 的哪一侧（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)，详见概念入门 §3）
- **旋转 $90^\circ$ 后的向量**: $\mathbf{a}_\perp = (-a_2,\ a_1)$，即 $\mathbf{a}$ 逆时针旋转 $90^\circ$；$\mathbf{a}_\perp\cdot\mathbf{b} = \det(\mathbf{a}, \mathbf{b})$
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
| “不计算精确数值” | 不求夹角的具体度数，只判断点积的符号与相对大小 | 先用象限法则和旋转规律目测，再用一步点积验证；二维点积只需两次乘法（概念入门 §2，Step 1–3） |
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

* **Pair 1**：两个向量都在第一象限，夹角很小。
* **Pair 2**：$\mathbf{a}$ 几乎指向左方，$\mathbf{b}$ 接近竖直向上，看上去“差别很大”，但两者的夹角恰好是 $90^\circ$。
* **Pair 3**：一个沿 $x$ 轴，一个沿 $y$ 轴，显然正交。

#### 方向角示意图 (Direction Angles)

把六个向量的方向角画在同一条 $0^\circ$–$180^\circ$ 的数轴上，每一对向量的夹角就是两个刻度之间的距离：

```text
0°           33.7°     56.3° 71.6°  90°                          161.6° 180°
+------------+---------+-----+------+----------------------------+------+
(3,0)        (3,2)     (2,3) (1,3)  (0,3)                        (-3,1)
             [= 22.6° =] Pair 1
                             [=========== Pair 2: 90° ===========]
[=========== Pair 3: 90° ===========]
```

Pair 2 与 Pair 3 的区间一样长，都是 $90^\circ$，只是位置不同：**正交与否只看两个方向之间相差多少，与它们是否沿着坐标轴无关**。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: Pair 1 —— $(3, 2)$ 与 $(2, 3)$**

* **目测**：两个向量都在第一象限，按象限法则点积一定为正，夹角为锐角。而且 $(2, 3)$ 是 $(3, 2)$ 交换两个分量的结果，两者关于直线 $y = x$ 对称，夹角很小。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = 3 \times 2 + 2 \times 3 = 12, \qquad \|\mathbf{a}\| = \|\mathbf{b}\| = \sqrt{3^2 + 2^2} = \sqrt{13} \approx 3.6056$$
  $$\cos\theta = \frac{12}{\sqrt{13}\cdot\sqrt{13}} = \frac{12}{13} \approx 0.9231 \quad\Longrightarrow\quad \theta \approx 22.62^\circ$$
* **用方向角复核**：$\alpha_{\mathbf{a}} = \operatorname{atan2}(2, 3) \approx 33.69^\circ$，$\alpha_{\mathbf{b}} = \operatorname{atan2}(3, 2) \approx 56.31^\circ$，两者相差 $22.62^\circ$ $\checkmark$。由镜像对称，也可以写成 $2 \times (45^\circ - 33.69^\circ) = 22.62^\circ$。

**Step 2: Pair 2 —— $(-3, 1)$ 与 $(1, 3)$**

* **目测**：$(-3, 1)$ 在第二象限，$(1, 3)$ 在第一象限，属于**相邻象限**：两项 $a_1b_1 = -3$ 为负，$a_2b_2 = 3$ 为正，单凭象限无法判断点积的符号。
* **发现规律**：$(1, 3)$ 的两个分量对调、再把新的第一个分量变号，就得到 $(-3, 1)$。按旋转规律，它是 $(1, 3)$ 逆时针旋转 $90^\circ$ 的结果，所以两者必然正交。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = (-3) \times 1 + 1 \times 3 = -3 + 3 = 0 \quad\Longrightarrow\quad \cos\theta = 0, \quad \theta = 90^\circ$$
* **用方向角复核**：$\alpha_{\mathbf{a}} = \operatorname{atan2}(1, -3) \approx 161.57^\circ$，$\alpha_{\mathbf{b}} = \operatorname{atan2}(3, 1) \approx 71.57^\circ$，两者相差 $90.00^\circ$ $\checkmark$。注意 $\mathbf{a}$ 的 $x$ 分量为负，不能用 $\arctan(y/x)$：$\arctan(1/(-3)) \approx -18.43^\circ$ 指向第四象限，是错误的方向。
* **容易误判的地方**：$(-3, 1)$ 几乎指向左方，只凭第一印象，很容易觉得它与 $(1, 3)$ “方向差别很大、夹角是钝角、点积为负”。但两者的夹角恰好是 $90^\circ$，点积为 $0$。这正是“相邻象限必须计算”的原因。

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

三对向量的长度各不相同，但 Pair 2、Pair 3 的点积为 $0$，无论长度是多少都是 $0$，所以这里按点积排序和按余弦排序的结果相同。本题中没有“夹角大（钝角）”的向量对。

**Step 5（补充）: 真正的“夹角大”是什么样？**

把 Pair 2 中的 $(-3, 1)$ 换成 $(-3, -1)$，记为 Pair 2′：$(-3, -1)$ 与 $(1, 3)$。

* **目测**：$(-3, -1)$ 在第三象限，$(1, 3)$ 在第一象限，属于**相对象限**，两项乘积都为负，点积一定为负。
* **验证**：
  $$\mathbf{a}\cdot\mathbf{b} = (-3) \times 1 + (-1) \times 3 = -6, \qquad \cos\theta = \frac{-6}{\sqrt{10}\cdot\sqrt{10}} = -0.6 \quad\Longrightarrow\quad \theta \approx 126.87^\circ$$

加入 Pair 2′ 后，正确的排序是 **Pair 1 > Pair 2 = Pair 3 > Pair 2′**：钝角的向量对比正交的向量对更不相似。在相似度刻度上：

```text
cos θ   -1          -0.6                 0                         0.923 1
         +------------+------------------+-----------------------------+-+
       180°        Pair 2'            Pair 2                        Pair 1
                   126.9°             Pair 3                         22.6°
                                        90°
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

Pair 1 还有一个巧合：$\cos\theta = 12/13$，$\sin\theta = 5/13$，正好对应 $5$–$12$–$13$ 直角三角形。Pair 2 与 Pair 3 的夹角大小相同，转向相反。点积只看夹角大小，所以把它们判为同样相似。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 按点积排序还是按余弦排序：长度何时会捣乱

本题三对向量的排序不受长度影响，但一般情况并非如此。再加一对 Pair 4：$(10, 0)$ 与 $(5, 5)$。

| | 点积 | $\cos\theta$ | 夹角 |
| --- | --- | --- | --- |
| Pair 1：$(3, 2)$ 与 $(2, 3)$ | $12$ | $0.9231$ | $22.62^\circ$ |
| Pair 4：$(10, 0)$ 与 $(5, 5)$ | $50$ | $0.7071$ | $45^\circ$ |

按点积，Pair 4 远比 Pair 1 “相似”；按余弦，Pair 1 的方向更一致。点积大，是因为 Pair 4 的向量更长（$10$ 与 $5\sqrt{2}$，而 Pair 1 只有 $\sqrt{13}$）。

* **向量检索 (Vector Search)**：如果直接用原始内积给文档打分，长度大的文档向量会在很多查询下都排得靠前。所以常见做法是先对嵌入做 L2 归一化，此时内积等于余弦相似度，排序也与欧氏距离一致（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）。
* **什么时候保留长度**：有些模型就是用原始内积训练的，长度本身也带有信息，比如“这个物品整体上有多受欢迎”。这时检索应该使用与训练一致的打分方式，即**最大内积搜索 (Maximum Inner Product Search, MIPS)**，而不能随手换成余弦。是否归一化，要与模型训练时的相似度定义保持一致。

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

[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5 证明过：在 $d$ 维空间中随机取两个单位向量，余弦相似度的均值为 $0$、标准差约为 $1/\sqrt{d}$。

* **$0$ 是“没有关联”的默认值**：$d = 768$ 时标准差约 $0.036$，两个毫无关联的随机方向，余弦相似度几乎总在 $\pm 0.1$ 以内。反过来，$0.2$ 的余弦相似度已经是 $0.2/0.036 \approx 5.5$ 个标准差，远超随机水平。二维中的直觉（“$0.2$ 很小”）到了高维就不再适用。
* **绝对阈值不能跨模型照搬**：实际训练出的嵌入往往并不在球面上均匀分布，而是挤在一个较窄的锥形区域里（称为**各向异性 (Anisotropy)**）。Ethayarajh (2019) 对 BERT、GPT-2 等模型的分析就发现，即使是随机的两个词，它们的上下文表示之间的余弦相似度也普遍明显大于 $0$。因此“余弦大于 $0.8$ 才算相似”这类阈值只对特定模型有意义。更可靠的做法是比较**同一个模型给出的相对排名**。
* **正交不等于无关**：$\cos\theta = 0$ 只说明在这个表示空间中没有线性对齐，并不说明两个对象在统计上独立或在语义上毫无联系（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

### 4. “负相似”不等于“意思相反”

**反义词通常不是反向向量**。词嵌入从“一个词出现在什么上下文中”学习表示（分布假说，Distributional Hypothesis）。*hot* 与 *cold*、*good* 与 *bad* 出现的上下文非常相似，在 word2vec、GloVe 等嵌入中，它们的余弦相似度往往较高，而不是负数。嵌入空间中的相似度反映的是上下文的相似，不是字面意义上的同义或反义。

**为什么很多向量不能两两“对立”**。设 $\hat{\mathbf{v}}_1, \ldots, \hat{\mathbf{v}}_k$ 是 $k$ 个单位向量，两两之间的余弦相似度都等于 $c$。由点积的分配律：

$$0 \le \Big\|\sum_{i=1}^{k}\hat{\mathbf{v}}_i\Big\|^2 = \sum_{i=1}^{k}\sum_{j=1}^{k}\hat{\mathbf{v}}_i\cdot\hat{\mathbf{v}}_j = \underbrace{k}_{i = j \text{ 的 } k \text{ 项}} + \underbrace{k(k-1)\,c}_{i \ne j \text{ 的项}} \quad\Longrightarrow\quad c \ge -\frac{1}{k-1}$$

| 向量个数 $k$ | 两两余弦的下限 | 例子 |
| --- | --- | --- |
| $2$ | $-1$ | 一对反向向量 |
| $3$ | $-0.5$ | 平面上两两相隔 $120^\circ$ 的三个方向 |
| $4$ | $-1/3$ | 正四面体的四个顶点方向（三维） |
| $1000$ | $-0.001$ | 几乎只能两两正交 |

只有两个向量时可以完全反向，但要让很多个向量“两两都不相似”，最好的情况也只能接近**两两正交**。这就是为什么在大规模的嵌入中，“不相关”的对象落在 $0$ 附近，而不是 $-1$ 附近。对比学习 (Contrastive Learning) 把不匹配的样本互相推开，追求的也是让表示在球面上尽量分布均匀，而不是两两反向。

**非负向量之间不会出现负相似度**。由概念入门 §2 的推广，两个分量全部非负的向量，点积一定 $\ge 0$。经过 ReLU 的激活向量、词频或 TF-IDF 向量都是这样，它们之间的余弦相似度只会落在 $[0, 1]$ 中。这时 $0$ 就是最不相似的情形。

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

* **零向量**：余弦相似度的分母会为 $0$。库函数通常在分母上加一个很小的 $\epsilon$（如 PyTorch 的 `F.cosine_similarity` 有参数 `eps`），此时零向量与任何向量的余弦为 $0$，但这只是约定，并不表示二者正交（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。
* **`arccos` 前要截断**：浮点舍入可能让算出的余弦略微超出 $[-1, 1]$，这时 `np.arccos` 会返回 NaN。应写成 `np.arccos(np.clip(cos, -1.0, 1.0))`。
* **小夹角时 `arccos` 不准**：$\theta$ 接近 $0^\circ$ 时，$\cos\theta$ 非常接近 $1$，微小的舍入误差会被放大成很大的角度误差。在 float32 下实测，夹角为 $10^{-4}$ 弧度的两个向量，`arccos` 给出 $0$，`arctan2(det, dot)` 给出正确的 $10^{-4}$；一个向量与自身的余弦可能算成 $0.99999994$，`arccos` 便给出约 $0.02^\circ$ 的“夹角”。二维中用 `arctan2(det, dot)` 可以避免这个问题。

### 6. 常见误区 (Common Pitfalls)

* **凭“看起来差别大”判定为钝角**：相邻象限的两个向量，点积可正、可负、可为 $0$，必须计算（Pair 2）。
* **把“不同（钝角）”排在“正交”之前**：相似度刻度上，$\cos\theta < 0$ 排在 $\cos\theta = 0$ 之后。
* **以为正交必须沿坐标轴**：Pair 2 与 Pair 3 同样正交，旋转规律 $(a, b) \perp (-b, a)$ 对任何方向都成立。
* **用点积的大小比较不同长度的向量对**：Pair 4 的点积 $50$ 大于 Pair 1 的 $12$，但方向一致程度更低（§1）。
* **把 $0$ 当作“无关”，把负数当作“反义”**：前者只是没有线性对齐（§3），后者在词嵌入中通常不成立（§4）。
* **用 $\arctan(y/x)$ 求第二、三象限向量的方向角**：$(-3, 1)$ 的方向角是 $\operatorname{atan2}(1, -3) \approx 161.57^\circ$，而不是 $-18.43^\circ$。

### 7. 术语加油站 (Terminology Glossary)

* **余弦相似度 (Cosine Similarity)**：$\cos\theta = \mathbf{a}\cdot\mathbf{b}/(\|\mathbf{a}\|\,\|\mathbf{b}\|)$，只看方向、不看长度的相似度，取值 $[-1, 1]$。
* **锐角 / 直角 / 钝角 (Acute / Right / Obtuse Angle)**：小于 / 等于 / 大于 $90^\circ$ 的角，分别对应点积为正 / 零 / 负。
* **象限 (Quadrant)**：二维平面被两条坐标轴分成的四个区域，第一象限 $x > 0, y > 0$，按逆时针依次为第二、三、四象限。
* **有符号夹角 (Signed Angle)**：从 $\mathbf{a}$ 转到 $\mathbf{b}$ 的角度，逆时针为正；二维中 $\theta = \operatorname{atan2}(\det(\mathbf{a}, \mathbf{b}),\ \mathbf{a}\cdot\mathbf{b})$。
* **最大内积搜索 (Maximum Inner Product Search, MIPS)**：按原始内积（不归一化）找出得分最高的向量；当模型用内积训练、长度带有信息时使用。
* **各向异性 (Anisotropy)**：嵌入不在球面上均匀分布，而是集中在某些方向上，使得无关样本的余弦相似度也偏高。
* **分布假说 (Distributional Hypothesis)**：出现在相似上下文中的词，含义也相近；词嵌入据此学习，因此反义词的嵌入往往也很接近。
* **对比学习 (Contrastive Learning)**：把匹配的样本对在表示空间中拉近、把不匹配的推远的训练方法。

---

> **核心要点 (Key Takeaway)**:  
> **点积的符号由夹角决定：正为锐角（方向大致相同），$0$ 为正交，负为钝角（方向大致相反）。本题 Pair 1 的点积为 $12$（$\cos\theta \approx 0.923$，$\theta \approx 22.6^\circ$），Pair 2 与 Pair 3 的点积都恰好为 $0$（$\theta = 90^\circ$），所以正确的排序是 Pair 1 > Pair 2 = Pair 3。**
>
> 点积的符号常常可以目测：同一象限为正，相对象限为负，“对调分量再变号”必然正交；但相邻象限必须计算，Pair 2 看起来方向差别很大，实际上恰好正交。比较相似的**程度**时，要用余弦相似度把长度剥离。在 AI 中，这种相似度驱动着向量检索与注意力打分，但要记住：注意力中点积为 $0$ 并不等于被忽略，嵌入空间中 $0$ 只表示没有线性对齐，负数也不等于语义上的反义。
