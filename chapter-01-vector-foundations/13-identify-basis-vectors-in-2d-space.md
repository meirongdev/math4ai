# 标准基向量与坐标表示：构成一切向量的基本方向与表征空间的坐标系 (Standard Basis Vectors and Coordinates: Building Blocks of Vectors and the Coordinate Frame of Representations)

在 [Problem 12](./12-linear-combination-neuron-input.md) 中，我们把神经元的计算写成了**线性组合** $z = \mathbf{w} \cdot \mathbf{x} + b$，其中的权重是模型学出来的参数。本题换个角度：**向量 $[7, -3]$ 自己的两个数字，也是一组线性组合的系数。**

$[7, -3]$ 的意思是“沿 $\hat{\mathbf{e}}_1$ 方向走 $7$ 份，再沿 $\hat{\mathbf{e}}_2$ 方向走 $-3$ 份”，这就是“坐标”的含义；$\hat{\mathbf{e}}_1$、$\hat{\mathbf{e}}_2$ 是**标准基向量 (Standard Basis Vectors)**。理解基向量，是读懂 One-Hot 编码、嵌入矩阵、权重矩阵、PCA 与旋转位置编码的共同前提。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么是基底 (Basis)？用一组“基本方向”拼出所有向量
* **一句话理解**：基底是一组**基本方向向量**，英文常称 **building blocks**（本仓库不硬译，见 [术语表](./GLOSSARY.md#保留英文的术语-terms-kept-in-english)）。任何向量都由它们各取若干**份数（系数）**再相加得到。
* **生活例子**：[Problem 10](./10-plotting-3d-input-vectors.md) 中，任何颜色都能由**红 (R)、绿 (G)、蓝 (B)** 三原色按比例调出。三原色是 RGB 色彩空间的一组基本方向，$[R, G, B]$ 数值就是每种原色各取多少份。
* **数学定义**：一组向量 $\{\mathbf{b}_1, \ldots, \mathbf{b}_n\}$ 要成为空间 $\mathbb{R}^n$ 的**基底 (Basis)**，必须同时满足两个条件：
  1. **张成整个空间 (Span)**：空间里的任何向量都能写成它们的线性组合（一组向量所有线性组合构成的集合称为它们张成的空间），“一个方向都不缺”；
  2. **线性无关 (Linear Independence)**：任何一个向量都不能由其余向量组合出来，“没有多余的方向”。这一条保证**表示唯一**：同一个向量只有一组系数。在 $\mathbb{R}^2$ 中，**两个向量线性无关 ⟺ 它们不平行**：$[1,2]$ 与 $[2,4]$ 平行（后者是前者的 $2$ 倍），线性相关，只能张成一条直线；$[1,0]$ 与 $[1,1]$ 不平行，可以张成整个平面。
* **坐标 (Coordinates)**：给定基底后，向量 $\mathbf{v} = c_1\mathbf{b}_1 + \cdots + c_n\mathbf{b}_n$ 的系数 $(c_1, \ldots, c_n)$ 就是 $\mathbf{v}$ 在这组基底下的坐标。

### 2. 为什么偏爱“标准正交基” (Orthonormal Basis)？
基底不必正交（见下表），但**标准正交基**最省事：
* **正交 (Orthogonal)**：基向量互不干扰，改变一个坐标不影响另一个方向的读数；
* **单位长度 (Unit Length)**：每个方向的刻度统一，“1 份”就是长度 $1$；
* 两者合起来，**读取坐标只需要一次点积**（Step 5），不必解方程组。

基底、正交、标准正交的对照（均在 $\mathbb{R}^2$ 中）：

| 一组向量 | 是基底吗？ | 正交吗？ | 标准正交吗？ |
| --- | --- | --- | --- |
| $\{[1,0],\ [0,1]\}$ | ✓ | ✓ | ✓ |
| $\{[2,0],\ [0,3]\}$ | ✓ | ✓（点积 $0$） | ✗（长度为 $2$、$3$） |
| $\{[1,0],\ [1,1]\}$ | ✓ | ✗（点积 $1$） | ✗ |
| $\{[1,2],\ [2,4]\}$ | ✗（线性相关） | ✗（点积 $10$） | ✗ |

包含关系是：标准正交基 ⊂ 正交基 ⊂ 基底。对**非零**向量而言，“正交”与“垂直”是同一回事；$n$ 个两两正交的非零向量一定线性无关，从而构成 $\mathbb{R}^n$ 的基底，而 $\mathbb{R}^n$ 中最多只有 $n$ 个两两正交的非零向量。

> 标准基 (Standard Basis) 是最“朴素”的标准正交基：$\mathbb{R}^n$ 中，第 $i$ 个基向量 $\hat{\mathbf{e}}_i$ 只有第 $i$ 个分量为 $1$，其余全为 $0$。

---

## 数学符号说明 (Notation)

- **标准基向量 (Standard Basis Vector)**: $\hat{\mathbf{e}}_1 = [1, 0]^T$，$\hat{\mathbf{e}}_2 = [0, 1]^T$（推广到 $\mathbb{R}^n$：$\hat{\mathbf{e}}_i$ 的第 $i$ 位为 $1$，其余为 $0$）
- **坐标 / 系数 (Coordinates)**: $c_1, c_2 \in \mathbb{R}$，满足 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$
- **克罗内克 δ (Kronecker Delta)**: $i = j$ 时 $\delta_{ij} = 1$，否则为 $0$；标准正交即 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = \delta_{ij}$
- **基底矩阵 (Basis Matrix)**: $\mathbf{Q} = [\mathbf{q}_1\ \ \mathbf{q}_2\ \ \cdots\ \ \mathbf{q}_n]$，把基向量按**列**并排得到的矩阵
- **格拉姆矩阵 (Gram Matrix)**: $\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$，第 $(i,j)$ 个元素是 $\mathbf{q}_i \cdot \mathbf{q}_j$（Step 4）
- **权重矩阵 / 嵌入矩阵 (Weight / Embedding Matrix)**: $\mathbf{W} \in \mathbb{R}^{m \times n}$，$\mathbf{E} \in \mathbb{R}^{V \times d}$；$\mathbf{W}_{:,j}$ 表示 $\mathbf{W}$ 的第 $j$ **列**，$\mathbf{E}_{k,:}$ 表示 $\mathbf{E}$ 的第 $k$ **行**
- **单位矩阵 (Identity Matrix)**: $\mathbf{I}$（对角线为 $1$、其余为 $0$）

> **符号提醒**：帽子 $\hat{\ }$ 只表示“单位长度”：[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 的 $\hat{\mathbf{u}} = \mathbf{x}/\|\mathbf{x}\|$ 是归一化得到的单位向量，本题的 $\hat{\mathbf{e}}_i$ 则本身就是单位长度的坐标轴方向。

---

## 实践练习 (Problem 13)

### 识别二维空间中的基向量 (Identify Basis Vectors in 2D Space)

**难度等级**: Intermediate (中级)  
**核心概念**: 标准基向量作为构成任意向量的基本方向 (Standard basis vectors as building blocks for any vector)

#### 问题描述 (Problem Statement)

标准基向量为 $\hat{\mathbf{e}}_1 = [1, 0]$ 与 $\hat{\mathbf{e}}_2 = [0, 1]$。

1. 将 $\mathbf{v} = [7, -3]$ 表示为 $\hat{\mathbf{e}}_1$ 与 $\hat{\mathbf{e}}_2$ 的线性组合；
2. 验证 $\hat{\mathbf{e}}_1$ 与 $\hat{\mathbf{e}}_2$ 是**标准正交 (Orthonormal)** 的。

#### 给定数值 (Given Values)

$$\mathbf{v} = \begin{bmatrix} 7 \\ -3 \end{bmatrix}, \quad \hat{\mathbf{e}}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad \hat{\mathbf{e}}_2 = \begin{bmatrix} 0 \\ 1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “标准正交” | 正交 $\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 = 0$ **且** 单位长度 $\lVert\hat{\mathbf{e}}_1\rVert = \lVert\hat{\mathbf{e}}_2\rVert = 1$ | 一次点积、两次范数（Step 2–4） |
| “张成整个空间” | $\mathbb{R}^2$ 中**任意** $[a, b]$ 都等于 $a\hat{\mathbf{e}}_1 + b\hat{\mathbf{e}}_2$ | 见 Step 1 的一般化 |

#### 分解示意图 (Decomposition Diagram)

先沿 $\hat{\mathbf{e}}_1$ 走 $7$ 格，再沿 $\hat{\mathbf{e}}_2$ 走 $-3$ 格，对角点线就是 $\mathbf{v}$：

```text
  y (ê₂ 方向)
  ^
  |
  O---------------------------*--> x (ê₁ 方向)
  |  ....                     |
  |      .....                |
  |           .....           |
  |                .....      |
  |                     ....  |
  |                           *
```

* $O \to$ 右上角的 `*`：$7\hat{\mathbf{e}}_1 = [7, 0]$；
* 右上角的 `*` $\to$ 右下角的 `*`：$(-3)\hat{\mathbf{e}}_2 = [0, -3]$，方向与 $\hat{\mathbf{e}}_2$ 相反；
* $O \to$ 右下角的 `*`：$\mathbf{v} = [7, -3]$，两段位移之和。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 将 $\mathbf{v}$ 写成线性组合（并解释系数从何而来）**

设 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$，逐分量展开：

$$\begin{bmatrix} 7 \\ -3 \end{bmatrix} = c_1\begin{bmatrix} 1 \\ 0 \end{bmatrix} + c_2\begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} c_1 \\ c_2 \end{bmatrix}$$

比较两边分量得 $c_1 = 7$，$c_2 = -3$。代回验证：

$$\mathbf{v} = 7\hat{\mathbf{e}}_1 + (-3)\hat{\mathbf{e}}_2 = \begin{bmatrix} 7 \\ 0 \end{bmatrix} + \begin{bmatrix} 0 \\ -3 \end{bmatrix} = \begin{bmatrix} 7 \\ -3 \end{bmatrix} \checkmark$$

> **一般化（“张成整个空间”）**：对任意 $[a, b] \in \mathbb{R}^2$，都有 $[a, b] = a\hat{\mathbf{e}}_1 + b\hat{\mathbf{e}}_2$。**对标准基而言，向量的分量本身就是它的坐标。**
>
> **唯一性**：若 $a\hat{\mathbf{e}}_1 + b\hat{\mathbf{e}}_2 = a'\hat{\mathbf{e}}_1 + b'\hat{\mathbf{e}}_2$，移项得 $[a - a',\, b - b'] = [0, 0]$，故 $a = a'$，$b = b'$：线性无关保证系数唯一。

**Step 2: 验证正交性 (Orthogonality)**

$$\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 = (1)(0) + (0)(1) = 0 + 0 = 0 \checkmark$$

由 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)，$\cos\theta = \dfrac{\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2}{\|\hat{\mathbf{e}}_1\|\,\|\hat{\mathbf{e}}_2\|} = 0$，即夹角 $\theta = 90^\circ$，两个轴相互垂直。

> “点积为 $0$ ⟺ 垂直”的前提是两个向量**都不是零向量**（零向量与任何向量的点积都是 $0$）；下一步的单位长度检验同时排除了这一情形。

**Step 3: 验证单位长度 (Unit Length)**

$$\|\hat{\mathbf{e}}_1\| = \sqrt{1^2 + 0^2} = \sqrt{1} = 1 \checkmark$$

$$\|\hat{\mathbf{e}}_2\| = \sqrt{0^2 + 1^2} = \sqrt{1} = 1 \checkmark$$

**Step 4: 得出结论——标准正交基**

“两两正交”加上“各自单位长度”，合起来就是 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = \delta_{ij}$。把四个点积排成一个矩阵（**格拉姆矩阵 Gram Matrix**）：

$$\begin{bmatrix} \hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_1 & \hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 \\ \hat{\mathbf{e}}_2 \cdot \hat{\mathbf{e}}_1 & \hat{\mathbf{e}}_2 \cdot \hat{\mathbf{e}}_2 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \mathbf{I}$$

格拉姆矩阵恰为单位矩阵，所以 $\{\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2\}$ 是 $\mathbb{R}^2$ 的一组**标准正交基** $\checkmark$。

> **为什么“格拉姆矩阵 $= \mathbf{I}$”恰好等价于“标准正交”？** 格拉姆矩阵的第 $(i,j)$ 格是 $\mathbf{q}_i \cdot \mathbf{q}_j$：
> * **对角线**：$\mathbf{q}_i \cdot \mathbf{q}_i = \|\mathbf{q}_i\|^2$，等于 $1$ ⟺ 每个向量都是单位长度；
> * **非对角线**：$\mathbf{q}_i \cdot \mathbf{q}_j\ (i \ne j)$，等于 $0$ ⟺ 任意两个向量正交。
>
> 所以 $\mathbf{G} = \mathbf{I}$ 一次概括了 Step 2 和 Step 3 的两项检验。把基向量按**列**并排成 $\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$，则 $\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$（$\mathbf{Q}^T$ 的第 $i$ 行 $\mathbf{q}_i$ 乘 $\mathbf{Q}$ 的第 $j$ 列，正是 $\mathbf{q}_i \cdot \mathbf{q}_j$）。本题 $\mathbf{Q} = [\hat{\mathbf{e}}_1\ \hat{\mathbf{e}}_2] = \mathbf{I}$，故 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$。

**Step 5（补充）: 利用标准正交性，用点积“读出”坐标**

对 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$ 两边同时与 $\hat{\mathbf{e}}_1$ 做点积：

$$\mathbf{v} \cdot \hat{\mathbf{e}}_1 = c_1(\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_1) + c_2(\hat{\mathbf{e}}_2 \cdot \hat{\mathbf{e}}_1) = c_1 \cdot 1 + c_2 \cdot 0 = c_1$$

同理 $\mathbf{v} \cdot \hat{\mathbf{e}}_2 = c_2$。代入数值：

$$c_1 = \mathbf{v} \cdot \hat{\mathbf{e}}_1 = 7 \cdot 1 + (-3) \cdot 0 = 7, \qquad c_2 = \mathbf{v} \cdot \hat{\mathbf{e}}_2 = 7 \cdot 0 + (-3) \cdot 1 = -3$$

与 Step 1 一致：**在标准正交基下，坐标就是向量在各基向量上的（标量）投影**。因为 $\|\hat{\mathbf{e}}_i\| = 1$，[Problem 11](./11-vector-projection-decomposing-signals.md) 的投影公式 $\dfrac{\mathbf{v} \cdot \mathbf{u}}{\mathbf{u} \cdot \mathbf{u}}\mathbf{u}$ 中的分母恒为 $1$，直接化简为 $(\mathbf{v} \cdot \hat{\mathbf{e}}_i)\hat{\mathbf{e}}_i$。

**Step 6（补充）: 几何自检——模长与方向**

标准正交基下，长度的平方等于坐标平方和（勾股定理；交叉项为何消失见 AI 拓展 §1）：

$$\|\mathbf{v}\|^2 = c_1^2 + c_2^2 = 7^2 + (-3)^2 = 49 + 9 = 58, \qquad \|\mathbf{v}\| = \sqrt{58} \approx 7.616$$

$\mathbf{v}$ 与各坐标轴夹角的余弦（方向余弦）就是归一化后的坐标：

$$\cos\theta_1 = \frac{7}{\sqrt{58}} \approx 0.919, \qquad \cos\theta_2 = \frac{-3}{\sqrt{58}} \approx -0.394, \qquad \cos^2\theta_1 + \cos^2\theta_2 = \frac{49 + 9}{58} = 1 \checkmark$$

负号表示 $\mathbf{v}$ 指向 $\hat{\mathbf{e}}_2$ 的反方向（第四象限），极角为 $\operatorname{atan2}(-3, 7) \approx -23.2^\circ$（[Problem 8](./08-feature-space-data-points-as-vectors.md)）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 坐标依赖于基底：同一个向量，不同的坐标系

向量是空间中的一个箭头，坐标是**选定基底之后**对它的描述；写下一组坐标时，总是默认了某个基底（日常默认是标准基）。同一个 $\mathbf{v} = [7, -3]$ 在三组基底下：

| 基底 | 基向量 | $\mathbf{v}$ 的坐标 | $c_1^2 + c_2^2$ | 点积读数 $c_i = \mathbf{v}\cdot\mathbf{b}_i$ 是否有效 |
| --- | --- | --- | --- | --- |
| 标准基 | $\hat{\mathbf{e}}_1 = [1, 0]$，$\hat{\mathbf{e}}_2 = [0, 1]$ | $[7, -3]$ | $58$ | ✓ |
| 旋转 $45^\circ$ 的标准正交基 | $\mathbf{u}_1 = \tfrac{1}{\sqrt{2}}[1, 1]$，$\mathbf{u}_2 = \tfrac{1}{\sqrt{2}}[-1, 1]$ | $[2\sqrt{2},\, -5\sqrt{2}] \approx [2.828,\, -7.071]$ | $8 + 50 = 58$ | ✓ |
| 斜交（非正交）基 | $\mathbf{b}_1 = [1, 0]$，$\mathbf{b}_2 = [1, 1]$ | $[10, -3]$ | $109 \ne 58$ | ✗（$\mathbf{v}\cdot\mathbf{b}_1 = 7 \ne 10$） |

* **旋转基的验证**：$\mathbf{v}\cdot\mathbf{u}_1 = \tfrac{7 - 3}{\sqrt{2}} = 2\sqrt{2}$，$\mathbf{v}\cdot\mathbf{u}_2 = \tfrac{-7 - 3}{\sqrt{2}} = -5\sqrt{2}$。还原：$2\sqrt{2}\,\mathbf{u}_1 + (-5\sqrt{2})\,\mathbf{u}_2 = [2, 2] + [5, -5] = [7, -3]$ ✓。**坐标变了，向量和长度都没变**（$8 + 50 = 58$）。
* **斜交基的验证**：设 $\mathbf{v} = c_1[1,0] + c_2[1,1] = [c_1 + c_2,\, c_2] = [7, -3]$，解得 $c_2 = -3$，$c_1 = 10$。此时“点积读数”失效，坐标平方和也不再等于 $\|\mathbf{v}\|^2$。
* **为什么“坐标平方和 $= \|\mathbf{v}\|^2$”只在标准正交基下成立**：把 $\mathbf{v} = c_1\mathbf{b}_1 + c_2\mathbf{b}_2$ 与自身做点积并展开：
  $$\|\mathbf{v}\|^2 = c_1^2(\mathbf{b}_1\cdot\mathbf{b}_1) + c_2^2(\mathbf{b}_2\cdot\mathbf{b}_2) + 2c_1c_2(\mathbf{b}_1\cdot\mathbf{b}_2)$$
  标准正交时 $\mathbf{b}_i\cdot\mathbf{b}_i = 1$、$\mathbf{b}_1\cdot\mathbf{b}_2 = 0$，只剩 $c_1^2 + c_2^2$。斜交基下 $\mathbf{b}_1\cdot\mathbf{b}_1 = 1$，$\mathbf{b}_2\cdot\mathbf{b}_2 = 2$，$\mathbf{b}_1\cdot\mathbf{b}_2 = 1$，代入 $c_1 = 10$，$c_2 = -3$：$100\cdot 1 + 9\cdot 2 + 2\cdot 10\cdot(-3)\cdot 1 = 100 + 18 - 60 = 58$ ✓。交叉项和不等于 $1$ 的长度，正是正交性与单位长度消去的部分。

### 2. One-Hot 编码就是 $\mathbb{R}^V$ 中的标准基

设词表大小为 $V$（常见为数万到十几万）。词表中第 $k$ 个词的 **One-Hot 向量**就是 $\hat{\mathbf{e}}_k \in \mathbb{R}^V$：

* **两两正交、长度为 1**：不同词的 One-Hot 向量满足 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = 0$，欧氏距离恒为 $\|\hat{\mathbf{e}}_i - \hat{\mathbf{e}}_j\| = \sqrt{1 + 1 - 0} = \sqrt{2}$。所以 One-Hot **不携带语义远近信息**：“猫”与“小猫”的距离，和“猫”与“化油器”的距离相同。
* **嵌入查表 (Embedding Lookup) = 用基向量“挑选一行”**：设嵌入矩阵 $\mathbf{E} \in \mathbb{R}^{V \times d}$，则第 $k$ 个词的嵌入为 $\mathbf{E}^T\hat{\mathbf{e}}_k = \mathbf{E}_{k,:}^T$（$\mathbf{E}$ 的第 $k$ 行）。工程上框架直接按下标取行，不会真的做 $V \times d$ 的矩阵乘法。
  例如 $V = 4$、$d = 2$（$\mathbf{E}$ 的每一**行**是一个词的嵌入，共 $V$ 行；每一**列**是一个嵌入维度）：
  $$\mathbf{E} = \begin{bmatrix} 0.2 & 0.9 \\ -0.5 & 0.1 \\ 0.7 & -0.3 \\ 0.0 & 0.4 \end{bmatrix}, \qquad \hat{\mathbf{e}}_3 = \begin{bmatrix} 0 \\ 0 \\ 1 \\ 0 \end{bmatrix}$$
  $$\mathbf{E}^T\hat{\mathbf{e}}_3 = 0\cdot\mathbf{E}_{1,:}^T + 0\cdot\mathbf{E}_{2,:}^T + 1\cdot\mathbf{E}_{3,:}^T + 0\cdot\mathbf{E}_{4,:}^T = \begin{bmatrix} 0.7 \\ -0.3 \end{bmatrix}$$
  这是一个只有第 $3$ 个系数为 $1$ 的线性组合，结果恰好是第 $3$ 行。PyTorch 的 `nn.Embedding` 权重形状也是 `(V, d)`，取第 $k$ 个词就是取第 $k$ 行。
* **嵌入的价值**：训练后的稠密向量（$d \ll V$）不再两两正交，相似度反映词在语料中的**共现统计与语义关系**，而**不是拼写相似**（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

### 3. 权重矩阵与“新基底”：一个需要加限定词的直觉

常有一种说法：“权重矩阵学习新的基向量”。精确的表述是：$\mathbf{W}$ 乘标准基向量，得到的恰好是它的**列**：

$$\mathbf{W}\hat{\mathbf{e}}_j = \mathbf{W}_{:,j} \quad\Longrightarrow\quad \mathbf{W}\mathbf{x} = \sum_j x_j\,\mathbf{W}_{:,j}$$

即：**输入 $\mathbf{x}$ 的各分量，是以 $\mathbf{W}$ 的各列为基本方向时各自所取的份数**。以本题的 $\mathbf{v}$ 为例，取 $\mathbf{W} = \begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$：

$$\mathbf{W}\hat{\mathbf{e}}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad \mathbf{W}\hat{\mathbf{e}}_2 = \begin{bmatrix} -1 \\ 1 \end{bmatrix}, \quad \mathbf{W}\mathbf{v} = 7\begin{bmatrix} 1 \\ 1 \end{bmatrix} - 3\begin{bmatrix} -1 \\ 1 \end{bmatrix} = \begin{bmatrix} 10 \\ 4 \end{bmatrix}$$

坐标 $[7, -3]$ 没有变，但它现在是在**新的基本方向** $\{[1,1], [-1,1]\}$ 下的坐标。

#### 预备概念：线性相关、列空间与可逆 (Linear Dependence, Column Space and Invertibility)

下面的限定条件要用到几个术语，它们都可以从“**输出 = 各列的线性组合**”来理解：

* **线性相关 (Linear Dependence)**：某一列能由其余列组合出来（有“多余的方向”）；否则线性无关。
* **列空间 (Column Space)**：所有可能的输出 $\mathbf{W}\mathbf{x}$ 构成的集合，也就是 $\mathbf{W}$ 的各列所张成的空间。
* **秩 (Rank)**：线性无关的列的个数，也等于列空间的维数。
* **可逆 (Invertible)**：方阵 $\mathbf{W}$ 的每个输出都能唯一还原回输入，等价于“列线性无关”“秩等于 $n$”“行列式 $\ne 0$”。
* **行列式 (Determinant)**：对 $2 \times 2$ 矩阵 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$，$\det = ad - bc$。几何上 $|\det|$ 是两列所张成的平行四边形的面积；$\det = 0$ 说明两列共线、面积塌缩为 $0$，这正是不可逆的情形。可逆时，$2 \times 2$ 矩阵的逆为 $\dfrac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$（下文的 $\mathbf{A}^{-1}$ 就是这样算出来的）。行列式的正负号（两列的相对方向）见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) 概念入门 §3。

用两个 $2 \times 2$ 矩阵对比（左边是上例中的 $\mathbf{A}$）：

| | $\mathbf{A} = \begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$ | $\mathbf{B} = \begin{bmatrix} 1 & 2 \\ 2 & 4 \end{bmatrix}$ |
| --- | --- | --- |
| 两列 | $[1,1]$ 与 $[-1,1]$，不平行 → 线性无关 | $[1,2]$ 与 $[2,4]$，后者是前者的 $2$ 倍 → 线性相关 |
| 列空间 | 整个 $\mathbb{R}^2$ | 仅一条直线（$[1,2]$ 的所有倍数） |
| 秩 | $2$ | $1$ |
| 行列式 | $1\cdot 1 - (-1)\cdot 1 = 2 \ne 0$ | $1\cdot 4 - 2\cdot 2 = 0$ |
| 可逆吗？ | 是 | 否 |

* **可逆 = 能“撤销”**：$\mathbf{A}^{-1} = \tfrac{1}{2}\begin{bmatrix} 1 & 1 \\ -1 & 1 \end{bmatrix}$，把输出 $\mathbf{A}\mathbf{v} = [10, 4]^T$ 还原：$\tfrac{1}{2}[10 + 4,\ -10 + 4]^T = [7, -3]^T = \mathbf{v}$ ✓。
* **不可逆 = 信息丢失**：$\mathbf{B}[2, 0]^T = [2, 4]^T$，$\mathbf{B}[0, 1]^T = [2, 4]^T$，两个不同的输入得到了同一个输出，无法反推回去。

回到“学到新基底”这个说法，需要注意四点：

* **仅当 $\mathbf{W}$ 为方阵且可逆时，其列才构成基底**。若 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 且 $m < n$（降维层），列必然线性相关，这正是“压缩”的数学来源；若 $m > n$，输出只落在一个至多 $n$ 维的子空间（列空间）里（各列线性相关时维数更低）。
* **学到的列通常既不正交也不单位长度**。上例两列正交但长度为 $\sqrt{2}$，是正交基而非标准正交基（相当于旋转 $45^\circ$ 再放大 $\sqrt{2}$ 倍）；只有显式施加正交约束或正交初始化时，才接近标准正交。
* **“行视角”与“列视角”是同一个矩阵的两种读法**：[Problem 12](./12-linear-combination-neuron-input.md) 中 $\mathbf{W}$ 的**每一行**是一个神经元的权重向量（特征探测器）；本题里 $\mathbf{W}$ 的**每一列**是对应输入维度被送去的方向。
* **该直觉只描述每层的线性部分**：层与层之间还有非线性激活，整个网络并不是“一次基底变换”。

### 4. 标准正交基为什么对训练稳定性重要

各列构成标准正交基的方阵称为**正交矩阵 (Orthogonal Matrix)**，由 Step 4 的格拉姆矩阵，它满足 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$。由此得到两条性质：

* **它保持长度与夹角**：$\|\mathbf{Q}\mathbf{x}\|^2 = \mathbf{x}^T\mathbf{Q}^T\mathbf{Q}\mathbf{x} = \mathbf{x}^T\mathbf{x} = \|\mathbf{x}\|^2$；同理 $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}\cdot\mathbf{y}$，点积不变，夹角也不变。旋转与反射都属于这一类，上文 $58 = 8 + 50$ 即是一例。
* **它的逆等于转置**：$\mathbf{Q}^{-1} = \mathbf{Q}^T$，“换回坐标”几乎零成本。以旋转基 $\mathbf{Q} = \tfrac{1}{\sqrt{2}}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$（两列是 $\mathbf{u}_1, \mathbf{u}_2$）为例：$\mathbf{Q}^T\mathbf{v} = \tfrac{1}{\sqrt{2}}[7 - 3,\ -7 - 3]^T = [2\sqrt{2},\ -5\sqrt{2}]^T$，即 $\mathbf{v}$ 在新基底下的坐标；再乘 $\mathbf{Q}$ 就回到 $[7, -3]^T$。**“标准坐标 → 新坐标”乘 $\mathbf{Q}^T$，“新坐标 → 标准坐标”乘 $\mathbf{Q}$。**

它们在 AI 中的三个例子：

* **正交初始化 (Orthogonal Initialization)**：深层网络的前向传播是许多矩阵的连乘。每层把长度放大到 $1.1$ 倍，$100$ 层后就是 $1.1^{100} \approx 1.4 \times 10^4$ 倍（爆炸）；每层缩小到 $0.9$ 倍，则是 $0.9^{100} \approx 2.7 \times 10^{-5}$（消失）。正交矩阵的缩放倍数恰为 $1$，用它初始化权重（如 PyTorch 的 `torch.nn.init.orthogonal_`）能让信号长度有一个稳定的起点。这只是（近似）线性传播下的直觉：训练后权重会偏离正交，激活函数也会改变信号的尺度。
* **旋转位置编码 (RoPE, Rotary Position Embedding)**：把 query/key 的维度两两分组，每组二维向量按其位置 $m$ 旋转角度 $m\theta$（不同组的频率 $\theta$ 不同）。二维旋转矩阵 $\mathbf{R}(\varphi) = \begin{bmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{bmatrix}$ 的两列，正是把标准基 $\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2$ 旋转 $\varphi$ 后得到的新标准正交基：$\mathbf{R}(\varphi)\hat{\mathbf{e}}_1 = [\cos\varphi, \sin\varphi]^T$，$\mathbf{R}(\varphi)\hat{\mathbf{e}}_2 = [-\sin\varphi, \cos\varphi]^T$（$\varphi = 45^\circ$ 时就是上文的 $\mathbf{u}_1, \mathbf{u}_2$）。因此旋转不改变向量范数；又因为 $\mathbf{R}(\alpha)^T\mathbf{R}(\beta) = \mathbf{R}(\beta - \alpha)$，位置 $m$ 的 query 与位置 $n$ 的 key 的点积为 $\big(\mathbf{R}(m\theta)\mathbf{q}\big)\cdot\big(\mathbf{R}(n\theta)\mathbf{k}\big) = \mathbf{q}\cdot\mathbf{R}\big((n-m)\theta\big)\mathbf{k}$，**只依赖相对距离 $n - m$**。
* **主成分分析 (PCA, Principal Component Analysis)**：数据的协方差矩阵是对称矩阵，谱定理保证它有一组标准正交的特征向量。以它们为新基底，数据的各坐标彼此不相关，按方差从大到小排序后只保留前 $k$ 个就实现了降维（投影、重构误差与“方差最大化 = 重构误差最小化”见 [Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §1）。本质上是为这批数据挑选一组最合适的标准正交基。它与 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 的归一化不同：归一化**把长度缩成 $1$**，正交变换**不改变长度，只换坐标轴**。

### 5. 常见误区与高维直觉 (Common Pitfalls)

**高维的“近似正交”**：在 $\mathbb{R}^d$ 中随机取两个单位向量，它们的点积（即余弦相似度）均值为 $0$、标准差为 $1/\sqrt{d}$。$d = 768$ 时 $1/\sqrt{768} \approx 0.036$，夹角几乎总是非常接近 $90^\circ$（**近似正交**）；$d = 2$ 时标准差高达 $0.71$，谈不上近似正交。

* **为什么是 $1/\sqrt{d}$？** 固定单位向量 $\mathbf{a}$，让 $\mathbf{b}$ 在单位球面上均匀随机取值。球面关于旋转对称，不妨把坐标轴转到 $\mathbf{a} = \hat{\mathbf{e}}_1$，此时 $\mathbf{a}\cdot\mathbf{b} = b_1$，正是 $\mathbf{b}$ 的第一个坐标（本题“点积读坐标”的用法）。由对称性 $\mathbb{E}[b_1] = 0$；又因 $\sum_i b_i^2 = 1$ 且 $d$ 个坐标地位平等，每个 $b_i^2$ 的期望都是 $1/d$，故方差为 $1/d$，标准差为 $1/\sqrt{d}$。
* **误区：高维中余弦 $0.2$ 很小**。$d = 768$ 时，毫无关联的随机方向的余弦几乎总在 $\pm 0.1$ 以内（约 $2.8$ 个标准差），而 $0.2$ 已是 $0.2/0.036 \approx 5.5$ 个标准差，远超随机水平；$0$ 才是“没有关联”的默认值。真实模型的嵌入往往不是均匀分布的（各向异性），见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §3。
* **勾股定理对随机方向近似成立**：$\lVert\mathbf{a} + \mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 + 2\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$，而 $\cos\theta$ 只有 $\pm 1/\sqrt{d}$ 的量级，交叉项很小（精确正交时的勾股定理见 [Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)）。$L$ 个长度为 $\ell$、方向独立随机的向量相加，总长度平方的期望恰为 $L\ell^2$，即长度约按 $\sqrt{L}$ 增长，而不是 $L$ 倍。
* **不归一化时，点积按 $\sqrt{d}$ 增长**：若 $\mathbf{q}$、$\mathbf{k}$ 的各分量独立、零均值、单位方差，它们的长度约为 $\sqrt{d}$，点积的标准差为 $\sqrt{d}$（约等于 $\sqrt{d}\cdot\sqrt{d}\cdot\tfrac{1}{\sqrt{d}}$）。这正是注意力分数要除以 $\sqrt{d_k}$ 的原因，方差推导见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2。
* **能容纳的方向远多于 $d$ 个**：严格两两正交的非零方向不超过 $d$ 个，但若只要求两两余弦的绝对值不超过某个小量 $\varepsilon$，这样的方向数可以随 $d$ **指数增长**（Johnson–Lindenstrauss 引理的一个推论）。[Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §5 用这一性质解释多个模块的输出相加之后为什么仍能被分别读出（residual stream）。
* **误区：近似正交说明“特别无关”**。高维中毫无关系的方向本来就近似正交；反过来，余弦为 $0$ 也只说明在这个表示空间中没有线性对齐，不等于统计独立或语义无关（[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{v} = [7, -3] = 7\hat{\mathbf{e}}_1 + (-3)\hat{\mathbf{e}}_2$；$\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 = 0$ 且 $\lVert\hat{\mathbf{e}}_1\rVert = \lVert\hat{\mathbf{e}}_2\rVert = 1$，所以标准基是标准正交基，坐标可以用一次点积读出：$c_i = \mathbf{v} \cdot \hat{\mathbf{e}}_i$。**
>
> 坐标是向量在某组基底（building blocks）下的系数，换一组基底坐标就会变；只有在标准正交基下，点积读坐标和“坐标平方和 = 长度平方”才成立。神经网络中 $\mathbf{W}\mathbf{x} = \sum_j x_j\mathbf{W}_{:,j}$，权重矩阵的各列扮演“新的基本方向”，但它们通常不标准正交，只有方阵可逆时才构成基底。
