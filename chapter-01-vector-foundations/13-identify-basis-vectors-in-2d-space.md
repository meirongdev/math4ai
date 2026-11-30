# 标准基向量与坐标表示：构成一切向量的基本方向与表征空间的坐标系 (Standard Basis Vectors and Coordinates: Building Blocks of Vectors and the Coordinate Frame of Representations)

在 [Problem 12](./12-linear-combination-neuron-input.md) 中，我们把神经元的计算写成了**线性组合**：$z = \mathbf{w} \cdot \mathbf{x} + b$。那里的“权重”是模型学出来的参数。本章换一个角度提问：**一个向量 $[7, -3]$ 自己的两个数字，本身是不是也是一种线性组合的系数？**

答案是肯定的——而且这正是“坐标”这个概念的真正含义。我们日常写下的 $[7, -3]$，其实隐含了一句话：“沿着 $\hat{\mathbf{e}}_1$ 方向走 $7$ 份，再沿着 $\hat{\mathbf{e}}_2$ 方向走 $-3$ 份”。其中 $\hat{\mathbf{e}}_1$、$\hat{\mathbf{e}}_2$ 就是**标准基向量 (Standard Basis Vectors)**。理解基向量，是读懂 One-Hot 编码、嵌入矩阵、权重矩阵、PCA 以及旋转位置编码的共同前提。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么是基底 (Basis)？用一组“基本方向”拼出所有向量
* **一句话理解**：基底是一组**基本方向向量**，也就是英文里常说的 **building blocks**（本仓库不硬译成中文，见 [术语表](./GLOSSARY.md#保留英文的术语-terms-kept-in-english)）。任何向量都可以由它们各取若干**份数（系数）**、再相加得到。例如在平面上取“向右 $1$ 格”和“向上 $1$ 格”两个基本方向，则 $[7, -3]$ 的含义就是“向右走 $7$ 格，再向上走 $-3$ 格（即向下 $3$ 格）”。
* **生活例子**：在 [Problem 10](./10-plotting-3d-input-vectors.md) 里，任何一种颜色都能由 **红 (R)、绿 (G)、蓝 (B)** 三种“原色”按不同比例调出来。三原色就是 RGB 色彩空间的一组基本方向（基本成分），而一个颜色的 $[R, G, B]$ 数值就是它的**配比**：每种原色各取多少份。
* **数学定义**：一组向量 $\{\mathbf{b}_1, \ldots, \mathbf{b}_n\}$ 要成为空间 $\mathbb{R}^n$ 的**基底 (Basis)**，必须同时满足两个条件：
  1. **张成整个空间 (Span)**：空间里的任何向量都能写成它们的线性组合——“用这组向量就能拼出空间里的任何向量，一个方向都不缺”；
  2. **线性无关 (Linear Independence)**：其中任何一个向量都不能由其余向量组合出来——“没有多余的方向，每一个都不可替代”。这一条保证了**表示方式是唯一的**：同一个向量只有一组系数。在 $\mathbb{R}^2$ 里这很直观：**两个向量线性无关 ⟺ 它们不在同一条直线上**（互不平行）。例如 $[1,2]$ 与 $[2,4]$ 平行（后者是前者的 $2$ 倍），线性相关，只能张成一条直线；而 $[1,0]$ 与 $[1,1]$ 不平行，线性无关，可以张成整个平面。
* **坐标 (Coordinates)**：给定基底后，向量 $\mathbf{v} = c_1\mathbf{b}_1 + \cdots + c_n\mathbf{b}_n$ 的系数 $(c_1, \ldots, c_n)$ 就是 $\mathbf{v}$ 在这组基底下的坐标。

### 2. 为什么偏爱“标准正交基” (Orthonormal Basis)？
基底不必须是正交的（例如 $[1,0]$ 与 $[1,1]$ 也能构成 $\mathbb{R}^2$ 的基底，见后文）。但**标准正交基**拥有最省事的性质：
* **正交 (Orthogonal)** = 基向量之间互不干扰：改变一个坐标不会影响另一个方向的读数；
* **单位长度 (Unit Length)** = 每个方向的刻度统一：“1 份”就是长度 $1$；
* 两者合起来，**读取坐标只需要一次点积**（见 Step 5），不必解方程组。

基底、正交、标准正交是三个容易混淆的词，先放在一起对照（均在 $\mathbb{R}^2$ 中）：

| 一组向量 | 是基底吗？ | 正交吗？ | 标准正交吗？ |
| --- | --- | --- | --- |
| $\{[1,0],\ [0,1]\}$ | ✓ | ✓ | ✓ |
| $\{[2,0],\ [0,3]\}$ | ✓ | ✓（点积 $0$） | ✗（长度为 $2$、$3$） |
| $\{[1,0],\ [1,1]\}$ | ✓ | ✗（点积 $1$） | ✗ |
| $\{[1,2],\ [2,4]\}$ | ✗（线性相关） | ✗（点积 $10$） | ✗ |

包含关系是：标准正交基 ⊂ 正交基 ⊂ 基底。另外，对**非零**向量而言，“正交”与“垂直”是同一回事；并且 $n$ 个两两正交的非零向量一定线性无关，从而构成 $\mathbb{R}^n$ 的基底。

> 标准基 (Standard Basis) 是最“朴素”的标准正交基：$\mathbb{R}^n$ 中，第 $i$ 个基向量 $\hat{\mathbf{e}}_i$ 只有第 $i$ 个分量为 $1$，其余全为 $0$。

---

## 数学符号说明 (Notation)

- **标准基向量 (Standard Basis Vector)**: $\hat{\mathbf{e}}_1 = [1, 0]^T$，$\hat{\mathbf{e}}_2 = [0, 1]^T$（推广到 $\mathbb{R}^n$：$\hat{\mathbf{e}}_i$ 的第 $i$ 位为 $1$，其余为 $0$）
- **目标向量 (Target Vector)**: $\mathbf{v} = [7, -3]^T$
- **坐标 / 系数 (Coordinates)**: $c_1, c_2 \in \mathbb{R}$，满足 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$
- **点积 (Dot Product)**: $\mathbf{a} \cdot \mathbf{b} = \sum_i a_i b_i$；**L2 范数 (L2 Norm)**: $\|\mathbf{a}\| = \sqrt{\mathbf{a} \cdot \mathbf{a}}$（见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）
- **克罗内克 δ (Kronecker Delta)**: $\delta_{ij} = 1$（当 $i = j$），$\delta_{ij} = 0$（当 $i \neq j$）。标准正交的完整表述就是 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = \delta_{ij}$
- **基底矩阵 (Basis Matrix)**: $\mathbf{Q} = [\mathbf{q}_1\ \ \mathbf{q}_2\ \ \cdots\ \ \mathbf{q}_n]$，把基向量按**列**并排得到的矩阵
- **格拉姆矩阵 (Gram Matrix)**: $\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$，第 $(i,j)$ 个元素是 $\mathbf{q}_i \cdot \mathbf{q}_j$（Step 4 详述）
- **权重矩阵 / 嵌入矩阵 (Weight / Embedding Matrix)**: $\mathbf{W} \in \mathbb{R}^{m \times n}$，$\mathbf{E} \in \mathbb{R}^{V \times d}$；$\mathbf{W}_{:,j}$ 表示 $\mathbf{W}$ 的第 $j$ **列**，$\mathbf{E}_{k,:}$ 表示 $\mathbf{E}$ 的第 $k$ **行**
- **单位矩阵 (Identity Matrix)**: $\mathbf{I}$（对角线为 $1$、其余为 $0$）

> **符号提醒**：帽子 $\hat{\ }$ 在这里只表示“单位长度”。在 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 中，$\hat{\mathbf{u}} = \mathbf{x}/\|\mathbf{x}\|$ 是“归一化后得到的单位向量”；本章的 $\hat{\mathbf{e}}_i$ 则是“天生就是单位长度的坐标轴方向”。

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
| “表示为线性组合” | 找系数 $c_1, c_2$，使 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$ | 求出（并验证）坐标 |
| “验证正交” | $\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 = 0$ | 算一次点积 |
| “验证单位长度” | $\lVert\hat{\mathbf{e}}_1\rVert = \lVert\hat{\mathbf{e}}_2\rVert = 1$ | 各算一次范数 |
| “标准正交” | 正交 **且** 单位长度 | 两项检验同时通过 |
| 核心要点中的“张成整个空间” | $\mathbb{R}^2$ 中**任意** $[a, b]$ 都等于 $a\hat{\mathbf{e}}_1 + b\hat{\mathbf{e}}_2$ | 见 Step 1 的一般化 |

下面的逐步解析除了完成计算，还会说明三件事：**为什么系数恰好是 $7$ 和 $-3$**（Step 1）、**“正交”与“垂直”为何等价**（Step 2，需要向量非零），以及**标准正交到底带来什么好处**（Step 5）。

#### 分解示意图 (Decomposition Diagram)

向量 $\mathbf{v}$ 可以看作“先沿 $\hat{\mathbf{e}}_1$ 走 $7$ 格，再沿 $\hat{\mathbf{e}}_2$ 走 $-3$ 格（即向下 $3$ 格）”的结果，对角线虚线就是 $\mathbf{v}$：

```text
  y (ê₂ 方向)
  ▲
  │
  O───────────────────────────●──▶ x (ê₁ 方向)
  │  ····                     │
  │      ·····                │
  │           ·····           │
  │                ·····      │
  │                     ····  │
  │                           ●
```

* $O \to$ 右上角的 ●：$7\hat{\mathbf{e}}_1 = [7, 0]$，沿 $\hat{\mathbf{e}}_1$ 走 $+7$；
* 右上角的 ● $\to$ 右下角的 ●：$(-3)\hat{\mathbf{e}}_2 = [0, -3]$，沿 $\hat{\mathbf{e}}_2$ 走 $-3$，方向与 $\hat{\mathbf{e}}_2$ 相反；
* $O \to$ 右下角的 ●：$\mathbf{v} = [7, -3]$，是两段位移之和，即图中的虚线对角。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 将 $\mathbf{v}$ 写成线性组合（并解释系数从何而来）**

设 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$，逐分量展开：

$$\begin{bmatrix} 7 \\ -3 \end{bmatrix} = c_1\begin{bmatrix} 1 \\ 0 \end{bmatrix} + c_2\begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} c_1 \\ c_2 \end{bmatrix}$$

比较两边分量，立刻得到 $c_1 = 7$，$c_2 = -3$。代回验证：

$$\mathbf{v} = 7\hat{\mathbf{e}}_1 + (-3)\hat{\mathbf{e}}_2 = \begin{bmatrix} 7 \\ 0 \end{bmatrix} + \begin{bmatrix} 0 \\ -3 \end{bmatrix} = \begin{bmatrix} 7 \\ -3 \end{bmatrix} \checkmark$$

> **一般化（“张成整个空间”）**：对任意 $[a, b] \in \mathbb{R}^2$，都有 $[a, b] = a\hat{\mathbf{e}}_1 + b\hat{\mathbf{e}}_2$。**对标准基而言，向量的分量本身就是它的坐标。**
>
> **唯一性**：若 $a\hat{\mathbf{e}}_1 + b\hat{\mathbf{e}}_2 = a'\hat{\mathbf{e}}_1 + b'\hat{\mathbf{e}}_2$，移项得 $[a - a',\, b - b'] = [0, 0]$，故 $a = a'$，$b = b'$——系数唯一，这正是线性无关的作用。

**Step 2: 验证正交性 (Orthogonality)**

$$\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 = (1)(0) + (0)(1) = 0 + 0 = 0 \checkmark$$

由 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)，$\cos\theta = \dfrac{\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2}{\|\hat{\mathbf{e}}_1\|\,\|\hat{\mathbf{e}}_2\|} = 0$，即夹角 $\theta = 90^\circ$，两个轴相互垂直。

> 注意：“点积为 $0$ ⟺ 垂直”的前提是两个向量**都不是零向量**（零向量与任何向量的点积都是 $0$）。下一步的单位长度检验恰好同时排除了这一情形。

**Step 3: 验证单位长度 (Unit Length)**

$$\|\hat{\mathbf{e}}_1\| = \sqrt{1^2 + 0^2} = \sqrt{1} = 1 \checkmark$$

$$\|\hat{\mathbf{e}}_2\| = \sqrt{0^2 + 1^2} = \sqrt{1} = 1 \checkmark$$

**Step 4: 得出结论——标准正交基**

“两两正交”加上“各自单位长度”，合起来就是 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = \delta_{ij}$。把四个点积排成一个矩阵（**格拉姆矩阵 Gram Matrix**）：

$$\begin{bmatrix} \hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_1 & \hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_2 \\ \hat{\mathbf{e}}_2 \cdot \hat{\mathbf{e}}_1 & \hat{\mathbf{e}}_2 \cdot \hat{\mathbf{e}}_2 \end{bmatrix} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \end{bmatrix} = \mathbf{I}$$

格拉姆矩阵恰为单位矩阵，所以 $\{\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2\}$ 是 $\mathbb{R}^2$ 的一组**标准正交基** $\checkmark$。

> **为什么“格拉姆矩阵 $= \mathbf{I}$”恰好等价于“标准正交”？**  
> 格拉姆矩阵把**所有两两点积**一次性排成一张表，第 $(i,j)$ 格是 $\mathbf{q}_i \cdot \mathbf{q}_j$：
> * **对角线**：$\mathbf{q}_i \cdot \mathbf{q}_i = \|\mathbf{q}_i\|^2$，等于 $1$ ⟺ 每个向量都是单位长度；
> * **非对角线**：$\mathbf{q}_i \cdot \mathbf{q}_j\ (i \ne j)$，等于 $0$ ⟺ 任意两个向量正交。
>
> 单位矩阵恰好“对角线全为 $1$、其余全为 $0$”，所以 $\mathbf{G} = \mathbf{I}$ 一次性概括了 Step 2 和 Step 3 的两项检验。
>
> 如果把基向量按**列**并排成矩阵 $\mathbf{Q} = [\mathbf{q}_1\ \mathbf{q}_2]$，则 $\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$（$\mathbf{Q}^T$ 的第 $i$ 行就是 $\mathbf{q}_i$，它与 $\mathbf{Q}$ 的第 $j$ 列相乘，得到的正是 $\mathbf{q}_i \cdot \mathbf{q}_j$）。本题中 $\mathbf{Q} = [\hat{\mathbf{e}}_1\ \hat{\mathbf{e}}_2] = \mathbf{I}$，故 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$。这个式子会在“AI 工程深入与拓展”第 4 节再次出现。

**Step 5（补充）: 利用标准正交性，用点积“读出”坐标**

对 $\mathbf{v} = c_1\hat{\mathbf{e}}_1 + c_2\hat{\mathbf{e}}_2$ 两边同时与 $\hat{\mathbf{e}}_1$ 做点积：

$$\mathbf{v} \cdot \hat{\mathbf{e}}_1 = c_1(\hat{\mathbf{e}}_1 \cdot \hat{\mathbf{e}}_1) + c_2(\hat{\mathbf{e}}_2 \cdot \hat{\mathbf{e}}_1) = c_1 \cdot 1 + c_2 \cdot 0 = c_1$$

同理 $\mathbf{v} \cdot \hat{\mathbf{e}}_2 = c_2$。代入数值：

$$c_1 = \mathbf{v} \cdot \hat{\mathbf{e}}_1 = 7 \cdot 1 + (-3) \cdot 0 = 7, \qquad c_2 = \mathbf{v} \cdot \hat{\mathbf{e}}_2 = 7 \cdot 0 + (-3) \cdot 1 = -3$$

与 Step 1 一致。这说明：**在标准正交基下，坐标就是向量在各基向量上的（标量）投影**——因为 $\|\hat{\mathbf{e}}_i\| = 1$，[Problem 11](./11-vector-projection-decomposing-signals.md) 的投影公式 $\dfrac{\mathbf{v} \cdot \mathbf{u}}{\mathbf{u} \cdot \mathbf{u}}\mathbf{u}$ 中的分母恒为 $1$，直接化简为 $(\mathbf{v} \cdot \hat{\mathbf{e}}_i)\hat{\mathbf{e}}_i$。

**Step 6（补充）: 几何自检——模长与方向**

标准正交基下，向量长度的平方等于坐标平方和（勾股定理）：

$$\|\mathbf{v}\|^2 = c_1^2 + c_2^2 = 7^2 + (-3)^2 = 49 + 9 = 58, \qquad \|\mathbf{v}\| = \sqrt{58} \approx 7.616$$

$\mathbf{v}$ 与各坐标轴夹角的余弦（方向余弦）正好就是“归一化后的坐标”：

$$\cos\theta_1 = \frac{7}{\sqrt{58}} \approx 0.919, \qquad \cos\theta_2 = \frac{-3}{\sqrt{58}} \approx -0.394, \qquad \cos^2\theta_1 + \cos^2\theta_2 = \frac{49 + 9}{58} = 1 \checkmark$$

负号表示 $\mathbf{v}$ 在 $\hat{\mathbf{e}}_2$ 轴上指向反方向（第四象限）。若要求 $\mathbf{v}$ 的极角，这里 $x = 7 > 0$，$\arctan(-3/7)$ 恰好可用，结果为 $\approx -23.2^\circ$；但一般情形（$x \le 0$）必须使用 `atan2(y, x)`，否则会落错象限（参见 [Problem 8](./08-feature-space-data-points-as-vectors.md)）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 坐标依赖于基底：同一个向量，不同的坐标系

向量本身是空间中的一个客观对象，而坐标是**选定基底之后**的描述。下面用同一个 $\mathbf{v} = [7, -3]$，对比三组基底：

| 基底 | 基向量 | $\mathbf{v}$ 的坐标 | $c_1^2 + c_2^2$ | 点积读数 $c_i = \mathbf{v}\cdot\mathbf{b}_i$ 是否有效 |
| --- | --- | --- | --- | --- |
| 标准基 | $\hat{\mathbf{e}}_1 = [1, 0]$，$\hat{\mathbf{e}}_2 = [0, 1]$ | $[7, -3]$ | $58$ | ✓ |
| 旋转 $45^\circ$ 的标准正交基 | $\mathbf{u}_1 = \tfrac{1}{\sqrt{2}}[1, 1]$，$\mathbf{u}_2 = \tfrac{1}{\sqrt{2}}[-1, 1]$ | $[2\sqrt{2},\, -5\sqrt{2}] \approx [2.828,\, -7.071]$ | $8 + 50 = 58$ | ✓ |
| 斜交（非正交）基 | $\mathbf{b}_1 = [1, 0]$，$\mathbf{b}_2 = [1, 1]$ | $[10, -3]$ | $109 \ne 58$ | ✗（$\mathbf{v}\cdot\mathbf{b}_1 = 7 \ne 10$） |

* **旋转基的验证**：$\mathbf{v}\cdot\mathbf{u}_1 = \tfrac{7 - 3}{\sqrt{2}} = 2\sqrt{2}$，$\mathbf{v}\cdot\mathbf{u}_2 = \tfrac{-7 - 3}{\sqrt{2}} = -5\sqrt{2}$。还原：$2\sqrt{2}\,\mathbf{u}_1 + (-5\sqrt{2})\,\mathbf{u}_2 = [2, 2] + [5, -5] = [7, -3]$ ✓。**坐标变了，向量没变，长度也没变**（$8 + 50 = 58$）。
* **斜交基的验证**：设 $\mathbf{v} = c_1[1,0] + c_2[1,1] = [c_1 + c_2,\, c_2] = [7, -3]$，解得 $c_2 = -3$，$c_1 = 10$。此时“点积读数”失效，坐标平方和也不再等于 $\|\mathbf{v}\|^2$——**这些省事的性质，都是标准正交性带来的**。
* **向量 ≠ 它的坐标**：$[7,-3]$、$[2\sqrt{2},-5\sqrt{2}]$、$[10,-3]$ 是**同一个箭头**在三套不同坐标系下的读数。写下一组坐标时，总是默认了某个基底（日常默认是标准基）。
* **为什么“坐标平方和 $= \|\mathbf{v}\|^2$”只在标准正交基下成立**：把 $\mathbf{v} = c_1\mathbf{b}_1 + c_2\mathbf{b}_2$ 与自身做点积并展开：
  $$\|\mathbf{v}\|^2 = c_1^2(\mathbf{b}_1\cdot\mathbf{b}_1) + c_2^2(\mathbf{b}_2\cdot\mathbf{b}_2) + 2c_1c_2(\mathbf{b}_1\cdot\mathbf{b}_2)$$
  标准正交时 $\mathbf{b}_i\cdot\mathbf{b}_i = 1$、$\mathbf{b}_1\cdot\mathbf{b}_2 = 0$，只剩 $c_1^2 + c_2^2$。斜交基下 $\mathbf{b}_1\cdot\mathbf{b}_1 = 1$，$\mathbf{b}_2\cdot\mathbf{b}_2 = 2$，$\mathbf{b}_1\cdot\mathbf{b}_2 = 1$，代入 $c_1 = 10$，$c_2 = -3$：$100\cdot 1 + 9\cdot 2 + 2\cdot 10\cdot(-3)\cdot 1 = 100 + 18 - 60 = 58$ ✓。多出来的“交叉项”和不等于 $1$ 的长度，正是正交性与单位长度所消去的部分。

### 2. One-Hot 编码就是 $\mathbb{R}^V$ 中的标准基

设词表大小为 $V$（常见为数万到十几万）。词表中第 $k$ 个词的 **One-Hot 向量**就是 $\hat{\mathbf{e}}_k \in \mathbb{R}^V$：

* **两两正交、长度为 1**：任意两个不同词的 One-Hot 向量满足 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = 0$，欧氏距离 $\|\hat{\mathbf{e}}_i - \hat{\mathbf{e}}_j\| = \sqrt{1 + 1 - 0} = \sqrt{2}$ 恒定。这意味着 One-Hot **不携带任何语义远近信息**：“猫”与“小猫”的距离，和“猫”与“化油器”的距离完全相同。
* **嵌入查表 (Embedding Lookup) = 用基向量“挑选一行”**：设嵌入矩阵 $\mathbf{E} \in \mathbb{R}^{V \times d}$，则第 $k$ 个词的嵌入为 $\mathbf{E}^T\hat{\mathbf{e}}_k = \mathbf{E}_{k,:}^T$（$\mathbf{E}$ 的第 $k$ 行）。工程上框架直接按下标取行，不会真的做 $V \times d$ 的矩阵乘法。
  例如 $V = 4$、$d = 2$（$\mathbf{E}$ 的每一**行**是一个词的嵌入，共 $V$ 行；每一**列**是一个嵌入维度）：
  $$\mathbf{E} = \begin{bmatrix} 0.2 & 0.9 \\ -0.5 & 0.1 \\ 0.7 & -0.3 \\ 0.0 & 0.4 \end{bmatrix}, \qquad \hat{\mathbf{e}}_3 = \begin{bmatrix} 0 \\ 0 \\ 1 \\ 0 \end{bmatrix}$$
  $$\mathbf{E}^T\hat{\mathbf{e}}_3 = 0\cdot\mathbf{E}_{1,:}^T + 0\cdot\mathbf{E}_{2,:}^T + 1\cdot\mathbf{E}_{3,:}^T + 0\cdot\mathbf{E}_{4,:}^T = \begin{bmatrix} 0.7 \\ -0.3 \end{bmatrix}$$
  这就是线性组合：只有第 $3$ 个系数为 $1$，其余为 $0$，所以组合的结果恰好是第 $3$ 行。PyTorch 的 `nn.Embedding` 权重形状也是 `(V, d)`，取第 $k$ 个词就是取第 $k$ 行。
* 这也解释了嵌入的价值：训练后的稠密向量（$d \ll V$）不再两两正交，其相似度反映的是词在语料中的**共现统计与语义关系**，而**不是拼写相似**——这是对 One-Hot 那组“互不相关”的坐标轴的一次重要升级（呼应 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

### 3. 权重矩阵与“新基底”：一个需要加限定词的直觉

常有一种直观的说法：“权重矩阵学习新的基向量”。精确的数学表述是：把矩阵 $\mathbf{W}$ 乘到标准基向量上，得到的恰好是它的**列**：

$$\mathbf{W}\hat{\mathbf{e}}_j = \mathbf{W}_{:,j} \quad\Longrightarrow\quad \mathbf{W}\mathbf{x} = \sum_j x_j\,\mathbf{W}_{:,j}$$

即：**输入 $\mathbf{x}$ 的各分量，是以 $\mathbf{W}$ 的各列为基本方向时各自所取的份数**。以本章的 $\mathbf{v}$ 为例，取 $\mathbf{W} = \begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$：

$$\mathbf{W}\hat{\mathbf{e}}_1 = \begin{bmatrix} 1 \\ 1 \end{bmatrix}, \quad \mathbf{W}\hat{\mathbf{e}}_2 = \begin{bmatrix} -1 \\ 1 \end{bmatrix}, \quad \mathbf{W}\mathbf{v} = 7\begin{bmatrix} 1 \\ 1 \end{bmatrix} - 3\begin{bmatrix} -1 \\ 1 \end{bmatrix} = \begin{bmatrix} 10 \\ 4 \end{bmatrix}$$

坐标 $[7, -3]$ 没有变，但它现在是在**新的基本方向** $\{[1,1], [-1,1]\}$ 下的坐标。

#### 预备概念：线性相关、列空间与可逆 (Linear Dependence, Column Space and Invertibility)

下面的限定条件会用到几个线性代数术语。先记住上面的结论“**输出 = 各列的线性组合**”，三个概念就顺理成章了：

* **线性相关 (Linear Dependence)**：列中有“多余的方向”，即某一列能由其余列组合出来；否则称线性无关。
* **列空间 (Column Space)**：所有可能的输出 $\mathbf{W}\mathbf{x}$ 构成的集合，也就是 $\mathbf{W}$ 的各列所张成的空间。
* **秩 (Rank)**：线性无关的列的个数，也等于列空间的维数。
* **可逆 (Invertible)**：对方阵 $\mathbf{W}$，若每个输出都能唯一地还原回它的输入，则称 $\mathbf{W}$ 可逆。它等价于“列线性无关”“秩等于 $n$”“行列式 $\ne 0$”。
* **行列式 (Determinant)**：对 $2 \times 2$ 矩阵 $\begin{bmatrix} a & b \\ c & d \end{bmatrix}$，$\det = ad - bc$。几何上 $|\det|$ 是两列所张成的平行四边形的面积；$\det = 0$ 说明两列共线、面积塌缩为 $0$，这正是不可逆的情形。可逆时，$2 \times 2$ 矩阵的逆为 $\dfrac{1}{ad - bc}\begin{bmatrix} d & -b \\ -c & a \end{bmatrix}$（下文的 $\mathbf{A}^{-1}$ 就是这样算出来的）。更一般的行列式与逆矩阵留到后续的矩阵章节。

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

有了这些概念，再回到“学到新基底”这个说法，需要注意四点：

* **仅当 $\mathbf{W}$ 为方阵且可逆时，其列才构成基底**。若 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 且 $m < n$（降维层），列向量必然线性相关，不再是基底，这正是“压缩”的数学来源；若 $m > n$，输出只落在一个 $n$ 维的子空间（列空间）里。
* **学到的列通常既不正交也不单位长度**。上例中两列正交，但长度为 $\sqrt{2}$，所以是正交基而非标准正交基（相当于旋转 $45^\circ$ 再放大 $\sqrt{2}$ 倍）。只有在显式施加正交约束或正交初始化时，才接近标准正交。
* **“行视角”与“列视角”是同一个矩阵的两种读法**：[Problem 12](./12-linear-combination-neuron-input.md) 中 $\mathbf{W}$ 的**每一行**是一个神经元的权重向量（特征探测器）；本章里 $\mathbf{W}$ 的**每一列**是对应输入维度被送去的方向。
* **该直觉只描述每层的线性部分**：层与层之间还有非线性激活，整个网络并不是“一次基底变换”。

### 4. 标准正交基为什么对训练稳定性重要

若一个方阵 $\mathbf{Q}$ 的各列构成标准正交基（这样的矩阵称为**正交矩阵 (Orthogonal Matrix)**），则 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$。原因正是 Step 4 的格拉姆矩阵：$\mathbf{Q}^T\mathbf{Q}$ 的第 $(i,j)$ 格是 $\mathbf{q}_i \cdot \mathbf{q}_j = \delta_{ij}$，整张表就是单位矩阵。由此得到两条性质：

* **它保持长度与夹角**：$\|\mathbf{Q}\mathbf{x}\|^2 = (\mathbf{Q}\mathbf{x})^T(\mathbf{Q}\mathbf{x}) = \mathbf{x}^T\mathbf{Q}^T\mathbf{Q}\mathbf{x} = \mathbf{x}^T\mathbf{x} = \|\mathbf{x}\|^2$；同理 $(\mathbf{Q}\mathbf{x})\cdot(\mathbf{Q}\mathbf{y}) = \mathbf{x}\cdot\mathbf{y}$，点积不变，夹角也就不变。旋转与反射都属于这一类，上文 $58 = 8 + 50$ 即是一例。
* **它的逆等于转置**：对方阵，$\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$ 就是说 $\mathbf{Q}^T$ 是 $\mathbf{Q}$ 的逆，即 $\mathbf{Q}^{-1} = \mathbf{Q}^T$，“换回坐标”几乎零成本。以前面的旋转基 $\mathbf{Q} = \tfrac{1}{\sqrt{2}}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}$（两列正是 $\mathbf{u}_1, \mathbf{u}_2$）为例：$\mathbf{Q}^T\mathbf{v} = \tfrac{1}{\sqrt{2}}[7 - 3,\ -7 - 3]^T = [2\sqrt{2},\ -5\sqrt{2}]^T$，即 $\mathbf{v}$ 在新基底下的坐标；再乘 $\mathbf{Q}$ 就回到 $[7, -3]^T$。**“标准坐标 → 新坐标”乘 $\mathbf{Q}^T$，“新坐标 → 标准坐标”乘 $\mathbf{Q}$。**

这些性质在 AI 中反复出现。下面三个例子会在后续章节展开，这里先点明它们与标准正交基的关系：

* **正交初始化 (Orthogonal Initialization)**：深层网络的前向传播是许多矩阵的连乘。若每层把向量长度大致放大到 $1.1$ 倍，经过 $100$ 层就放大 $1.1^{100} \approx 1.4 \times 10^4$ 倍（爆炸）；若每层缩小到 $0.9$ 倍，则变为 $0.9^{100} \approx 2.7 \times 10^{-5}$（消失）。正交矩阵满足 $\|\mathbf{Q}\mathbf{x}\| = \|\mathbf{x}\|$，每层的缩放倍数恰为 $1$，所以用它初始化权重（如 PyTorch 的 `torch.nn.init.orthogonal_`）可以让信号长度在深度方向上有一个稳定的起点。注意这只是（近似）线性传播下的直觉：训练开始后权重会偏离正交，激活函数也会改变信号的尺度。
* **旋转位置编码 (RoPE, Rotary Position Embedding)**：把 query/key 的维度两两分组，每组是一个二维向量，并按其位置 $m$ 旋转角度 $m\theta$（不同组使用不同的频率 $\theta$）。二维旋转矩阵 $\mathbf{R}(\varphi) = \begin{bmatrix} \cos\varphi & -\sin\varphi \\ \sin\varphi & \cos\varphi \end{bmatrix}$ 的两列，正是把标准基 $\hat{\mathbf{e}}_1, \hat{\mathbf{e}}_2$ 旋转 $\varphi$ 后得到的新标准正交基：$\mathbf{R}(\varphi)\hat{\mathbf{e}}_1 = [\cos\varphi, \sin\varphi]^T$，$\mathbf{R}(\varphi)\hat{\mathbf{e}}_2 = [-\sin\varphi, \cos\varphi]^T$（$\varphi = 45^\circ$ 时就是上文的 $\mathbf{u}_1, \mathbf{u}_2$）。因此旋转不改变向量范数；又因为 $\mathbf{R}(\alpha)^T\mathbf{R}(\beta) = \mathbf{R}(\beta - \alpha)$，位置 $m$ 的 query 与位置 $n$ 的 key 的点积为 $\big(\mathbf{R}(m\theta)\mathbf{q}\big)\cdot\big(\mathbf{R}(n\theta)\mathbf{k}\big) = \mathbf{q}\cdot\mathbf{R}\big((n-m)\theta\big)\mathbf{k}$，**只依赖相对距离 $n - m$**。
* **主成分分析 (PCA, Principal Component Analysis)**：数据的协方差矩阵是对称矩阵，数学上（谱定理）保证它有一组标准正交的特征向量。以这组向量为新基底，数据的各个坐标彼此不相关，且可按方差从大到小排序，只保留前 $k$ 个坐标就实现了降维。本质上是为这批数据“挑选一组最合适的标准正交基”，而不是沿用默认的标准基。注意这与 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 的归一化不同：归一化是**把长度缩成 $1$**，而正交变换是**在不改变长度的前提下换坐标轴**。

### 5. 常见误区与高维直觉 (Common Pitfalls)

* **基底、正交、标准正交是逐级加强的三个条件**（见前文对照表）：$\{[2,0],[0,3]\}$ 正交但长度不是 $1$，不是标准正交；$\{[1,0],[1,1]\}$ 是合法基底但不正交，因此坐标只能解方程求得，不能直接点积；
* **维度上限**：$\mathbb{R}^n$ 中最多只能有 $n$ 个两两正交的非零向量，因此 $\mathbb{R}^2$ 里的标准基恰好是 $2$ 个；
* **高维的“近似正交”**：在高维空间里随机取两个单位向量，它们的点积均值为 $0$、标准差约为 $1/\sqrt{d}$。$d = 768$ 时 $1/\sqrt{768} \approx 0.036$，夹角几乎总是非常接近 $90^\circ$（**近似正交**）；而 $d = 2$ 时标准差高达 $0.71$，完全谈不上近似正交。
  * **为什么是 $1/\sqrt{d}$？** 固定单位向量 $\mathbf{a}$，让 $\mathbf{b}$ 在单位球面上均匀随机取值。球面关于旋转对称，所以不妨把坐标轴转到 $\mathbf{a} = \hat{\mathbf{e}}_1$，此时 $\mathbf{a}\cdot\mathbf{b} = b_1$——正是 $\mathbf{b}$ 的第一个坐标（本章“点积读坐标”的用法）。由对称性 $\mathbb{E}[b_1] = 0$；又因 $\sum_i b_i^2 = 1$ 且 $d$ 个坐标地位平等，每个 $b_i^2$ 的期望都是 $1/d$，故方差为 $1/d$，标准差为 $1/\sqrt{d}$。
  * **意义**：嵌入空间因此可以容纳远多于 $d$ 个“彼此几乎不干扰”的方向；但严格两两正交的非零方向数仍不会超过 $d$。[Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §5 会用这一性质解释：多个模块的输出相加之后，为什么仍能被分别读出（residual stream）。

### 6. 术语加油站 (Terminology Glossary)

* **张成 (Span)**：一组向量所有线性组合构成的集合。
* **线性无关 (Linear Independence)**：没有任何一个向量能由其余向量线性表出；它保证坐标唯一。
* **基底 (Basis)**：张成整个空间且线性无关的向量组；$\mathbb{R}^n$ 的任何基底都恰好含 $n$ 个向量。
* **标准正交基 (Orthonormal Basis)**：基底 + 两两正交 + 各自单位长度，即 $\mathbf{b}_i \cdot \mathbf{b}_j = \delta_{ij}$。
* **标准基 (Standard Basis)**：坐标轴方向上的单位向量 $\hat{\mathbf{e}}_i$，是标准正交基中最特殊的一组。
* **格拉姆矩阵 (Gram Matrix)**：把一组向量两两点积排成的表，$\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$；$\mathbf{G} = \mathbf{I}$ 当且仅当这组向量标准正交。
* **列空间 (Column Space)**：矩阵各列所有线性组合的集合，即矩阵所有可能的输出。
* **秩 (Rank)**：线性无关的列的个数，等于列空间的维数。
* **可逆矩阵 (Invertible Matrix)**：每个输出都能唯一还原为输入的方阵；等价于列线性无关、秩等于阶数、行列式非零。
* **正交矩阵 (Orthogonal Matrix)**：各列构成标准正交基的方阵，满足 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$、$\mathbf{Q}^{-1} = \mathbf{Q}^T$。

---

> **核心要点 (Key Takeaway)**:  
> **基向量是张成整个空间的 building blocks；向量的坐标，就是用这组基向量把它拼出来时，每个基向量所取的份数（系数）。** 标准基 $\hat{\mathbf{e}}_1 = [1, 0]$、$\hat{\mathbf{e}}_2 = [0, 1]$ 满足 $\hat{\mathbf{e}}_i \cdot \hat{\mathbf{e}}_j = \delta_{ij}$（正交且单位长度），因此任意向量 $\mathbf{v}$ 都能唯一写成 $\mathbf{v} = \sum_i (\mathbf{v} \cdot \hat{\mathbf{e}}_i)\hat{\mathbf{e}}_i$，且坐标只需一次点积即可读出。
>
> 在神经网络中，$\mathbf{W}\mathbf{x} = \sum_j x_j\mathbf{W}_{:,j}$：权重矩阵的各列扮演“新的基本方向”的角色，训练就是在为任务寻找更有用的坐标框架。但学到的列通常**不是**标准正交的，且仅在方阵可逆时才严格构成基底；每层的线性变换之后，还需要非线性激活才能构建深度网络的表达能力。
