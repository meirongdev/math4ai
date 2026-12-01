# 判断矩阵形状是否相容并预测输出形状 (Identify Valid vs. Invalid Matrix Shapes)

[Problem 31](./31-multiply-2x2-matrices.md) 和 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 已经算熟了矩阵乘法的具体数值。但在编写神经网络代码时，算得快不如先算得对：动手做任何一次乘加之前，第一步永远是**站在形状的层面快速安检**——两个矩阵到底能不能乘？乘完之后结果有多大？如果不相容，问题出在顺序反了、漏了转置，还是原本就该用逐元素乘法？

本题把五对极具代表性的矩阵形状放在一起比较：里面既有方阵输出、外积、也有看似对称却非法的同形矩阵对、顺序写反的矩形矩阵对，以及退化成一点的 $1 \times 1$ 内积。把这五对吃透，调试张量形状错误的速度会快上一大截。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 两步目测法：内侧判合法，外侧定形状

沿用 [Problem 31](./31-multiply-2x2-matrices.md) 概念入门 §3 的规则，对矩阵 $\mathbf{A}$（形状 $m \times n$）和 $\mathbf{B}$（形状 $p \times q$），判断 $\mathbf{A}\mathbf{B}$ 只需两步：

1. **看内侧两个数是否相等**：即检查 $\mathbf{A}$ 的列数 $n$ 是否等于 $\mathbf{B}$ 的行数 $p$。
   * 如果 $n = p$：合法（$\checkmark$）。$\mathbf{A}$ 的每一行都能与 $\mathbf{B}$ 的每一列逐个分量配对求点积。
   * 如果 $n \ne p$：非法（$\times$）。长度不匹配，矩阵乘法没有定义。
2. **消去内侧，读出外侧**：如果合法，把相等的 $n$（和 $p$）抹掉，剩下的左右两个外侧数就是结果形状 $m \times q$。

同时要分清**点积**、**矩阵乘法 (`@`)** 与**逐元素运算 (`+`、`*`)** 的名称、符号和形状规则（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）：

| 运算名称 | 数学记号 | Python 运算符 | 形状要求 | $(3 \times 2)$ 配 $(3 \times 2)$ 能否运算？ |
| --- | --- | --- | --- | --- |
| **点积 / 内积 (Dot Product)** | $\mathbf{a}\cdot\mathbf{b}$ | `a @ b`（一维向量）或 `np.dot` | 两个一维向量**长度相等** | 只针对一维向量；二维矩阵不叫点积 |
| **矩阵乘法 (Matrix Multiplication)** | $\mathbf{A}\mathbf{B}$ | **`@`**（`matmul`） | **内侧相等**：$\mathbf{A}$ 的列数 $=$ $\mathbf{B}$ 的行数 | 不能（$2 \ne 3$，除非其中一个是方阵） |
| **逐元素乘法 / 加法 (Element-wise / Hadamard 积)** | $\mathbf{A}\odot\mathbf{B}$、$\mathbf{A}+\mathbf{B}$ | **`*`**、`+` | **整体同形**（或某轴长度为 $1$ 可广播） | 可以，输出仍是 $(3 \times 2)$ |

> **名称避坑**：`@` 在中文里叫做**矩阵乘法运算符**（`matmul`）。当左右两边都是一维向量 `(n,)` 时，`a @ b` 退化为计算**点积**（返回零维标量）；两边是二维矩阵时做标准**矩阵乘法**；三维及以上时做**批量矩阵乘法**（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §3）。另外，工程口语里有人会把 `*` 叫作“点乘”（源自 MATLAB 的 `.*`），而把内积叫作“点积”——两者名称只差一字，实际含义与代码运算符完全不同，写作与排查 Bug 时应一律称 `*` 为**逐元素乘法（或 Hadamard 积）**，把 `@` 称为**矩阵乘法**。

### 2. 特殊维度 $1$ 的两端：内积 $(1 \times n)(n \times 1)$ 与外积 $(m \times 1)(1 \times p)$

当矩阵的某一边长为 $1$ 时，矩阵乘法会自然分化成 [Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2 里的**内积**与**外积**：

* **外侧都是 $1$：$(1 \times n)(n \times 1) = (1 \times 1)$（内积 / 点积）**
  * 左侧只有 $1$ 行（行向量 $\mathbf{a}^T$），右侧只有 $1$ 列（列向量 $\mathbf{b}$）。
  * 内侧 $n = n$ 消去，外侧留下 $1 \times 1$：唯一的元素就是 $\mathbf{a}\cdot\mathbf{b} = \sum_{k=1}^{n} a_k b_k$。
  * **代码中的重要区分**：数学上 $1 \times 1$ 矩阵等价于一个标量；但在 NumPy / PyTorch 中，二维乘法 `(1, 6) @ (6, 1)` 产出的数组形状是 **`(1, 1)`**（二维矩阵），而一维向量点积 `(6,) @ (6,)` 产出的才是 **`()`**（零维标量）。两者在后续加法和广播时的行为并不相同（AI 拓展 §2）。
* **内侧都是 $1$：$(m \times 1)(1 \times p) = (m \times p)$（外积）**
  * 左侧是 $m \times 1$ 的列向量 $\mathbf{u}$，右侧是 $1 \times p$ 的行向量 $\mathbf{v}^T$。
  * 内侧只有 $1$ 维（点积退化成单次乘法 $u_i v_j$），外侧撑开成一张 $m \times p$ 的大表。
  * 由 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3 的秩上界 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le n = 1$，非零外积矩阵的秩恒等于 $1$。

### 3. 形状不相容时的排错清单

实际写模型时遇到 `A @ B` 形状不匹配，几乎总落在下面三种原因之一：

1. **顺序写反（外侧能对上，内侧对不上）**：例如 $(2 \times 4)(3 \times 2)$ 报错，但调换顺序 $(3 \times 2)(2 \times 4)$ 刚好得到 $3 \times 4$（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）。
2. **漏了转置（同一边特征对齐了，行和列却没对齐）**：例如 $(3 \times 2)(3 \times 2)$ 中两者都有相同的特征维 $2$ 或样本维 $3$。把右侧转置成 $\mathbf{A}\mathbf{B}^T$（得 $3 \times 3$，常见于注意力分数 $\mathbf{Q}\mathbf{K}^T$ 或 PyTorch 的 $\mathbf{X}\mathbf{W}^T$），或把左侧转置成 $\mathbf{A}^T\mathbf{B}$（得 $2 \times 2$，常见于特征协方差 / 格拉姆矩阵）。
3. **写错了运算符（原本想要逐元素乘法）**：同样形状 $(3 \times 2)$ 与 $(3 \times 2)$ 之间如果要做门控或掩码（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)），应该用 `*`（Hadamard 积）而不是 `@`。

---

## 数学符号说明 (Notation)

- **形状相容判定**: 对 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 与 $\mathbf{B} \in \mathbb{R}^{p \times q}$，$\mathbf{A}\mathbf{B}$ 有定义当且仅当 $n = p$，此时 $\mathbf{A}\mathbf{B} \in \mathbb{R}^{m \times q}$（[Problem 31](./31-multiply-2x2-matrices.md)，[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)）
- **行向量与列向量**: $1 \times n$ 矩阵为行向量，$n \times 1$ 矩阵为列向量
- **内积与外积**: $(1 \times n)(n \times 1)$ 为内积（点积），$(m \times 1)(1 \times p)$ 为外积（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2）
- **数组维度区分**: 在 NumPy / PyTorch 中，`()` 表示零维标量，`(1,)` 表示长度为 $1$ 的一维向量，`(1, 1)` 表示 $1 \times 1$ 的二维矩阵
- **矩阵乘 `@` 与逐元素乘 `*`**: `@` 要求内侧维度相等；`*` 要求形状相同或按广播规则兼容（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)，[Problem 31](./31-multiply-2x2-matrices.md)）

---

## 实践练习 (Problem 33)

### 判断矩阵形状是否相容并预测输出形状 (Identify Valid vs. Invalid Matrix Shapes)

**难度等级**: Beginner (初学者)  
**核心概念**: 判断哪些矩阵对可以相乘并预测输出形状 (Knowing which matrix pairs can be multiplied and predicting the result shape)

#### 问题描述 (Problem Statement)

给定五对矩阵的形状。请逐一判断它们能否按给定顺序相乘（$\mathbf{A}\mathbf{B}$）；如果可以相乘，写出输出矩阵的形状，如果不行，说明原因。

#### 给定数值 (Given Values)

1. $(2 \times 3) \times (3 \times 2)$
2. $(4 \times 1) \times (1 \times 5)$
3. $(3 \times 2) \times (3 \times 2)$
4. $(2 \times 4) \times (3 \times 2)$
5. $(1 \times 6) \times (6 \times 1)$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “能否按给定顺序相乘” | 对 $(m \times n) \times (p \times q)$，检验内侧 $n = p$ 是否成立 | 比较左矩阵的列数与右矩阵的行数（Step 1–5） |
| “写出输出矩阵的形状” | 若 $n = p$，消去内侧维度，保留外侧 $m \times q$ | 写出 $m \times q$ 并识别它的几何或 AI 角色（Step 1、2、5） |
| “如果不行，说明原因” | 若 $n \ne p$，指出哪两个维度不相等 | 并检查调换顺序、转置或改用 `*` 是否可行（Step 3、4、6） |

#### 形状判断示意图 (Shape Check Diagram)

```text
Pair 1:  (2 x 3) @ (3 x 2)  ->  3 == 3  [VALID]    ->  (2 x 2)
Pair 2:  (4 x 1) @ (1 x 5)  ->  1 == 1  [VALID]    ->  (4 x 5)  outer product
Pair 3:  (3 x 2) @ (3 x 2)  ->  2 != 3  [INVALID]  ->  columns of A != rows of B
Pair 4:  (2 x 4) @ (3 x 2)  ->  4 != 3  [INVALID]  ->  outer 2 == 2, inner 4 != 3
Pair 5:  (1 x 6) @ (6 x 1)  ->  6 == 6  [VALID]    ->  (1 x 1)  dot product
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 第 1 对 —— $(2 \times 3) \times (3 \times 2)$**

* **内侧维度**：左矩阵有 $3$ 列，右矩阵有 $3$ 行，$3 = 3$ $\checkmark$，**可以相乘**。
* **输出形状**：抹掉内侧 $3$，保留外侧 $2$ 和 $2$，得到 **$2 \times 2$**（需要做 $4$ 次 $3$ 维点积，共 $12$ 次乘加）。
* **补充观察**：这对形状在 Transformer 自注意力中非常常见——若把 $2$ 看作序列长度 $T$、$3$ 看作每个头的维度 $d_k$，那么 $\mathbf{Q}$ ($2 \times 3$) 乘以 $\mathbf{K}^T$ ($3 \times 2$) 得到的正是 $2 \times 2$ 的注意力分数矩阵（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1）。如果反过来乘 $(3 \times 2)(2 \times 3)$，也合法，输出会变成 $3 \times 3$（但秩不超过 $2$，见 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3）。

**Step 2: 第 2 对 —— $(4 \times 1) \times (1 \times 5)$**

* **内侧维度**：左矩阵有 $1$ 列，右矩阵有 $1$ 行，$1 = 1$ $\checkmark$，**可以相乘**。
* **输出形状**：抹掉内侧 $1$，保留外侧 $4$ 和 $5$，得到 **$4 \times 5$**（一共 $20$ 个元素，每个元素只需 $1$ 次乘法）。
* **补充观察**：这就是典型的**外积 (Outer Product)** $\mathbf{u}\mathbf{v}^T$（概念入门 §2）。以 $\mathbf{u} = [1, 2, 3, 4]^T$、$\mathbf{v}^T = [10, 20, 30, 40, 50]$ 为例，结果每一行都是 $\mathbf{v}^T$ 的倍数，整个 $4 \times 5$ 矩阵的秩只有 $1$。注意调换顺序 $(1 \times 5)(4 \times 1)$ 时内侧 $5 \ne 4$，非法。

**Step 3: 第 3 对 —— $(3 \times 2) \times (3 \times 2)$**

* **内侧维度**：左矩阵有 $2$ 列，右矩阵有 $3$ 行，$2 \ne 3$ $\times$，**不能相乘（非法）**。
* **常见误区**：很多人看到左右两边形状完全一样，就本能地以为“一定能乘”。实际上只有方阵（$n \times n$）才能自己乘自己；对非方阵的同形矩阵，只可以做加法 `A + B` 或逐元素乘法 `A * B`（得 $3 \times 2$）。
* **怎样修复**：如果确实想做矩阵乘法，通常漏了**转置**——$\mathbf{A}\mathbf{B}^T$ 是 $(3 \times 2)(2 \times 3) = 3 \times 3$（样本两两内积），$\mathbf{A}^T\mathbf{B}$ 是 $(2 \times 3)(3 \times 2) = 2 \times 2$（特征两两内积）。

**Step 4: 第 4 对 —— $(2 \times 4) \times (3 \times 2)$**

* **内侧维度**：左矩阵有 $4$ 列，右矩阵有 $3$ 行，$4 \ne 3$ $\times$，**不能相乘（非法）**。
* **陷阱所在**：这对矩阵的外侧两个数恰好相等（$2 = 2$），如果看错位置去核对外侧，就会误判成合法。
* **补充观察**：这正是把 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 的两个矩阵反过来写成了 $\mathbf{B}\mathbf{A}$！只要把顺序调回来，写成 $(3 \times 2)(2 \times 4)$，内侧 $2 = 2$ 就匹配了，输出形状为 $3 \times 4$。

**Step 5: 第 5 对 —— $(1 \times 6) \times (6 \times 1)$**

* **内侧维度**：左矩阵有 $6$ 列，右矩阵有 $6$ 行，$6 = 6$ $\checkmark$，**可以相乘**。
* **输出形状**：抹掉内侧 $6$，保留外侧 $1$ 和 $1$，得到 **$1 \times 1$**。
* **数学与代码的精细区分**：$1 \times 1$ 矩阵只有一个元素，在数学上等价于一次 $6$ 维向量点积（标量结果）。但在 NumPy 与 PyTorch 中，二维乘法 `(1, 6) @ (6, 1)` 产出的仍然是形状为 `(1, 1)` 的二维张量，而不是 `()` 零维标量（AI 拓展 §2）。若调换顺序写成 $(6 \times 1)(1 \times 6)$，则会变成 $6 \times 6$ 的外积矩阵。

**Step 6（补充）: 五对矩阵全景对比（正序、反序与逐元素乘法）**

| 编号 | 正序 `A @ B` | 反序 `B @ A` | 逐元素 `A * B` | 几何 / AI 对应 |
| --- | --- | --- | --- | --- |
| 第 1 对 `(2×3), (3×2)` | 合法 $\to$ `2×2` | 合法 $\to$ `3×3` | 非法 | 类似注意力 $\mathbf{Q}\mathbf{K}^T$（$T=2, d_k=3$） |
| 第 2 对 `(4×1), (1×5)` | 合法 $\to$ `4×5` | 非法（$5 \ne 4$） | **合法（广播成 `4×5`）** | 秩 $1$ 外积；与 `*` 广播结果完全相同 |
| 第 3 对 `(3×2), (3×2)` | 非法（$2 \ne 3$） | 非法（$2 \ne 3$） | 合法 $\to$ `3×2` | 同形只能做 `+` / `*`；乘积须加转置（$\mathbf{A}\mathbf{B}^T$ 或 $\mathbf{A}^T\mathbf{B}$） |
| 第 4 对 `(2×4), (3×2)` | 非法（$4 \ne 3$） | **合法 $\to$ `3×4`** | 非法 | [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 写反顺序；外侧 $2=2$ 是视觉陷阱 |
| 第 5 对 `(1×6), (6×1)` | 合法 $\to$ `1×1` | 合法 $\to$ `6×6` | **合法（广播成 `6×6`）** | $6$ 维点积的 $1 \times 1$ 矩阵形式；写错成 `*` 会悄悄变外积 |

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 形状错误为什么高频——以及“不报错的形状 Bug”才最危险

在深度学习训练代码中，形状不兼容确实是最常见的异常（如 PyTorch 的 `RuntimeError: mat1 and mat2 shapes cannot be multiplied (3x2 and 3x2)`）。但只记住“形状不对会在运行时崩溃”还不够全面——工程上真正让人头疼的有两类原因与两类**静默错误**：

**① 常见报错的四大源头**：

* **相邻层宽度未对齐**：前一层 `nn.Linear(..., 128)`，下一层却写了 `nn.Linear(256, ...)`；
* **漏了转置**：直接拿批输入 `(N, d_in)` 去乘 PyTorch `nn.Linear` 的 `weight` `(d_out, d_in)`（而非 `weight.T`），或注意力中算 `Q @ K` 而非 `Q @ K.transpose(-2, -1)`；
* **卷积到全连接的展平算错**：CNN 特征图 `(B, C, H, W)` 展平后是 `(B, C*H*W)`，只要算错一步步幅或池化输出尺寸，第一层全连接就立刻形状报错；
* **轴顺序混淆**：例如把图像 `(B, H, W, C)` 与 `(B, C, H, W)` 混用，或把序列 `(T, B, D)` 直接送进按 `(B, T, D)` 设计的模块。

**② 更危险的“静默错误”（程序不崩溃，结果全算错）**：

1. **两个不同的维度碰巧相等**：如果批大小 $N$ 刚好等于特征数 $d$（如 $N = d = 3$），或者方阵权重 `nn.Linear(d, d)` 输入输出维相等，漏写转置 `.T` 或把 $\mathbf{X}$ 转置成 $\mathbf{X}^T$ 时，内侧维度依然满足 `d == d`（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。代码**不会报错**，而是默默把错误的矩阵相乘并继续反向传播，模型往往表现为怎么训都不收敛。
2. **误把 `@` 写成 `*` 触发广播**：看 Step 6 表中的第 2 对与第 5 对——在 NumPy 和 PyTorch 中，`(1, 6) @ (6, 1)` 算的是 `(1, 1)` 的点积，而误写成 `(1, 6) * (6, 1)` **不会崩溃**，反而会通过广播机制静默扩展成一张 `(6, 6)` 的外积矩阵（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §3）！同理，第 3 对 `(3, 2) * (3, 2)` 也会静默返回 `(3, 2)`。

### 2. `(1, 1)`、`(1,)` 与 `()`：框架里“只有一个数”的三种形状

Step 5 把 $(1 \times 6)(6 \times 1) = (1 \times 1)$ 称为点积。在代码里，“只含一个数字”有三种截然不同的张量形态：

| 形态 | 维度数 (`ndim`) | 怎么得到的 | 与形状 `(6,)` 的一维向量相加 `res + v` 会怎样？ |
| --- | --- | --- | --- |
| `()`（零维标量） | $0$ | `a @ b`（两个 1D 向量 `(6,)`）或 `np.dot(a, b)` | 得 `(6,)`：标量加到每个分量上 |
| `(1,)`（1D 向量） | $1$ | `(1, 6) @ (6,)` | 得 `(6,)`：长度为 $1$ 的轴广播到 $6$ |
| `(1, 1)`（2D 矩阵） | $2$ | `(1, 6) @ (6, 1)` | **得 `(1, 6)`（升成二维矩阵！）**；若与 `(6, 1)` 相加仍得 `(6, 1)` |

最隐蔽的陷阱就在最后一行：如果你用 `(1, 6) @ (6, 1)` 算出一个自以为是“标量”的 `(1, 1)` 损失或权重，再拿它去和形状为 `(6,)` 的梯度或偏置相加，PyTorch / NumPy 会通过广播把它变成 **`(1, 6)`**（甚至和 `(6,)` 的另一端对齐后变成 **`(6, 6)`**）而不报任何错误！工程上如果需要真正的标量，应显式调用 `.item()` 或 `.squeeze()`。

### 3. 如何系统性地预防形状错误

* **用“互不相等的素数尺寸”写单元测试**：不要用 `B=4, T=4, d_model=4, d_k=4` 这种全相等的假数据测模型——那样漏掉转置或写反轴都不会崩溃。测试时故意设 `B=2, T=5, d_in=3, d_out=7`，任何轴错位或漏转置都会立刻报 `RuntimeError`。
* **在关键张量运算旁标注形状注释与断言**：如 `# x: (B, T, d_model) -> (B, T, d_ff)`，配合 `assert x.shape == (B, T, d_model)`，尤其在 `reshape`、`view` 和多头注意力维度拆分后。
* **使用显式命名维度的工具（`einops` / `jaxtyping`）**：`einops.rearrange(x, "b t (h d) -> b h t d", h=8)` 或类型标注 `Float[Tensor, "B T D"]` 把原本匿名的位置索引变成具名维度，能大幅减少“数错第几维”的低级错误。

### 4. 代码实现与数值细节

```python
import numpy as np

pairs = [
    ("Pair 1", (2, 3), (3, 2)),
    ("Pair 2", (4, 1), (1, 5)),
    ("Pair 3", (3, 2), (3, 2)),
    ("Pair 4", (2, 4), (3, 2)),
    ("Pair 5", (1, 6), (6, 1)),
]

for name, s1, s2 in pairs:
    A, B = np.ones(s1), np.ones(s2)
    try:
        C = A @ B
        print(f"{name}: {s1} @ {s2} -> 合法, 输出形状 {C.shape}")
    except ValueError as err:
        print(f"{name}: {s1} @ {s2} -> 非法 ({err})")

# 1. Pair 5 的 "(1, 1)" 矩阵 vs. 0D 标量 "()" vs. 误用 "*" 广播
u_1d = np.arange(1, 7)
v_1d = np.ones(6, dtype=int)
print("1D @ 1D 形状:", np.shape(u_1d @ v_1d))          # ()，零维标量 21
print("(1,6) @ (6,1) 形状:", (u_1d.reshape(1, 6) @ v_1d.reshape(6, 1)).shape)  # (1, 1)
print("(1,6) * (6,1) 形状:", (u_1d.reshape(1, 6) * v_1d.reshape(6, 1)).shape)  # (6, 6) 静默广播！

# 2. Pair 3 修复：加转置而非直接相乘
A3, B3 = np.ones((3, 2)), np.ones((3, 2))
print("A3 @ B3.T:", (A3 @ B3.T).shape)                # (3, 3)
print("A3.T @ B3:", (A3.T @ B3).shape)                # (2, 2)
```

### 5. 常见误区 (Common Pitfalls)

* **看到两个矩阵形状相同，就以为能相乘**：`(3×2)` 和 `(3×2)` 可以相加或做逐元素乘法 `*`，但不能做 `@`（$2 \ne 3$）。
* **错把外侧维度当成相容条件**：`(2×4)(3×2)` 的外侧 $2 = 2$ 相等，但内侧 $4 \ne 3$，依然非法。
* **以为 `(1, 1)` 在代码里就是标量**：`(1, 6) @ (6, 1)` 返回二维数组 `(1, 1)`，和 `(6,)` 相加会触发二维广播变成 `(1, 6)`。
* **以为“维度写错了程序一定会报错崩溃”**：当批大小碰巧等于特征维、方阵忘写转置，或把 `@` 误写成 `*`（如 `(1, 6) * (6, 1)` 得 `(6, 6)`）时，程序不会崩溃，而是静默算出错误结果。
* **用 `4×4`、`8×8` 等对称假数据做单元测试**：相等的维度会掩盖转置和轴顺序错误；应使用互不相等的维度做测试。

### 6. 术语加油站 (Terminology Glossary)

* **形状相容 (Shape Compatibility)**：$\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数时 $\mathbf{A}\mathbf{B}$ 才有定义，$(m \times n)(n \times p) \to (m \times p)$。
* **内积 vs. 外积**：$(1 \times n)(n \times 1)$ 给出包含单个点积值的 $1 \times 1$ 矩阵（内积）；$(m \times 1)(1 \times p)$ 给出秩不超过 $1$ 的 $m \times p$ 矩阵（外积）。
* **$(1, 1)$ 矩阵 vs. 标量 `()`**：在张量框架中，`(1, 1)` 是 $2$ 维数组，`()` 是 $0$ 维标量，两者在维度检查与广播时并不等价。
* **静默形状错误 (Silent Shape Bug)**：张量运算虽然没有触发运行时异常（如维度碰巧相等或 `*` 触发广播），却算出了与数学意图不符的结果。
* **einops / jaxtyping**：用于显式声明与变换具名张量维度（如 `rearrange`、`Float[Tensor, "B T D"]`）的工程工具，帮助尽早捕获轴错位。

---

> **核心要点 (Key Takeaway)**:  
> **判断矩阵乘法 $\mathbf{A}\mathbf{B}$ 是否合法只看内侧两维是否相等，输出形状由外侧两维决定：$(2\times3)(3\times2) \to 2\times2$、$(4\times1)(1\times5) \to 4\times5$（外积）、$(1\times6)(6\times1) \to 1\times1$（点积的矩阵形式）均合法；而 $(3\times2)(3\times2)$（$2 \ne 3$）与 $(2\times4)(3\times2)$（$4 \ne 3$）均非法。**
>
> 在神经网络开发中，不仅要检查层与层之间 `out_features == next_in_features`，还要留心转置、`Flatten` 尺寸和轴顺序；并且代码中的维度错误**并不总会崩溃**——`batch == dim`、方阵漏写 `.T`、`(1, 1)` 的意外广播以及误将 `@` 写成 `*`（如 `(1, 6) * (6, 1) -> (6, 6)`）都会静默放行错误计算。写代码时务必用互不相等的维度做测试，并在关键节点加形状断言。
