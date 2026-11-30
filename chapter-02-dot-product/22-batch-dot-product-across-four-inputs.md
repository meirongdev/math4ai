# 批量点积：一个权重向量，一批输入 (Batch Dot Product: One Weight Vector, a Batch of Inputs)

[Problem 18](./18-dot-product-in-a-single-neuron.md) 用权重 $\mathbf{w} = [0.5, -0.3, 0.8]$ 为**一个**输入完成了神经元的前向计算；Problem 18 AI 拓展 §6 还预告了“把多个输入按行叠成矩阵，一次算完”。本篇把这件事做完整：同一个 $\mathbf{w}$ 与一批 $4$ 个输入分别做点积，得到的 $4$ 个结果正好是一次**矩阵乘向量** $\mathbf{z} = \mathbf{X}\mathbf{w}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）。

神经网络在训练和推理时几乎从不一次只处理一个样本，而是一批 (Batch) 一批地处理。这引出两个需要说准确的问题。第一，“每个样本各算各的”在什么意义上成立：前向计算中，第 $i$ 个输出只取决于第 $i$ 个输入；但训练时，共享的 $\mathbf{w}$ 要从整批样本汇总出一个梯度，Batch Normalization 还会让同一批的样本在前向计算中互相影响。第二，批量计算为什么快：样本之间互不依赖，固然让计算可以并行，但 GPU 上批量计算的主要收益来自 $\mathbf{w}$ **只读一次、用 $N$ 次**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 把一批输入叠成矩阵：形状与记号

把 $N$ 个 $n$ 维输入按**行**叠起来，得到**批量输入矩阵** $\mathbf{X} \in \mathbb{R}^{N \times n}$（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。本题 $N = 4$、$n = 3$：

$$\mathbf{X} = \begin{bmatrix} \mathbf{x}_1^T \\ \mathbf{x}_2^T \\ \mathbf{x}_3^T \\ \mathbf{x}_4^T \end{bmatrix} = \begin{bmatrix} 2 & 1 & 3 \\ 1 & -1 & 2 \\ 0 & 4 & -1 \\ 3 & 2 & 1 \end{bmatrix}$$

* **行是样本，列是特征**：第 $i$ 行 $\mathbf{X}_{i,:} = \mathbf{x}_i^T$ 是第 $i$ 个样本；第 $j$ 列 $\mathbf{X}_{:,j}$ 是第 $j$ 个特征在整批样本上的取值。例如第 $2$ 列 $[1, -1, 4, 2]$ 是四个样本的第 $2$ 个特征。这与 [Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md) 中数据表的排法相同。
* **形状规则**：$(N \times n)$ 的矩阵乘以 $n$ 维向量，得到 $N$ 维向量。中间的 $n$ 必须相等，它在点积中被“求和消掉”；外侧的 $N$ 保留下来，每个样本对应一个输出。本题是 $(4 \times 3)(3) \to (4)$。
* **为什么写成 $\mathbf{X}\mathbf{w}$**：[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 写的是 $\mathbf{W}\mathbf{x}$，那里的行是**神经元**、输入是一个列向量。这里的行是**样本**，权重向量放在右边。两种写法算的都是“行与向量的点积”，只是行代表的东西不同。PyTorch 等框架采用本题的排法，第一个维度是批 (batch-first)。

### 2. 行视角：每个样本各做一次点积

按矩阵乘向量的定义，输出的第 $i$ 个分量是 $\mathbf{X}$ 的第 $i$ 行与 $\mathbf{w}$ 的点积：

$$z_i = \mathbf{X}_{i,:}\cdot\mathbf{w} = \mathbf{x}_i\cdot\mathbf{w} = \sum_{j=1}^{n} X_{ij}\,w_j$$

由这个式子可以直接读出三条性质：

* **只依赖自己那一行**：$z_i$ 只用到 $\mathbf{x}_i$ 和 $\mathbf{w}$。改动、删除或新增别的样本，$z_i$ 都不变。所以 $N$ 次点积不需要等待彼此的结果，可以同时计算。
* **换行序，输出跟着换**：把 $\mathbf{X}$ 的行重新排列，$\mathbf{z}$ 的分量按同样的方式重新排列，数值不变。这称为**置换等变 (Permutation Equivariance)**。
* **可以分块计算**：把一批拆成几小批分别计算，再把结果首尾拼接，与整批一次计算的结果相同（数学上相同，浮点数可能在最后几位有差异，见 AI 拓展 §5）。

### 3. 列视角：每个权重作用于一整列

同样 $N \times n$ 个乘积，也可以按列来组合。由 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 的线性组合：

$$\mathbf{X}\mathbf{w} = w_1\,\mathbf{X}_{:,1} + w_2\,\mathbf{X}_{:,2} + \cdots + w_n\,\mathbf{X}_{:,n}$$

* **含义**：$w_j$ 一次性缩放整批样本的第 $j$ 个特征，再把各列加起来。$w_j$ 的大小与正负，决定了特征 $j$ 对**整批**输出的贡献（[Problem 21](./21-dot-product-with-negative-weights.md) 概念入门 §1 中逐项看符号的道理，现在作用在一整列上）。
* **两种视角，同一组乘积**：行视角对每个 $i$ 先求和，列视角先对每个 $j$ 缩放、最后把各列相加，两者只是加法的分组方式不同，结果相同（Step 6）。
* **为什么要两种视角**：行视角说明前向计算中样本互不影响；列视角说明一个权重同时牵动整批样本，这正是训练时共享的 $\mathbf{w}$ 要从整批样本汇总梯度的原因（AI 拓展 §3）。

### 4. 对整批求和、求平均：可以先合并输入

把 $\mathbf{z}$ 的分量全部加起来，由点积的分配律（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5）：

$$\sum_{i=1}^{N} z_i = \sum_{i=1}^{N} \mathbf{x}_i\cdot\mathbf{w} = \Big(\sum_{i=1}^{N} \mathbf{x}_i\Big)\cdot\mathbf{w}, \qquad \bar{z} = \frac{1}{N}\sum_{i=1}^{N} z_i = \bar{\mathbf{x}}\cdot\mathbf{w}$$

* **输出的平均 = 平均输入的输出**：$\bar{\mathbf{x}}$ 是批中样本的平均（逐分量平均）。先平均再做一次点积，与先做 $N$ 次点积再平均，结果相同。
* **可以用来校验**：$\sum_i \mathbf{x}_i$ 就是 $\mathbf{X}$ 的各列之和。用一次点积 $(\text{列和})\cdot\mathbf{w}$ 就能检查 $N$ 个输出之和是否正确（Step 7）。
* **只对线性运算成立**：先过激活函数再平均，与先平均再过激活函数，一般不相等。例如对 $-2$ 与 $2$ 两个值，先 ReLU 再平均得 $(0 + 2)/2 = 1$，先平均再 ReLU 得 $\operatorname{ReLU}(0) = 0$。方差也不能这样交换：$\mathbf{z}$ 的方差还取决于各特征之间的协方差（后续章节）。

---

## 数学符号说明 (Notation)

- **权重向量 (Weight Vector)**: $\mathbf{w} = [w_1, \ldots, w_n]^T \in \mathbb{R}^n$，被批中所有样本共享，本题 $n = 3$
- **输入样本 (Input Samples)**: $\mathbf{x}_1, \ldots, \mathbf{x}_N \in \mathbb{R}^n$，本题 $N = 4$
- **批量输入矩阵 (Batch Input Matrix)**: $\mathbf{X} \in \mathbb{R}^{N \times n}$，第 $i$ 行 $\mathbf{X}_{i,:} = \mathbf{x}_i^T$，第 $j$ 列 $\mathbf{X}_{:,j}$ 是第 $j$ 个特征在整批上的取值（[Problem 18](./18-dot-product-in-a-single-neuron.md)）
- **批量输出 (Batch Output)**: $\mathbf{z} = \mathbf{X}\mathbf{w} \in \mathbb{R}^N$，$z_i = \mathbf{x}_i\cdot\mathbf{w}$
- **转置 (Transpose)**: $\mathbf{X}^T$ 把行与列互换（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）；$\mathbf{X}^T\mathbf{e}$ 是以 $e_i$ 为系数、对 $\mathbf{X}$ 各行的线性组合
- **全 $1$ 向量**: $\mathbf{1} = [1, \ldots, 1]$；$\mathbf{1}^T\mathbf{X}$ 是 $\mathbf{X}$ 的各列之和（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）
- **批均值 (Batch Mean)**: $\bar{\mathbf{x}} = \frac{1}{N}\sum_i \mathbf{x}_i$，$\bar{z} = \frac{1}{N}\sum_i z_i$
- **模长、余弦、标量投影**: $\|\mathbf{x}\|$、$\cos\theta = \dfrac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|}$、$\operatorname{comp}_{\mathbf{w}}(\mathbf{x}) = \mathbf{x}\cdot\mathbf{w}/\|\mathbf{w}\|$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)、[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)、[Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)）
- **偏置与激活 (Step 9)**: $b \in \mathbb{R}$，$\sigma(z) = 1/(1 + e^{-z})$，$\operatorname{ReLU}(z) = \max(z, 0)$（[Problem 18](./18-dot-product-in-a-single-neuron.md)）
- **训练相关（AI 拓展 §3）**: 目标值 $\mathbf{t} \in \mathbb{R}^N$，误差 $\mathbf{e} = \mathbf{z} - \mathbf{t}$，损失 $L$ 对 $\mathbf{w}$ 的梯度 $\nabla_{\mathbf{w}}L$

---

## 实践练习 (Problem 22)

### 对一批输入计算点积 (Batch Dot Product Across Four Inputs)

**难度等级**: Intermediate (中级)  
**核心概念**: 把同一个权重向量同时作用于多个输入 (Applying the same weight vector to multiple inputs simultaneously)

#### 问题描述 (Problem Statement)

一个权重向量 $\mathbf{w} = [0.5, -0.3, 0.8]$ 被一批四个输入样本共享。对批中的每个输入计算 $\mathbf{x}_i\cdot\mathbf{w}$，并把四个结果写成一次矩阵乘向量 $\mathbf{z} = \mathbf{X}\mathbf{w}$。

#### 给定数值 (Given Values)

$$\mathbf{w} = \begin{bmatrix} 0.5 \\ -0.3 \\ 0.8 \end{bmatrix}, \quad \mathbf{x}_1 = \begin{bmatrix} 2 \\ 1 \\ 3 \end{bmatrix}, \quad \mathbf{x}_2 = \begin{bmatrix} 1 \\ -1 \\ 2 \end{bmatrix}, \quad \mathbf{x}_3 = \begin{bmatrix} 0 \\ 4 \\ -1 \end{bmatrix}, \quad \mathbf{x}_4 = \begin{bmatrix} 3 \\ 2 \\ 1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “被一批四个输入样本共享” | 四次点积用的是同一个 $\mathbf{w}$；参数只有 $3$ 个，与批中有多少样本无关 | 每一步都用同一个 $\mathbf{w}$ |
| “对每个输入计算 $\mathbf{x}_i\cdot\mathbf{w}$” | $N = 4$ 次 $3$ 维点积 | 对应相乘、再求和（Step 1–4） |
| “写成矩阵乘向量” | 把 $\mathbf{x}_i$ 按行叠成 $\mathbf{X}$，$z_i$ 是第 $i$ 行与 $\mathbf{w}$ 的点积 | 拼成 $\mathbf{z}$（Step 5），再按列视角复算、用列和校验（Step 6–7） |
| “同时作用” | 数学上，$z_i$ 只依赖第 $i$ 行，$4$ 次点积互不等待；硬件上，$\mathbf{w}$ 读一次、用 $4$ 次 | 概念入门 §2；为什么快、何时不再独立，见 AI 拓展 §1–§3 |

#### 计算示意图 (Computation Diagram)

```text
            X (4 x 3)              w (3)         z = Xw (4)
        +----------------+       +------+        +------+
   x1   |  2    1    3   |       |  0.5 |        |  3.1 |   第 1 行 · w
   x2   |  1   -1    2   |   @   | -0.3 |   =    |  2.4 |   第 2 行 · w
   x3   |  0    4   -1   |       |  0.8 |        | -2.0 |   第 3 行 · w
   x4   |  3    2    1   |       +------+        |  1.7 |   第 4 行 · w
        +----------------+                       +------+
          f1   f2   f3                                        每列是一个特征
```

* **行视角**：每一行与同一个 $\mathbf{w}$ 做一次点积，得到 $\mathbf{z}$ 中同一行的数（Step 1–5）。
* **列视角**：$f_1$、$f_2$、$f_3$ 三列分别乘以 $w_1$、$w_2$、$w_3$，再相加（Step 6）。
* $\mathbf{w}$ 的每个分量都要用 $4$ 次，一行一次：$3$ 个参数参与了 $12$ 次乘法。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: $\mathbf{x}_1\cdot\mathbf{w}$**

$$\mathbf{x}_1\cdot\mathbf{w} = 2 \times 0.5 + 1 \times (-0.3) + 3 \times 0.8 = 1.0 - 0.3 + 2.4 = 3.1$$

**Step 2: $\mathbf{x}_2\cdot\mathbf{w}$**

$$\mathbf{x}_2\cdot\mathbf{w} = 1 \times 0.5 + (-1) \times (-0.3) + 2 \times 0.8 = 0.5 + 0.3 + 1.6 = 2.4$$

第二项是负输入乘负权重，得到**正**贡献 $+0.3$（[Problem 21](./21-dot-product-with-negative-weights.md) AI 拓展 §1）。

**Step 3: $\mathbf{x}_3\cdot\mathbf{w}$**

$$\mathbf{x}_3\cdot\mathbf{w} = 0 \times 0.5 + 4 \times (-0.3) + (-1) \times 0.8 = 0 - 1.2 - 0.8 = -2.0$$

第一个特征为 $0$，$w_1$ 对这个样本不起作用；另外两项都为负，点积为负。

**Step 4: $\mathbf{x}_4\cdot\mathbf{w}$**

$$\mathbf{x}_4\cdot\mathbf{w} = 3 \times 0.5 + 2 \times (-0.3) + 1 \times 0.8 = 1.5 - 0.6 + 0.8 = 1.7$$

**Step 5: 拼成 $\mathbf{z} = \mathbf{X}\mathbf{w}$**

$$\mathbf{z} = \mathbf{X}\mathbf{w} = \begin{bmatrix} 2 & 1 & 3 \\ 1 & -1 & 2 \\ 0 & 4 & -1 \\ 3 & 2 & 1 \end{bmatrix} \begin{bmatrix} 0.5 \\ -0.3 \\ 0.8 \end{bmatrix} = \begin{bmatrix} 3.1 \\ 2.4 \\ -2.0 \\ 1.7 \end{bmatrix}$$

* **形状**：$(4 \times 3)(3) \to (4)$，每个样本一个输出。
* **计算量**：$4$ 次 $3$ 维点积，共 $4 \times 3 = 12$ 次乘法、$4 \times 2 = 8$ 次加法，即 $12$ 次乘加 (MAC)（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2）。
* **逐项一览**：把 Step 1–4 的每一项排成表，行是样本，列是特征：

| 样本 | $x_{i1}w_1$ | $x_{i2}w_2$ | $x_{i3}w_3$ | $z_i$（行和） |
| --- | --- | --- | --- | --- |
| $\mathbf{x}_1$ | $1.0$ | $-0.3$ | $2.4$ | $3.1$ |
| $\mathbf{x}_2$ | $0.5$ | $0.3$ | $1.6$ | $2.4$ |
| $\mathbf{x}_3$ | $0$ | $-1.2$ | $-0.8$ | $-2.0$ |
| $\mathbf{x}_4$ | $1.5$ | $-0.6$ | $0.8$ | $1.7$ |
| 列和 | $3.0$ | $-1.8$ | $4.0$ | $5.2$ |

按行求和是行视角（概念入门 §2），按列看是列视角（概念入门 §3）。右下角的 $5.2$ 既是 $z_i$ 之和，也是三列之和：$3.0 - 1.8 + 4.0 = 5.2$。

**Step 6（补充）: 用列视角再算一遍**

$$\mathbf{X}\mathbf{w} = 0.5\begin{bmatrix} 2 \\ 1 \\ 0 \\ 3 \end{bmatrix} + (-0.3)\begin{bmatrix} 1 \\ -1 \\ 4 \\ 2 \end{bmatrix} + 0.8\begin{bmatrix} 3 \\ 2 \\ -1 \\ 1 \end{bmatrix} = \begin{bmatrix} 1.0 \\ 0.5 \\ 0 \\ 1.5 \end{bmatrix} + \begin{bmatrix} -0.3 \\ 0.3 \\ -1.2 \\ -0.6 \end{bmatrix} + \begin{bmatrix} 2.4 \\ 1.6 \\ -0.8 \\ 0.8 \end{bmatrix} = \begin{bmatrix} 3.1 \\ 2.4 \\ -2.0 \\ 1.7 \end{bmatrix} \;\checkmark$$

三个列向量正是 Step 5 表格的三列。这一次是 $3$ 次“数乘整列”，而不是 $4$ 次点积；乘积还是那 $12$ 个，只是加法的分组方式不同。

**Step 7（补充）: 用列和校验**

由概念入门 §4，四个输出之和应等于“列和向量”与 $\mathbf{w}$ 的点积：

$$\mathbf{1}^T\mathbf{X} = [2 + 1 + 0 + 3,\ 1 - 1 + 4 + 2,\ 3 + 2 - 1 + 1] = [6,\ 6,\ 5]$$

$$[6, 6, 5]\cdot\mathbf{w} = 3.0 - 1.8 + 4.0 = 5.2, \qquad 3.1 + 2.4 - 2.0 + 1.7 = 5.2 \;\checkmark$$

两边各除以 $N = 4$：平均输入 $\bar{\mathbf{x}} = [1.5, 1.5, 1.25]$，$\bar{\mathbf{x}}\cdot\mathbf{w} = 0.75 - 0.45 + 1.0 = 1.3 = \bar{z}$。

这个校验只需要 $1$ 次点积，就能发现 $N$ 个输出中的大多数计算错误：只要某一个 $z_i$ 算错，总和通常就对不上（几个错误恰好相互抵消的情形除外）。在大规模矩阵乘法中，用多算的一行列和来检测硬件错误，称为**基于算法的容错 (Algorithm-Based Fault Tolerance, ABFT)**。

**Step 8（补充）: 解读结果——符号与排序**

$\|\mathbf{w}\| = \sqrt{0.25 + 0.09 + 0.64} = \sqrt{0.98} \approx 0.990$（与 [Problem 18](./18-dot-product-in-a-single-neuron.md) 的权重相同）。

| 样本 | $\lVert\mathbf{x}_i\rVert$ | $z_i = \mathbf{x}_i\cdot\mathbf{w}$ | $\operatorname{comp}_{\mathbf{w}}(\mathbf{x}_i) = z_i/\lVert\mathbf{w}\rVert$ | $\cos\theta_i$ | $\theta_i$ |
| --- | --- | --- | --- | --- | --- |
| $\mathbf{x}_1$ | $\sqrt{14} \approx 3.742$ | $3.1$ | $3.131$ | $0.837$ | $33.18^\circ$ |
| $\mathbf{x}_2$ | $\sqrt{6} \approx 2.449$ | $2.4$ | $2.424$ | $0.990$ | $8.21^\circ$ |
| $\mathbf{x}_3$ | $\sqrt{17} \approx 4.123$ | $-2.0$ | $-2.020$ | $-0.490$ | $119.34^\circ$ |
| $\mathbf{x}_4$ | $\sqrt{14} \approx 3.742$ | $1.7$ | $1.717$ | $0.459$ | $62.68^\circ$ |

以 $\mathbf{x}_1$ 为例：$\cos\theta_1 = 3.1/(3.742 \times 0.990) = 3.1/3.704 \approx 0.837$。

* **符号**：只有 $\mathbf{x}_3$ 的点积为负，它与 $\mathbf{w}$ 成钝角（$119.34^\circ$）；其余三个成锐角（[Problem 17](./17-interpret-dot-product-as-similarity.md)）。
* **共享向量的长度不影响排序**：所有 $z_i$ 都除以同一个 $\|\mathbf{w}\|$ 得到投影，所以按 $z_i$ 排序与按 $\mathbf{w}$ 方向上的投影排序完全一致：$\mathbf{x}_1 > \mathbf{x}_2 > \mathbf{x}_4 > \mathbf{x}_3$。把 $\mathbf{w}$ 放大或缩小，所有输出按同一比例变化，排序不变。反过来，同一个输入与多个权重向量比较时，输入的长度不影响排序，各个权重的长度会（[Problem 24](./24-compare-two-dot-products-choose-larger.md) 概念入门 §1）。
* **样本自己的长度会影响排序**：按余弦（方向）排序是 $\mathbf{x}_2 > \mathbf{x}_1 > \mathbf{x}_4 > \mathbf{x}_3$。$\mathbf{x}_2$ 的方向几乎与 $\mathbf{w}$ 一致（$8.21^\circ$），但它最短，点积反而排在 $\mathbf{x}_1$ 之后（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §1，[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §1）。
* **长度相同的样本之间，两种排序一致**：$\mathbf{x}_1$ 与 $\mathbf{x}_4$ 的长度都是 $\sqrt{14}$，点积 $3.1 > 1.7$ 与余弦 $0.837 > 0.459$ 给出同样的先后。

**Step 9（补充）: 加上偏置与激活，完成整批的前向计算**

沿用 [Problem 18](./18-dot-product-in-a-single-neuron.md) 的偏置 $b = 0.5$。偏置对每个样本只加一次，广播 (Broadcasting) 到 $\mathbf{z}$ 的每个分量；激活函数逐元素作用：

$$\mathbf{z} + b = \begin{bmatrix} 3.6 \\ 2.9 \\ -1.5 \\ 2.2 \end{bmatrix}, \qquad \operatorname{ReLU}(\mathbf{z} + b) = \begin{bmatrix} 3.6 \\ 2.9 \\ 0 \\ 2.2 \end{bmatrix}, \qquad \sigma(\mathbf{z} + b) \approx \begin{bmatrix} 0.9734 \\ 0.9478 \\ 0.1824 \\ 0.9002 \end{bmatrix}$$

以 $\mathbf{x}_3$ 为例：$\sigma(-1.5) = 1/(1 + e^{1.5}) = 1/(1 + 4.4817) \approx 0.1824$。偏置与激活函数也都是逐个样本计算的，所以到这里为止，每个样本的输出仍然只取决于它自己。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 批量为什么快：$\mathbf{w}$ 只读一次，用 $N$ 次

“样本之间互不依赖”只说明可以并行，并不足以说明批量计算更快。

* **一次点积内部本来就能并行**：$n$ 次乘法互不依赖，可以同时做；求和可以两两相加，$n$ 个数只需约 $\log_2 n$ 轮。所以即使只有一个样本，GPU 也有大量可以并行的工作。
* **真正的瓶颈常常是读内存**：计算之前，权重和输入必须先从显存搬到计算单元。只算一个样本时，每读进来一个权重，只做 $1$ 次乘加就用完了；一批 $N$ 个样本共享 $\mathbf{w}$，读一次就能做 $N$ 次乘加。本题中 $3$ 个权重读一次，用在了 $12$ 次乘法中。每读取 $1$ 字节数据所做的浮点运算次数称为**算术强度 (Arithmetic Intensity)**，批量计算让它大约随 $N$ 线性增长。
* **内存受限与计算受限 (Memory-Bound vs. Compute-Bound)**：以 NVIDIA A100 为例，半精度矩阵运算峰值约 $312$ TFLOPS，显存带宽约 $2.0$ TB/s，两者之比约为 $150$：每读 $1$ 字节至少要做约 $150$ 次运算，计算单元才不会闲着。半精度权重每个占 $2$ 字节，批大小为 $N$ 时每读一个权重做 $N$ 次乘加，即 $2N$ 次浮点运算，算术强度约为 $N$。所以粗略地说，$N$ 小于约 $150$ 时，耗时主要由读权重决定，与 $N$ 关系不大。这种分析方法称为**屋顶线模型 (Roofline Model)**。
* **大模型推理的例子**：LLaMA-7B 除输入嵌入表外约有 $66$ 亿个参与乘加的参数，半精度约 $13$ GB。逐 token 生成时，每一步都要把这些权重读一遍，在 A100（80 GB）上至少需要约 $6.5$ 毫秒；而一个 token 的计算量约 $130$ 亿次浮点运算（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §6 中约 $66$ 亿次乘加），按峰值算力只需约 $0.04$ 毫秒。批大小为 $1$ 时，计算单元绝大部分时间在等数据。把多个请求的 token 放进同一步一起算，权重仍然只读一次，吞吐量几乎随批大小成倍增长。这是 LLM 推理服务要把请求凑成批的原因（以上是不计 KV cache 和注意力计算的粗略估算）。
* **吞吐量不等于延迟 (Throughput vs. Latency)**：批量提高的是单位时间内处理的样本数。单个样本的计算并不会因此变快，还可能要等其他样本凑齐一批。
* **矩阵乘向量与矩阵乘矩阵**：本题一个神经元处理一批是 $\mathbf{X}\mathbf{w}$；一层 $m$ 个神经元处理一批是 $\mathbf{X}\mathbf{W}^T$（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。数值计算库 BLAS 中两者分别叫 GEMV 与 GEMM。只处理一个样本时，一层的计算 $\mathbf{W}\mathbf{x}$ 是 GEMV，权重只用一次；凑成一批就成了 GEMM，同一份权重被每个样本重复使用，GPU 的 Tensor Core 正是为它设计的。

### 2. 前向计算互不影响：哪些操作会把样本耦合起来

概念入门 §2 的“$z_i$ 只依赖第 $i$ 行”，对线性层、逐元素的激活函数（Step 9）、在**每个样本内部**做归一化的 LayerNorm 都成立。这让推理结果不取决于同一批里还有哪些样本（浮点误差除外，见 §5），也让一批可以随意拆分、合并、打乱。

**Batch Normalization 在训练时是例外**。它对每个特征，用**这一批**样本的均值和标准差做标准化（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。把本题的 $\mathbf{z}$ 当作这个特征，忽略 BN 中防止除以 $0$ 的小常数 $\epsilon$ 和可学习的缩放、平移参数：

| 这一批包含 | 批均值 | 批标准差 | $\mathbf{x}_1$ 标准化后的值 |
| --- | --- | --- | --- |
| $\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3, \mathbf{x}_4$ | $1.3$ | $1.969$ | $(3.1 - 1.3)/1.969 \approx 0.914$ |
| $\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_4$ | $2.4$ | $0.5715$ | $(3.1 - 2.4)/0.5715 \approx 1.225$ |
| $\mathbf{x}_1, \mathbf{x}_2$ | $2.75$ | $0.35$ | $(3.1 - 2.75)/0.35 = 1.0$ |

以第一行为例：偏差为 $[1.8, 1.1, -3.3, 0.4]$，平方和 $3.24 + 1.21 + 10.89 + 0.16 = 15.5$，方差 $15.5/4 = 3.875$，标准差 $\sqrt{3.875} \approx 1.969$。

同一个样本 $\mathbf{x}_1$，只因为同批的其他样本不同，标准化后得到了 $0.914$、$1.225$、$1.0$ 三个不同的值。由此带来几个工程上的后果：

* **推理时要切换模式**：推理时 BN 改用训练中累积的滑动平均统计量，每个样本的输出重新变得只取决于它自己。PyTorch 中忘记调用 `model.eval()`，同一张图片的预测就会随同批图片变化。
* **批太小时统计量不可靠**：只有两个样本时，标准化后的值总是 $\pm 1$（上表第三行），几乎不携带信息。
* **LayerNorm 不受批的影响**：它在每个样本内部、沿特征维度做标准化，训练和推理的计算完全相同。LayerNorm 论文 (Ba et al., 2016) 提出它的动机之一，正是摆脱 BN 对批大小的依赖；Transformer 也使用 LayerNorm 或 RMSNorm，而不是 BN。
* **注意力混合的是同一个序列中的 token，不是批中的样本**：一批序列一起计算时，每个序列只在自己内部做注意力；长度不同的序列补齐后，还要用掩码 (Mask) 挡住补齐的位置。

### 3. 反向汇总：共享的 $\mathbf{w}$ 从整批得到一个梯度

前向计算中样本互不影响，训练中却不是这样：$\mathbf{w}$ 只有一份，每一步更新只能有一个方向，它必须综合整批样本的意见。

用线性回归说明。设四个样本的目标值为 $\mathbf{t} = [3, 2, -2, 2]$，损失为平均平方误差的一半：

$$L = \frac{1}{2N}\sum_{i=1}^{N}(z_i - t_i)^2, \qquad \mathbf{e} = \mathbf{z} - \mathbf{t} = [0.1,\ 0.4,\ 0,\ -0.3]$$

**梯度从哪里来**：把 $\mathbf{w}$ 改动一个很小的 $\Delta\mathbf{w}$，由分配律，$z_i$ 改变 $\mathbf{x}_i\cdot\Delta\mathbf{w}$；$\tfrac{1}{2}e_i^2$ 约改变 $e_i\,(\mathbf{x}_i\cdot\Delta\mathbf{w}) = (e_i\mathbf{x}_i)\cdot\Delta\mathbf{w}$。对整批求平均，$\Delta L \approx \mathbf{g}\cdot\Delta\mathbf{w}$，其中

$$\mathbf{g} = \nabla_{\mathbf{w}}L = \frac{1}{N}\sum_{i=1}^{N} e_i\,\mathbf{x}_i = \frac{1}{N}\mathbf{X}^T\mathbf{e}$$

这个 $\mathbf{g}$ 就是梯度：沿 $-\mathbf{g}$ 走一小步，损失下降最快（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §2）。代入本题的数值：

$$\mathbf{g} = \frac{1}{4}\Big(0.1\,[2, 1, 3] + 0.4\,[1, -1, 2] + 0\,[0, 4, -1] - 0.3\,[3, 2, 1]\Big) = \frac{1}{4}[-0.3,\ -0.9,\ 0.8] = [-0.075,\ -0.225,\ 0.2]$$

以第一个分量为例：$0.1 \times 2 + 0.4 \times 1 + 0 \times 0 - 0.3 \times 3 = 0.2 + 0.4 - 0.9 = -0.3$。

* **每个样本按自己的误差“投票”**：梯度是各行 $\mathbf{x}_i$ 的加权和，权重是误差 $e_i$。$\mathbf{x}_3$ 的预测恰好等于目标（$e_3 = 0$），对这一步的更新没有贡献；$\mathbf{x}_2$ 误差最大，贡献最大。
* **前向用 $\mathbf{X}$，反向用 $\mathbf{X}^T$**：前向是 $\mathbf{X}$ 的各行分别与 $\mathbf{w}$ 做点积（行视角）；反向是把 $\mathbf{X}$ 的各行按 $e_i$ 加权求和，等价地说，$\mathbf{g}$ 的第 $j$ 个分量是第 $j$ 列 $\mathbf{X}_{:,j}$ 与 $\mathbf{e}$ 的点积除以 $N$（列视角）。
* **数据并行 (Data Parallelism)**：把一批样本平均分到 $K$ 块 GPU 上，每块 GPU 持有一份相同的 $\mathbf{w}$。前向计算按行切分，GPU 之间不需要通信（概念入门 §2）；反向时，$\mathbf{X}^T\mathbf{e}$ 等于各块 GPU 上子批次的 $\mathbf{X}_k^T\mathbf{e}_k$ 之和，所以要做一次 all-reduce，把各块的梯度加起来，再让所有 GPU 用同一个梯度更新。用了 BN 的模型，各块 GPU 默认只用本地的子批次计算统计量，需要跨卡统一时要改用 SyncBatchNorm。
* **为什么用一批而不是一个样本更新**：$\mathbf{g}$ 是整批的平均，比单个样本的梯度更稳定；批越大，这个平均越接近在整个数据集上算出的梯度。

### 4. 同一个形状，不同的角色：$\mathbf{X}\mathbf{w}$ 在网络中出现在哪里

“一个共享的向量，与很多行分别做点积”在网络中反复出现，只是哪个是参数、哪个是数据各不相同：

| 场景 | 共享的向量 | 叠成矩阵的行 | 每行得到 |
| --- | --- | --- | --- |
| 一个神经元处理一批样本（本题） | 权重 $\mathbf{w}$（参数） | 批中各样本 $\mathbf{x}_i$ | 该样本的预激活值 |
| Transformer 中的线性层 | 权重（参数） | 批中所有序列的所有 token | 该 token 的输出 |
| 注意力打分 | 一个 query $\mathbf{q}$（数据） | 同一序列中各个 key $\mathbf{k}_t$ | 该 key 的分数 |
| 向量检索 | 查询的嵌入（数据） | 库中各文档的嵌入 | 该文档的相关度 |
| 语言模型的输出层 | 最后的隐藏向量 $\mathbf{h}$（数据） | unembedding 矩阵的各行，每个词一行 | 该词的 logit |

* **token 也是“行”**：Transformer 的线性层作用在最后一个维度上。形状为 $(B, T, d)$ 的输入（$B$ 个序列，每个 $T$ 个 token）被当作 $B \cdot T$ 行的一批，同一份权重作用于每个位置。这与 CNN 中同一个卷积核在每个位置上共用（[CNN 入门](../ai-primers/convolutional-neural-networks.md)）是同一个思路，参数量与序列长度无关。
* **Step 8 的结论在检索中的含义**：对同一个查询，把查询向量归一化只是让所有分数除以同一个数，排序不变；把文档向量归一化，则会改变排序。所以最大内积搜索与余弦检索的区别，只来自文档向量的长度（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §1）。
* **注意力中的缩放**：所有分数同除以 $\sqrt{d_k}$，排序同样不变，变的是 Softmax 之后权重分布的尖锐程度（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。

### 5. 代码实现与数值细节

```python
import numpy as np

w = np.array([0.5, -0.3, 0.8])
X = np.array([[2.0,  1.0,  3.0],
              [1.0, -1.0,  2.0],
              [0.0,  4.0, -1.0],
              [3.0,  2.0,  1.0]])

z_loop = np.array([x @ w for x in X])   # 逐个样本：4 次点积
z = X @ w                               # 一次矩阵乘向量
print(z)                                # [ 3.1  2.4 -2.   1.7]
print(np.allclose(z, z_loop))           # True
print(z[0])                             # 3.1000000000000005

print((X * w).shape)                    # (4, 3)：逐元素相乘，还没有求和
print((X * w).sum(axis=1))              # [ 3.1  2.4 -2.   1.7]
print(np.einsum('ij,j->i', X, w))       # 同上：按下标写明“对 j 求和”

X3 = X[:3]                              # 只取 3 个样本：X3 恰好是方阵
print(X3 @ w)                           # [ 3.1  2.4 -2. ]
print(X3.T @ w)                         # [0.7 4.  0.1]  方向错了，却不报错

print(z.sum(), X.sum(axis=0) @ w)       # 5.200000000000001 5.2
print(z.sum() == X.sum(axis=0) @ w)     # False
print(np.isclose(z.sum(), X.sum(axis=0) @ w))  # True

t = np.array([3.0, 2.0, -2.0, 2.0])
e = z - t                               # [ 0.1  0.4  0.  -0.3]
grad = X.T @ e / len(X)                 # [-0.075 -0.225  0.2  ]：AI 拓展 §3
```

* **`X * w` 不是批量点积**：它把 $\mathbf{w}$ 广播到每一行、逐元素相乘，得到 Step 5 表格中的 $4 \times 3$ 个乘积，还差按行求和这一步。
* **方阵会掩盖转置错误**：`X @ w` 要求 `X` 的列数等于 `w` 的长度，$4 \times 3$ 写反了会直接报错。但批大小恰好等于特征数时（$3 \times 3$），`X3.T @ w` 也能运行，算的却是“每个特征列与 $\mathbf{w}$ 的点积”，没有任何意义。写测试时，让批大小与特征数取不同的值，或者显式检查形状。
* **PyTorch 的形状**：`nn.Linear(3, 1, bias=False)` 作用在形状为 `(4, 3)` 的输入上，输出形状是 `(4, 1)` 而不是 `(4,)`，需要时用 `squeeze(-1)` 去掉最后一维。
* **数学上相等，浮点数上不一定逐位相等**：`z.sum()` 与 `X.sum(axis=0) @ w` 在数学上都等于 $5.2$（Step 7），但两者的加法顺序不同，结果差在最后一位。浮点加法不满足结合律：`(0.1 + 0.2) + 0.3` 得到 `0.6000000000000001`，`0.1 + (0.2 + 0.3)` 得到 `0.6`。打印出的 `3.1` 实际是 `3.1000000000000005`，只是 NumPy 显示时做了舍入。比较时用 `np.allclose` 或 `np.isclose`，不要用 `==`。
* **批量不变性 (Batch Invariance)**：GPU 上的矩阵乘法库会根据矩阵形状选择不同的分块和求和顺序。所以同一个样本，单独计算和放在不同大小的批里计算，结果可能在最后几位不同。概念入门 §2 中“$z_i$ 只依赖第 $i$ 行”在数学上成立，在浮点数上却不一定逐位成立。Thinking Machines Lab 在 2025 年的文章 *Defeating Nondeterminism in LLM Inference* 中指出，这是温度为 $0$ 时 LLM 推理服务仍然输出不一致的主要原因：服务器负载不同，批大小就不同。需要逐位可复现的场景，要使用专门保证批量不变性的计算核。

### 6. 常见误区 (Common Pitfalls)

* **以为批中的样本在训练中也完全独立**：前向的线性层里互不影响，但共享 $\mathbf{w}$ 的梯度是整批的加权和（§3），训练模式下的 BN 还会让同批样本在前向中相互影响（§2）。
* **把批量的速度优势只归因于“可以并行”**：一次点积内部本来就能并行。批量的主要收益是 $\mathbf{w}$ 读一次、用 $N$ 次，提高了算术强度（§1）。
* **以为批越大，单个样本算得越快**：批量提高的是吞吐量，不是单个样本的延迟（§1）。
* **以为点积最大的样本就是方向最一致的样本**：$\mathbf{x}_1$ 的点积最大，但方向最接近 $\mathbf{w}$ 的是 $\mathbf{x}_2$（Step 8）。只有样本长度相同时，两种排序才一致。
* **以为对平均输入做一次前向，就等于对整批前向后求平均**：只对线性部分成立（Step 7）；激活函数之后一般不成立（概念入门 §4）。
* **用 `X * w` 代替 `X @ w`，或者在方阵上转置弄反了**：前者忘了求和，后者不报错但结果没有意义（§5）。
* **推理时忘记把 BN 切换到推理模式**：同一个输入的输出会随同批的其他输入变化（§2）。
* **用 `==` 比较批量计算与逐个计算的结果**：加法顺序不同，浮点结果可能差在最后几位（§5）。

### 7. 术语加油站 (Terminology Glossary)

* **批 / 小批量 (Batch / Mini-batch)**：一次前向计算中一起处理的一组样本；训练时每一步只取数据集中的一小批来计算梯度。
* **批量输入矩阵 (Batch Input Matrix)**：把 $N$ 个样本按行叠成的 $\mathbf{X} \in \mathbb{R}^{N \times n}$，行是样本，列是特征。
* **行视角 / 列视角 (Row View / Column View)**：矩阵乘向量的两种读法：$z_i$ 是第 $i$ 行与 $\mathbf{w}$ 的点积；$\mathbf{X}\mathbf{w}$ 是以 $w_j$ 为系数、对各列的线性组合。
* **置换等变 (Permutation Equivariance)**：把输入的行重新排列，输出按同样的方式重新排列。
* **基于算法的容错 (Algorithm-Based Fault Tolerance, ABFT)**：利用 $\mathbf{1}^T(\mathbf{X}\mathbf{w}) = (\mathbf{1}^T\mathbf{X})\mathbf{w}$ 这类恒等式，用很少的额外计算检测矩阵运算中的错误。
* **算术强度 (Arithmetic Intensity)**：每从内存读取 $1$ 字节数据所做的浮点运算次数；共享权重的批量计算让它随批大小增长。
* **内存受限 / 计算受限 (Memory-Bound / Compute-Bound)**：耗时主要由读写数据决定 / 由计算量决定。屋顶线模型 (Roofline Model) 用算术强度区分两者。
* **吞吐量 / 延迟 (Throughput / Latency)**：单位时间内处理的样本数 / 单个样本从输入到输出的耗时。
* **数据并行 (Data Parallelism)**：把一批样本分给多块 GPU，各自前向与反向，再把梯度加起来统一更新。
* **批量不变性 (Batch Invariance)**：同一个样本的计算结果不随批大小、同批的其他样本而改变；数学上的线性层满足它，浮点实现则不一定。
* **GEMV / GEMM**：BLAS 中矩阵乘向量 / 矩阵乘矩阵的例程名。
* **all-reduce**：多个设备各持有一个数组，运算结束后每个设备都得到所有数组之和（或其他归约结果）。

---

> **核心要点 (Key Takeaway)**:  
> **同一个 $\mathbf{w} = [0.5, -0.3, 0.8]$ 与四个输入分别做点积，得到 $\mathbf{z} = \mathbf{X}\mathbf{w} = [3.1, 2.4, -2.0, 1.7]$：第 $i$ 个输出是 $\mathbf{X}$ 的第 $i$ 行与 $\mathbf{w}$ 的点积，只取决于这一行。按列看，$\mathbf{X}\mathbf{w} = 0.5\,\mathbf{X}_{:,1} - 0.3\,\mathbf{X}_{:,2} + 0.8\,\mathbf{X}_{:,3}$，结果相同；列和校验 $[6, 6, 5]\cdot\mathbf{w} = 5.2 = 3.1 + 2.4 - 2.0 + 1.7$ 也吻合。**
>
> 在线性层、激活函数和 LayerNorm 中，批中的样本在前向计算里互不影响，所以一批可以随意拆分、打乱、分到多块 GPU 上。但这种独立有边界：训练时共享的 $\mathbf{w}$ 只得到一个梯度 $\frac{1}{N}\mathbf{X}^T\mathbf{e}$，它是整批样本按误差加权的和；训练模式下的 Batch Normalization 用批统计量做标准化，让同一个样本的输出随同批样本变化；浮点实现中，结果的最后几位还可能随批大小变化。批量在 GPU 上快，主要不是因为样本可以并行（一次点积内部本来就能并行），而是因为 $\mathbf{w}$ 读一次就能用 $N$ 次：只处理一个样本的矩阵乘向量通常受限于内存带宽，凑成一批之后才能让计算单元忙起来。
