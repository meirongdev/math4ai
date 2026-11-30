# 向量投影与正交分解：从信号提取到注意力相关性 (Vector Projection and Orthogonal Decomposition: From Signal Extraction to Attention Relevance)

在 [Problem 3](./03-vector-subtraction-measuring-displacement.md) 和 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 中，我们分别学会了用向量减法衡量差异、用点积与夹角衡量相似度。现在，我们将这两者结合起来，回答一个机器学习中最为核心的问题：

**“给定一个复杂信号 $\mathbf{a}$，其中有多少成分沿着目标方向 $\mathbf{b}$ 分布，又有多少成分是与之完全无关的？”**

回答这个问题所需的数学工具就是**向量投影 (Vector Projection)** 与**正交分解 (Orthogonal Decomposition)**。它是线性回归、主成分分析 (PCA) 降维以及 Transformer 注意力相关性计算背后的共同几何语言。

---

## 核心概念入门 (Conceptual Bridge)

在做题之前，只需用“阳光与影子”的比喻掌握理解本题所需的两个核心概念：

### 1. 什么是向量投影 (Vector Projection)？—— “阳光下的影子”
想象正午的阳光从正上方垂直照射下来，地面方向代表向量 $\mathbf{b}$，一根斜插在原点的木棍代表向量 $\mathbf{a}$：
* **标量投影 (Scalar Projection, $\operatorname{comp}_{\mathbf{b}}(\mathbf{a})$)**：木棍在地面上投出的**影子的有符号长度**（一个标量数字）。如果影子朝向 $\mathbf{b}$ 的正方向为正数，朝向反方向为负数，木棍垂直于地面时影子长度为 $0$。
* **向量投影 (Vector Projection, $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$)**：不仅知道影子多长，还赋予它沿 $\mathbf{b}$ 的方向，得到地面上的**影子向量本身**。它代表了 $\mathbf{a}$ 中“与 $\mathbf{b}$ 方向一致（相关）”的那部分信号。

### 2. 什么是残差 (Residual)？—— “投影没能捕捉的剩余部分”
从原始木棍 $\mathbf{a}$ 中减去地上的影子 $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$，剩下的就是木棍顶端垂直向下到地面的高度向量 $\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a})$：
* 它在数学上严格**垂直/正交 (Perpendicular / Orthogonal)** 于地面 $\mathbf{b}$；
* 它代表了 $\mathbf{a}$ 中**完全无法用 $\mathbf{b}$ 解释的独立分量**。于是任何信号都被完美拆解为两项正交之和：$\mathbf{a} = \text{相关投影} + \text{无关残差}$。

---

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$（$\mathbf{a}$ 为待分解的输入向量，$\mathbf{b}$ 为非零目标方向向量 $\mathbf{b} \neq \mathbf{0}$）
- **单位方向向量 (Unit Direction Vector)**: $\mathbf{\hat{u}}_b = \frac{\mathbf{b}}{\|\mathbf{b}\|_2}$，表示 $\mathbf{b}$ 的纯方向（见 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）
- **标量投影 (Scalar Projection / Component)**: $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2} = \mathbf{a} \cdot \mathbf{\hat{u}}_b$，$\mathbf{a}$ 在 $\mathbf{b}$ 方向上的有符号投影长度
- **向量投影 (Vector Projection)**: $\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \operatorname{comp}_{\mathbf{b}}(\mathbf{a})\,\mathbf{\hat{u}}_b = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2^2}\,\mathbf{b}$，沿 $\mathbf{b}$ 方向的投影向量
- **残差向量 (Residual Vector)**: $\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a})$，与 $\mathbf{b}$ 正交（$\mathbf{r} \cdot \mathbf{b} = 0$）的剩余向量

---

## 实践练习 (Problem 11)

### 计算向量投影与正交残差 (Compute Vector Projection and Orthogonal Residual)

**难度等级**: Intermediate (中级)  
**核心概念**: 将一个向量投影到另一个向量以分解信号 (Projecting one vector onto another to decompose signals)

#### 问题描述 (Problem Statement)

给定两个二维向量 $\mathbf{a} = [4, 3]$ 和 $\mathbf{b} = [1, 0]$：
1. 计算 $\mathbf{a}$ 在 $\mathbf{b}$ 上的**标量投影 (Scalar Projection)** $\operatorname{comp}_{\mathbf{b}}(\mathbf{a})$。
2. 计算 $\mathbf{a}$ 在 $\mathbf{b}$ 上的**向量投影 (Vector Projection)** $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$。
3. 计算**残差向量 (Residual)** $\mathbf{r}$，并验证它与 $\mathbf{b}$ 的几何关系。

#### 给定数值 (Given Values)

$$\mathbf{a} = \begin{bmatrix} 4 \\ 3 \end{bmatrix}, \quad \mathbf{b} = \begin{bmatrix} 1 \\ 0 \end{bmatrix}$$

#### 几何示意图 (2D Projection Diagram)

```text
      Y
      ^
    3 +                  * a = [4, 3]
      |               .  |
      |            .     |
      |         .        | r = [0, 3] (残差: 垂直于 b)
      |      .           |
      |   .              | (90° 直角)
    0 +--*---------------+-------> X
      O  b=[1,0]      proj=[4, 0]
      |<---------------->|  标量投影 = 4
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算标量投影 $\operatorname{comp}_{\mathbf{b}}(\mathbf{a})$**

标量投影的公式是点积除以目标向量的模长（本质上是 $\mathbf{a}$ 与 $\mathbf{b}$ 的单位方向向量做点积）：

1. 计算点积：$\mathbf{a} \cdot \mathbf{b} = (4 \times 1) + (3 \times 0) = 4$
2. 计算 $\mathbf{b}$ 的模长：$\|\mathbf{b}\|_2 = \sqrt{1^2 + 0^2} = 1$
3. 计算标量投影：

$$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2} = \frac{4}{1} = 4$$

这说明 $\mathbf{a}$ 沿着 $\mathbf{b}$ 方向投出的“影子”长度为 $4$。

**Step 2: 计算向量投影 $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$**

将标量投影乘以 $\mathbf{b}$ 的**单位方向向量** $\mathbf{\hat{u}}_b = \frac{\mathbf{b}}{\|\mathbf{b}\|_2}$：

由于本题中 $\|\mathbf{b}\|_2 = 1$，因此 $\mathbf{b}$ 本身就已经是单位向量（$\mathbf{\hat{u}}_b = [1, 0]$）：

$$\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \operatorname{comp}_{\mathbf{b}}(\mathbf{a}) \cdot \mathbf{\hat{u}}_b = 4 \cdot \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}$$

> **通用公式提醒（避坑指南）**：本题因为 $\mathbf{b}=[1,0]$ 恰好长度为 $1$，直接乘以 $\mathbf{b}$ 即可。但如果题目给的不是单位向量（例如 $\mathbf{b}=[2,0]$），务必使用通用公式：
> $$\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \left(\frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2}\right) \frac{\mathbf{b}}{\|\mathbf{b}\|_2} = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2^2}\,\mathbf{b}$$
> 除以 $\|\mathbf{b}\|_2^2$ 能确保投影结果只取决于 $\mathbf{b}$ 的**方向**，而不会被 $\mathbf{b}$ 自身的长度放大或缩小（如用 $\mathbf{b}=[2,0]$ 验证，$\frac{4 \times 2}{2^2}[2,0] = [4,0]$，影子依然不变！）。

**Step 3: 计算残差向量 $\mathbf{r}$ (Compute the Residual)**

根据向量减法（见 [Problem 3](./03-vector-subtraction-measuring-displacement.md)），从原向量 $\mathbf{a}$ 中减去投影部分：

$$\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \begin{bmatrix} 4 \\ 3 \end{bmatrix} - \begin{bmatrix} 4 \\ 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}$$

**Step 4: 验证正交性与信号完整分解 (Verify Orthogonality)**

1. **正交性验证（点积是否为 $0$）**：
   $$\mathbf{r} \cdot \mathbf{b} = (0 \times 1) + (3 \times 0) = 0 \quad \checkmark$$
   点积为 $0$ 证明残差向量 $\mathbf{r} = [0, 3]$ **严格垂直（正交）于 $\mathbf{b}$**——它是 $\mathbf{a}$ 中完全没有被 $\mathbf{b}$ 方向所捕捉到的剩余部分。这里的“互不重叠”是几何意义上的，不是统计意义上的“独立”。
2. **勾股定理能量守恒验证**：
   $$\|\mathbf{a}\|_2^2 = 4^2 + 3^2 = 25$$
   $$\|\operatorname{proj}_{\mathbf{b}}(\mathbf{a})\|_2^2 + \|\mathbf{r}\|_2^2 = 4^2 + 3^2 = 16 + 9 = 25 \quad \checkmark$$
   平方长度能直接相加，是因为投影与残差正交：展开 $\|\operatorname{proj} + \mathbf{r}\|^2$ 时，交叉项 $2\,\operatorname{proj}\cdot\mathbf{r}$ 为 $0$。[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) 用同样的 $[4, 0]$ 与 $[0, 3]$ 反过来把两部分拼成 $[4, 3]$，并说明不正交时等式为什么不成立。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

掌握了三维以内“影子 + 残差”的分解直觉后，我们来看这一几何操作在现代机器学习与大模型中扮演的三大关键角色：

### 1. 注意力机制 (Attention) 中的投影视角
在 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 中我们看到注意力计算 $\mathbf{q} \cdot \mathbf{k}$。从向量投影的视角重新审视它：

$$\mathbf{q} \cdot \mathbf{k} = \|\mathbf{k}\|_2 \cdot \operatorname{comp}_{\mathbf{k}}(\mathbf{q})$$

* **相关性度量**：给定一个 Key 向量 $\mathbf{k}$，Query 向量 $\mathbf{q}$ 在 $\mathbf{k}$ 方向上的**标量投影越大**，点积得分就越高，经过 Softmax 后分配到的注意力权重就越多。
* **方向与符号的含义**：
  * **正投影**：Query 与 Key 语义高度对齐，模型会强烈关注该 Token；
  * **零投影（正交）**：点积得分为 $0$。这只说明在学到的 Query/Key 空间中二者没有线性对齐，并不等于两个 token 毫无关系（正交与“无关”“独立”的区别见 [Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §2）。得分为 $0$ 也不等于权重为 $0$：Softmax 只看分数之间的相对大小，权重取决于其他 Key 的得分（见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §2）；
  * **负投影**：点积为负、得分很低，在 Softmax 指数归一化下获得的权重相对很小（这里的“对立”指在学到的 Query/Key 空间中方向相反，并不一定对应字面上的语义反义）。
* **工程稳健性**：在高维注意力中，工程上常通过 **LayerNorm / QK-Norm** 控制 $\mathbf{q}, \mathbf{k}$ 的模长，并乘以缩放因子 $1/\sqrt{d_k}$ 来抑制高维点积的方差膨胀，防止 Softmax 进入梯度饱和区。

### 2. 经典算法与深度学习中的“残差”哲学
* **线性回归与最小二乘法 (OLS)**：在统计学与机器学习中，已知样本特征矩阵 $\mathbf{X}$ 和目标标签 $\mathbf{y}$。模型寻找最优预测 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$，在几何上等价于**将高维标签向量 $\mathbf{y}$ 正交投影到由特征列张成的子空间上**。因为“点到平面的垂线段最短”，要使平方误差 $\|\mathbf{y} - \hat{\mathbf{y}}\|_2^2$ 最小，误差向量 $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ 必须严格垂直于整个预测平面——它正是正交**残差向量**。
* **ResNet 与 Transformer 的残差连接 (Residual Connection)**：层与层之间的跳跃连接 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$，让网络把主信号 $\mathbf{x}$ 保留下来，只去学习修正或补充的**残差 $F(\mathbf{x})$**。反向传播求导时，其导数形式变为 $\mathbf{I} + \mathbf{J}_F$（标量情形即 $1 + F'(x)$）——即使支路的梯度 $\mathbf{J}_F$ 很小，恒定的单位矩阵项依然像一条直通通道，让误差信号可以不经过 $F$ 直接流回浅层，从而大幅缓解了梯度消失（详见 [Problem 14](./14-add-three-input-feature-vectors.md)）。
* **主成分分析 (PCA)**：面对高维数据，方差越大意味着数据在该方向上铺得越开、保留的个体差异与信息越多（反之若从头顶垂直看人群，所有人高度压缩为一个点，方差极小、信息丢失）。PCA 正是寻找方差最大的几个正交方向（主成分），将样本投影上去完成压缩降维，而丢弃的残差常被视为噪声或次要信息（但低方差方向并不总是无用）。

### 3. 从投影到标准正交基：Gram–Schmidt 正交化 (Gram–Schmidt Orthogonalization)

本题“减去投影、留下残差”的操作不只用来分解信号，还能把**任意一组线性无关的向量**改造成标准正交基。[Problem 13](./13-identify-basis-vectors-in-2d-space.md) 会看到：在斜交（非正交）基下，不能用点积直接读出坐标。Gram–Schmidt（格拉姆-施密特）正交化就是把斜交基“扶正”的标准方法。

以 $\{\mathbf{b}_1, \mathbf{b}_2\} = \{[1, 1],\ [1, 0]\}$ 为例（与 Problem 13 中的斜交基是同一组向量，只是顺序不同）：

1. **第一个向量直接归一化**：$\mathbf{q}_1 = \mathbf{b}_1/\|\mathbf{b}_1\|_2 = [1, 1]/\sqrt{2} \approx [0.7071,\ 0.7071]$。
2. **第二个向量减去它在 $\mathbf{q}_1$ 上的投影**（即本题的残差公式）：$\mathbf{b}_2\cdot\mathbf{q}_1 = 1/\sqrt{2}$，投影为 $(1/\sqrt{2})\,\mathbf{q}_1 = [0.5,\ 0.5]$，残差 $\mathbf{r}_2 = [1, 0] - [0.5, 0.5] = [0.5,\ -0.5]$。验证：$\mathbf{r}_2\cdot\mathbf{q}_1 \approx 0.3536 - 0.3536 = 0$ ✓。
3. **把残差归一化**：$\|\mathbf{r}_2\|_2 = \sqrt{0.5} \approx 0.7071$，$\mathbf{q}_2 = \mathbf{r}_2/\|\mathbf{r}_2\|_2 \approx [0.7071,\ -0.7071]$。

得到的 $\{\mathbf{q}_1, \mathbf{q}_2\}$ 两两正交、各自单位长度，正是 Problem 13 中旋转 $45^\circ$ 的那组标准正交基（$\mathbf{q}_2$ 与那里的 $\mathbf{u}_2$ 只差一个符号）。

* **一般规则**：对第 $k$ 个向量，先减去它在前面所有 $\mathbf{q}_j$ 上的投影，再归一化：
  $$\mathbf{r}_k = \mathbf{b}_k - \sum_{j<k}(\mathbf{b}_k\cdot\mathbf{q}_j)\,\mathbf{q}_j,\qquad \mathbf{q}_k = \frac{\mathbf{r}_k}{\|\mathbf{r}_k\|_2}$$
  若某个 $\mathbf{r}_k = \mathbf{0}$，说明 $\mathbf{b}_k$ 能由前面的向量组合出来，即这组向量线性相关（见 Problem 13），零向量也无法归一化（见 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）。
* **工程对应**：这一过程对应矩阵的 **QR 分解 (QR Decomposition)**；数值计算中常用更稳定的变体（如修正 Gram–Schmidt 或 Householder 变换）。PyTorch 的正交初始化 `torch.nn.init.orthogonal_` 就是对随机矩阵做 QR 分解来得到正交矩阵（见 Problem 13 AI 拓展 §4）。

### 4. 术语加油站 (Terminology Glossary)
* **张成与子空间 (Span & Subspace)**：将几个向量做各种线性组合（伸长、缩短、相加）所能拼出的所有点的集合，称为这组向量**张成 (Span)** 的**子空间 (Subspace)**。例如两个不共线的 3D 向量，能张成三维空间中的一整张二维平面。
* **正交 (Orthogonal) vs. 垂直 (Perpendicular)**：在 2D/3D 空间我们习惯说“垂直（夹角 $90°$）”，推广到 $n$ 维抽象特征空间时无法画直角，数学上统一以 $\mathbf{u} \cdot \mathbf{v} = 0$ 定义为**正交**。
* **用残差消除大模型偏见 / 概念擦除 (Concept Erasure)**：假设在大语言模型的隐藏层表征中，某向量 $\mathbf{a}$ 同时混合了核心语义和某种不需要的特定属性方向 $\mathbf{b}$（例如性别偏见或特定风格方向）。如果我们想保留纯粹语义而抹除属性 $\mathbf{b}$，工程上只需减去投影、保留正交残差：
  $$\mathbf{a}_{\text{clean}} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \mathbf{r}$$
  经过这一步减法，净化后的向量 $\mathbf{a}_{\text{clean}}$ 与 $\mathbf{b}$ 完全正交，沿 $\mathbf{b}$ 方向的**线性**成分被剥离。注意：属性信息可能还分布在其他方向，或以非线性方式编码，所以这只是消除了一个方向上的线性信息，并不等于彻底消除偏见。

---

> **核心要点 (Key Takeaway)**:  
> **向量投影将输入信号正交分解为“沿目标方向的相关分量（投影）”与“完全无关的正交分量（残差）”：$\mathbf{a} = \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) + \mathbf{r}$。**
>
> 在深度学习中，这种分解思想贯穿始终：在注意力机制中，Query 向 Key 方向的投影大小直接决定了相关性与注意力权重分配；在表征学习与线性模型中，投影提取主干信号，而残差则刻画了未被当前特征解释的独立信息或误差。
