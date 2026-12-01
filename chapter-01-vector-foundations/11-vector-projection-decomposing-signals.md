# 向量投影与正交分解：从信号提取到注意力相关性 (Vector Projection and Orthogonal Decomposition: From Signal Extraction to Attention Relevance)

在 [Problem 3](./03-vector-subtraction-measuring-displacement.md) 和 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 中，我们分别用向量减法衡量差异、用点积与夹角衡量相似度。本题把两者结合起来，回答一个问题：

**“给定一个复杂信号 $\mathbf{a}$，其中有多少成分沿着目标方向 $\mathbf{b}$ 分布，又有多少成分与 $\mathbf{b}$ 正交、在 $\mathbf{b}$ 方向上没有分量？”**

所需的工具是**向量投影 (Vector Projection)** 与**正交分解 (Orthogonal Decomposition)**，它们也是线性回归、主成分分析 (PCA) 与注意力打分背后的共同几何语言。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么是向量投影 (Vector Projection)？—— “阳光下的影子”
想象正午的阳光垂直照下，地面方向代表向量 $\mathbf{b}$，一根斜插在原点的木棍代表向量 $\mathbf{a}$：
* **标量投影 (Scalar Projection, $\operatorname{comp}_{\mathbf{b}}(\mathbf{a})$)**：木棍在地面上投出的**影子的有符号长度**（一个标量）：影子朝 $\mathbf{b}$ 的正方向为正，朝反方向为负，木棍垂直于地面时为 $0$。
* **向量投影 (Vector Projection, $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$)**：给影子长度配上 $\mathbf{b}$ 的方向，得到地面上的**影子向量本身**，即 $\mathbf{a}$ 中沿 $\mathbf{b}$ 方向的那部分信号。

### 2. 什么是残差 (Residual)？—— “投影没能捕捉的剩余部分”
从原始木棍 $\mathbf{a}$ 中减去地上的影子 $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$，剩下的就是木棍顶端垂直向下到地面的高度向量 $\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a})$：
* 它**垂直/正交 (Perpendicular / Orthogonal)** 于 $\mathbf{b}$：$\mathbf{r}\cdot\mathbf{b} = 0$（$n$ 维中画不出直角，就用点积为 $0$ 定义正交）；
* 它是 $\mathbf{a}$ 中**无法用 $\mathbf{b}$ 的倍数表示的那部分**。于是任何信号都拆成两项正交之和：$\mathbf{a} = \text{沿 } \mathbf{b} \text{ 的投影} + \text{与 } \mathbf{b} \text{ 正交的残差}$。这里的“正交”是几何意义上的，不表示残差与 $\mathbf{b}$ 在统计或语义上无关。

---

## 数学符号说明 (Notation)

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
    0 +----*-------------+-------> X
      O b=[1,0]     proj=[4, 0]
      |<---------------->|  标量投影 = 4
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算标量投影 $\operatorname{comp}_{\mathbf{b}}(\mathbf{a})$**

标量投影是点积除以目标向量的模长（即 $\mathbf{a}$ 与 $\mathbf{b}$ 的单位方向向量做点积）：

1. 计算点积：$\mathbf{a} \cdot \mathbf{b} = (4 \times 1) + (3 \times 0) = 4$
2. 计算 $\mathbf{b}$ 的模长：$\|\mathbf{b}\|_2 = \sqrt{1^2 + 0^2} = 1$
3. 计算标量投影：

$$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2} = \frac{4}{1} = 4$$

$\mathbf{a}$ 沿 $\mathbf{b}$ 方向的“影子”长度为 $4$。

**Step 2: 计算向量投影 $\operatorname{proj}_{\mathbf{b}}(\mathbf{a})$**

将标量投影乘以 $\mathbf{b}$ 的**单位方向向量** $\mathbf{\hat{u}}_b = \frac{\mathbf{b}}{\|\mathbf{b}\|_2}$。本题 $\|\mathbf{b}\|_2 = 1$，$\mathbf{b}$ 本身就是单位向量：

$$\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \operatorname{comp}_{\mathbf{b}}(\mathbf{a}) \cdot \mathbf{\hat{u}}_b = 4 \cdot \begin{bmatrix} 1 \\ 0 \end{bmatrix} = \begin{bmatrix} 4 \\ 0 \end{bmatrix}$$

> **通用公式**：$\mathbf{b}$ 不是单位向量时（例如 $\mathbf{b}=[2,0]$），不能直接乘以 $\mathbf{b}$，要用：
> $$\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \left(\frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2}\right) \frac{\mathbf{b}}{\|\mathbf{b}\|_2} = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{b}\|_2^2}\,\mathbf{b}$$
> 除以 $\|\mathbf{b}\|_2^2$ 使投影只取决于 $\mathbf{b}$ 的**方向**，不随 $\mathbf{b}$ 的长度变化：$\frac{4 \times 2}{2^2}[2,0] = [4,0]$，影子不变。

**Step 3: 计算残差向量 $\mathbf{r}$ (Compute the Residual)**

根据向量减法（见 [Problem 3](./03-vector-subtraction-measuring-displacement.md)），从原向量 $\mathbf{a}$ 中减去投影部分：

$$\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \begin{bmatrix} 4 \\ 3 \end{bmatrix} - \begin{bmatrix} 4 \\ 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 3 \end{bmatrix}$$

**Step 4: 验证正交性与信号完整分解 (Verify Orthogonality)**

1. **正交性验证（点积是否为 $0$）**：
   $$\mathbf{r} \cdot \mathbf{b} = (0 \times 1) + (3 \times 0) = 0 \quad \checkmark$$
   残差 $\mathbf{r} = [0, 3]$ **正交于 $\mathbf{b}$**：它是 $\mathbf{a}$ 中没有被 $\mathbf{b}$ 方向捕捉到的部分。
2. **勾股定理能量守恒验证**：
   $$\|\mathbf{a}\|_2^2 = 4^2 + 3^2 = 25$$
   $$\|\operatorname{proj}_{\mathbf{b}}(\mathbf{a})\|_2^2 + \|\mathbf{r}\|_2^2 = 4^2 + 3^2 = 16 + 9 = 25 \quad \checkmark$$
   平方长度能直接相加，是因为投影与残差正交：展开 $\|\operatorname{proj} + \mathbf{r}\|^2$ 时，交叉项 $2\,\operatorname{proj}\cdot\mathbf{r}$ 为 $0$。[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) 用同样的 $[4, 0]$ 与 $[0, 3]$ 反过来把两部分拼成 $[4, 3]$，并说明不正交时等式为什么不成立。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 注意力机制 (Attention) 中的投影视角
在 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 中我们看到注意力计算 $\mathbf{q} \cdot \mathbf{k}$。从向量投影的视角重新审视它：

$$\mathbf{q} \cdot \mathbf{k} = \|\mathbf{k}\|_2 \cdot \operatorname{comp}_{\mathbf{k}}(\mathbf{q})$$

* **Softmax**：注意力把 Query 与每个 Key 的点积得分送进 **Softmax**：对每个得分取指数，再除以所有指数之和，得到一组和为 $1$ 的正权重，得分越高权重越大（公式与数值例子见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2）。
* **相关性度量**：对**固定的** Key $\mathbf{k}$，$\mathbf{q}$ 在 $\mathbf{k}$ 方向上的**标量投影越大**，得分越高。但比较不同的 Key 时，得分还要乘以各自的长度 $\|\mathbf{k}\|_2$：投影较小但更长的 Key 可能得分更高。而且权重是相对的，一个 Key 分到多少权重还取决于其他 Key 的得分（Softmax 竞争）。
* **符号的含义**（都是在学到的 Query/Key 空间中而言）：
  * **正投影**：二者方向一致，得分为正；
  * **零投影（正交）**：得分为 $0$，只说明二者没有线性对齐，不等于两个 token 毫无关系（见 [Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §2）；得分为 $0$ 也不等于权重为 $0$，权重取决于与其他得分的相对大小（见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §2）；
  * **负投影**：方向相反、得分低，Softmax 后权重相对很小；方向相反不一定对应字面上的语义反义。

### 2. 经典算法与深度学习中的“残差”哲学
* **线性回归与最小二乘法 (OLS)**：已知特征矩阵 $\mathbf{X}$ 和标签 $\mathbf{y}$，最优预测 $\hat{\mathbf{y}} = \mathbf{X}\mathbf{w}$ 在几何上就是**把 $\mathbf{y}$ 正交投影到特征列张成 (Span) 的子空间 (Subspace) 上**（子空间即特征列所有线性组合的集合）。因为“垂线段最短”，平方误差 $\|\mathbf{y} - \hat{\mathbf{y}}\|_2^2$ 最小时，误差 $\mathbf{e} = \mathbf{y} - \hat{\mathbf{y}}$ 垂直于整个子空间，正是正交**残差向量**。
* **残差连接 (Residual Connection)**：ResNet 与 Transformer 的 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 保留主信号 $\mathbf{x}$，只学习修正量 $F(\mathbf{x})$；这里的“残差”指修正量，并不要求与 $\mathbf{x}$ 正交。它的导数 $\mathbf{I} + \mathbf{J}_F$ 让梯度有一条不经过 $F$ 的直通路径（详见 [Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §1）。
* **主成分分析 (PCA)**：方差越大，数据在该方向上铺得越开、保留的差异越多。PCA 寻找方差最大的几个正交方向（主成分），把样本投影上去完成降维，丢弃的残差常被视为噪声或次要信息（但低方差方向并不总是无用，见 [Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §1）。
* **概念擦除 (Concept Erasure)**：若隐藏表征 $\mathbf{a}$ 混入了不需要的属性方向 $\mathbf{b}$（如性别偏见或某种风格），减去投影、只保留残差 $\mathbf{a}_{\text{clean}} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \mathbf{r}$，就剥离了沿 $\mathbf{b}$ 方向的**线性**成分。属性信息可能还分布在其他方向或以非线性方式编码，所以这只消除了一个方向上的线性信息，不等于彻底消除偏见。

### 3. 从投影到标准正交基：Gram–Schmidt 正交化 (Gram–Schmidt Orthogonalization)

“减去投影、留下残差”还能把**任意一组线性无关的向量**改造成标准正交基。[Problem 13](./13-identify-basis-vectors-in-2d-space.md) 会看到：在斜交（非正交）基下，不能用点积直接读出坐标；Gram–Schmidt（格拉姆-施密特）正交化就是把斜交基“扶正”的标准方法。

以 $\{\mathbf{b}_1, \mathbf{b}_2\} = \{[1, 1],\ [1, 0]\}$ 为例（与 Problem 13 中的斜交基是同一组向量，只是顺序不同）：

1. **第一个向量直接归一化**：$\mathbf{q}_1 = \mathbf{b}_1/\|\mathbf{b}_1\|_2 = [1, 1]/\sqrt{2} \approx [0.7071,\ 0.7071]$。
2. **第二个向量减去它在 $\mathbf{q}_1$ 上的投影**（即本题的残差公式）：$\mathbf{b}_2\cdot\mathbf{q}_1 = 1/\sqrt{2}$，投影为 $(1/\sqrt{2})\,\mathbf{q}_1 = [0.5,\ 0.5]$，残差 $\mathbf{r}_2 = [1, 0] - [0.5, 0.5] = [0.5,\ -0.5]$。验证：$\mathbf{r}_2\cdot\mathbf{q}_1 \approx 0.3536 - 0.3536 = 0$ ✓。
3. **把残差归一化**：$\|\mathbf{r}_2\|_2 = \sqrt{0.5} \approx 0.7071$，$\mathbf{q}_2 = \mathbf{r}_2/\|\mathbf{r}_2\|_2 \approx [0.7071,\ -0.7071]$。

得到的 $\{\mathbf{q}_1, \mathbf{q}_2\}$ 两两正交、各自单位长度，正是 Problem 13 中旋转 $45^\circ$ 的那组标准正交基（$\mathbf{q}_2$ 与那里的 $\mathbf{u}_2$ 只差一个符号）。

* **一般规则**：对第 $k$ 个向量，先减去它在前面所有 $\mathbf{q}_j$ 上的投影，再归一化：
  $$\mathbf{r}_k = \mathbf{b}_k - \sum_{j<k}(\mathbf{b}_k\cdot\mathbf{q}_j)\,\mathbf{q}_j,\qquad \mathbf{q}_k = \frac{\mathbf{r}_k}{\|\mathbf{r}_k\|_2}$$
  若某个 $\mathbf{r}_k = \mathbf{0}$，说明 $\mathbf{b}_k$ 能由前面的向量组合出来，即这组向量线性相关（见 Problem 13），零向量也无法归一化（见 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）。
* **工程对应**：这一过程对应矩阵的 **QR 分解 (QR Decomposition)**；数值计算中常用更稳定的变体（如修正 Gram–Schmidt 或 Householder 变换）。PyTorch 的正交初始化 `torch.nn.init.orthogonal_` 就是对随机矩阵做 QR 分解来得到正交矩阵（见 Problem 13 AI 拓展 §4）。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{a} = [4, 3]$ 在 $\mathbf{b} = [1, 0]$ 上的标量投影为 $4$，向量投影为 $[4, 0]$，残差 $\mathbf{r} = [0, 3]$ 与 $\mathbf{b}$ 正交（$\mathbf{r}\cdot\mathbf{b} = 0$），且 $16 + 9 = 25 = \lVert\mathbf{a}\rVert^2$。**
>
> 投影把信号拆成“沿 $\mathbf{b}$ 的分量”与“与 $\mathbf{b}$ 正交的残差”，这是最小二乘、PCA 与概念擦除的共同工具。正交只是几何上的“在 $\mathbf{b}$ 方向上没有分量”，不等于统计独立或语义无关；在注意力中，得分 $\mathbf{q}\cdot\mathbf{k} = \lVert\mathbf{k}\rVert\operatorname{comp}_{\mathbf{k}}(\mathbf{q})$ 还受 Key 的长度影响，最终权重还取决于 Softmax 中其他 Key 的得分。
