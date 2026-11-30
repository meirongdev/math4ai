# 向量夹角：余弦相似度与注意力机制 (Vector Angle: Cosine Similarity and Attention Mechanisms)

在掌握了向量的加、减、乘运算后，我们进入了向量几何的核心领域：**向量间的夹角 (Angle Between Vectors)**。在机器学习特别是自然语言处理（NLP）中，计算向量间的夹角是衡量语义相似度的数学灵魂。

通过计算夹角，我们可以知道两个向量在特征空间中是“高度相关”还是“完全无关”。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 点积 (Dot Product) 的定义

* **代数定义**：两个同维度向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$ 的点积，是对应分量相乘再求和，结果是一个**标量**：
  $$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1 b_1 + a_2 b_2 + \cdots + a_n b_n$$
  维度不同的向量不能做点积。它也常写成 $\mathbf{a}^T\mathbf{b}$（转置记号见 [Problem 12](./12-linear-combination-neuron-input.md)）。
* **几何形式**：$\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$，$\theta$ 是两向量的夹角。本题的余弦公式就是把它移项得到的；这个等式的推导（极坐标与余弦定理两种方法）见第 2 章的 [Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)。
* **三条常用性质**：
  * 交换律：$\mathbf{a}\cdot\mathbf{b} = \mathbf{b}\cdot\mathbf{a}$；
  * 对加法的分配律：$\mathbf{a}\cdot(\mathbf{b} + \mathbf{c}) = \mathbf{a}\cdot\mathbf{b} + \mathbf{a}\cdot\mathbf{c}$；
  * 与自身的点积等于长度的平方：$\mathbf{a}\cdot\mathbf{a} = \|\mathbf{a}\|^2$（见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）。
* **为什么 $\cos\theta$ 一定落在 $[-1, 1]$**：柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality) 保证 $|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$（见 [Problem 15](./15-which-vector-is-closer-to-the-origin.md)；只用点积展开式的证明与等号条件见第 2 章的 [Problem 20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md)），所以算出的余弦不会越界，$\arccos$ 总有定义。前提是 $\mathbf{a}$、$\mathbf{b}$ 都不是零向量，否则分母为 $0$，夹角没有定义。

### 2. 距离与夹角的联系

用上面的性质，把 $\mathbf{a} - \mathbf{b}$ 与自身做点积并展开：

$$\|\mathbf{a} - \mathbf{b}\|^2 = (\mathbf{a} - \mathbf{b})\cdot(\mathbf{a} - \mathbf{b}) = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 - 2\,\mathbf{a}\cdot\mathbf{b}$$

加法版本 $\|\mathbf{a} + \mathbf{b}\|^2 = \|\mathbf{a}\|^2 + \|\mathbf{b}\|^2 + 2\,\mathbf{a}\cdot\mathbf{b}$ 同理（[Problem 14](./14-add-three-input-feature-vectors.md) 会用到）。用本题数值验证：$\mathbf{a} - \mathbf{b} = [0, -1]$，左边 $= 1$；右边 $= 1 + 2 - 2 \times 1 = 1$ ✓。

**对单位向量**（$\|\hat{\mathbf{a}}\| = \|\hat{\mathbf{b}}\| = 1$，见 [Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)），上式化简为

$$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 = 2 - 2\cos\theta$$

本题 $\hat{\mathbf{a}} = [1, 0]$，$\hat{\mathbf{b}} \approx [0.7071, 0.7071]$：$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 \approx 0.2929^2 + 0.7071^2 \approx 0.5858 = 2 - 2 \times 0.7071$ ✓。

* **工程意义**：向量归一化之后，“欧氏距离越小”与“余弦相似度越大”完全等价，按两者排序得到的结果相同。这就是向量检索 (Vector Search) 中常把嵌入先做 L2 归一化、再用内积检索的原因。
* [Problem 13](./13-identify-basis-vectors-in-2d-space.md) 中任意两个 One-Hot 向量的距离恒为 $\sqrt{2}$，就是 $\theta = 90^\circ$（$\cos\theta = 0$）时的特例。

---

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b}$
- **夹角 (Angle)**: $\theta$
- **点积 (Dot Product)**: $\mathbf{a} \cdot \mathbf{b}$
- **模长 (Magnitude/Norm)**: $\|\mathbf{a}\|$
- **余弦相似度 (Cosine Similarity)**: $\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$

---

## 实践练习 (Problem 7)

### 计算两个输入向量之间的夹角 (Compute the Angle Between Two Input Vectors)

**难度等级**: Intermediate (中级)  
**核心概念**: 使用点积计算夹角，理解余弦相似度 (Cosine Similarity) 的几何意义。

#### 问题描述 (Problem Statement)

给定两个特征向量：$\mathbf{a} = [1, 0]$ 和 $\mathbf{b} = [1, 1]$。
请计算它们之间的夹角 $\theta$，并分别以弧度 (Radians) 和角度 (Degrees) 的形式给出结果。

#### 给定数值 (Given Values)
$\mathbf{a} = [1, 0], \quad \mathbf{b} = [1, 1]$

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算点积 (Dot Product)**
$$\mathbf{a} \cdot \mathbf{b} = (1 \times 1) + (0 \times 1) = 1$$

**Step 2: 计算两个向量的模长 (Magnitudes)**
$$\|\mathbf{a}\| = \sqrt{1^2 + 0^2} = 1$$
$$\|\mathbf{b}\| = \sqrt{1^2 + 1^2} = \sqrt{2} \approx 1.4142$$

**Step 3: 计算余弦值 (Cosine of the angle)**
$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|} = \frac{1}{1 \times \sqrt{2}} = \frac{1}{\sqrt{2}} \approx 0.7071$$

**Step 4: 求出角度 $\theta$**
*   **弧度**: $\theta = \arccos(0.7071) = \frac{\pi}{4} \text{ rad}$
*   **角度**: $\theta = 45^\circ$

---

> **核心要点 (Key Takeaway)**:  
> **向量间的夹角衡量了特征之间的相似度 (Similarity)。**
> 
> 在现代深度学习架构（如 Transformer）的**注意力机制 (Attention Mechanism)** 中，**Query (查询)** 与 **Key (键)** 向量之间的相关性分数由**点积**计算（实际使用缩放点积 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$）。点积 $\mathbf{q}\cdot\mathbf{k} = \|\mathbf{q}\|\,\|\mathbf{k}\|\cos\theta$ 同时包含**方向的一致程度（余弦）**与**向量的长度**；只有当 $\mathbf{q}$、$\mathbf{k}$ 先被归一化（如 QK-Norm）时，点积才严格等于余弦相似度。
> 
> *   **$0^\circ$（$\cos\theta = 1$）**：两个向量方向完全一致 $\rightarrow$ **高度相关 (Highly Related)**。
> *   **$90^\circ$（$\cos\theta = 0$）**：两个向量相互正交 $\rightarrow$ 在该表示空间中**没有线性对齐**，常被直观地称为“无关 (Unrelated)”；但这并不等于两个对象在统计上独立，或在语义上毫无联系。
> *   **$180^\circ$（$\cos\theta = -1$）**：两个向量方向完全相反 $\rightarrow$ **负相关 (Opposite)**；这是在学到的表示中方向对立，并不一定对应字面上的语义反义（见 [Problem 11](./11-vector-projection-decomposing-signals.md)）。
> 
> 用点积的符号给向量对按相似度排序，以及“正交不等于被忽略”“负相似不等于反义”的进一步讨论，见第 2 章的 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)。
>
> 分数经过 Softmax 归一化后得到注意力权重，模型据此决定在处理当前 Token 时，应该分配多少“注意力”给序列中的其他 Token。
