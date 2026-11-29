# 向量夹角：余弦相似度与注意力机制 (Vector Angle: Cosine Similarity and Attention Mechanisms)

在掌握了向量的加、减、乘运算后，我们进入了向量几何的核心领域：**向量间的夹角 (Angle Between Vectors)**。在机器学习特别是自然语言处理（NLP）中，计算向量间的夹角是衡量语义相似度的数学灵魂。

通过计算夹角，我们可以知道两个向量在特征空间中是“高度相关”还是“完全无关”。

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
> *   **$0^\circ$ (夹角为 0)**：两个向量方向完全一致 $\rightarrow$ **高度相关 (Highly Related)**。
> *   **$90^\circ$ (夹角为 90 度)**：两个向量相互正交 $\rightarrow$ **毫无关联 (Unrelated)**。
> 
> 分数经过 Softmax 归一化后得到注意力权重，模型据此决定在处理当前 Token 时，应该分配多少“注意力”给序列中的其他 Token。
