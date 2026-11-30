# 第 2 章：点积 (Chapter 2: Dot Product)

点积 (Dot Product) 是神经网络中最基本、执行次数最多的运算：每个神经元的加权求和、注意力机制的相关性打分、卷积核每一次滑动得到的响应，归根结底都是同一个计算，即**把对应分量相乘，再把乘积加起来**。本章会依次手算点积、从几何上把它理解为相似度的度量、把它放进神经元，并看它如何驱动 Transformer 的注意力机制。

**核心公式 (Key Formula)**：

$$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1b_1 + a_2b_2 + \cdots + a_nb_n = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$$

> **状态**：编写中，后续文章将陆续加入本目录。已完成的文章见文末的 [Problem 索引](#problem-索引-problem-index)。

本章的术语、符号与易混淆概念见 [第 2 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)。

---

## 与第 1 章的衔接 (Where Chapter 1 Already Used It)

[第 1 章](../chapter-01-vector-foundations/README.md)已经在多处用到点积，本章会在这些基础上系统地展开：

* [Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)：用点积定义夹角与余弦相似度（几何形式的推导见 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)，用点积的符号给向量对按相似度排序见 [Problem 17](./17-interpret-dot-product-as-similarity.md)，保证余弦落在 $[-1, 1]$ 的柯西-施瓦茨不等式的证明与等号条件见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md)）；
* [Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)：CNN 的卷积是点积在图像网格上的滑动计算；
* [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)：用点积定义标量投影与向量投影（反过来把两个正交的部分拼起来、验证勾股定理，见 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md)；用投影去掉两个任务梯度之间相互冲突的分量，见 [Problem 21](./21-dot-product-with-negative-weights.md)）；
* [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)：把神经元的加权求和写成 $z = \mathbf{w}\cdot\mathbf{x} + b$（加上激活函数的完整前向计算见 [Problem 18](./18-dot-product-in-a-single-neuron.md)）；
* [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)：在标准正交基下，用点积直接读出坐标；
* [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)、[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)：相加后平方范数中的交叉项、方差的逐项相加（为什么正交或不相关时可以直接相加，见 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）。

---

## 本章小结 (Chapter Summary)

（待本章文章完成后补充，格式同[第 1 章小结](../chapter-01-vector-foundations/README.md#本章小结-chapter-summary)。）

## Problem 索引 (Problem Index)

| Problem | 主题 | 难度 |
| --- | --- | --- |
| [16](./16-compute-dot-product-of-two-2d-vectors.md) | 两个二维向量的点积：对应相乘，再求和 | Beginner |
| [17](./17-interpret-dot-product-as-similarity.md) | 把点积理解为相似度：由符号判断锐角、正交、钝角，并按余弦给向量对排序 | Beginner |
| [18](./18-dot-product-in-a-single-neuron.md) | 单个神经元中的点积：点积 → 加偏置 → Sigmoid 激活的完整前向计算 | Beginner |
| [19](./19-zero-dot-product-orthogonal-inputs.md) | 点积为零：正交、交叉项消失与勾股定理，以及正交、不相关、独立的区别 | Beginner |
| [20](./20-maximum-dot-product-parallel-inputs.md) | 点积最大：同向平行、柯西-施瓦茨不等式及其等号条件，以及“最大”为什么必须固定长度 | Beginner |
| [21](./21-dot-product-with-negative-weights.md) | 负权重下的点积：负权重只翻转它自己那一项，钝角、补角与接近反向，以及负权重何时才是“抑制” | Intermediate |
