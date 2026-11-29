# 第 2 章：点积 (Chapter 2: Dot Product)

点积 (Dot Product) 是深度学习中出现频率最高的运算之一：神经元的加权求和、注意力机制的相关性打分、卷积核的滑动计算、余弦相似度，底层都是点积。本章把点积作为主角，系统地展开。

> **状态**：筹备中，文章将陆续加入本目录。

术语、符号与易混淆概念的速查见 [术语表 (Glossary)](../GLOSSARY.md)；全部章节的索引见 [仓库首页](../README.md)。

---

## 与第 1 章的衔接 (Where Chapter 1 Already Used It)

[第 1 章](../chapter-01-vector-foundations/README.md)已经在多处用到点积，本章会在这些基础上系统地展开：

* [Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)：用点积定义夹角与余弦相似度；
* [Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)：CNN 的卷积是点积在图像网格上的滑动计算；
* [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)：用点积定义标量投影与向量投影；
* [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)：把神经元的加权求和写成 $z = \mathbf{w}\cdot\mathbf{x} + b$；
* [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)：在标准正交基下，用点积直接读出坐标。

---

## 本章小结 (Chapter Summary)

（待本章文章完成后补充，格式同[第 1 章小结](../chapter-01-vector-foundations/README.md#本章小结-chapter-summary)。）

## Problem 索引 (Problem Index)

（文章加入后在此建立索引：Problem 编号、主题、难度。）
