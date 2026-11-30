# 第 3 章：矩阵乘法 (Chapter 3: Matrix Multiplication)

如果说点积是一个神经元内部的运算，矩阵乘法 (Matrix Multiplication) 就是一整层神经元的运算：把权重矩阵 $\mathbf{W}$ 乘以输入向量 $\mathbf{x}$，就一次算出了这一层每个神经元的点积；再把一批输入并排成矩阵，就算出了这一层对整批输入的全部点积。本章手算矩阵乘法，学习在多层网络中追踪形状，并看这一种运算如何支撑批处理、特征混合，以及几乎所有神经网络架构的核心计算。

> **状态**：编写中，文章将陆续加入本目录。本章的 Problem 编号从 31 开始。

**核心规则 (Key Rule)**：

$$(m \times n)\,(n \times p) = (m \times p), \qquad C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$$

结果中的每个元素，都是 $\mathbf{A}$ 的一行与 $\mathbf{B}$ 的一列的一次点积。

本章的术语、符号与易混淆概念见 [第 3 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)，上一章见 [第 2 章：点积](../chapter-02-dot-product/README.md)。

---

## 与前两章的衔接 (Where Chapters 1–2 Already Used It)

前两章已经在多处用到矩阵乘法，本章会在这些基础上系统地展开：

* **矩阵乘向量的行视角**：[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3 把一层神经元写成 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，输出的第 $i$ 个分量是 $\mathbf{W}$ 的第 $i$ 行与 $\mathbf{x}$ 的点积；[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) 用 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 让同一个输入送进多个神经元相互比较（把一批输入并排成矩阵、得到矩阵乘矩阵，见 [Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1）；
* **矩阵乘向量的列视角**：[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3 由 $\mathbf{W}\hat{\mathbf{e}}_j = \mathbf{W}_{:,j}$ 得到 $\mathbf{W}\mathbf{x} = \sum_j x_j\mathbf{W}_{:,j}$，即输出是 $\mathbf{W}$ 各列的线性组合（用它推出矩阵乘矩阵的定义，见 [Problem 31](./31-multiply-2x2-matrices.md) 概念入门 §2）；
* **从点积到矩阵乘矩阵**：[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 指出 $C_{ij}$ 是行与列的点积、$(m \times n)$ 乘 $(n \times p)$ 要做 $m \cdot p$ 次 $n$ 维点积，并介绍乘加 (MAC) 与 FLOPs（手算 $2 \times 2$ 的完整例子、四种计算视角与非交换性见 [Problem 31](./31-multiply-2x2-matrices.md)）；
* **批量与整层**：[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6 把一批输入经过一层神经元写成 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{b}$（PyTorch `nn.Linear` 的约定）；[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §1 讲 $\mathbf{z} = \mathbf{X}\mathbf{w}$ 的形状与记号，Problem 22 AI 拓展 §1 解释批量为什么在 GPU 上快（权重复用与算术强度）；
* **外积与投影矩阵**：[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2 对比内积 $\mathbf{a}^T\mathbf{b}$ 与外积 $\mathbf{a}\mathbf{b}^T$，得到投影矩阵 $\mathbf{U}_k\mathbf{U}_k^T$（把矩阵乘积拆成外积之和，见 [Problem 31](./31-multiply-2x2-matrices.md) Step 7）；[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §3 讲 `(N, 1) * (1, N)` 广播悄悄变成外积的陷阱；
* **对角矩阵**：[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) 概念入门 §2 把 Hadamard 积写成对角矩阵乘法 $\operatorname{diag}(\mathbf{a})\,\mathbf{b}$，并与“行乘列”对比；
* **卷积即矩阵乘法**：[Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) AI 拓展 §2 用 `im2col` 把滑动窗口卷积展开成一次 GEMM；
* **注意力中的矩阵乘法**：[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1 用 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ 投影出 Query、Key、Value，并说明分数矩阵 $\mathbf{Q}\mathbf{K}^T$ 为什么是非对称的；[Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1 追踪多头注意力的张量形状与 $\mathbf{W}_O$ 输出投影。

---

## 本章小结 (Chapter Summary)

（待本章文章完成后补充，格式同[第 2 章小结](../chapter-02-dot-product/README.md#本章小结-chapter-summary)。）

---

## Problem 索引 (Problem Index)

| Problem | 主题 | 难度 |
| --- | --- | --- |
| [31](./31-multiply-2x2-matrices.md) | 2×2 矩阵相乘：行乘列的点积，定义的来历与形状规则，列视角、行视角与外积之和，以及非交换性与层的先后 | Beginner |
