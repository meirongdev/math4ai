# 第 3 章术语表 (Chapter 3 Glossary)

收录第 3 章首次系统讲解的术语、符号与易混淆概念。每条只给出一两句定义，推导与例子见“出处”中的文章。矩阵乘向量、转置、行列式等在第 1 章已经出现的术语，见 [第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md)；矩阵乘法的定义、行视角与列视角、外积、GEMM 等在第 2 章已经出现的术语，见 [第 2 章术语表](../chapter-02-dot-product/GLOSSARY.md)；使用说明与翻译约定见 [术语表索引](../GLOSSARY.md)。

* [符号速查 (Notation Quick Reference)](#符号速查-notation-quick-reference)
* [矩阵与矩阵乘法 (Matrices & Matrix Multiplication)](#矩阵与矩阵乘法-matrices--matrix-multiplication)
* [计算与实现 (Computation & Implementation)](#计算与实现-computation--implementation)
* [易混淆概念对照 (Commonly Confused Pairs)](#易混淆概念对照-commonly-confused-pairs)
* [保留英文的术语 (Terms Kept in English)](#保留英文的术语-terms-kept-in-english)

---

## 符号速查 (Notation Quick Reference)

| 符号 | 含义 | 出处 |
| --- | --- | --- |
| $\mathbf{A} \in \mathbb{R}^{m \times n}$ | $m$ 行 $n$ 列的实数矩阵，先说行数、再说列数 | [P31][p31] |
| $A_{ij}$ | 矩阵第 $i$ 行第 $j$ 列的元素，下标先行后列 | [P31][p31] |
| $\mathbf{A}\mathbf{B}$ | 矩阵乘法，$(\mathbf{A}\mathbf{B})_{ij} = \sum_k A_{ik}B_{kj}$；代码中写作 `A @ B` | [P31][p31] |
| $\operatorname{tr}(\mathbf{A})$ | 迹：方阵主对角线元素之和 | [P31][p31] |

## 矩阵与矩阵乘法 (Matrices & Matrix Multiplication)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 矩阵 (Matrix) | 按 $m$ 行 $n$ 列排列的数表，形状记作 $m \times n$。列向量可看作 $n \times 1$ 的矩阵。 | [P31][p31] |
| 方阵 (Square Matrix) | 行数与列数相等的矩阵；迹、行列式与逆矩阵只对方阵定义。 | [P31][p31] |
| 形状相容 (Shape Compatibility) | $\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数时 $\mathbf{A}\mathbf{B}$ 才有定义：$(m \times n)(n \times p)$ 得 $m \times p$，内侧维度在求和中消掉。 | [P31][p31] |
| 非交换性 (Non-commutativity) | 一般 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$，交换后形状可能改变，甚至无法相乘。乘法的顺序对应线性变换（层）的先后。 | [P31][p31] |
| 矩阵乘法结合律 (Associativity of Matrix Multiplication) | $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，结果相同，但两种计算顺序的代价可能相差很大。 | [P31][p31] |
| 外积展开 (Outer-Product Expansion) | $\mathbf{A}\mathbf{B} = \sum_k \mathbf{A}_{:,k}\mathbf{B}_{k,:}$，把矩阵乘积写成 $n$ 个秩 $1$ 外积之和。 | [P31][p31] |
| 乘积的转置 (Transpose of a Product) | $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$，顺序必须反过来。`nn.Linear` 的 $\mathbf{X}\mathbf{W}^T$ 就是 $(\mathbf{W}\mathbf{X}^T)^T$。 | [P31][p31] |
| 迹 (Trace) | 方阵主对角线元素之和。即使 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$，也有 $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$。 | [P31][p31] |
| 行列式的乘法性 (Multiplicativity of the Determinant) | $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$：先后两次变换，面积的放大倍数相乘。 | [P31][p31] |

## 计算与实现 (Computation & Implementation)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 行优先 (Row-Major) | 按行把矩阵元素连续存入内存，是 NumPy 与 PyTorch 的默认方式；同一列的相邻元素相隔一整行。 | [P31][p31] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| $\mathbf{A}\mathbf{B}$ vs. $\mathbf{B}\mathbf{A}$ | 一般不相等，P31 中两者的四个元素各不相同；但两者的迹与行列式总是相同。 | [P31][p31] |
| 行乘列 $\mathbf{A}\mathbf{B}$ vs. 行乘行 $\mathbf{A}\mathbf{B}^T$ | 矩阵乘法用 $\mathbf{A}$ 的行配 $\mathbf{B}$ 的列。误用 $\mathbf{B}$ 的行算出的是 $\mathbf{A}\mathbf{B}^T$，$\mathbf{Q}\mathbf{K}^T$ 中的转置是显式写出的。 | [P31][p31] |
| $(\mathbf{A}\mathbf{B})^T$ vs. $\mathbf{A}^T\mathbf{B}^T$ | 前者等于 $\mathbf{B}^T\mathbf{A}^T$；后者等于 $(\mathbf{B}\mathbf{A})^T$，一般是另一个矩阵。 | [P31][p31] |
| 矩阵乘法 `A @ B` vs. 逐元素乘法 `A * B` | `@` 做行乘列的点积；`*` 把同位置的元素相乘，要求形状相同或可广播。 | [P31][p31] |
| 矩阵乘向量 $\mathbf{W}\mathbf{x}$ vs. 矩阵乘矩阵 $\mathbf{W}\mathbf{X}$ | 前者是一层神经元处理一个输入（GEMV）；后者把一批输入并排成列，一次算出整批输出（GEMM）。 | [P31][p31] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| `@` / matmul | Python 的矩阵乘法运算符；NumPy 与 PyTorch 中 `A @ B` 即 `matmul(A, B)`，并支持批量维度的广播。 | [P31][p31] |

[p31]: ./31-multiply-2x2-matrices.md
