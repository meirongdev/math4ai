# 术语表 (Glossary)

本术语表汇总 [Problem 1](./chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) 至 [Problem 15](./chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) 中出现的核心术语、符号与易混淆概念，供查阅与复习。

---

## 使用说明与翻译约定 (How to Use & Translation Conventions)

* **分组**：条目按主题分组，大体与 [README](./README.md) 的模块对应；每条给出简明定义，并在“出处”列标注首次系统讲解的章节（`P5` 即 Problem 5，可点击跳转）。
* **双语**：术语格式为 `中文 (English)`。
* **保留英文**：**没有合适中文译法的术语，直接保留英文，不硬译**。例如 *building blocks* 不译作“积木”，*logit* 不译作生硬的中文。这类术语集中列在 [§11](#11-保留英文的术语-terms-kept-in-english)。
* **维护**：新增章节后，请同步把新术语补进本表，并在 README 的索引里保持链接有效。

## 目录 (Contents)

1. [符号速查 (Notation Quick Reference)](#1-符号速查-notation-quick-reference)
2. [基础概念与运算 (Foundations & Basic Operations)](#2-基础概念与运算-foundations--basic-operations)
3. [度量与相似度 (Metrics & Similarity)](#3-度量与相似度-metrics--similarity)
4. [特征空间与坐标 (Feature Space & Coordinates)](#4-特征空间与坐标-feature-space--coordinates)
5. [投影与正交分解 (Projection & Orthogonal Decomposition)](#5-投影与正交分解-projection--orthogonal-decomposition)
6. [线性组合与神经元 (Linear Combinations & Neurons)](#6-线性组合与神经元-linear-combinations--neurons)
7. [基底与坐标系 (Basis & Coordinate Systems)](#7-基底与坐标系-basis--coordinate-systems)
8. [正则化与训练稳定性 (Regularization & Training Stability)](#8-正则化与训练稳定性-regularization--training-stability)
9. [深度学习架构中的向量 (Vectors in Deep Learning Architectures)](#9-深度学习架构中的向量-vectors-in-deep-learning-architectures)
10. [易混淆概念对照 (Commonly Confused Pairs)](#10-易混淆概念对照-commonly-confused-pairs)
11. [保留英文的术语 (Terms Kept in English)](#11-保留英文的术语-terms-kept-in-english)

---

## 1. 符号速查 (Notation Quick Reference)

| 符号 | 含义 | 出处 |
| --- | --- | --- |
| $\mathbf{x}, \mathbf{v}, \mathbf{w}$ | 粗体小写：向量 | [P1][p1] |
| $x_i,\ v_i$ | 向量的第 $i$ 个分量 | [P2][p2] |
| $\alpha,\ w,\ b$ | 普通小写希腊/拉丁字母：标量（缩放因子、权重分量、偏置） | [P1][p1], [P4][p4] |
| $\mathbb{R}^n$ | $n$ 维实数向量空间 | [P1][p1], [P9][p9] |
| $\lVert\mathbf{x}\rVert_1,\ \lVert\mathbf{x}\rVert_2$ | L1 / L2 范数；不带下标的 $\lVert\mathbf{x}\rVert$ 默认指 L2 范数 | [P5][p5], [P9][p9] |
| $\hat{\mathbf{u}}$ | 单位向量，如 $\hat{\mathbf{u}} = \mathbf{x}/\lVert\mathbf{x}\rVert$ | [P6][p6] |
| $\hat{\mathbf{e}}_i$ | 标准基向量（第 $i$ 位为 $1$，其余为 $0$） | [P13][p13] |
| $\mathbf{a}\cdot\mathbf{b}$ | 点积 | [P7][p7] |
| $\theta$ | 两向量的夹角，或极坐标中的方向角 | [P7][p7], [P8][p8] |
| $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}),\ \operatorname{proj}_{\mathbf{b}}(\mathbf{a}),\ \mathbf{r}$ | 标量投影、向量投影、残差向量 | [P11][p11] |
| $z,\ a,\ \sigma(\cdot)$ | 预激活值、激活值、激活函数 | [P12][p12] |
| $\mathbf{W},\ \mathbf{E},\ \mathbf{Q},\ \mathbf{G},\ \mathbf{I}$ | 权重矩阵、嵌入矩阵、基底矩阵、格拉姆矩阵、单位矩阵 | [P12][p12], [P13][p13] |
| $\mathbf{W}_{:,j},\ \mathbf{E}_{k,:}$ | 矩阵的第 $j$ 列、第 $k$ 行 | [P13][p13] |
| $\delta_{ij}$ | 克罗内克 δ：$i=j$ 时为 $1$，否则为 $0$ | [P13][p13] |
| $\lambda,\ \eta$ | 正则化强度、学习率（均为超参数） | [P9][p9], [P1][p1] |
| $\mathbf{f}_i,\ \mathbf{m}$ | 第 $i$ 个模块输出的特征向量、多个特征向量相加后的合并向量 | [P14][p14] |
| $F(\mathbf{x}),\ \mathbf{J}_F$ | 残差函数、其雅可比矩阵 $\partial F/\partial\mathbf{x}$ | [P14][p14] |
| $\lVert\mathbf{x}\rVert_\infty,\ \rho(\mathbf{x})$ | L∞ 范数（各分量绝对值的最大值）；L1/L2 比值 $\lVert\mathbf{x}\rVert_1/\lVert\mathbf{x}\rVert_2$，取值范围 $[1, \sqrt{n}]$ | [P15][p15] |
| $n_{\text{in}},\ \sigma^2$ | 扇入（神经元的输入个数）、初始化时每个权重分量的方差 | [P15][p15] |
| $\odot$ | 逐元素乘法（Hadamard 积）：两个同维度向量对应分量相乘 | [P4][p4] |
| $\mathbf{g}$ | 梯度向量（与参数同形状） | [P5][p5] |
| $\epsilon$ | 数值稳定项：防止除以零的极小正数 | [P6][p6] |
| $\mu_j,\ \sigma_j$ | 第 $j$ 列特征的均值、标准差（注意与激活函数 $\sigma(\cdot)$、权重方差 $\sigma^2$ 区分，含义看上下文） | [P8][p8] |
| $\mathbf{x}^T,\ \mathbf{A}^T$ | 转置；本仓库的向量默认是列向量，$\mathbf{x}^T$ 为行向量，$\mathbf{w}\cdot\mathbf{x} = \mathbf{w}^T\mathbf{x}$ | [P12][p12] |
| $\det(\mathbf{A})$ | 行列式；$2\times 2$ 矩阵（第一行 $a, b$，第二行 $c, d$）的行列式为 $ad - bc$ | [P13][p13] |
| $\hat{\mathbf{q}}_j,\ c_j$ | 写入方向（单位向量）与沿该方向写入的系数；读出为 $\mathbf{m}\cdot\hat{\mathbf{q}}_j$ | [P14][p14] |
| $\mathbb{E}[X],\ \operatorname{Var}(X)$ | 随机变量的期望、方差 | [P15][p15] |

## 2. 基础概念与运算 (Foundations & Basic Operations)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 标量 (Scalar) | 单个数值，如学习率、偏置 $b$、缩放因子 $w$。 | [P1][p1] |
| 向量 (Vector) | 有序的一组数 $[v_1, \dots, v_n]$；既可看作特征空间中的一个点，也可看作带方向与长度的箭头。 | [P1][p1] |
| 维度 (Dimension) | 向量所含分量的个数；$\mathbf{x} \in \mathbb{R}^n$ 表示 $n$ 维向量。只有同维度的向量才能相加或做点积。 | [P1][p1] |
| 分量 (Component) | 向量中第 $i$ 个位置上的数值 $v_i$；在特征向量中即第 $i$ 个特征值。 | [P2][p2], [P8][p8] |
| 逐元素运算 (Element-wise Operation) | 对两个同维度向量的对应分量分别运算（加、减等），结果仍是同维度向量。 | [P2][p2], [P3][p3] |
| 向量加法 (Vector Addition) | 逐元素相加，用于汇聚、叠加多个信号。 | [P2][p2] |
| 首尾相接 / 平行四边形法则 (Head-to-Tail / Parallelogram Rule) | 加法的几何意义：把 $\mathbf{b}$ 的起点接到 $\mathbf{a}$ 的终点，从原点指向 $\mathbf{b}$ 终点的箭头就是 $\mathbf{a} + \mathbf{b}$；两种先后顺序构成平行四边形的两组边，对角线相同，直观体现交换律。 | [P2][p2] |
| 位移向量 (Displacement Vector) | 两点之差 $\mathbf{d} = \mathbf{p} - \mathbf{q}$（“终点减起点”），方向由 $\mathbf{q}$ 指向 $\mathbf{p}$，满足 $\mathbf{q} + \mathbf{d} = \mathbf{p}$；其长度就是两点间的距离。 | [P3][p3] |
| 缩放因子 (Scaling Factor) | 与向量相乘的标量 $w$。$\lvert w\rvert > 1$ 时放大，$0 < \lvert w\rvert < 1$ 时缩小。 | [P4][p4] |
| 翻转 (Flipping) | 负的缩放因子使向量方向反转。 | [P4][p4] |
| 零向量 (Zero Vector) | 所有分量都为 $0$ 的向量 $\mathbf{0}$：长度为 $0$、没有方向，因此无法归一化；它与任何向量的点积都是 $0$。 | [P4][p4], [P6][p6] |
| 逐元素乘法 / Hadamard 积 (Element-wise / Hadamard Product) | $\mathbf{a}\odot\mathbf{b} = [a_1b_1, \dots, a_nb_n]$：每个分量有自己的系数，一般会改变方向。各分量求和即点积：$\mathbf{w}\cdot\mathbf{x} = \sum_i(\mathbf{w}\odot\mathbf{x})_i$。常用于门控、注意力掩码与 LayerNorm 的逐维增益。 | [P4][p4] |
| 线性组合 (Linear Combination) | 若干向量各乘一个标量系数后相加：$\sum_i c_i\mathbf{v}_i$。神经元的加权求和是它的一个实例。 | [P12][p12] |
| 交换律与结合律 (Commutativity & Associativity) | 向量加法满足 $\mathbf{a}+\mathbf{b}=\mathbf{b}+\mathbf{a}$ 与 $(\mathbf{a}+\mathbf{b})+\mathbf{c}=\mathbf{a}+(\mathbf{b}+\mathbf{c})$，所以多个向量相加与顺序、分组无关（浮点运算可能有微小的舍入差异）。 | [P14][p14] |
| 特征融合 (Feature Fusion) | 把多个来源的特征合并成一个表示，常见方式有相加、拼接和加权求和。相加要求维度一致且位置语义对齐。 | [P14][p14] |
| 拼接 (Concatenation) | 把多个向量首尾相接成更长的向量（维度相加），保留各来源的信息。后接线性层时，“拼接 + 线性层”包含相加这一特例。 | [P14][p14] |

## 3. 度量与相似度 (Metrics & Similarity)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 模长 / 范数 (Magnitude / Norm) | 衡量向量“大小”的函数；最常用的是 L2 范数（欧几里得长度）。 | [P5][p5] |
| 范数公理 (Norm Axioms) | 一个函数是范数，当且仅当满足三条性质：正定性（$\lVert\mathbf{v}\rVert \ge 0$，仅零向量取 $0$）、齐次性（$\lVert c\mathbf{v}\rVert = \lvert c\rvert\lVert\mathbf{v}\rVert$）、三角不等式。L1、L2、L∞ 都满足；L0 不满足齐次性。 | [P5][p5] |
| L2 范数 (L2 Norm / Euclidean Norm) | $\lVert\mathbf{x}\rVert_2 = \sqrt{\sum_i x_i^2}$，各分量平方和的算术平方根。 | [P5][p5], [P9][p9] |
| L1 范数 (L1 Norm / Manhattan Norm) | $\lVert\mathbf{x}\rVert_1 = \sum_i \lvert x_i\rvert$，各分量绝对值之和。 | [P9][p9] |
| 欧几里得距离 (Euclidean Distance) | 两点之间的直线距离，等于差向量的 L2 范数 $\lVert\mathbf{p}-\mathbf{q}\rVert_2$。 | [P5][p5] |
| 曼哈顿距离 (Manhattan Distance) | 沿坐标轴折线行走的距离，等于差向量的 L1 范数。 | [P9][p9] |
| 单位向量 (Unit Vector) | 模长为 $1$ 的向量，只保留方向信息。 | [P6][p6] |
| 向量归一化 (Vector Normalization) | $\hat{\mathbf{u}} = \mathbf{x}/\lVert\mathbf{x}\rVert$：除以自身模长，方向不变、长度变为 $1$。前提是 $\mathbf{x} \ne \mathbf{0}$。 | [P6][p6] |
| 数值稳定项 (Epsilon, $\epsilon$) | 加在分母上的极小正数，防止除以零或除以极小的数，如 $\mathbf{x}/\max(\lVert\mathbf{x}\rVert, \epsilon)$；LayerNorm、RMSNorm 中也有。 | [P6][p6] |
| 点积 (Dot Product) | $\mathbf{a}\cdot\mathbf{b} = \sum_i a_i b_i = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$；衡量两向量方向的一致程度，同时受长度影响。 | [P7][p7] |
| 夹角 (Angle) | 两向量之间的角度 $\theta = \arccos\dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}$。 | [P7][p7] |
| 余弦相似度 (Cosine Similarity) | $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}$，取值 $[-1, 1]$，只看方向、与长度无关：$1$ 同向，$0$ 正交，$-1$ 反向。 | [P7][p7] |
| 距离–余弦关系 (Distance–Cosine Identity) | $\lVert\mathbf{a}-\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b}$；对单位向量化简为 $2 - 2\cos\theta$。因此归一化之后，按欧氏距离与按余弦相似度排序的结果相同。 | [P7][p7] |
| 三角不等式 (Triangle Inequality) | $\lVert\mathbf{a}+\mathbf{b}\rVert \le \lVert\mathbf{a}\rVert + \lVert\mathbf{b}\rVert$，等号仅在两向量同向时成立；推广到多个向量：$\lVert\sum_i\mathbf{f}_i\rVert \le \sum_i\lVert\mathbf{f}_i\rVert$。 | [P14][p14] |
| 距离度量 (Distance Metric) | 衡量两点远近的函数；由范数诱导的距离为 $d(\mathbf{p},\mathbf{q})=\lVert\mathbf{p}-\mathbf{q}\rVert$，到原点的距离即 $d(\mathbf{x},\mathbf{0})=\lVert\mathbf{x}\rVert$。 | [P15][p15] |
| L∞ 范数 (L∞ Norm / Max Norm) | $\lVert\mathbf{x}\rVert_\infty=\max_i\lvert x_i\rvert$，各分量绝对值的最大值。 | [P15][p15] |
| L0“范数” (L0 Pseudo-norm) | 非零分量的个数，常用来度量稀疏程度；它不满足 $\lVert c\mathbf{x}\rVert=\lvert c\rvert\lVert\mathbf{x}\rVert$，严格说不是范数。 | [P15][p15] |
| L1/L2 比值 (L1/L2 Ratio) | $\rho=\lVert\mathbf{x}\rVert_1/\lVert\mathbf{x}\rVert_2\in[1,\sqrt{n}]$：所有分量绝对值相等时取最大值 $\sqrt{n}$（最均匀）；对非零向量，仅当只有一个分量非零时取 $1$（最集中）。 | [P15][p15] |
| 柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality) | $\lvert\mathbf{a}\cdot\mathbf{b}\rvert\le\lVert\mathbf{a}\rVert_2\lVert\mathbf{b}\rVert_2$，等号当且仅当两向量共线；它保证余弦相似度落在 $[-1, 1]$，也可推出 $\lVert\mathbf{x}\rVert_1\le\sqrt{n}\,\lVert\mathbf{x}\rVert_2$。 | [P7][p7], [P15][p15] |

## 4. 特征空间与坐标 (Feature Space & Coordinates)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 特征向量 (Feature Vector) | 把一个数据样本的各个特征值排成的向量 $\mathbf{x} = [x_1, \dots, x_n]$。 | [P8][p8] |
| 特征空间 (Feature Space) | 特征向量所在的空间；每个样本是其中的一个点。 | [P8][p8] |
| 直角坐标 (Cartesian Coordinates) | 用各坐标轴上的分量 $(x, y)$ 描述点的位置。 | [P8][p8] |
| 极坐标 (Polar Coordinates) | 用模长与方向 $(r, \theta)$ 描述点：$r = \lVert\mathbf{x}\rVert$，$\theta = \operatorname{atan2}(y, x)$。 | [P8][p8] |
| 象限 (Quadrant) | 平面被坐标轴分成的四个区域，由分量的正负号决定。 | [P8][p8] |
| atan2 | 接收 $(y, x)$ 两个参数的反正切，能区分象限（取值范围 $(-\pi, \pi]$）。$\arctan(y/x)$ 只在 $x > 0$ 时才等价于它，因此一般情形应使用 `atan2`。 | [P8][p8] |
| 解耦 (Decoupling) | 把“强度（模长 $r$）”与“方向（$\theta$）”分开处理，例如 RoPE 只旋转角度而不改变模长。 | [P8][p8] |
| RGB 色彩立方体 (RGB Color Cube) | $[0, 255]^3 \subset \mathbb{R}^3$，由三原色取值界定的三维特征空间；向量方向对应色调，模长对应亮度。 | [P10][p10] |
| 各向同性缩放 (Isotropic Scaling) | 各坐标轴除以（或乘以）同一个数：方向与各分量的比例不变，只改变模长。 | [P10][p10] |
| 张量 (Tensor) | 多维数组。彩色图像常存为 $(C, H, W)$ 或 $(H, W, C)$ 的张量，每个像素位置的通道切片是一个 RGB 向量。 | [P10][p10] |
| 均值、方差与标准差 (Mean, Variance & Standard Deviation) | 对一列特征：$\mu_j = \frac{1}{N}\sum_i x_{ij}$，$\sigma_j^2 = \frac{1}{N}\sum_i (x_{ij} - \mu_j)^2$，$\sigma_j = \sqrt{\sigma_j^2}$。均值描述平均水平，方差与标准差描述分散程度。 | [P8][p8] |
| Z-score 标准化 (Z-score Standardization) | 按列做 $x' = (x - \mu_j)/\sigma_j$，使该列均值为 $0$、标准差为 $1$。 | [P8][p8] |
| Min-Max 缩放 (Min-Max Scaling) | 按列做 $x' = (x - \min_j)/(\max_j - \min_j)$，使该列落在 $[0, 1]$ 区间。 | [P8][p8] |
| 数据泄漏 (Data Leakage) | 若用包含测试集的全部数据来计算预处理统计量（均值、标准差、最值等），测试信息会提前进入训练，使评估偏乐观；这些统计量应只在训练集上计算。 | [P8][p8] |
| 期望 (Expectation) | 随机变量的理论平均值 $\mathbb{E}[X]$，样本均值是它的估计。方差 $\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]$ 满足 $\operatorname{Var}(cX) = c^2\operatorname{Var}(X)$，且在相互独立（或不相关）时可加。 | [P15][p15] |

## 5. 投影与正交分解 (Projection & Orthogonal Decomposition)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 张成 (Span) | 一组向量所有线性组合构成的集合。 | [P11][p11] |
| 子空间 (Subspace) | 由张成得到的、过原点的向量集合；例如 3D 中两个不共线的向量张成一张过原点的平面。 | [P11][p11] |
| 正交 (Orthogonal) | 点积为 $0$：$\mathbf{u}\cdot\mathbf{v} = 0$。是“垂直”在任意维度中的推广；对非零向量，正交等价于夹角 $90^\circ$。 | [P11][p11] |
| 标量投影 (Scalar Projection / Component) | $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{b}\rVert_2}$，$\mathbf{a}$ 在 $\mathbf{b}$ 方向上的有符号长度（一个数）。 | [P11][p11] |
| 向量投影 (Vector Projection) | $\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{b}\rVert_2^2}\,\mathbf{b}$，$\mathbf{a}$ 中沿 $\mathbf{b}$ 方向的那部分（一个向量）。 | [P11][p11] |
| 残差向量 (Residual Vector) | $\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a})$，与 $\mathbf{b}$ 正交的剩余部分。 | [P11][p11] |
| 概念擦除 (Concept Erasure) | 从表征中减去某个属性方向上的投影、保留正交残差，使结果与该方向正交。 | [P11][p11] |
| Gram–Schmidt 正交化 (Gram–Schmidt Orthogonalization) | 把一组线性无关的向量逐个“减去在已有方向上的投影、再归一化”，得到标准正交基：$\mathbf{r}_k = \mathbf{b}_k - \sum_{j<k}(\mathbf{b}_k\cdot\mathbf{q}_j)\,\mathbf{q}_j$，$\mathbf{q}_k = \mathbf{r}_k/\lVert\mathbf{r}_k\rVert$。若某个 $\mathbf{r}_k = \mathbf{0}$，说明这组向量线性相关。 | [P11][p11] |
| QR 分解 (QR Decomposition) | 把矩阵写成正交矩阵 $\mathbf{Q}$ 与上三角矩阵 $\mathbf{R}$ 的乘积，是 Gram–Schmidt 的矩阵形式；PyTorch 的正交初始化即基于它。 | [P11][p11] |

## 6. 线性组合与神经元 (Linear Combinations & Neurons)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 权重 (Weights) | 模型学到的系数，用来缩放各个输入特征；权重向量记作 $\mathbf{w}$。 | [P1][p1], [P4][p4] |
| 偏置 (Bias) | 加在加权和上的常数 $b$，调节神经元的激活基准线。 | [P12][p12] |
| 预激活值 (Pre-activation) | $z = \mathbf{w}\cdot\mathbf{x} + b$，尚未经过激活函数的输出，也常称 *logit*（见 [§11](#11-保留英文的术语-terms-kept-in-english)）。 | [P12][p12] |
| 激活值 (Activation) | 激活函数作用于预激活值后的输出 $a = \sigma(z)$。 | [P1][p1], [P12][p12] |
| 激活函数 (Activation Function) | 对 $z$ 施加的非线性函数 $\sigma(\cdot)$，如 Sigmoid、ReLU、GELU。 | [P12][p12] |
| 仿射变换 (Affine Transformation) | “线性变换 + 平移”：$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。线性变换必须保持原点不动，加上偏置后才允许脱离原点。 | [P12][p12] |
| 线性坍塌 (Linear Collapse) | 若不使用非线性激活函数，任意多层线性层堆叠，等价于一层线性（仿射）变换。 | [P12][p12] |
| 超平面 (Hyperplane) | 满足 $\mathbf{w}\cdot\mathbf{x} + b = 0$ 的点集（2D 为直线，3D 为平面）；$\mathbf{w}$ 是其法向量，该平面把空间分成 $z > 0$ 与 $z < 0$ 两侧。 | [P12][p12] |
| 点到超平面的有符号距离 (Signed Distance to a Hyperplane) | $d(\mathbf{x}) = (\mathbf{w}\cdot\mathbf{x} + b)/\lVert\mathbf{w}\rVert$，即 $\mathbf{x}$ 相对平面上任一点的位移在法向量方向上的标量投影；原点到平面的距离为 $\lvert b\rvert/\lVert\mathbf{w}\rVert$。 | [P12][p12] |
| 矩阵乘向量 (Matrix-Vector Product) | $(m \times n)$ 矩阵乘以 $n$ 维向量得到 $m$ 维向量，第 $i$ 个输出是矩阵第 $i$ 行与输入的点积；一层 $m$ 个神经元的计算即 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。 | [P12][p12] |
| 转置 (Transpose) | 行列互换：$(\mathbf{A}^T)_{ij} = A_{ji}$。向量默认为列向量（$n \times 1$），$\mathbf{x}^T$ 为行向量，因此 $\mathbf{w}\cdot\mathbf{x} = \mathbf{w}^T\mathbf{x}$。 | [P12][p12] |
| 通用函数近似定理 (Universal Approximation Theorem) | 在适当条件下，带非线性激活函数的神经网络可以以任意精度逼近一大类连续函数。 | [P12][p12] |

## 7. 基底与坐标系 (Basis & Coordinate Systems)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 基底 (Basis) | 张成整个空间且线性无关的一组向量；$\mathbb{R}^n$ 的基底恰含 $n$ 个向量。常被形象地称为 *building blocks*。 | [P13][p13] |
| 线性无关 (Linear Independence) | 组内任何一个向量都不能由其余向量线性组合得到；保证了向量在基底下的坐标唯一。 | [P13][p13] |
| 线性相关 (Linear Dependence) | 组内某个向量可由其余向量线性组合得到，即存在“多余”的方向。 | [P13][p13] |
| 坐标 (Coordinates) | 向量在给定基底下的系数 $(c_1, \dots, c_n)$，满足 $\mathbf{v} = \sum_i c_i\mathbf{b}_i$。同一个向量在不同基底下的坐标不同。 | [P13][p13] |
| 标准基向量 (Standard Basis Vector) | $\hat{\mathbf{e}}_i$：第 $i$ 位为 $1$、其余为 $0$ 的向量，如 $\mathbb{R}^2$ 中的 $[1, 0]$ 与 $[0, 1]$。 | [P13][p13] |
| 标准正交基 (Orthonormal Basis) | 两两正交且各自单位长度的基底：$\mathbf{q}_i\cdot\mathbf{q}_j = \delta_{ij}$。此时坐标可用点积直接读出：$c_i = \mathbf{v}\cdot\mathbf{q}_i$。 | [P13][p13] |
| 克罗内克 δ (Kronecker Delta) | $\delta_{ij} = 1$（$i = j$），$\delta_{ij} = 0$（$i \ne j$）。 | [P13][p13] |
| 格拉姆矩阵 (Gram Matrix) | 一组向量两两点积排成的矩阵 $\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$；$\mathbf{G} = \mathbf{I}$ 当且仅当这组向量标准正交。 | [P13][p13] |
| 正交矩阵 (Orthogonal Matrix) | 各列构成标准正交基的方阵，满足 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$、$\mathbf{Q}^{-1} = \mathbf{Q}^T$；保持向量的长度与夹角。 | [P13][p13] |
| 列空间 (Column Space) | 矩阵各列的所有线性组合，即 $\mathbf{W}\mathbf{x}$ 所有可能的输出。 | [P13][p13] |
| 秩 (Rank) | 线性无关的列的个数，等于列空间的维数。 | [P13][p13] |
| 可逆矩阵 (Invertible Matrix) | 每个输出都能唯一还原为输入的方阵；等价于列线性无关、秩等于阶数、行列式非零。 | [P13][p13] |
| 行列式 (Determinant) | $2 \times 2$ 矩阵（第一行 $a, b$，第二行 $c, d$）的行列式为 $ad - bc$；$\lvert\det\rvert$ 是两列张成的平行四边形面积，$\det = 0$ 当且仅当两列共线、矩阵不可逆。 | [P13][p13] |
| 嵌入 (Embedding) | 把词等离散对象映射为稠密向量；训练后的相似度反映共现统计与语义关系，而不是拼写相似。 | [P3][p3], [P13][p13] |
| 读出 (Readout) | 用点积 $\mathbf{m}\cdot\hat{\mathbf{q}}_j$ 从合并向量中取出沿某个方向的分量；若各写入方向标准正交，读出值恰为各路原始系数。 | [P14][p14] |
| 干扰 (Interference) | 写入方向不正交时，读某一方向会混入其他信号的贡献，大小 = 对方强度 × 两方向余弦相似度（如 $3 + 2\cos\theta$ 中的 $2\cos\theta$）。 | [P14][p14] |
| 近似正交 (Near-Orthogonality) | 高维空间中随机单位向量的余弦相似度均值为 $0$、标准差约 $1/\sqrt{d}$，因此随机方向几乎互相正交；近似正交的方向数量可远多于维度 $d$。推导见 P13 AI 拓展 §5，P14 用它解释 residual stream 如何承载大量信息。 | [P13][p13], [P14][p14] |

## 8. 正则化与训练稳定性 (Regularization & Training Stability)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 正则化 (Regularization) | 在损失函数中加入对权重的惩罚项，限制模型复杂度，以提升泛化能力。 | [P9][p9] |
| 正则化惩罚项 (Regularization Penalty) | $\lambda\lVert\mathbf{w}\rVert_1$（L1）或 $\lambda\lVert\mathbf{w}\rVert_2^2$（L2），其中 $\lambda > 0$ 控制惩罚强度。 | [P9][p9] |
| L1 正则化 (L1 Regularization / Lasso) | 惩罚 L1 范数；倾向于把不重要特征的权重压成 $0$，得到稀疏模型。 | [P9][p9] |
| L2 正则化 (L2 Regularization / Ridge) | 惩罚 L2 范数的平方；均匀地缩小所有权重，使权重小而分散。在优化器语境下常称**权重衰减**。 | [P9][p9] |
| 权重衰减 (Weight Decay) | 让权重在每步更新中按比例衰减、保持较小，从而限制模型复杂度、提升泛化。对 SGD，它与“在损失中加 $\lambda\lVert\mathbf{w}\rVert_2^2$ 的 L2 惩罚”等价；对 Adam 等自适应优化器二者不等价，AdamW 把衰减与梯度更新解耦。 | [P5][p5], [P9][p9] |
| 梯度爆炸 (Exploding Gradients) | 训练中梯度数值变得过大，使参数更新失控、训练极不稳定；权重的 L2 范数过大是诱因之一。 | [P5][p5] |
| 梯度 (Gradient) | 损失函数对每个参数的偏导数组成的向量，与参数同形状，指示参数应如何调整。导数与链式法则将在后续章节系统讲解。 | [P5][p5] |
| 梯度裁剪 (Gradient Clipping) | 按范数裁剪：若 $\lVert\mathbf{g}\rVert_2 > c$，令 $\mathbf{g} \leftarrow c\,\mathbf{g}/\lVert\mathbf{g}\rVert_2$。长度被压到 $c$、方向不变，用于限制单步更新的幅度、缓解梯度爆炸。 | [P5][p5] |
| 残差连接 / 跳跃连接 (Residual / Skip Connection) | 把某层的输入直接加到该层的输出上：$\mathbf{y}=\mathbf{x}+F(\mathbf{x})$。反向传播时 $\partial\mathbf{y}/\partial\mathbf{x}=\mathbf{I}+\mathbf{J}_F$，梯度多了一条不经过 $F$ 的直通路径，可缓解深层网络的训练困难。要求 $F(\mathbf{x})$ 与 $\mathbf{x}$ 形状相同。 | [P14][p14] |
| 恒等映射 (Identity Mapping) | 输出等于输入的映射，即残差连接中跳连支路所做的事。 | [P14][p14] |
| 雅可比矩阵 (Jacobian) | 向量值函数的所有偏导数组成的矩阵 $\mathbf{J}_F=\partial F/\partial\mathbf{x}$，描述输出对输入的局部线性变化。 | [P14][p14] |
| 权重初始化 (Weight Initialization) | 训练开始前为权重赋予的初值；初值的尺度决定信号逐层被放大还是缩小。输入各分量独立、零均值、单位方差时，$\operatorname{Var}(\mathbf{w}\cdot\mathbf{x})=\lVert\mathbf{w}\rVert_2^2$。 | [P15][p15] |
| 对称性破缺 (Symmetry Breaking) | 用随机初始化让同一层的神经元从一开始就彼此不同；若权重全为 $0$，同层神经元的输出与梯度完全相同，永远无法分化。 | [P15][p15] |
| 激活爆炸与消失 (Exploding / Vanishing Activations) | 每层对信号的放大倍数大于（小于）$1$ 时，激活的量级随深度指数增长（衰减）。 | [P15][p15] |
| 稀疏性 (Sparsity) | 权重中大量分量恰好为 $0$。 | [P9][p9] |
| 单位球 (Unit Ball) | 到原点的距离（按所用范数）不超过 $1$ 的点集。2D 中 L1 单位球是菱形（尖角落在坐标轴上，对应稀疏性），L2 单位球是圆形。 | [P9][p9] |
| 次梯度 (Subgradient) | 在不可导点上用来替代梯度的“斜率”；如 $\lvert w\rvert$ 在 $w = 0$ 处的次梯度可取 $[-1, 1]$ 内的任意值。 | [P9][p9] |
| 特征选择 (Feature Selection) | 剔除不重要的特征；L1 把无关特征的权重压成 $0$，起到这一作用。 | [P9][p9] |
| 模型剪枝 (Model Pruning) | 部署前把权重为 $0$ 的连接从网络中物理剔除，节省存储并加速推理。 | [P9][p9] |
| 等高线 (Contour Lines) | 损失函数在权重空间中取值相同的点连成的曲线；越靠近中心，损失越小。 | [P9][p9] |
| 参数 (Parameters) | 由训练（反向传播）自动学习的量，如权重 $\mathbf{w}$、偏置 $b$。 | [P9][p9] |
| 超参数 (Hyperparameters) | 训练前由人手动设定的量，如惩罚强度 $\lambda$、学习率 $\eta$。 | [P9][p9] |
| 学习率 (Learning Rate, LR) | 控制每次参数更新步长的超参数。 | [P1][p1] |
| 泛化能力 (Generalization) | 模型在未见过的数据上的表现。 | [P9][p9] |
| 过拟合 (Overfitting) | 模型在训练集上表现很好、在新数据上表现变差。 | [P8][p8] |
| 可解释性 (Interpretability) | 人能理解模型依据哪些特征做出决策的程度；L1 的稀疏性有助于定位关键特征。 | [P9][p9] |

## 9. 深度学习架构中的向量 (Vectors in Deep Learning Architectures)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 注意力机制 (Attention Mechanism) | 用 Query 与 Key 向量的相似度（点积）决定对序列中各 Token 分配多少“注意力”。 | [P7][p7] |
| 向量检索 (Vector Search) | 在大量嵌入中查找与查询向量最相近的若干个。常先做 L2 归一化再用内积检索：此时内积等于余弦相似度，排序也与欧氏距离一致。 | [P7][p7] |
| 缩放点积注意力 (Scaled Dot-Product Attention) | 分数为 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$。除以 $\sqrt{d_k}$ 是为了抑制点积的方差随维度 $d_k$ 增大而增长（在各分量独立、零均值、单位方差的假设下，方差等于 $d_k$），避免 Softmax 饱和、梯度趋近于 $0$。注意：点积 $= \cos\theta\cdot\lVert\mathbf{q}\rVert\lVert\mathbf{k}\rVert$，只有当 $\mathbf{q}$、$\mathbf{k}$ 已归一化（如 QK-Norm）时才等于余弦相似度。推导见 P15 AI 拓展 §2：$d_k = 64$ 时点积的标准差为 $8$，分数 $[8, 0]$ 经 Softmax 后约为 $[0.9997, 0.0003]$，几乎饱和；除以 $8$ 后约为 $[0.731, 0.269]$。 | [P7][p7], [P15][p15] |
| 卷积神经网络 (Convolutional Neural Network, CNN) | 用卷积核在输入网格上滑动、做局部点积的网络，擅长处理图像。 | [P10][p10] |
| 卷积核 (Convolution Kernel / Filter) | 一组权重；在图像局部窗口上滑动，每处把窗口内的像素展开成向量，与核权重做一次点积。作用于 RGB 图像的首层 $3\times3$ 卷积核实际是 $3\times3\times3$，即 $27$ 维权重向量。 | [P10][p10] |
| 局部连接 (Local Connectivity) | 每次只处理一个小窗口（如 $3\times3$ 邻域）内的像素。 | [P10][p10] |
| 权重共享 (Weight Sharing) | 同一个卷积核在整张图像上共用同一套权重，使参数量大幅下降。 | [P10][p10] |
| ResNet (Residual Network) | 使用残差连接的深层卷积网络（He et al., 2015），使上百层的网络可以训练。 | [P14][p14] |

## 10. 易混淆概念对照 (Commonly Confused Pairs)

**① 三类“数值控制”手段**（出处：[P8][p8]）

| | 作用对象 | 做法 | 目的 |
| --- | --- | --- | --- |
| 按列特征缩放 (Column-wise Feature Scaling, Z-score / Min-Max) | 数据集的**某一列特征** | 对同一特征跨样本做平移与缩放 | 消除不同特征间的量纲差异 |
| 样本级 L2 归一化 (Sample-wise L2 Normalization) | **单个样本向量** $\mathbf{x}$ | $\hat{\mathbf{u}} = \mathbf{x}/\lVert\mathbf{x}\rVert_2$，强制模长为 $1$ | 剥离绝对强度（如亮度），使点积等价于余弦相似度 |
| L2 权重衰减 (L2 Weight Decay) | 模型的**权重参数** $\mathbf{w}$ | 在损失中对 $\lVert\mathbf{w}\rVert_2^2$ 施加惩罚 | 限制模型复杂度，抑制过拟合（同时有助于控制权重尺度） |

**② 其他常见易混项**

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 基底 vs. 正交基 vs. 标准正交基 | 逐级加强：基底只要求张成且线性无关；正交基再要求两两正交；标准正交基再要求各自单位长度。 | [P13][p13] |
| 正交 vs. 垂直 | 垂直是 2D/3D 的几何说法；正交以 $\mathbf{u}\cdot\mathbf{v} = 0$ 定义，适用于任意维度。零向量与任何向量都正交，故说“垂直”需要向量非零。 | [P11][p11], [P13][p13] |
| 标量投影 vs. 向量投影 | 前者是一个有符号的数（长度），后者是一个沿目标方向的向量。 | [P11][p11] |
| 线性变换 vs. 仿射变换 | 线性变换保持原点不动；仿射变换 = 线性变换 + 平移（偏置）。 | [P12][p12] |
| 归一化（单位化）vs. 正交变换 | 归一化把长度缩成 $1$；正交变换在不改变长度的前提下换坐标轴。 | [P6][p6], [P13][p13] |
| 参数 vs. 超参数 | 参数由训练自动学习；超参数由人在训练前设定。 | [P9][p9] |
| L1 vs. L2 正则化 | L1 产生稀疏权重（把不重要的压成 $0$）；L2 使权重小而分散。 | [P9][p9] |
| 相加 (Add) vs. 拼接 (Concatenate) | 相加要求同维度、位置语义对齐，输出维度不变，来源信息混合；拼接使输出维度相加，来源信息分开保留。相加是“拼接 + 线性层”在权重取单位矩阵时的特例。 | [P14][p14] |
| 不同范数下的“更近” | 同一对向量在不同范数下可能得出相反的结论，如 $[3,0,0,0]$ 与 $[2,2,0,0]$：L1 认为前者更近，L2 认为后者更近。比较必须在同一种度量下进行。 | [P15][p15] |
| 标量乘法 vs. 逐元素乘法 | 标量乘法用一个数缩放整个向量，方向不变或反转；逐元素乘法（$\odot$）每个分量有自己的系数，一般会改变方向。神经元是逐元素相乘后再求和（即点积）。 | [P4][p4] |
| LayerNorm vs. RMSNorm | LayerNorm 先减均值、再除以标准差；RMSNorm 不减均值，直接除以均方根，忽略 $\epsilon$ 与增益时等于 $\sqrt{d}\cdot\mathbf{x}/\lVert\mathbf{x}\rVert$，与单位向量归一化只差一个常数倍。 | [P6][p6] |
| 欧氏距离 vs. 余弦相似度 | 一般情况下二者可能给出不同的远近排序；对单位向量，$\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert^2 = 2 - 2\cos\theta$，排序完全一致。 | [P7][p7] |
| 正交 vs. 无关 | $\cos\theta = 0$ 只说明在该表示空间中没有线性对齐，并不等于统计上独立，或语义上毫无联系。 | [P7][p7] |
| 预激活值 $z$ vs. 到超平面的距离 | $z = \mathbf{w}\cdot\mathbf{x} + b = \lVert\mathbf{w}\rVert\cdot d(\mathbf{x})$，只有 $\lVert\mathbf{w}\rVert = 1$ 时二者相等；$\mathbf{w}$、$b$ 同乘 $2$ 会让 $z$ 翻倍，但平面与距离都不变。 | [P12][p12] |

## 11. 保留英文的术语 (Terms Kept in English)

以下术语没有合适或通用的中文译法，本仓库直接使用英文。

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| building blocks | 指基向量 / 基底：用来“拼出”空间中所有向量的一组基本方向向量。不译作“积木”。 | [P13][p13] |
| logit | 即预激活值 $z = \mathbf{w}\cdot\mathbf{x} + b$：尚未送入 Sigmoid 或 Softmax 的原始未归一化分数，取值范围 $(-\infty, +\infty)$。 | [P12][p12] |
| token | 序列模型处理的最小单位（词或子词片段）。 | [P7][p7] |
| Query / Key | 注意力机制中的查询向量与键向量；二者的点积（经缩放）给出相关性分数。 | [P7][p7] |
| Softmax | 把一组 logits 转成和为 $1$ 的概率分布：$\operatorname{softmax}(\mathbf{s})_i = e^{s_i}/\sum_j e^{s_j}$。它对分数差距很敏感，差距过大时输出接近 One-Hot（饱和），梯度趋近于 $0$。 | [P12][p12], [P15][p15] |
| Sigmoid | $\sigma(z) = \dfrac{1}{1+e^{-z}}$，把数值压缩到 $(0, 1)$；$\lvert z\rvert$ 较大时梯度趋近于 $0$。 | [P12][p12] |
| ReLU | $\max(0, z)$：负数截断为 $0$，正数原样通过。 | [P12][p12] |
| GELU | ReLU 的平滑版本，是 Transformer 类模型的主流激活函数。 | [P12][p12] |
| Batch Normalization | 沿 batch 维度，对每个特征通道做标准化，控制激活值的分布与幅度。 | [P6][p6] |
| Layer Normalization | 对单个样本（如一个 token）的特征维度做标准化（减均值、除以标准差），再施加可学习的缩放与平移；忽略数值稳定项 $\epsilon$ 与可学习增益时，输出的 L2 范数恒为 $\sqrt{d}$（$d$ 为特征维度）。 | [P6][p6] |
| RMSNorm (Root Mean Square Normalization) | 不减均值，直接除以均方根 $\operatorname{RMS}(\mathbf{x}) = \lVert\mathbf{x}\rVert/\sqrt{d}$，再施加可学习增益；忽略 $\epsilon$ 与增益时输出为 $\sqrt{d}\cdot\mathbf{x}/\lVert\mathbf{x}\rVert$。LLaMA 等大模型采用。 | [P6][p6] |
| One-Hot | 长度为 $V$、仅一位为 $1$ 其余为 $0$ 的向量，即 $\mathbb{R}^V$ 的标准基向量；任意两个不同的 One-Hot 向量正交、距离恒为 $\sqrt{2}$。 | [P13][p13] |
| RoPE (Rotary Position Embedding) | 把 query/key 向量的维度两两分组，按位置旋转角度而不改变模长；位置 $m$ 与 $n$ 的 Query、Key 点积只依赖相对距离 $n - m$。 | [P8][p8], [P13][p13] |
| PCA (Principal Component Analysis) | 以数据协方差矩阵的标准正交特征向量为新基底，使各坐标彼此不相关；按方差排序后保留前 $k$ 个坐标即可降维。 | [P13][p13] |
| residual stream | Transformer 中贯穿各层的主干向量：每个子层（注意力、前馈网络）的输出都被加回其中，因此最终表示是初始嵌入与各模块输出之和。 | [P14][p14] |
| superposition | 可解释性研究中的假说：模型用近似正交（而非严格正交）的方向，在同一个向量里存放多于维度数的特征，代价是少量干扰，适合稀疏特征。是常用直觉，不是已证明的定理。 | [P14][p14] |
| fan-in | 一个神经元接收的输入个数，即其权重向量的维度 $n_{\text{in}}$；初始化方差通常与 $1/n_{\text{in}}$ 成正比。 | [P15][p15] |
| Xavier (Glorot) initialization | 权重方差取 $2/(n_{\text{in}}+n_{\text{out}})$，在前向与反向的方差保持之间折中；适用于线性或近似线性的激活（如 tanh）。 | [P15][p15] |
| He (Kaiming) initialization | 权重方差取 $2/n_{\text{in}}$，用于 ReLU：补偿 ReLU 截掉的一半二阶矩，使每层激活的方差大致不变。 | [P15][p15] |

---

[p1]: ./chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md
[p2]: ./chapter-01-vector-foundations/02-vector-addition-combining-signals.md
[p3]: ./chapter-01-vector-foundations/03-vector-subtraction-measuring-displacement.md
[p4]: ./chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md
[p5]: ./chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md
[p6]: ./chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md
[p7]: ./chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md
[p8]: ./chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md
[p9]: ./chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md
[p10]: ./chapter-01-vector-foundations/10-plotting-3d-input-vectors.md
[p11]: ./chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md
[p12]: ./chapter-01-vector-foundations/12-linear-combination-neuron-input.md
[p13]: ./chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md
[p14]: ./chapter-01-vector-foundations/14-add-three-input-feature-vectors.md
[p15]: ./chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md
