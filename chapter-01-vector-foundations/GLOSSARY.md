# 第 1 章术语表 (Chapter 1 Glossary)

收录第 1 章首次系统讲解的术语、符号与易混淆概念。每条只给出一两句定义，推导与例子见“出处”中的文章。使用说明、翻译约定与其他章节的术语表见 [术语表索引](../GLOSSARY.md)。

* [符号速查 (Notation Quick Reference)](#符号速查-notation-quick-reference)
* [基础概念与运算 (Foundations & Basic Operations)](#基础概念与运算-foundations--basic-operations)
* [度量与相似度 (Metrics & Similarity)](#度量与相似度-metrics--similarity)
* [特征空间与坐标 (Feature Space & Coordinates)](#特征空间与坐标-feature-space--coordinates)
* [投影与正交分解 (Projection & Orthogonal Decomposition)](#投影与正交分解-projection--orthogonal-decomposition)
* [线性组合与神经元 (Linear Combinations & Neurons)](#线性组合与神经元-linear-combinations--neurons)
* [基底与坐标系 (Basis & Coordinate Systems)](#基底与坐标系-basis--coordinate-systems)
* [正则化与训练稳定性 (Regularization & Training Stability)](#正则化与训练稳定性-regularization--training-stability)
* [深度学习架构中的向量 (Vectors in Deep Learning Architectures)](#深度学习架构中的向量-vectors-in-deep-learning-architectures)
* [易混淆概念对照 (Commonly Confused Pairs)](#易混淆概念对照-commonly-confused-pairs)
* [保留英文的术语 (Terms Kept in English)](#保留英文的术语-terms-kept-in-english)

---

## 符号速查 (Notation Quick Reference)

| 符号 | 含义 | 出处 |
| --- | --- | --- |
| $\mathbf{x}, \mathbf{v}, \mathbf{w}$ | 粗体小写：向量 | [P1][p1] |
| $x_i,\ v_i$ | 向量的第 $i$ 个分量 | [P2][p2] |
| $\alpha,\ w,\ b$ | 普通字母：标量（缩放因子、权重分量、偏置） | [P1][p1], [P4][p4] |
| $\mathbb{R}^n$ | $n$ 维实数向量空间 | [P1][p1], [P9][p9] |
| $\lVert\mathbf{x}\rVert_1,\ \lVert\mathbf{x}\rVert_2$ | L1 / L2 范数；不带下标时默认指 L2 范数 | [P5][p5], [P9][p9] |
| $\lVert\mathbf{x}\rVert_\infty,\ \rho(\mathbf{x})$ | L∞ 范数；L1/L2 比值 $\lVert\mathbf{x}\rVert_1/\lVert\mathbf{x}\rVert_2$ | [P15][p15] |
| $\hat{\mathbf{u}}$ | 单位向量，如 $\mathbf{x}/\lVert\mathbf{x}\rVert$ | [P6][p6] |
| $\hat{\mathbf{e}}_i$ | 标准基向量：第 $i$ 位为 $1$，其余为 $0$ | [P13][p13] |
| $\mathbf{a}\cdot\mathbf{b}$ | 点积 | [P7][p7], [P16][p16] |
| $\theta$ | 两向量的夹角，或极坐标中的方向角 | [P7][p7], [P8][p8] |
| $\odot$ | 逐元素乘法（Hadamard 积） | [P4][p4] |
| $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}),\ \operatorname{proj}_{\mathbf{b}}(\mathbf{a}),\ \mathbf{r}$ | 标量投影、向量投影、残差向量 | [P11][p11] |
| $z,\ a,\ \sigma(\cdot)$ | 预激活值、激活值、激活函数 | [P12][p12], [P18][p18] |
| $\mathbf{x}^T,\ \mathbf{A}^T$ | 转置；向量默认是列向量，$\mathbf{w}\cdot\mathbf{x} = \mathbf{w}^T\mathbf{x}$ | [P12][p12], [P31][p31], [P35][p35] |
| $\mathbf{W},\ \mathbf{E},\ \mathbf{Q},\ \mathbf{G},\ \mathbf{I}$ | 权重矩阵、嵌入矩阵、基底矩阵、格拉姆矩阵、单位矩阵 | [P12][p12], [P13][p13], [P36][p36] |
| $\mathbf{W}_{:,j},\ \mathbf{E}_{k,:}$ | 矩阵的第 $j$ 列、第 $k$ 行 | [P13][p13], [P31][p31] |
| $\delta_{ij}$ | 克罗内克 δ：$i = j$ 时为 $1$，否则为 $0$ | [P13][p13], [P36][p36] |
| $\det(\mathbf{A})$ | 行列式；$2\times 2$ 矩阵（第一行 $a, b$，第二行 $c, d$）为 $ad - bc$ | [P13][p13], [P31][p31] |
| $\lambda,\ \eta$ | 正则化强度、学习率（均为超参数） | [P9][p9], [P1][p1] |
| $\mathbf{g}$ | 梯度向量，与参数同形状 | [P5][p5] |
| $\epsilon$ | 数值稳定项：防止除以零的极小正数 | [P6][p6] |
| $\mu_j,\ \sigma_j$ | 第 $j$ 列特征的均值、标准差（勿与激活函数 $\sigma(\cdot)$ 混淆） | [P8][p8] |
| $\mathbf{f}_i,\ \mathbf{m}$ | 第 $i$ 个模块输出的特征向量、相加后的合并向量 | [P14][p14] |
| $\hat{\mathbf{q}}_j,\ c_j$ | 写入方向（单位向量）与写入系数；读出为 $\mathbf{m}\cdot\hat{\mathbf{q}}_j$ | [P14][p14] |
| $F(\mathbf{x}),\ \mathbf{J}_F$ | 残差函数及其雅可比矩阵 $\partial F/\partial\mathbf{x}$ | [P14][p14] |
| $\mathbb{E}[X],\ \operatorname{Var}(X)$ | 随机变量的期望、方差 | [P15][p15] |
| $n_{\text{in}},\ \sigma^2$ | 扇入（神经元的输入个数）、每个权重分量的初始化方差 | [P15][p15] |
| $-\mathbf{v}$ | 相反向量：每个分量变号 | [P3][p3] |
| $\hat{\mathbf{y}},\ \mathbf{e}$ | 预测值、误差向量 $\hat{\mathbf{y}} - \mathbf{y}$ | [P3][p3] |
| $\operatorname{RMS}(\mathbf{x})$ | 均方根 $\lVert\mathbf{x}\rVert/\sqrt{d}$ | [P6][p6] |
| $\boldsymbol{\gamma},\ \boldsymbol{\beta}$ | 归一化层的可学习增益与偏移 | [P6][p6] |

## 基础概念与运算 (Foundations & Basic Operations)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 标量 (Scalar) | 单个数值，如学习率、偏置 $b$、缩放因子 $w$。 | [P1][p1] |
| 向量 (Vector) | 有序的一组数 $[v_1, \dots, v_n]$，可看作特征空间中的一个点，也可看作带方向与长度的箭头。 | [P1][p1] |
| 维度 (Dimension) | 向量所含分量的个数；只有同维度的向量才能相加或做点积。 | [P1][p1] |
| 分量 (Component) | 向量第 $i$ 个位置上的数值 $v_i$，在特征向量中即第 $i$ 个特征值。 | [P1][p1], [P2][p2], [P8][p8] |
| 逐元素运算 (Element-wise Operation) | 对两个同维度向量的对应分量分别运算，结果仍是同维度向量。 | [P2][p2], [P3][p3] |
| 向量加法 (Vector Addition) | 逐元素相加，用于汇聚、叠加多个信号。 | [P2][p2] |
| 向量减法 (Vector Subtraction) | 对应分量相减，等于加上相反向量；不满足交换律，$\mathbf{q} - \mathbf{p} = -(\mathbf{p} - \mathbf{q})$。 | [P3][p3] |
| 首尾相接 / 平行四边形法则 (Head-to-Tail / Parallelogram Rule) | 把 $\mathbf{b}$ 的起点接到 $\mathbf{a}$ 的终点，从原点指向 $\mathbf{b}$ 终点的箭头就是 $\mathbf{a} + \mathbf{b}$。两种先后顺序围成平行四边形，对角线相同，体现交换律。 | [P2][p2] |
| 位移向量 (Displacement Vector) | $\mathbf{d} = \mathbf{p} - \mathbf{q}$（终点减起点），从 $\mathbf{q}$ 指向 $\mathbf{p}$，长度即两点间的距离。 | [P3][p3] |
| 缩放因子 (Scaling Factor) | 与向量相乘的标量 $w$：$\lvert w\rvert > 1$ 时放大，$0 < \lvert w\rvert < 1$ 时缩小。 | [P4][p4] |
| 翻转 (Flipping) | 负的缩放因子使向量方向反转。 | [P4][p4] |
| 零向量 (Zero Vector) | 所有分量都为 $0$ 的向量 $\mathbf{0}$：没有方向、无法归一化，与任何向量的点积都是 $0$。 | [P2][p2], [P4][p4], [P6][p6], [P37][p37] |
| 逐元素乘法 / Hadamard 积 (Element-wise / Hadamard Product) | $\mathbf{a}\odot\mathbf{b} = [a_1b_1, \dots, a_nb_n]$，一般会改变方向；各分量求和即点积。常用于门控与 Dropout 掩码。 | [P4][p4], [P16][p16], [P28][p28], [P31][p31] |
| 线性组合 (Linear Combination) | 若干向量各乘一个系数后相加 $\sum_i c_i\mathbf{v}_i$；神经元的加权求和是它的一个实例。 | [P12][p12] |
| 交换律与结合律 (Commutativity & Associativity) | 向量加法满足交换律与结合律，所以多个向量相加与顺序、分组无关（浮点运算可能有微小的舍入差异）。 | [P14][p14] |
| 特征融合 (Feature Fusion) | 把多个来源的特征合并成一个表示，常用相加、拼接或加权求和。 | [P14][p14] |
| 拼接 (Concatenation) | 把多个向量首尾相接成更长的向量（维度相加），各来源的信息分开保留。 | [P2][p2], [P14][p14] |
| 形状 (Shape) | 张量各轴长度组成的元组，如标量 `()`、三维向量 `(3,)`。 | [P1][p1] |
| 平均池化 (Mean Pooling) | 把一组向量（如一句话中各 token 的向量）取平均，汇总成一个向量。 | [P2][p2] |
| 整数溢出 (Integer Overflow) | 结果超出整数类型的范围后回绕，如 `uint8` 中 $200 + 100 = 44$、$2 - 7 = 251$。 | [P2][p2], [P3][p3] |
| 相反向量 (Opposite Vector) | 每个分量变号得到的 $-\mathbf{v}$，满足 $\mathbf{v} + (-\mathbf{v}) = \mathbf{0}$；减法就是加上相反向量。 | [P3][p3] |
| 位置向量 (Position Vector) | 从原点指向某点的向量，分量即该点坐标；它依赖原点，两点间的位移则不依赖。 | [P3][p3] |
| 数乘 / 标量乘法 (Scalar Multiplication) | 每个分量乘以同一个数 $w$：长度变为 $\lvert w\rvert$ 倍，$w > 0$ 时方向不变，$w < 0$ 时反转。 | [P4][p4] |
| 标量除法 (Scalar Division) | 每个分量都除以同一个非零标量 $c$，即 $\mathbf{x}/c = \tfrac{1}{c}\mathbf{x}$，是数乘的特例。 | [P6][p6] |

## 度量与相似度 (Metrics & Similarity)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 模长 / 范数 (Magnitude / Norm) | 衡量向量“大小”的函数，最常用的是 L2 范数。 | [P5][p5] |
| 范数公理 (Norm Axioms) | 范数须满足正定性、齐次性 $\lVert c\mathbf{v}\rVert = \lvert c\rvert\lVert\mathbf{v}\rVert$ 与三角不等式。L1、L2、L∞ 都满足，L0 不满足齐次性。 | [P5][p5] |
| L2 范数 (L2 Norm / Euclidean Norm) | $\lVert\mathbf{x}\rVert_2 = \sqrt{\sum_i x_i^2}$，各分量平方和的平方根。 | [P5][p5], [P9][p9] |
| L1 范数 (L1 Norm / Manhattan Norm) | $\lVert\mathbf{x}\rVert_1 = \sum_i \lvert x_i\rvert$，各分量绝对值之和。 | [P9][p9] |
| L∞ 范数 (L∞ Norm / Max Norm) | $\lVert\mathbf{x}\rVert_\infty = \max_i\lvert x_i\rvert$，各分量绝对值的最大值。 | [P15][p15] |
| L0“范数” (L0 Pseudo-norm) | 非零分量的个数，用来度量稀疏程度；它不满足齐次性，严格说不是范数。 | [P15][p15], [P44][p44] |
| L1/L2 比值 (L1/L2 Ratio) | $\rho = \lVert\mathbf{x}\rVert_1/\lVert\mathbf{x}\rVert_2 \in [1, \sqrt{n}]$：各分量绝对值相等时最大（最均匀），只有一个分量非零时为 $1$（最集中）。 | [P15][p15] |
| 欧几里得距离 (Euclidean Distance) | 两点间的直线距离，即差向量的 L2 范数 $\lVert\mathbf{p}-\mathbf{q}\rVert_2$。 | [P3][p3], [P5][p5] |
| 曼哈顿距离 (Manhattan Distance) | 沿坐标轴折线行走的距离，即差向量的 L1 范数。 | [P9][p9] |
| 距离度量 (Distance Metric) | 衡量两点远近的函数；范数诱导的距离为 $d(\mathbf{p},\mathbf{q}) = \lVert\mathbf{p}-\mathbf{q}\rVert$。 | [P15][p15] |
| 单位向量 (Unit Vector) | 模长为 $1$ 的向量，只保留方向信息。 | [P6][p6], [P23][p23] |
| 向量归一化 (Vector Normalization) | $\hat{\mathbf{u}} = \mathbf{x}/\lVert\mathbf{x}\rVert$：方向不变、长度变为 $1$，要求 $\mathbf{x} \ne \mathbf{0}$。 | [P6][p6] |
| 数值稳定项 (Epsilon, $\epsilon$) | 加在分母上的极小正数，防止除以零，如 $\mathbf{x}/\max(\lVert\mathbf{x}\rVert, \epsilon)$。 | [P6][p6] |
| 点积 (Dot Product) | $\mathbf{a}\cdot\mathbf{b} = \sum_i a_ib_i = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$，结果是标量。它同时受方向与长度影响。 | [P7][p7], [P16][p16] |
| 夹角 (Angle) | $\theta = \arccos\dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert}$，取值 $[0^\circ, 180^\circ]$。 | [P7][p7] |
| 余弦相似度 (Cosine Similarity) | $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert} \in [-1, 1]$，只看方向、与长度无关。比较相似的程度时应使用它，而不是原始点积。 | [P7][p7], [P17][p17], [P25][p25] |
| 距离–余弦关系 (Distance–Cosine Identity) | $\lVert\mathbf{a}-\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2 - 2\,\mathbf{a}\cdot\mathbf{b}$，对单位向量为 $2 - 2\cos\theta$。所以归一化之后，按欧氏距离与按余弦排序的结果相同。 | [P7][p7] |
| 柯西-施瓦茨不等式 (Cauchy–Schwarz Inequality) | $\lvert\mathbf{a}\cdot\mathbf{b}\rvert \le \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$，等号当且仅当两向量共线；它保证余弦相似度落在 $[-1, 1]$。 | [P7][p7], [P15][p15], [P20][p20], [P21][p21] |
| 三角不等式 (Triangle Inequality) | $\lVert\mathbf{a}+\mathbf{b}\rVert \le \lVert\mathbf{a}\rVert + \lVert\mathbf{b}\rVert$，等号仅在两向量同向时成立。 | [P2][p2], [P5][p5], [P14][p14], [P20][p20] |
| 交叉项 (Cross Term) | $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \lVert\mathbf{b}\rVert^2$ 中的 $2\,\mathbf{a}\cdot\mathbf{b}$：锐角为正、钝角为负、正交为 $0$。 | [P14][p14], [P19][p19] |
| 平方范数 (Squared Norm) | $\lVert\mathbf{v}\rVert_2^2 = \mathbf{v}\cdot\mathbf{v}$，没有根号、处处可导；L2 权重衰减惩罚的就是它。 | [P5][p5] |
| 均方根 (Root Mean Square, RMS) | $\sqrt{\tfrac{1}{d}\sum_i x_i^2} = \lVert\mathbf{x}\rVert/\sqrt{d}$，RMSNorm 的分母。 | [P6][p6] |
| 弧度 (Radian) | 单位圆上圆心角所对的弧长，$180^\circ = \pi$ rad；NumPy 的三角函数都用弧度。 | [P7][p7], [P20][p20] |
| 反余弦 (Arccosine) | 由余弦求角，结果在 $[0, \pi]$；舍入可能让输入略超 $[-1, 1]$，调用前先截断。 | [P7][p7] |

## 特征空间与坐标 (Feature Space & Coordinates)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 特征向量 (Feature Vector) | 一个样本的各个特征值排成的向量 $\mathbf{x} = [x_1, \dots, x_n]$。 | [P8][p8] |
| 特征空间 (Feature Space) | 特征向量所在的空间，每个样本是其中的一个点。 | [P8][p8] |
| 直角坐标 (Cartesian Coordinates) | 用各坐标轴上的分量 $(x, y)$ 描述点的位置。 | [P8][p8] |
| 极坐标 (Polar Coordinates) | 用模长与方向 $(r, \theta)$ 描述点：$r = \lVert\mathbf{x}\rVert$，$\theta = \operatorname{atan2}(y, x)$。 | [P8][p8] |
| 象限 (Quadrant) | 平面被两条坐标轴分成的四个区域，由分量的正负号决定。 | [P8][p8] |
| atan2 | 接收 $(y, x)$ 两个参数的反正切，能区分象限，取值 $(-\pi, \pi]$。$\arctan(y/x)$ 只在 $x > 0$ 时与它等价。 | [P8][p8], [P56][p56] |
| 解耦 (Decoupling) | 把强度（模长 $r$）与方向（$\theta$）分开处理，如 RoPE 只旋转角度、不改变模长。 | [P8][p8] |
| RGB 色彩立方体 (RGB Color Cube) | $[0, 255]^3$ 构成的三维特征空间：向量方向对应色调，模长对应亮度。 | [P10][p10] |
| 各向同性缩放 (Isotropic Scaling) | 各坐标轴乘以同一个数：方向不变，只改变模长。 | [P10][p10] |
| 张量 (Tensor) | 多维数组，如形状为 $(C, H, W)$ 的彩色图像。 | [P1][p1], [P10][p10] |
| 均值、方差与标准差 (Mean, Variance & Standard Deviation) | 一列特征的均值 $\mu_j = \frac{1}{N}\sum_i x_{ij}$ 描述平均水平，方差 $\sigma_j^2 = \frac{1}{N}\sum_i (x_{ij} - \mu_j)^2$ 与标准差 $\sigma_j$ 描述分散程度。 | [P6][p6], [P8][p8] |
| Z-score 标准化 (Z-score Standardization) | 按列做 $(x - \mu_j)/\sigma_j$，使该列均值为 $0$、标准差为 $1$。 | [P8][p8], [P41][p41], [P51][p51] |
| Min-Max 缩放 (Min-Max Scaling) | 按列做 $(x - \min_j)/(\max_j - \min_j)$，使该列落在 $[0, 1]$。 | [P8][p8] |
| 数据泄漏 (Data Leakage) | 用包含测试集的数据计算预处理统计量，使评估偏乐观；这些统计量应只在训练集上计算。 | [P8][p8] |
| 期望 (Expectation) | 随机变量的理论平均值 $\mathbb{E}[X]$。方差 $\operatorname{Var}(X) = \mathbb{E}[(X - \mathbb{E}[X])^2]$ 满足 $\operatorname{Var}(cX) = c^2\operatorname{Var}(X)$，不相关时可加。 | [P15][p15] |
| 中心化 (Centering) | 每个样本减去平均向量，把原点移到数据中心；样本之间的位移不变。 | [P3][p3], [P54][p54] |

## 投影与正交分解 (Projection & Orthogonal Decomposition)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 张成 (Span) | 一组向量所有线性组合构成的集合。 | [P11][p11], [P13][p13] |
| 子空间 (Subspace) | 张成得到的、过原点的向量集合，如 3D 中两个不共线的向量张成的平面。 | [P11][p11] |
| 正交 (Orthogonal) | $\mathbf{u}\cdot\mathbf{v} = 0$，即“垂直”在任意维度中的推广：彼此方向上的投影为 $0$。正交不要求沿坐标轴，如 $[2.4, 3.2] \perp [-2.4, 1.8]$。 | [P11][p11], [P13][p13], [P19][p19] |
| 标量投影 (Scalar Projection / Component) | $\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \mathbf{a}\cdot\mathbf{b}/\lVert\mathbf{b}\rVert$，$\mathbf{a}$ 在 $\mathbf{b}$ 方向上的有符号长度。 | [P11][p11], [P23][p23] |
| 向量投影 (Vector Projection) | $\operatorname{proj}_{\mathbf{b}}(\mathbf{a}) = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\lVert\mathbf{b}\rVert^2}\,\mathbf{b}$，$\mathbf{a}$ 中沿 $\mathbf{b}$ 方向的那部分。 | [P11][p11], [P23][p23] |
| 残差向量 (Residual Vector) | $\mathbf{r} = \mathbf{a} - \operatorname{proj}_{\mathbf{b}}(\mathbf{a})$，与 $\mathbf{b}$ 正交的剩余部分。 | [P11][p11], [P21][p21], [P23][p23] |
| 概念擦除 (Concept Erasure) | 从表征中减去某个属性方向上的投影，只保留与该方向正交的残差。 | [P11][p11] |
| Gram–Schmidt 正交化 (Gram–Schmidt Orthogonalization) | 把线性无关的向量逐个“减去在已有方向上的投影、再归一化”，得到标准正交基。若某一步残差为 $\mathbf{0}$，说明这组向量线性相关。 | [P11][p11] |
| QR 分解 (QR Decomposition) | 把矩阵写成正交矩阵 $\mathbf{Q}$ 与上三角矩阵 $\mathbf{R}$ 的乘积，是 Gram–Schmidt 的矩阵形式。 | [P11][p11] |

## 线性组合与神经元 (Linear Combinations & Neurons)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 神经元 (Neuron) | 输入一组数、输出一个数的计算单元：$a = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$，即加权求和、加偏置、再经激活函数。 | [P1][p1], [神经元][neuron] |
| 权重 (Weights) | 模型学到的系数，用来缩放各个输入特征，记作 $\mathbf{w}$。 | [P1][p1], [P4][p4], [神经元][neuron] |
| 偏置 (Bias) | 加在加权和上的常数 $b$，平移判定的门槛。没有偏置时，决策边界 $\mathbf{w}\cdot\mathbf{x} = 0$ 必过原点。 | [P12][p12], [神经元][neuron], [P46][p46], [P48][p48] |
| 预激活值 (Pre-activation) | $z = \mathbf{w}\cdot\mathbf{x} + b$，尚未经过激活函数的值；输出层的预激活值常称 *logit*。 | [P1][p1], [P12][p12], [P47][p47] |
| 激活值 (Activation) | 激活函数作用于预激活值后的输出 $a = \sigma(z)$。 | [P1][p1], [P12][p12] |
| 激活函数 (Activation Function) | 对 $z$ 施加的非线性函数 $\sigma(\cdot)$，如 Sigmoid、ReLU、GELU。 | [P1][p1], [P12][p12], [神经元][neuron] |
| 前向传播 (Forward Pass) | 数据从输入逐层流向输出的计算，单个神经元为“点积 → 加偏置 → 激活”。与之相对的反向传播 (Backpropagation) 从输出往回计算梯度。 | [P1][p1], [P18][p18], [反向传播][backprop], [P47][p47], [P52][p52] |
| 仿射变换 (Affine Transformation) | “线性变换 + 平移”：$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。线性变换保持原点不动，加上偏置后才能脱离原点。 | [P12][p12], [P37][p37], [P39][p39] |
| 线性坍塌 (Linear Collapse) | 不用非线性激活函数时，任意多层线性层的堆叠等价于一层线性（仿射）变换。 | [P12][p12], [神经元][neuron], [P31][p31], [P34][p34], [P41][p41], [P42][p42], [P49][p49] |
| 超平面 (Hyperplane) | 满足 $\mathbf{w}\cdot\mathbf{x} + b = 0$ 的点集（2D 为直线，3D 为平面），$\mathbf{w}$ 是它的法向量。 | [P12][p12] |
| 分界线 / 决策边界 (Decision Boundary) | 预激活值 $z = 0$ 的超平面，把输入分成两侧；权重决定它的朝向，偏置决定它的位置。 | [P12][p12], [P24][p24], [神经元][neuron], [P48][p48] |
| 点到超平面的有符号距离 (Signed Distance to a Hyperplane) | $d(\mathbf{x}) = (\mathbf{w}\cdot\mathbf{x} + b)/\lVert\mathbf{w}\rVert$；原点到平面的距离为 $\lvert b\rvert/\lVert\mathbf{w}\rVert$。 | [P12][p12], [P48][p48] |
| 矩阵乘向量 (Matrix-Vector Product) | $(m \times n)$ 矩阵乘 $n$ 维向量得到 $m$ 维向量，第 $i$ 个输出是第 $i$ 行与输入的点积。一层 $m$ 个神经元即 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。 | [P12][p12], [P22][p22], [P31][p31], [P34][p34] |
| 转置 (Transpose) | 行列互换 $(\mathbf{A}^T)_{ij} = A_{ji}$；列向量 $\mathbf{x}$ 的转置 $\mathbf{x}^T$ 是行向量。 | [P12][p12], [P31][p31], [P35][p35] |
| 通用函数近似定理 (Universal Approximation Theorem) | 激活函数不是多项式、隐藏层足够宽时，单隐藏层网络能以任意精度逼近有界闭区域上的连续函数。它只保证这样的权重存在，不保证训练能找到。 | [P12][p12] |

## 基底与坐标系 (Basis & Coordinate Systems)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 基底 (Basis) | 张成整个空间且线性无关的一组向量，$\mathbb{R}^n$ 的基底恰含 $n$ 个向量；常被称为 *building blocks*。 | [P13][p13] |
| 线性无关 (Linear Independence) | 组内任何一个向量都不能由其余向量线性组合得到，从而保证坐标唯一。 | [P13][p13] |
| 线性相关 (Linear Dependence) | 组内某个向量可由其余向量线性组合得到，即存在“多余”的方向。 | [P13][p13] |
| 坐标 (Coordinates) | 向量在给定基底下的系数 $(c_1, \dots, c_n)$，满足 $\mathbf{v} = \sum_i c_i\mathbf{b}_i$；换一组基底，坐标就不同。 | [P13][p13] |
| 标准基向量 (Standard Basis Vector) | $\hat{\mathbf{e}}_i$：第 $i$ 位为 $1$、其余为 $0$，如 $[1, 0]$ 与 $[0, 1]$。 | [P13][p13] |
| 标准正交基 (Orthonormal Basis) | 两两正交且各自单位长度的基底，$\mathbf{q}_i\cdot\mathbf{q}_j = \delta_{ij}$；坐标可用点积直接读出：$c_i = \mathbf{v}\cdot\mathbf{q}_i$。 | [P13][p13] |
| 克罗内克 δ (Kronecker Delta) | $i = j$ 时 $\delta_{ij} = 1$，否则 $\delta_{ij} = 0$。 | [P13][p13], [P36][p36] |
| 格拉姆矩阵 (Gram Matrix) | 一组向量两两点积排成的矩阵 $\mathbf{G} = \mathbf{Q}^T\mathbf{Q}$；$\mathbf{G} = \mathbf{I}$ 当且仅当这组向量标准正交。 | [P13][p13] |
| 正交矩阵 (Orthogonal Matrix) | 各列构成标准正交基的方阵，$\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$，保持向量的长度与夹角。 | [P13][p13], [P56][p56] |
| 列空间 (Column Space) | 矩阵各列的所有线性组合，即 $\mathbf{W}\mathbf{x}$ 所有可能的输出。 | [P13][p13], [P31][p31], [P49][p49], [P57][p57] |
| 秩 (Rank) | 线性无关的列的个数，等于列空间的维数。 | [P13][p13], [P32][p32], [P49][p49], [P53][p53] |
| 可逆矩阵 (Invertible Matrix) | 每个输出都能唯一还原为输入的方阵，等价于列线性无关、行列式非零。 | [P13][p13] |
| 行列式 (Determinant) | $2 \times 2$ 矩阵的行列式 $ad - bc$，绝对值是两列张成的平行四边形面积，为 $0$ 当且仅当两列共线。对两个二维向量，$\det(\mathbf{a}, \mathbf{b}) = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\sin\theta$，与点积成对：点积检测垂直，行列式检测平行。 | [P13][p13], [P17][p17], [P31][p31] |
| 嵌入 (Embedding) | 把词等离散对象映射为稠密向量；训练后的相似度反映共现统计与语义关系，而不是拼写。 | [P3][p3], [P13][p13] |
| 读出 (Readout) | 用点积 $\mathbf{m}\cdot\hat{\mathbf{q}}_j$ 取出合并向量沿某个方向的分量；写入方向标准正交时，读出值恰为原始系数。 | [P14][p14] |
| 干扰 (Interference) | 写入方向不正交时，读某一方向会混入其他信号，大小为对方强度乘以两方向的余弦相似度。 | [P14][p14] |
| 近似正交 (Near-Orthogonality) | 高维中随机单位向量的余弦约为 $0 \pm 1/\sqrt{d}$，所以随机方向几乎互相正交；近似正交的方向可以远多于 $d$ 个。 | [P13][p13], [P14][p14] |

## 正则化与训练稳定性 (Regularization & Training Stability)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 正则化 (Regularization) | 在损失中加入对权重的惩罚项，限制模型复杂度，以提升泛化能力。 | [P9][p9] |
| 正则化惩罚项 (Regularization Penalty) | $\lambda\lVert\mathbf{w}\rVert_1$（L1）或 $\lambda\lVert\mathbf{w}\rVert_2^2$（L2），$\lambda > 0$ 控制惩罚强度。 | [P5][p5], [P9][p9] |
| L1 正则化 (L1 Regularization / Lasso) | 惩罚 L1 范数，倾向于把不重要特征的权重压成 $0$，得到稀疏模型。 | [P9][p9] |
| L2 正则化 (L2 Regularization / Ridge) | 惩罚 L2 范数的平方，均匀地缩小所有权重；在优化器语境下常称权重衰减。 | [P9][p9] |
| 权重衰减 (Weight Decay) | 每步更新时让权重按比例衰减。对 SGD 它与 L2 惩罚等价，对 Adam 不等价，AdamW 把两者解耦。 | [P5][p5], [P9][p9], [P48][p48] |
| 梯度 (Gradient) | 损失对每个参数的偏导数组成的向量，与参数同形状，指示参数应如何调整。 | [P5][p5], [反向传播][backprop] |
| 梯度爆炸 (Exploding Gradients) | 梯度数值过大，使参数更新失控；权重的 L2 范数过大是诱因之一。 | [P5][p5], [反向传播][backprop] |
| 梯度裁剪 (Gradient Clipping) | 若 $\lVert\mathbf{g}\rVert_2 > c$，令 $\mathbf{g} \leftarrow c\,\mathbf{g}/\lVert\mathbf{g}\rVert_2$：长度压到 $c$、方向不变，以限制单步更新的幅度。 | [P5][p5] |
| 残差连接 / 跳跃连接 (Residual / Skip Connection) | $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$：把输入直接加到输出上，梯度多了一条不经过 $F$ 的直通路径。要求 $F(\mathbf{x})$ 与 $\mathbf{x}$ 形状相同。 | [P14][p14], [P36][p36], [反向传播][backprop] |
| 投影捷径 (Projection Shortcut) | 残差块输入输出形状不同时，把跳连支路换成线性投影 $\mathbf{W}_s\mathbf{x}$，即 $\mathbf{y} = F(\mathbf{x}) + \mathbf{W}_s\mathbf{x}$。 | [P14][p14], [P36][p36] |
| 退化问题 (Degradation Problem) | 不带残差的普通网络加深后，训练误差反而上升的现象。 | [P14][p14] |
| 恒等映射 (Identity Mapping) | 输出等于输入的映射，即残差连接中跳连支路所做的事。 | [P14][p14], [P36][p36] |
| 雅可比矩阵 (Jacobian) | 向量值函数所有偏导数组成的矩阵 $\mathbf{J}_F = \partial F/\partial\mathbf{x}$，描述输出对输入的局部线性变化。 | [P14][p14], [P47][p47], [P51][p51] |
| 权重初始化 (Weight Initialization) | 训练前为权重赋的初值，其尺度决定信号逐层被放大还是缩小。输入各分量独立、零均值、单位方差时，$\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \lVert\mathbf{w}\rVert_2^2$。 | [P15][p15] |
| 对称性破缺 (Symmetry Breaking) | 用随机初始化让同层神经元一开始就彼此不同；整个网络用同一常数（如全零）初始化时，同层神经元的输出与梯度始终相同，无法分化。 | [P15][p15], [P37][p37], [P51][p51] |
| 激活爆炸与消失 (Exploding / Vanishing Activations) | 每层对信号的放大倍数大于（小于）$1$ 时，激活的量级随深度指数增长（衰减）。 | [P15][p15] |
| 稀疏性 (Sparsity) | 权重中大量分量恰好为 $0$。 | [P9][p9], [P44][p44] |
| 单位球 (Unit Ball) | 到原点的距离（按所用范数）不超过 $1$ 的点集；2D 中 L1 单位球是菱形，L2 单位球是圆。 | [P9][p9] |
| 次梯度与次微分 (Subgradient & Subdifferential) | 不可导点上可代替梯度的“斜率”叫次梯度，全体次梯度构成次微分；如 $\lvert w\rvert$ 在 $0$ 处的次微分是 $[-1, 1]$。 | [P9][p9] |
| 软阈值 (Soft Thresholding) | 近端方法中 L1 的更新 $w \leftarrow \operatorname{sign}(w)\max(\lvert w\rvert - \eta\lambda, 0)$：绝对值不超过阈值的权重被置为精确的 $0$。 | [P9][p9] |
| 特征选择 (Feature Selection) | 剔除不重要的特征；L1 把无关特征的权重压成 $0$，起到这一作用。 | [P9][p9] |
| 模型剪枝 (Model Pruning) | 把权重为 $0$ 的连接从网络中剔除，节省存储并加速推理。 | [P9][p9], [P40][p40], [P44][p44] |
| 等高线 (Contour Lines) | 损失函数在权重空间中取值相同的点连成的曲线。 | [P9][p9] |
| 参数 (Parameters) | 由训练自动学习的量，如权重 $\mathbf{w}$、偏置 $b$。 | [P1][p1], [P9][p9], [P46][p46], [P51][p51] |
| 超参数 (Hyperparameters) | 训练前由人设定的量，如惩罚强度 $\lambda$、学习率 $\eta$。 | [P1][p1], [P9][p9], [P46][p46] |
| 学习率 (Learning Rate, LR) | 控制每次参数更新步长的超参数。 | [P1][p1] |
| 泛化能力 (Generalization) | 模型在未见过的数据上的表现。 | [P9][p9] |
| 过拟合 (Overfitting) | 模型在训练集上表现很好、在新数据上表现变差。 | [P5][p5], [P8][p8] |
| 可解释性 (Interpretability) | 人能理解模型依据哪些特征做出决策的程度；L1 的稀疏性有助于定位关键特征。 | [P9][p9] |
| 误差向量 (Error Vector) | 预测值减真实值 $\hat{\mathbf{y}} - \mathbf{y}$，各分量的符号说明预测偏高还是偏低。 | [P3][p3] |
| 均方误差 (Mean Squared Error, MSE) | 误差向量各分量平方的平均值，回归任务的常用损失。 | [P3][p3] |

## 深度学习架构中的向量 (Vectors in Deep Learning Architectures)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 注意力机制 (Attention Mechanism) | 用 Query 与 Key 的点积决定对序列中各 token 分配多少注意力。 | [P7][p7], [P29][p29] |
| 缩放点积注意力 (Scaled Dot-Product Attention) | 分数为 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$。除以 $\sqrt{d_k}$ 抵消点积方差随维度的增长（方差为 $d_k$），避免 Softmax 饱和。 | [P7][p7], [P15][p15], [P29][p29] |
| 向量检索 (Vector Search) | 在大量嵌入中查找与查询最相近的向量；常先做 L2 归一化，此时内积等于余弦相似度。 | [P7][p7] |
| 卷积神经网络 (Convolutional Neural Network, CNN) | 用卷积核在输入网格上滑动、做局部点积的网络，擅长处理图像。 | [P10][p10], [P26][p26], [CNN][cnn] |
| 卷积核 (Convolution Kernel / Filter) | 一组权重，在每个局部窗口上与展开后的像素做一次点积；RGB 图像上的 $3\times3$ 卷积核实际有 $27$ 个权重。 | [P10][p10], [P26][p26], [CNN][cnn] |
| 局部连接 (Local Connectivity) | 每次只处理一个小窗口（如 $3\times3$ 邻域）内的像素。 | [P10][p10], [CNN][cnn] |
| 权重共享 (Weight Sharing) | 同一个卷积核在整张图像上共用一套权重，参数量因此与图片大小无关。 | [P10][p10], [CNN][cnn], [P55][p55] |
| 线性层 / 全连接层 (Linear / Fully Connected Layer) | 保存可学习的 $\mathbf{W}$、$\mathbf{b}$ 并计算 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 的网络层，每个输出连接全部输入；PyTorch 中为 `nn.Linear`，Keras 中为 `Dense`。 | [P12][p12], [CNN][cnn], [P32][p32], [P39][p39], [P46][p46] |
| 通道 (Channel) | 数据在每个位置上的不同分量，如 R、G、B 或各张特征图；输出通道数等于卷积核个数。 | [P10][p10], [CNN][cnn] |
| ResNet (Residual Network) | 使用残差连接的深层卷积网络（He et al., 2015），使上百层的网络可以训练。 | [P14][p14], [P36][p36] |
| 注意力掩码 (Attention Mask) | 在 Softmax 之前给要屏蔽位置的分数加上 $-\infty$，使其权重为 $0$；把分数乘以 $0$ 做不到。 | [P4][p4], [P29][p29] |
| 正齐次性 (Positive Homogeneity) | 对 $c > 0$ 有 $f(c\mathbf{x}) = c\,f(\mathbf{x})$；ReLU 满足，$c < 0$ 时不成立。 | [P4][p4], [P48][p48] |

## 易混淆概念对照 (Commonly Confused Pairs)

**三类“数值控制”手段**（出处：[P8][p8]）

| | 作用对象 | 做法 | 目的 |
| --- | --- | --- | --- |
| 按列特征缩放 (Column-wise Feature Scaling, Z-score / Min-Max) | 数据集的**某一列特征** | 对同一特征跨样本做平移与缩放 | 消除不同特征间的量纲差异 |
| 样本级 L2 归一化 (Sample-wise L2 Normalization) | **单个样本向量** $\mathbf{x}$ | $\hat{\mathbf{u}} = \mathbf{x}/\lVert\mathbf{x}\rVert_2$，强制模长为 $1$ | 剥离绝对强度（如亮度），使点积等价于余弦相似度 |
| L2 权重衰减 (L2 Weight Decay) | 模型的**权重参数** $\mathbf{w}$ | 在损失中对 $\lVert\mathbf{w}\rVert_2^2$ 施加惩罚 | 限制模型复杂度，抑制过拟合 |

**其他常见易混项**

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 基底 vs. 正交基 vs. 标准正交基 | 逐级加强：基底只要求张成且线性无关，正交基再要求两两正交，标准正交基再要求各自单位长度。 | [P13][p13] |
| 正交 vs. 垂直 | 正交以 $\mathbf{u}\cdot\mathbf{v} = 0$ 定义，适用于任意维度；零向量与任何向量都正交，说“垂直”需要两个向量都非零。 | [P11][p11], [P13][p13] |
| 正交 vs. 无关 | $\cos\theta = 0$ 只说明在该表示空间中没有线性对齐，不等于统计上独立或语义上无关。 | [P7][p7], [P17][p17] |
| 标量投影 vs. 向量投影 | 前者是一个有符号的数，后者是一个沿目标方向的向量。 | [P11][p11] |
| 标量乘法 vs. 逐元素乘法 | 标量乘法用一个数缩放整个向量，方向不变或反转；逐元素乘法每个分量有自己的系数，一般会改变方向。 | [P4][p4] |
| 逐元素乘法 vs. 点积 | $\mathbf{a}\odot\mathbf{b}$ 是向量，点积再把各分量加起来得到标量。NumPy 中 `a * b` 是前者，`a @ b` 是后者。 | [P4][p4], [P16][p16], [P28][p28] |
| 点积 vs. 余弦相似度 | 点积 $= \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$ 同时受长度与方向影响，余弦只看方向。两者只在向量归一化后相等。 | [P7][p7], [P16][p16], [P17][p17] |
| 欧氏距离 vs. 余弦相似度 | 一般情况下二者可能给出不同的远近排序；对单位向量，$\lVert\hat{\mathbf{a}}-\hat{\mathbf{b}}\rVert^2 = 2 - 2\cos\theta$，排序完全一致。 | [P7][p7] |
| 负相似 vs. 反义 | $\cos\theta < 0$ 只是在表示空间中方向大致相反；词嵌入里的反义词上下文相似，余弦往往为正。 | [P7][p7], [P17][p17] |
| 不同范数下的“更近” | 不同范数可能得出相反的远近结论，如 L1 认为 $[3,0,0,0]$ 更近，L2 认为 $[2,2,0,0]$ 更近。比较必须在同一种度量下进行。 | [P15][p15] |
| 线性变换 vs. 仿射变换 | 线性变换保持原点不动；仿射变换 = 线性变换 + 平移（偏置）。 | [P12][p12], [P37][p37], [P39][p39] |
| 预激活值 $z$ vs. 到超平面的距离 | $z = \lVert\mathbf{w}\rVert\cdot d(\mathbf{x})$，只有 $\lVert\mathbf{w}\rVert = 1$ 时二者相等；$\mathbf{w}$、$b$ 同乘 $2$ 会让 $z$ 翻倍，但平面与距离都不变。 | [P12][p12] |
| 归一化（单位化）vs. 正交变换 | 归一化把长度缩成 $1$；正交变换不改变长度，只换坐标轴。 | [P6][p6], [P13][p13] |
| LayerNorm vs. RMSNorm | LayerNorm 先减均值、再除以标准差；RMSNorm 不减均值，直接除以均方根。 | [P6][p6], [P50][p50] |
| 参数 vs. 超参数 | 参数由训练自动学习；超参数由人在训练前设定。 | [P1][p1], [P9][p9], [P46][p46] |
| 参数 vs. 激活值 | 参数（$\mathbf{w}$、$b$）由训练学出、随模型保存；激活值（$z$、$a$）每来一个输入现算，只在训练时为反向传播暂存。 | [P1][p1], [反向传播][backprop], [P51][p51] |
| L1 vs. L2 正则化 | L1 产生稀疏权重，L2 使权重小而分散。 | [P9][p9] |
| 相加 (Add) vs. 拼接 (Concatenate) | 相加要求同维度、位置语义对齐，来源信息混合在一起；拼接使维度相加，来源信息分开保留。 | [P14][p14] |
| 卷积 (Convolution) vs. 互相关 (Cross-correlation) | 互相关把核直接盖在窗口上做点积，数学上的卷积要先把核翻转 $180^\circ$。深度学习框架的“卷积层”实际计算的是互相关，因为核是学出来的，两者效果没有区别。 | [P10][p10], [P26][p26], [CNN][cnn] |
| 三维向量 vs. 一维数组 | 前者指有 3 个分量；后者指 NumPy 数组只有 1 个轴（ndim 为 1），二者可以是同一个对象。 | [P1][p1] |

## 保留英文的术语 (Terms Kept in English)

以下术语没有合适或通用的中文译法，本仓库直接使用英文。

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| building blocks | 指基向量 / 基底：用来“拼出”空间中所有向量的基本方向向量，不译作“积木”。 | [P13][p13] |
| logit | 输出层的预激活值，即尚未送入 Sigmoid 或 Softmax 的原始分数；对 Sigmoid 输出而言，它正是对数几率。 | [P12][p12], [P18][p18] |
| Pre-LN / Post-LN | LayerNorm 放在残差分支的输入处 $\mathbf{x} + F(\operatorname{LN}(\mathbf{x}))$ 或相加之后 $\operatorname{LN}(\mathbf{x} + F(\mathbf{x}))$；前者让主干保持纯相加。 | [P14][p14], [P36][p36] |
| token | 序列模型处理的最小单位（词或子词片段）。 | [P7][p7] |
| Query / Key | 注意力机制中的查询向量与键向量，二者的（缩放）点积给出相关性分数。 | [P7][p7], [P29][p29] |
| Softmax | $\operatorname{softmax}(\mathbf{s})_i = e^{s_i}/\sum_j e^{s_j}$，把一组 logits 转成和为 $1$ 的概率分布。分数差距过大时输出接近 One-Hot（饱和）。 | [P11][p11], [P12][p12], [P15][p15], [P46][p46] |
| Sigmoid | $\sigma(z) = 1/(1 + e^{-z})$，把数值压缩到 $(0, 1)$，$\sigma(0) = 0.5$。斜率最大只有 $\tfrac{1}{4}$，$\lvert z\rvert$ 较大时饱和。 | [P1][p1], [P12][p12], [P18][p18] |
| ReLU | $\max(0, z)$：负数截断为 $0$，正数原样通过。 | [P4][p4], [P12][p12] |
| GELU | $z\,\Phi(z)$（$\Phi$ 为标准正态分布的累积分布函数），ReLU 的平滑版本，BERT、GPT 系列采用。 | [P12][p12], [P18][p18] |
| tanh | 双曲正切 $2\sigma(2z) - 1$，输出在 $(-1, 1)$、以 $0$ 为中心。 | [P15][p15], [P18][p18] |
| SwiGLU | 门控前馈层 $\mathbf{W}_2\big(\operatorname{SiLU}(\mathbf{W}_1\mathbf{x}) \odot \mathbf{W}_3\mathbf{x}\big)$，LLaMA 等模型采用。 | [P12][p12], [P18][p18], [P28][p28] |
| Batch Normalization | 沿 batch 维度对每个特征通道做标准化，控制激活值的分布与幅度。 | [P6][p6], [P22][p22] |
| Layer Normalization | 对单个样本的特征维度做标准化（减均值、除以标准差），再施加可学习的缩放与平移。 | [P6][p6] |
| RMSNorm (Root Mean Square Normalization) | 不减均值，直接除以均方根 $\lVert\mathbf{x}\rVert/\sqrt{d}$，再施加可学习增益；LLaMA 等大模型采用。 | [P6][p6] |
| One-Hot | 仅一位为 $1$、其余为 $0$ 的向量，即 $\mathbb{R}^V$ 的标准基向量；不同的 One-Hot 向量两两正交。 | [P13][p13] |
| RoPE (Rotary Position Embedding) | 把 query/key 的维度两两分组、按位置旋转角度，不改变模长；Query 与 Key 的点积只依赖相对位置。 | [P8][p8], [P13][p13] |
| PCA (Principal Component Analysis) | 以协方差矩阵的标准正交特征向量为新基底，使各坐标互不相关；保留方差最大的前 $k$ 个坐标即可降维。 | [P13][p13], [P23][p23] |
| residual stream | Transformer 中贯穿各层的主干向量，各子层（注意力、前馈网络）的输出都被加回其中。 | [P14][p14] |
| superposition | 可解释性研究中的假说：模型用近似正交的方向，在一个向量里存放多于维度数的特征。它是常用直觉，不是已证明的定理。 | [P14][p14] |
| fan-in | 一个神经元的输入个数 $n_{\text{in}}$；初始化方差通常与 $1/n_{\text{in}}$ 成正比。 | [P15][p15], [CNN][cnn] |
| Xavier (Glorot) initialization | 权重方差取 $2/(n_{\text{in}} + n_{\text{out}})$，适用于 tanh 等近似线性的激活。 | [P15][p15] |
| He (Kaiming) initialization | 权重方差取 $2/n_{\text{in}}$，补偿 ReLU 截掉的一半二阶矩，用于 ReLU 网络。 | [P15][p15], [P46][p46] |
| QK-Norm | 在注意力点积前对 Query、Key 施加 RMSNorm 或 LayerNorm 以控制模长。点积约为 $d\cos\theta$ 再受增益影响，不严格等于余弦。 | [P7][p7], [P17][p17], [P29][p29] |

---

[p1]: ./01-introduction-to-scalars-and-vectors.md
[p2]: ./02-vector-addition-combining-signals.md
[p3]: ./03-vector-subtraction-measuring-displacement.md
[p4]: ./04-scalar-vector-multiplication-scaling-signals.md
[p5]: ./05-vector-magnitude-l2-norm-weight-decay.md
[p6]: ./06-vector-normalization-unit-length-stabilizing-training.md
[p7]: ./07-vector-angle-cosine-similarity-attention-mechanisms.md
[p8]: ./08-feature-space-data-points-as-vectors.md
[p9]: ./09-comparing-l1-and-l2-norms.md
[p10]: ./10-plotting-3d-input-vectors.md
[p11]: ./11-vector-projection-decomposing-signals.md
[p12]: ./12-linear-combination-neuron-input.md
[p13]: ./13-identify-basis-vectors-in-2d-space.md
[p14]: ./14-add-three-input-feature-vectors.md
[p15]: ./15-which-vector-is-closer-to-the-origin.md
[p16]: ../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md
[p17]: ../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md
[p18]: ../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md
[p19]: ../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md
[p20]: ../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md
[p21]: ../chapter-02-dot-product/21-dot-product-with-negative-weights.md
[p22]: ../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md
[p23]: ../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md
[p24]: ../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md
[p25]: ../chapter-02-dot-product/25-dot-product-in-cosine-similarity-formula.md
[p26]: ../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md
[p28]: ../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md
[p29]: ../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md
[p31]: ../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md
[p32]: ../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md
[p34]: ../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md
[p35]: ../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md
[p36]: ../chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md
[p37]: ../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md
[p39]: ../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md
[p40]: ../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md
[p41]: ../chapter-03-matrix-multiplication/41-matrix-multiplication-as-feature-mixing.md
[p42]: ../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md
[p44]: ../chapter-03-matrix-multiplication/44-sparse-matrix-zero-weights.md
[p46]: ../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md
[p47]: ../chapter-04-linear-layers/47-compute-pre-activation-output-z-wx-plus-b.md
[p48]: ../chapter-04-linear-layers/48-add-bias-term-to-a-linear-layer.md
[p49]: ../chapter-04-linear-layers/49-stack-two-linear-layers.md
[p50]: ../chapter-04-linear-layers/50-count-total-parameters-in-a-linear-layer.md
[p51]: ../chapter-04-linear-layers/51-visualize-weight-matrix-as-a-heatmap.md
[p52]: ../chapter-04-linear-layers/52-forward-pass-through-a-single-linear-layer.md
[p53]: ../chapter-04-linear-layers/53-transform-4d-input-to-2d-output.md
[p54]: ../chapter-04-linear-layers/54-linear-layer-without-bias-center-constraint.md
[p55]: ../chapter-04-linear-layers/55-shared-weight-layer.md
[p56]: ../chapter-04-linear-layers/56-linear-layer-as-geometric-rotation.md
[p57]: ../chapter-04-linear-layers/57-underdetermined-vs-overdetermined-layers.md
[cnn]: ../ai-primers/convolutional-neural-networks.md
[neuron]: ../ai-primers/neuron-forward-pass.md
[backprop]: ../ai-primers/backpropagation.md
