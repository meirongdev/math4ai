# 第 2 章术语表 (Chapter 2 Glossary)

收录第 2 章首次系统讲解的术语、符号与易混淆概念。每条只给出一两句定义，推导与例子见“出处”中的文章。点积、余弦相似度、正交等在第 1 章已经出现的术语，见 [第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md)；使用说明与翻译约定见 [术语表索引](../GLOSSARY.md)。

* [符号速查 (Notation Quick Reference)](#符号速查-notation-quick-reference)
* [基础概念与运算 (Foundations & Basic Operations)](#基础概念与运算-foundations--basic-operations)
* [点积、夹角与长度 (Dot Product, Angles & Lengths)](#点积夹角与长度-dot-product-angles--lengths)
* [统计与相关性 (Statistics & Correlation)](#统计与相关性-statistics--correlation)
* [投影与正交分解 (Projection & Orthogonal Decomposition)](#投影与正交分解-projection--orthogonal-decomposition)
* [神经元与前向计算 (Neurons & Forward Pass)](#神经元与前向计算-neurons--forward-pass)
* [正则化与训练稳定性 (Regularization & Training Stability)](#正则化与训练稳定性-regularization--training-stability)
* [深度学习架构中的向量 (Vectors in Deep Learning Architectures)](#深度学习架构中的向量-vectors-in-deep-learning-architectures)
* [易混淆概念对照 (Commonly Confused Pairs)](#易混淆概念对照-commonly-confused-pairs)
* [保留英文的术语 (Terms Kept in English)](#保留英文的术语-terms-kept-in-english)

---

## 符号速查 (Notation Quick Reference)

| 符号 | 含义 | 出处 |
| --- | --- | --- |
| $\sum_{i=1}^{n}$ | 求和：让 $i$ 从 $1$ 取到 $n$，把各项加起来 | [P16][p16] |
| $\det(\mathbf{a}, \mathbf{b})$ | 两个二维向量的行列式 $a_1b_2 - a_2b_1 = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\sin\theta$ | [P17][p17] |
| $\mathbf{a}_\perp$ | $\mathbf{a}$ 逆时针旋转 $90^\circ$ 的结果 $(-a_2, a_1)$ | [P17][p17] |
| $e^{t},\ \ln t$ | 指数函数（$e \approx 2.71828$）与它的反函数自然对数 | [P18][p18] |
| $\sigma'(z)$ | Sigmoid 的斜率 $\sigma(z)(1 - \sigma(z))$，最大值为 $\tfrac{1}{4}$ | [P18][p18] |
| $\tilde{\mathbf{x}},\ \tilde{\mathbf{w}}$ | 增广向量 $[\mathbf{x};\,1]$ 与 $[\mathbf{w};\,b]$，满足 $\tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}} = \mathbf{w}\cdot\mathbf{x} + b$ | [P18][p18] |
| $\mathbf{X}$ | 批量输入矩阵 $\mathbf{X} \in \mathbb{R}^{N\times n}$，每行一个样本 | [P18][p18] |
| $\mathbf{a}\perp\mathbf{b}$ | 正交：$\mathbf{a}\cdot\mathbf{b} = 0$ | [P19][p19] |
| $\mathbf{1}$ | 全 $1$ 向量；$\mathbf{x} - \bar{x}\mathbf{1}$ 表示把特征列中心化 | [P19][p19] |
| $\operatorname{Cov}(\mathbf{x}, \mathbf{y}),\ \operatorname{corr}(\mathbf{x}, \mathbf{y})$ | 样本协方差、相关系数（勿与 L1/L2 比值 $\rho$ 混淆） | [P19][p19] |

## 基础概念与运算 (Foundations & Basic Operations)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 指数函数 (Exponential Function) | $e^t$（$e \approx 2.71828$）恒为正、单调递增，$e^0 = 1$，$e^{-t} = 1/e^t$。Sigmoid 与 Softmax 都建立在它之上。 | [P18][p18] |
| 自然对数 (Natural Logarithm) | 指数函数的反函数 $\ln$，满足 $\ln(e^t) = t$。 | [P18][p18] |

## 点积、夹角与长度 (Dot Product, Angles & Lengths)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 内积 / 标量积 (Inner Product / Scalar Product) | 点积的别称；严格地说，点积是 $\mathbb{R}^n$ 上的标准内积。 | [P16][p16] |
| 余弦定理 (Law of Cosines) | $c^2 = a^2 + b^2 - 2ab\cos\theta$；与 $\lVert\mathbf{a}-\mathbf{b}\rVert^2$ 的展开式对比，即得点积的几何形式。 | [P16][p16] |
| 双线性 (Bilinearity) | 固定一个参数时，对另一个参数是线性的（数乘可提出、对加法可分配）；点积对两个参数都如此。 | [P16][p16] |
| 锐角 / 直角 / 钝角 (Acute / Right / Obtuse Angle) | 夹角小于 / 等于 / 大于 $90^\circ$，分别对应点积为正 / 零 / 负。点积的符号与长度无关，大小与长度有关。 | [P16][p16], [P17][p17] |
| 象限法则 (Quadrant Rule) | 二维中目测点积的符号：同一象限为正，相对象限为负，相邻象限必须计算。 | [P17][p17] |
| 旋转 $90^\circ$ 必正交 (Rotation by $90^\circ$) | $(a, b)$ 逆时针旋转 $90^\circ$ 为 $(-b, a)$，两者点积恒为 $0$，如 $(1, 3) \perp (-3, 1)$。 | [P17][p17] |
| 有符号夹角 (Signed Angle) | 从 $\mathbf{a}$ 转到 $\mathbf{b}$ 的角度，逆时针为正：$\theta = \operatorname{atan2}(\det(\mathbf{a}, \mathbf{b}),\ \mathbf{a}\cdot\mathbf{b})$。小夹角时它比 $\arccos$ 数值上更可靠。 | [P17][p17] |
| 叉积 (Cross Product) | 三维中 $\mathbf{a}\times\mathbf{b}$ 是同时垂直于两者的向量，长度为 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\sin\theta$，即两者张成的平行四边形面积。 | [P17][p17] |
| 两两余弦的下限 (Lower Bound on Pairwise Cosine) | $k$ 个单位向量两两余弦都等于 $c$ 时，$c \ge -1/(k-1)$。所以很多向量无法两两“对立”，最多接近两两正交。 | [P17][p17] |
| 勾股定理 (Pythagorean Theorem) | $\mathbf{a}\perp\mathbf{b}$ 时 $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2$，对两个向量这是充要条件。相加的是平方长度，长度本身不相加（$5$ 而不是 $7$）。 | [P19][p19] |
| 极化恒等式 (Polarization Identity) | $\mathbf{a}\cdot\mathbf{b} = \tfrac{1}{4}(\lVert\mathbf{a}+\mathbf{b}\rVert^2 - \lVert\mathbf{a}-\mathbf{b}\rVert^2)$：只用长度就能算出点积。点积为 $0$ 当且仅当平行四边形的两条对角线等长。 | [P19][p19] |

## 统计与相关性 (Statistics & Correlation)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 协方差 (Covariance) | $\operatorname{Cov}(\mathbf{x}, \mathbf{y}) = \frac{1}{N}(\mathbf{x} - \bar{x}\mathbf{1})\cdot(\mathbf{y} - \bar{y}\mathbf{1})$，即中心化之后的点积除以 $N$。 | [P19][p19] |
| 相关系数 (Correlation Coefficient) | $\operatorname{Cov}/(\sigma_x\sigma_y) \in [-1, 1]$，即中心化之后的余弦相似度，只度量线性关系。 | [P19][p19] |
| 不相关 (Uncorrelated) | 相关系数为 $0$，等价于中心化之后正交；此时方差相加，标准差不相加。 | [P19][p19] |
| 统计独立 (Statistical Independence) | 知道一个变量的取值，不改变另一个变量的概率分布。它能推出不相关，反之不成立（如 $y = x^2$）。 | [P19][p19] |
| 多重共线性 (Multicollinearity) | 特征列之间（近似）线性相关，使线性模型的各个权重相互耦合、不稳定。 | [P19][p19] |
| 白化 (Whitening) | 把特征变换为两两不相关、方差均为 $1$；Z-score 标准化只逐列缩放，不去相关。 | [P19][p19] |

## 投影与正交分解 (Projection & Orthogonal Decomposition)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 帕塞瓦尔恒等式 (Parseval's Identity) | 在标准正交基 $\{\hat{\mathbf{q}}_i\}$ 下，$\lVert\mathbf{v}\rVert^2 = \sum_i(\mathbf{v}\cdot\hat{\mathbf{q}}_i)^2$：平方长度可以按正交方向拆分。 | [P19][p19] |
| 解释方差比例 (Explained Variance Ratio) | PCA 中沿某个主成分的方差占总方差的比例；主成分两两正交，所以各比例之和为 $1$。 | [P19][p19] |

## 神经元与前向计算 (Neurons & Forward Pass)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 矩阵乘法 (Matrix Multiplication) | $\mathbf{C} = \mathbf{A}\mathbf{B}$ 的元素 $C_{ij}$ 是 $\mathbf{A}$ 第 $i$ 行与 $\mathbf{B}$ 第 $j$ 列的点积。 | [P16][p16] |
| 等值线 (Level Set) | 使 $\mathbf{w}\cdot\mathbf{x}$ 取同一个值的所有输入，是一个与 $\mathbf{w}$ 垂直的超平面；同一条等值线上的输入对神经元来说无法区分。 | [P16][p16], [神经元][neuron] |
| 模板匹配 (Template Matching) | 把权重向量看作神经元要寻找的模式：输入长度固定时，与 $\mathbf{w}$ 越同向，点积越大。 | [P18][p18] |
| 激活门槛 (Activation Threshold) | 输入在 $\mathbf{w}$ 方向上的投影越过 $-b/\lVert\mathbf{w}\rVert$ 时，Sigmoid 输出才大于 $0.5$。 | [P18][p18] |
| 逻辑回归 (Logistic Regression) | 单个 Sigmoid 神经元构成的二分类模型，$a = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$ 被解释为属于正类的概率。 | [P18][p18] |
| 几率 / 对数几率 (Odds / Log-odds) | 几率 $a/(1 - a)$ 是正负两类的可能性之比，对 Sigmoid 输出恒等于 $e^{z}$；所以对数几率恰好等于 $z$。 | [P18][p18] |

## 正则化与训练稳定性 (Regularization & Training Stability)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 饱和 (Saturation) | 激活函数在 $\lvert z\rvert$ 很大时几乎水平，斜率趋近于 $0$，导致梯度消失。 | [P18][p18] |
| 死亡 ReLU (Dying ReLU) | 对所有训练样本都有 $z < 0$ 的 ReLU 神经元：输出与斜率恒为 $0$，权重得不到任何更新。 | [P18][p18] |
| 正交正则化 (Orthogonal Regularization) | 惩罚权重向量两两之间的点积，使它们接近两两正交。它约束的是权重的几何关系，不是输入数据的统计关系。 | [P19][p19] |

## 深度学习架构中的向量 (Vectors in Deep Learning Architectures)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 最大内积搜索 (Maximum Inner Product Search, MIPS) | 不归一化，按原始内积检索；模型用内积训练、长度本身带有信息时使用。 | [P17][p17] |
| 各向异性 (Anisotropy) | 嵌入集中在较窄的锥形区域内，使无关样本的余弦相似度也明显大于 $0$。所以相似度阈值不能跨模型照搬。 | [P17][p17] |
| 分布假说 (Distributional Hypothesis) | 出现在相似上下文中的词含义相近；所以反义词的嵌入余弦往往较高，而不是负数。 | [P17][p17] |
| 对比学习 (Contrastive Learning) | 把匹配的样本对拉近、把不匹配的样本对推远的训练方法。 | [P17][p17] |
| 乘加 (Multiply-Accumulate, MAC) | $s \leftarrow s + a_ib_i$，点积与矩阵乘法在硬件中的基本操作；一次 $n$ 维点积需要 $n$ 次乘加。 | [P16][p16] |
| 广播 (Broadcasting) | 把标量或较小的数组自动扩展成与较大数组同形状再逐元素运算，如 `X @ w + b`。 | [P18][p18] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 点积为 $0$ vs. 注意力权重为 $0$ | Softmax 的输出总为正，权重取决于分数之间的相对差距。有更相似的 Key 时，正交的 Key 几乎拿不到权重；其余 Key 都反向时，它反而拿走几乎全部权重。 | [P17][p17] |
| 看起来差别大 vs. 钝角 | 相邻象限的两个向量点积可正、可负、可为 $0$，必须计算，如 $(-3, 1)$ 与 $(1, 3)$ 恰好正交。 | [P17][p17] |
| 概率 vs. 几率 (Probability vs. Odds) | 概率 $\sigma(z) \in (0, 1)$，几率 $a/(1 - a) = e^{z} \in (0, +\infty)$；把 $1/(1 + e^{0.2})$ 误算成 $1/e^{0.2}$，得到的正是几率。 | [P18][p18] |
| 正交 vs. 不相关 vs. 独立 | 正交是 $\mathbf{x}\cdot\mathbf{y} = 0$，不相关是中心化之后正交，独立是一个变量不提供另一个变量的任何信息。独立能推出不相关，反之不成立；均值不为 $0$ 时，正交与不相关互不蕴含（如 One-Hot 的两列正交，相关系数却是 $-1$）。 | [P19][p19] |
| 平方长度相加 vs. 长度相加 | 正交时平方长度相加（$25 = 16 + 9$），长度是 $5$ 而不是 $7$。同理，不相关的随机变量方差相加，标准差不相加。 | [P19][p19] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| SiLU (Swish) | $z\,\sigma(z)$；LLaMA 等模型的 SwiGLU 前馈层以它为门控部件。 | [P18][p18] |
| bias trick | 在输入末尾追加常数 $1$、在权重末尾追加 $b$，把 $\mathbf{w}\cdot\mathbf{x} + b$ 写成一次点积 $\tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}}$。 | [P18][p18] |
| unembedding | 语言模型输出层的矩阵 $\mathbf{W}_U$：第 $k$ 行与最后的隐藏向量的点积就是第 $k$ 个词的 logit。 | [P16][p16] |
| FLOPs | 浮点运算次数 (Floating-Point Operations)，衡量计算量；1 次乘加通常计为 2 FLOPs。 | [P16][p16] |

---

[p16]: ./16-compute-dot-product-of-two-2d-vectors.md
[p17]: ./17-interpret-dot-product-as-similarity.md
[p18]: ./18-dot-product-in-a-single-neuron.md
[p19]: ./19-zero-dot-product-orthogonal-inputs.md
[neuron]: ../ai-primers/neuron-forward-pass.md
