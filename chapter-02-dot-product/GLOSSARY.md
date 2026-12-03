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
| $\tilde{\mathbf{x}},\ \tilde{\mathbf{w}}$ | 增广向量 $[\mathbf{x};\,1]$ 与 $[\mathbf{w};\,b]$，满足 $\tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}} = \mathbf{w}\cdot\mathbf{x} + b$ | [P18][p18], [P48][p48] |
| $\mathbf{X}$ | 批量输入矩阵 $\mathbf{X} \in \mathbb{R}^{N\times n}$，每行一个样本 | [P18][p18], [P22][p22] |
| $\mathbf{X}_{i,:},\ \mathbf{X}_{:,j}$ | $\mathbf{X}$ 的第 $i$ 行（第 $i$ 个样本）与第 $j$ 列（第 $j$ 个特征在整批上的取值） | [P22][p22] |
| $\mathbf{z} = \mathbf{X}\mathbf{w}$ | 批量输出，$z_i = \mathbf{x}_i\cdot\mathbf{w}$，每个样本一个值 | [P22][p22] |
| $\mathbf{1}^T\mathbf{X}$ | $\mathbf{X}$ 的各列之和；$\mathbf{1}^T(\mathbf{X}\mathbf{w}) = (\mathbf{1}^T\mathbf{X})\mathbf{w}$ 可用来校验批量输出 | [P22][p22] |
| $\mathbf{a}\perp\mathbf{b}$ | 正交：$\mathbf{a}\cdot\mathbf{b} = 0$ | [P19][p19] |
| $\mathbf{1}$ | 全 $1$ 向量；$\mathbf{x} - \bar{x}\mathbf{1}$ 表示把特征列中心化 | [P19][p19] |
| $\operatorname{Cov}(\mathbf{x}, \mathbf{y}),\ \operatorname{corr}(\mathbf{x}, \mathbf{y})$ | 样本协方差、相关系数（勿与 L1/L2 比值 $\rho$ 混淆） | [P19][p19] |
| $\operatorname{sign}(\mathbf{w})$ | 逐分量取符号：正为 $1$、负为 $-1$、零为 $0$ | [P20][p20] |
| $s,\ \tau$ | Softmax 之前 logit 的缩放系数与温度，$s = 1/\tau$ | [P20][p20] |
| $\mathbf{w}^{+},\ \mathbf{w}^{-}$ | 权重的正部 $\max(\mathbf{w}, 0)$ 与负部 $\max(-\mathbf{w}, 0)$（逐分量），$\mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$ | [P21][p21] |
| $\mathbf{g}_1,\ \mathbf{g}_2$ | 两个任务的损失对共享参数的梯度 | [P21][p21] |
| $\hat{\mathbf{x}},\ \mathbf{e}$ | 沿方向或子空间的重构向量与重构误差 $\mathbf{x} - \hat{\mathbf{x}}$ | [P23][p23] |
| $\mathbf{a}\mathbf{b}^T$ | 两个列向量的外积，结果是第 $(i,j)$ 个元素为 $a_ib_j$ 的矩阵 | [P23][p23] |
| $\mathbf{d}$ | 差向量 $\mathbf{w}_B - \mathbf{w}_A$，满足 $z_B - z_A = \mathbf{d}\cdot\mathbf{x}$ | [P24][p24] |
| $\mathbf{P},\ \mathbf{P}_\perp$ | 投影矩阵 $\mathbf{U}_k\mathbf{U}_k^T$ 与互补投影矩阵 $\mathbf{I} - \mathbf{P}$，均对称且幂等 | [P23][p23] |
| $\mathbf{U}_k$ | 由 $k$ 个标准正交方向按列排成的矩阵，满足 $\mathbf{U}_k^T\mathbf{U}_k = \mathbf{I}_k$ | [P23][p23] |
| $\lVert\mathbf{A}\rVert_F$ | 矩阵的 Frobenius 范数 $\sqrt{\sum_{i,j} A_{ij}^2}$，即把元素拉平后的 L2 范数 | [P23][p23] |

## 基础概念与运算 (Foundations & Basic Operations)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 指数函数 (Exponential Function) | $e^t$（$e \approx 2.71828$）恒为正、单调递增，$e^0 = 1$，$e^{-t} = 1/e^t$。Sigmoid 与 Softmax 都建立在它之上。 | [P18][p18] |
| 自然对数 (Natural Logarithm) | 指数函数的反函数 $\ln$，满足 $\ln(e^t) = t$。 | [P18][p18] |
| 正部与负部 (Positive & Negative Part) | $\mathbf{w}^{+} = \max(\mathbf{w}, 0)$、$\mathbf{w}^{-} = \max(-\mathbf{w}, 0)$，两者都非负且 $\mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$。输入非负时，点积等于推高的总量减去拉低的总量。 | [P21][p21] |
| 外积 (Outer Product) | 列向量乘行向量 $\mathbf{a}\mathbf{b}^T$，得到第 $(i,j)$ 个元素为 $a_ib_j$ 的矩阵；非零向量的外积秩恒为 $1$。 | [P23][p23], [P31][p31], [P32][p32], [P33][p33], [P45][p45] |
| Frobenius 范数 (Frobenius Norm) | $\lVert\mathbf{A}\rVert_F = \sqrt{\sum_{i,j} A_{ij}^2}$，把矩阵所有元素拉平计算的 L2 范数，其平方等于各行平方模长之和。 | [P23][p23] |
| 凸组合 (Convex Combination) | 权重非负且之和为 $1$ 的线性组合 $\sum w_i x_i$，即加权平均；结果必落在输入最小与最大值之间。 | [P27][p27] |
| 概率单纯形 (Probability Simplex) | 所有分量非负且之和等于 $1$ 的向量集合 $\Delta^{n-1}$，是合法权重分布或概率分布的空间。 | [P27][p27] |
| 对角矩阵表示 (Diagonal Matrix Representation) | 把向量 $\mathbf{a}$ 排成对角阵 $\operatorname{diag}(\mathbf{a})$ 后，$\mathbf{a}\odot\mathbf{b} = \operatorname{diag}(\mathbf{a})\mathbf{b}$，从而用矩阵乘法统一表达逐元素乘法。 | [P28][p28] |
| 坐标系不变性 (Basis Invariance) | 正交变换不改变点积 $\mathbf{a}\cdot\mathbf{b}$；Hadamard 积只在坐标轴置换时随之置换，一般的旋转会改变它。 | [P28][p28] |

## 点积、夹角与长度 (Dot Product, Angles & Lengths)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 内积 / 标量积 (Inner Product / Scalar Product) | 点积的别称；严格地说，点积是 $\mathbb{R}^n$ 上的标准内积。 | [P16][p16] |
| 余弦定理 (Law of Cosines) | $c^2 = a^2 + b^2 - 2ab\cos\theta$；与 $\lVert\mathbf{a}-\mathbf{b}\rVert^2$ 的展开式对比，即得点积的几何形式。 | [P16][p16] |
| 双线性 (Bilinearity) | 固定一个参数时，对另一个参数是线性的（数乘可提出、对加法可分配）；点积对两个参数都如此。 | [P16][p16] |
| 锐角 / 直角 / 钝角 (Acute / Right / Obtuse Angle) | 夹角小于 / 等于 / 大于 $90^\circ$，分别对应点积为正 / 零 / 负。点积的符号与长度无关，大小与长度有关。 | [P16][p16], [P17][p17], [P21][p21] |
| 象限法则 (Quadrant Rule) | 二维中目测点积的符号：同一象限为正，相对象限为负，相邻象限必须计算。 | [P17][p17], [P21][p21] |
| 补角 (Supplementary Angle) | 相加等于 $180^\circ$ 的两个角，$\cos(180^\circ - \theta) = -\cos\theta$。所以 $\mathbf{w}$ 整体取反后，点积变号，夹角变为补角。 | [P21][p21] |
| 旋转 $90^\circ$ 必正交 (Rotation by $90^\circ$) | $(a, b)$ 逆时针旋转 $90^\circ$ 为 $(-b, a)$，两者点积恒为 $0$，如 $(1, 3) \perp (-3, 1)$。 | [P17][p17] |
| 有符号夹角 (Signed Angle) | 从 $\mathbf{a}$ 转到 $\mathbf{b}$ 的角度，逆时针为正：$\theta = \operatorname{atan2}(\det(\mathbf{a}, \mathbf{b}),\ \mathbf{a}\cdot\mathbf{b})$。小夹角时它比 $\arccos$ 数值上更可靠。 | [P17][p17] |
| 叉积 (Cross Product) | 三维中 $\mathbf{a}\times\mathbf{b}$ 是同时垂直于两者的向量，长度为 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\sin\theta$，即两者张成的平行四边形面积。 | [P17][p17], [P34][p34] |
| 两两余弦的下限 (Lower Bound on Pairwise Cosine) | $k$ 个单位向量两两余弦的平均值至少是 $-1/(k-1)$（各对相等时每对都满足）。所以很多向量无法两两“对立”。 | [P17][p17], [P20][p20] |
| 勾股定理 (Pythagorean Theorem) | $\mathbf{a}\perp\mathbf{b}$ 时 $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2$，对两个向量这是充要条件。相加的是平方长度，长度本身不相加（$5$ 而不是 $7$）。 | [P19][p19] |
| 极化恒等式 (Polarization Identity) | $\mathbf{a}\cdot\mathbf{b} = \tfrac{1}{4}(\lVert\mathbf{a}+\mathbf{b}\rVert^2 - \lVert\mathbf{a}-\mathbf{b}\rVert^2)$：只用长度就能算出点积。点积为 $0$ 当且仅当平行四边形的两条对角线等长。 | [P19][p19] |
| 共线 / 同向 / 反向 (Collinear / Same / Opposite Direction) | 其中一个是另一个的数乘；非零时 $\mathbf{b} = c\,\mathbf{a}$，$c > 0$ 为同向（$\theta = 0^\circ$），$c < 0$ 为反向（$\theta = 180^\circ$）。“平行”可能只指同向，也可能两者都算。 | [P20][p20] |
| 稳健夹角公式 (Robust Angle Formula) | $\theta = 2\operatorname{atan2}(\lVert\hat{\mathbf{u}} - \hat{\mathbf{v}}\rVert,\ \lVert\hat{\mathbf{u}} + \hat{\mathbf{v}}\rVert)$，适用于任意维度；小夹角时比 $\arccos$ 精确得多。 | [P20][p20] |
| 弦长与半角公式 (Chord Length & Half-Angle Formula) | 夹角为 $\theta$ 的单位向量满足 $\lVert\hat{\mathbf{u}} - \hat{\mathbf{v}}\rVert = 2\sin(\theta/2)$，由此 $1 - \cos\theta = 2\sin^2(\theta/2)$。 | [P20][p20] |
| 小角度近似 (Small-Angle Approximation) | $\theta$（弧度）很小时 $1 - \cos\theta \approx \theta^2/2$，所以余弦分辨不出很小的夹角。 | [P20][p20] |
| 尺度不变性 (Scale Invariance) | 输入被任意正标量放大或缩小时函数值保持不变的性质，即 $f(s\mathbf{x}, t\mathbf{y}) = f(\mathbf{x}, \mathbf{y})$。 | [P25][p25] |
| 余弦距离 (Cosine Distance) | $1 - \cos\theta \in [0, 2]$，将余弦相似度转化为“越近越小”的指标；它不满足三角不等式。 | [P25][p25] |
| 角距离 (Angular Distance) | $\arccos(\cos\theta)/\pi \in [0, 1]$，单位超球面上的真实测地线距离，满足度量三公理。 | [P25][p25] |
| 单位超球面 (Unit Hypersphere) | 空间中所有模长为 $1$ 的向量集合 $S^{n-1}$；L2 归一化即把任意非零向量投影到此球面上。 | [P25][p25] |

## 统计与相关性 (Statistics & Correlation)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 协方差 (Covariance) | $\operatorname{Cov}(\mathbf{x}, \mathbf{y}) = \frac{1}{N}(\mathbf{x} - \bar{x}\mathbf{1})\cdot(\mathbf{y} - \bar{y}\mathbf{1})$，即中心化之后的点积除以 $N$。 | [P19][p19] |
| 相关系数 (Correlation Coefficient) | $\operatorname{Cov}/(\sigma_x\sigma_y) \in [-1, 1]$，即中心化之后的余弦相似度，只度量线性关系。 | [P19][p19], [P20][p20] |
| 不相关 (Uncorrelated) | 相关系数为 $0$，等价于中心化之后正交；此时方差相加，标准差不相加。 | [P19][p19] |
| 统计独立 (Statistical Independence) | 知道一个变量的取值，不改变另一个变量的概率分布。它能推出不相关，反之不成立（如 $y = x^2$）。 | [P19][p19] |
| 多重共线性 (Multicollinearity) | 特征列之间（近似）线性相关，使线性模型的各个权重相互耦合、不稳定。 | [P19][p19], [P20][p20] |
| 白化 (Whitening) | 把特征变换为两两不相关、方差均为 $1$；Z-score 标准化只逐列缩放，不去相关。 | [P19][p19] |
| 最小范数解 (Minimum-Norm Solution) | 满足约束的所有权重中长度最小的一个；特征列共线时 `lstsq` 返回它，正则化很弱的岭回归也收敛到它。 | [P20][p20] |

## 投影与正交分解 (Projection & Orthogonal Decomposition)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 帕塞瓦尔恒等式 (Parseval's Identity) | 在标准正交基 $\{\hat{\mathbf{q}}_i\}$ 下，$\lVert\mathbf{v}\rVert^2 = \sum_i(\mathbf{v}\cdot\hat{\mathbf{q}}_i)^2$：平方长度可以按正交方向拆分。 | [P19][p19], [P23][p23] |
| 解释方差比例 (Explained Variance Ratio) | PCA 中沿某个主成分的方差占总方差的比例；主成分两两正交，所以各比例之和为 $1$。 | [P19][p19], [P23][p23] |
| 非负矩阵分解 (Non-negative Matrix Factorization, NMF) | 把非负数据分解为非负成分的非负组合。成分只能相加、不能抵消，因而倾向于学到局部的“部件”。 | [P21][p21] |
| 投影矩阵 (Projection Matrix) | 把向量正交投影到子空间的矩阵 $\mathbf{P} = \mathbf{U}_k\mathbf{U}_k^T$，满足对称性 $\mathbf{P}^T = \mathbf{P}$ 与幂等性 $\mathbf{P}^2 = \mathbf{P}$。 | [P23][p23] |
| 幂等性 (Idempotence) | 操作连续执行两次与执行一次结果相同，即 $\mathbf{P}^2 = \mathbf{P}$；对已投影的向量再投影一次不会改变它。 | [P23][p23] |
| 最佳逼近 / 投影定理 (Best Approximation / Projection Theorem) | 子空间中离 $\mathbf{x}$ 最近的点正是它的正交投影 $\hat{\mathbf{x}}$，此时误差 $\mathbf{x} - \hat{\mathbf{x}}$ 与子空间正交。 | [P23][p23] |
| 重构误差 (Reconstruction Error) | 原始信号与重构结果之差 $\mathbf{e} = \mathbf{x} - \hat{\mathbf{x}}$（或其模长 $\lVert\mathbf{e}\rVert$、平方误差 $\lVert\mathbf{e}\rVert^2$）。 | [P23][p23] |
| 正交补与互补投影 (Orthogonal Complement & Complementary Projection) | 与子空间中所有向量都正交的向量集合构成正交补；$\mathbf{P}_\perp = \mathbf{I} - \mathbf{P}$ 把向量投向正交补，恰取出残差 $\mathbf{e}$。 | [P23][p23] |
| 方向消融 (Directional Ablation) | 在模型隐藏表示上乘以 $\mathbf{I} - \hat{\mathbf{r}}\hat{\mathbf{r}}^T$，精确抹除沿特定方向 $\hat{\mathbf{r}}$ 的线性分量而保留正交残差。 | [P23][p23] |

## 神经元与前向计算 (Neurons & Forward Pass)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 矩阵乘法 (Matrix Multiplication) | $\mathbf{C} = \mathbf{A}\mathbf{B}$ 的元素 $C_{ij}$ 是 $\mathbf{A}$ 第 $i$ 行与 $\mathbf{B}$ 第 $j$ 列的点积。 | [P16][p16], [P31][p31], [P32][p32] |
| 等值线 (Level Set) | 使 $\mathbf{w}\cdot\mathbf{x}$ 取同一个值的所有输入，是一个与 $\mathbf{w}$ 垂直的超平面；同一条等值线上的输入对神经元来说无法区分。 | [P16][p16], [神经元][neuron] |
| 模板匹配 (Template Matching) | 把权重向量看作神经元要寻找的模式：输入长度固定时，与 $\mathbf{w}$ 越同向，点积越大。 | [P18][p18], [P20][p20] |
| 归一化互相关 (Normalized Cross-Correlation, NCC) | 模板匹配时把图像块与模板都除以各自的长度再做点积，即改用余弦，消除对比度的影响。 | [P20][p20], [P26][p26] |
| 零均值归一化互相关 (Zero-mean NCC, ZNCC) | 先减去各自的均值再算余弦，等于皮尔逊相关系数；对亮度偏移与对比度缩放都不变。 | [P26][p26] |
| 激活最大化 (Activation Maximization) | 在限定输入长度等条件下寻找使某个单元输出最大的输入；对第一层单元，答案与权重向量同向。 | [P20][p20] |
| 多义神经元 (Polysemantic Neuron) | 对多种互不相关的输入都有强响应的神经元，所以“一个神经元检测一种特征”只是理想化。 | [P20][p20] |
| 兴奋性 / 抑制性连接 (Excitatory / Inhibitory Connection) | 使下游神经元更容易 / 更难被激活的连接。在人工网络中，正 / 负权重只在输入非负时才总是起这种作用。 | [P21][p21], [P51][p51] |
| 戴尔原则 (Dale's Principle) | 生物神经元在所有突触上释放相同的递质，对下游的作用大体全是兴奋性或全是抑制性；人工神经元不受此限。 | [P21][p21] |
| 零和卷积核 (Zero-Sum Kernel) | 权重之和为 $0$，即 $\mathbf{w}\perp\mathbf{1}$：对整体亮度不敏感、只对变化敏感，如 $[-1, 0, 1]$ 与 Sobel 算子。 | [P21][p21], [P26][p26] |
| 特征图 (Feature Map) | 一个卷积核在所有位置的输出排成的二维图，标出“这种图案在哪里”。 | [P26][p26], [CNN][cnn] |
| 中心-周边感受野 (Center-Surround Receptive Field) | 中心兴奋、周边抑制的感受野，对均匀的光照几乎没有反应，与零和卷积核思路相同。 | [P21][p21] |
| 激活门槛 (Activation Threshold) | 输入在 $\mathbf{w}$ 方向上的投影越过 $-b/\lVert\mathbf{w}\rVert$ 时，Sigmoid 输出才大于 $0.5$。 | [P18][p18] |
| 逻辑回归 (Logistic Regression) | 单个 Sigmoid 神经元构成的二分类模型，$a = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$ 被解释为属于正类的概率。 | [P18][p18] |
| 几率 / 对数几率 (Odds / Log-odds) | 几率 $a/(1 - a)$ 是正负两类的可能性之比，对 Sigmoid 输出恒等于 $e^{z}$；所以对数几率恰好等于 $z$。 | [P18][p18], [P48][p48] |
| 批 / 小批量 (Batch / Mini-batch) | 一次前向计算中一起处理的一组样本；训练时每一步只取数据集中的一小批来计算梯度。 | [P18][p18], [P22][p22], [P38][p38] |
| 行视角 / 列视角 (Row View / Column View) | 矩阵乘向量的两种读法：$z_i$ 是第 $i$ 行与 $\mathbf{w}$ 的点积；$\mathbf{X}\mathbf{w}$ 是以 $w_j$ 为系数、对各列的线性组合。 | [P22][p22], [P31][p31], [P34][p34] |
| 置换等变 (Permutation Equivariance) | 输入的行重新排列，输出按同样方式重新排列。线性层、逐元素激活和 LayerNorm 沿批维度都满足它。 | [P22][p22], [P38][p38] |
| 差向量 (Difference Vector) | 两神经元权重之差 $\mathbf{d} = \mathbf{w}_B - \mathbf{w}_A$；输入与 $\mathbf{d}$ 的点积符号直接决定哪方响应更强。 | [P24][p24] |
| 赢者通吃 (Winner-Take-All) | 只保留响应最大（点积最大）的单元、其余置零或抑制的机制，如 MoE 的路由。 | [P24][p24] |

## 正则化与训练稳定性 (Regularization & Training Stability)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 饱和 (Saturation) | 激活函数在 $\lvert z\rvert$ 很大时几乎水平，斜率趋近于 $0$，导致梯度消失。 | [P18][p18], [P21][p21] |
| 死亡 ReLU (Dying ReLU) | 对所有训练样本都有 $z < 0$ 的 ReLU 神经元：输出与斜率恒为 $0$，权重得不到任何更新。 | [P18][p18], [P37][p37] |
| 正交正则化 (Orthogonal Regularization) | 惩罚权重向量两两之间的点积，使它们接近两两正交。它约束的是权重的几何关系，不是输入数据的统计关系。 | [P19][p19] |
| 最速下降 (Steepest Descent) | 长度相同的小步中，沿 $-\nabla L$ 走损失下降最快（柯西-施瓦茨的等号情形），这是梯度下降的依据。 | [P20][p20] |
| 对抗样本 (Adversarial Example) | 对输入施加难以察觉、但与权重或梯度方向对齐的扰动，使模型输出出错。 | [P20][p20] |
| 利普希茨常数 (Lipschitz Constant) | 输出变化与输入变化之比的上限；对 $\mathbf{w}\cdot\mathbf{x}$ 而言就是 $\lVert\mathbf{w}\rVert$。 | [P20][p20] |
| 交叉熵损失 (Cross-Entropy Loss) | 分类训练常用的损失，对一个样本等于 $-\ln p$（$p$ 为正确类的概率）；$p$ 越接近 $1$，损失越接近 $0$。 | [P20][p20] |
| 多任务学习 (Multi-Task Learning) | 用同一组共享参数同时优化多个任务的损失。 | [P21][p21] |
| 梯度冲突 (Gradient Conflict) | 两个任务的梯度点积为负：沿一个任务的负梯度走一小步，另一个任务的损失就会上升。 | [P21][p21] |
| 数据并行 (Data Parallelism) | 把一批样本分给多块 GPU 各自前向、反向，再把梯度加起来统一更新。前向无需通信，梯度要做 all-reduce。 | [P22][p22] |
| 间隔 (Margin) | 两个得分之差，或输入到决策边界的有符号距离 $\mathbf{d}\cdot\mathbf{x}/\lVert\mathbf{d}\rVert$；衡量预测抗扰动的稳健程度。 | [P24][p24] |
| 长尾分类 (Long-Tailed Classification) | 样本类别分布极不均衡的分类任务；常见类权重常学得更长，使未归一化的预测偏向常见类。 | [P24][p24] |

## 深度学习架构中的向量 (Vectors in Deep Learning Architectures)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 最大内积搜索 (Maximum Inner Product Search, MIPS) | 不归一化，按原始内积检索；模型用内积训练、长度本身带有信息时使用。 | [P17][p17], [P25][p25] |
| 各向异性 (Anisotropy) | 嵌入集中在较窄的锥形区域内，使无关样本的余弦相似度也明显大于 $0$。所以相似度阈值不能跨模型照搬。 | [P17][p17], [P25][p25] |
| 分布假说 (Distributional Hypothesis) | 出现在相似上下文中的词含义相近；所以反义词的嵌入余弦往往较高，而不是负数。 | [P17][p17] |
| 对比学习 (Contrastive Learning) | 把匹配的样本对拉近、把不匹配的样本对推远的训练方法。 | [P17][p17] |
| 温度 (Temperature) | Softmax 之前把 logit 除以 $\tau$。余弦 logit 只在 $[-1, 1]$ 中，需除以较小的 $\tau$ 才能给出有把握的概率。 | [P20][p20], [推理][inference] |
| 乘加 (Multiply-Accumulate, MAC) | $s \leftarrow s + a_ib_i$，点积与矩阵乘法在硬件中的基本操作；一次 $n$ 维点积需要 $n$ 次乘加。 | [P16][p16], [P31][p31], [P32][p32], [P38][p38], [P46][p46] |
| 广播 (Broadcasting) | 把标量或较小的数组自动扩展成与较大数组同形状再逐元素运算，如 `X @ w + b`。 | [P18][p18], [P22][p22], [P28][p28], [P32][p32], [P33][p33], [P58][p58] |
| 算术强度 (Arithmetic Intensity) | 每从内存读取 $1$ 字节所做的浮点运算次数。共享权重的批量计算让它随批大小增长。 | [P22][p22], [P32][p32], [P38][p38], [推理][inference] |
| 内存受限 / 计算受限 (Memory-Bound / Compute-Bound) | 耗时主要由读写数据决定 / 由计算量决定。屋顶线模型 (Roofline Model) 用算术强度区分两者。 | [P22][p22], [P38][p38], [推理][inference] |
| 批量不变性 (Batch Invariance) | 同一样本的结果不随批大小与同批样本改变。数学上的线性层满足它，浮点实现因求和顺序不同而不一定满足。 | [P22][p22], [P38][p38] |
| 基于算法的容错 (Algorithm-Based Fault Tolerance, ABFT) | 用 $\mathbf{1}^T(\mathbf{X}\mathbf{w}) = (\mathbf{1}^T\mathbf{X})\mathbf{w}$ 这类恒等式，以很少的额外计算检测矩阵运算中的错误。 | [P22][p22], [P31][p31], [P32][p32] |
| 余弦分类器 (Cosine Classifier) | 把特征和各类别权重都归一化后再计算点积作 logit，消除权重长度对分类决策的干扰。 | [P24][p24] |
| 线性自编码器 (Linear Autoencoder) | 不加非线性激活的编码器–解码器 $\hat{\mathbf{x}} = \mathbf{W}_{\text{dec}}\mathbf{W}_{\text{enc}}\mathbf{x}$；最小化均方误差时学到与前 $k$ 个主成分相同的子空间。 | [P23][p23] |
| 低秩近似 (Low-Rank Approximation) | 用秩不超过 $k$ 的矩阵（如截断 SVD $\mathbf{W}_k$）逼近原矩阵，以更少参数或存储保留主要结构。 | [P23][p23], [P45][p45] |
| 语义特异性 (Semantic Specificity) | 概念的含义有多具体、使用的上下文有多固定；在 word2vec 类词向量中，出现次数相近的词里它往往与模长正相关。 | [P25][p25] |
| 直流分量 (DC Component) | 局部图像块的平均亮度 $\bar{x}\mathbf{1}$；当滤波器权重和不为 $0$ 时，它直接贡献 $\bar{x}\sum w_i$ 的偏置响应。 | [P26][p26] |
| 软投票 (Soft Voting) | 模型集成中按权重加权平均各模型输出的连续概率或置信度，再做最终决策。 | [P27][p27] |
| 置信度校准 (Confidence Calibration) | 调整模型输出分数或概率使其真实反映准确可能性并统一刻度，防止集成投票被过度自信模型劫持。 | [P27][p27] |
| 门控机制 (Gating Mechanism) | 用门控信号 $\mathbf{g}$ 与信息载体 $\mathbf{h}$ 做 Hadamard 积 $\mathbf{g}\odot\mathbf{h}$，按分量控制信息通过比例。 | [P28][p28] |
| Value 向量 (Value Vector) | 注意力机制中实际被加权求和的信息载体 $\mathbf{v}_i$；Query 与 Key 只决定权重，输出则是 $\sum \alpha_i \mathbf{v}_i$。 | [P29][p29] |
| 因果掩码 (Causal Mask) | 自回归生成中在 Softmax 前把未来位置的分数置为 $-\infty$，使其注意力权重严格归 $0$，防止信息泄露。 | [P29][p29], [推理][inference] |
| 多头注意力 (Multi-Head Attention, MHA) | 把 Q、K、V 拆成多个低维子空间并行做缩放点积与 Softmax，再把各头 Value 输出拼接并经 $\mathbf{W}_O$ 投影融合。 | [P29][p29], [P30][p30], [P50][p50] |
| 输出投影矩阵 ($\mathbf{W}_O$) | 多头注意力末尾的线性矩阵，把各头拼接后的 Value 输出混合回统一的隐藏维度，而非投影原始分数。 | [P30][p30] |
| 分组查询注意力 (Grouped-Query Attention, GQA) | 让多个 Query 头共享同一组 Key 和 Value 头，以在不显著降质的前提下大幅压缩推理时的 KV Cache 显存。 | [P30][p30], [推理][inference] |
| 多查询注意力 (Multi-Query Attention, MQA) | 所有 Query 头共享同一组 Key 和 Value 头，`KV Cache` 缩为 MHA 的 $1/H$，质量略降。 | [P30][p30], [推理][inference] |
| Logit 软截断 (Logit Soft-Capping) | 用 $c\tanh(s/c)$ 代替 logit $s$，把它的绝对值限制在 $c$ 以内。 | [P29][p29] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 点积为 $0$ vs. 注意力权重为 $0$ | Softmax 的输出总为正，权重取决于分数之间的相对差距。有更相似的 Key 时，正交的 Key 几乎拿不到权重；其余 Key 都反向时，它反而拿走几乎全部权重。 | [P17][p17], [P29][p29] |
| 看起来差别大 vs. 钝角 | 相邻象限的两个向量点积可正、可负、可为 $0$，必须计算，如 $(-3, 1)$ 与 $(1, 3)$ 恰好正交。 | [P17][p17] |
| 概率 vs. 几率 (Probability vs. Odds) | 概率 $\sigma(z) \in (0, 1)$，几率 $a/(1 - a) = e^{z} \in (0, +\infty)$；把 $1/(1 + e^{0.2})$ 误算成 $1/e^{0.2}$，得到的正是几率。 | [P18][p18] |
| 正交 vs. 不相关 vs. 独立 | 正交是 $\mathbf{x}\cdot\mathbf{y} = 0$，不相关是中心化之后正交，独立是一个变量不提供另一个变量的任何信息。独立能推出不相关，反之不成立；均值不为 $0$ 时，正交与不相关互不蕴含（如 One-Hot 的两列正交，相关系数却是 $-1$）。 | [P19][p19] |
| 平方长度相加 vs. 长度相加 | 正交时平方长度相加（$25 = 16 + 9$），长度是 $5$ 而不是 $7$。同理，不相关的随机变量方差相加，标准差不相加。 | [P19][p19] |
| 平行 vs. 同向 | 平行（共线）包括同向与反向。长度为 $3$、$5$ 时，同向的点积最大，为 $15$；反向的点积最小，为 $-15$。 | [P20][p20] |
| 点积最大 vs. 方向最一致 | 只有长度固定时两者才一致：$[6, 8]$ 与 $[3, 0]$ 的点积 $18$ 大于同向的 $[5, 0]$ 的 $15$。余弦为 $1$ 也不说明两个向量相等。 | [P20][p20] |
| 负权重 vs. 负贡献 | 一项的符号由 $x_i$ 与 $w_i$ 共同决定，负输入乘负权重是正贡献。只有输入非负时，负权重才一定带来负贡献。 | [P21][p21] |
| 负权重 vs. 零权重 | 零权重才是“忽略”：输入怎么变，$z$ 都不变。负权重是在使用这个输入，把它当作反向的证据。 | [P21][p21] |
| 钝角 vs. 反向 | 点积为负只说明 $\theta > 90^\circ$；离反向多近要看余弦，如 $\cos\theta \approx -0.992$ 对应 $172.87^\circ$。 | [P21][p21] |
| 点积为负 vs. 神经元沉默 | 输出还取决于偏置与激活函数：偏置足够大时 $z > 0$；tanh 输出接近 $-1$，是强烈的负信号。 | [P21][p21] |
| 共享向量的长度 vs. 样本的长度 | 用同一个 $\mathbf{w}$ 给一批样本排序时，$\lVert\mathbf{w}\rVert$ 不影响排序，样本自身的长度会。所以按点积排序与按余弦排序可能不同。 | [P22][p22] |
| 前向独立 vs. 训练独立 | 线性层前向中 $z_i$ 只依赖 $\mathbf{x}_i$；但共享 $\mathbf{w}$ 的梯度 $\frac{1}{N}\mathbf{X}^T\mathbf{e}$ 汇总整批，训练模式的 BN 也让同批样本相互影响。 | [P22][p22] |
| 吞吐量 vs. 延迟 (Throughput vs. Latency) | 批量提高单位时间处理的样本数（吞吐量），不缩短单个样本的耗时（延迟），还可能要等凑齐一批。 | [P22][p22], [P38][p38], [推理][inference] |
| $\mathbf{X}\mathbf{w}$ vs. $\mathbf{X}^T\mathbf{w}$ | 前者是每个样本与 $\mathbf{w}$ 的点积，后者是每个特征列与 $\mathbf{w}$ 的点积，没有意义。批大小等于特征数时，写反也不报错。 | [P22][p22] |
| 单位向量投影 vs. 一般向量投影 | 对单位向量 $\hat{\mathbf{u}}$，$\hat{\mathbf{x}} = (\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$；对非单位向量 $\mathbf{u}$，必须除以 $\lVert\mathbf{u}\rVert^2$，否则结果会缩放 $\lVert\mathbf{u}\rVert^2$ 倍。 | [P23][p23] |
| 内积 $\mathbf{a}^T\mathbf{b}$ vs. 外积 $\mathbf{a}\mathbf{b}^T$ | 内积是“行乘列”，把两个向量缩成一个标量；外积是“列乘行”，把两个向量张成一张秩不超过 $1$ 的矩阵。 | [P23][p23], [P33][p33], [P45][p45] |
| 翻转主轴符号 $-\hat{\mathbf{u}}$ vs. 重构结果改变 | 把 $\hat{\mathbf{u}}$ 换成 $-\hat{\mathbf{u}}$ 会让标量投影 $c$ 变号，但重构向量 $(-c)(-\hat{\mathbf{u}})$ 与投影矩阵 $\hat{\mathbf{u}}\hat{\mathbf{u}}^T$ 完全不变。 | [P23][p23] |
| 标准正交基相加 vs. 非正交方向相加 | 标准正交方向上可以直接把 $(\mathbf{x}\cdot\hat{\mathbf{u}}_j)\hat{\mathbf{u}}_j$ 相加重构；非正交方向会重复计算重叠部分，不能直接相加。 | [P23][p23] |
| PCA 方差最大 vs. 下游任务有用 | PCA 保留方差（线性重构能量）最大的方向，但分类或预测所需的判别信息有时恰恰落在低方差残差方向中。 | [P23][p23] |
| 点积更大 vs. 方向更一致 (Larger Dot Product vs. Better Aligned) | 权重长度不同时，点积更大不代表方向更对齐；归一化消除长度差异后，赢家可能对调。 | [P24][p24] |
| 余弦距离 vs. 严格距离度量 | 余弦距离 $1 - \cos\theta$ 不满足三角不等式，严格度量需用单位超球面上的角距离 $\theta/\pi$。 | [P25][p25] |
| Logit 加权 vs. 概率加权 | 前者相当于几率的加权几何平均，易受极端打分劫持；后者将每票锁在 $[0, 1]$，更稳健但对极端信心不敏感。 | [P27][p27] |
| Self-Attention vs. Cross-Attention | 前者的 Q、K、V 来自同一序列（各自投影）；后者的 Q 来自目标序列，K、V 来自外部上下文序列。 | [P29][p29] |
| 拼接原始分数 vs. 拼接各头 Value 输出 | 直接线性组合各头原始点积会退化成单次加权点积；真实 MHA 先在各头内做独立 Softmax 与 Value 加权，再拼接投影。 | [P30][p30] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| SiLU (Swish) | $z\,\sigma(z)$；LLaMA 等模型的 SwiGLU 前馈层以它为门控部件。 | [P18][p18] |
| bias trick | 在输入末尾追加常数 $1$、在权重末尾追加 $b$，把 $\mathbf{w}\cdot\mathbf{x} + b$ 写成一次点积 $\tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}}$。 | [P18][p18], [P39][p39] |
| unembedding | 语言模型输出层的矩阵 $\mathbf{W}_U$：第 $k$ 行与最后的隐藏向量的点积就是第 $k$ 个词的 logit。 | [P16][p16] |
| FLOPs | 浮点运算次数 (Floating-Point Operations)，衡量计算量；1 次乘加通常计为 2 FLOPs。 | [P16][p16], [P31][p31], [P32][p32], [P46][p46] |
| FGSM | Fast Gradient Sign Method：$\boldsymbol{\delta} = \varepsilon\operatorname{sign}(\nabla_{\mathbf{x}}L)$，每个分量改动不超过 $\varepsilon$ 时最坏的扰动方向。 | [P20][p20] |
| GAN | 生成对抗网络 (Generative Adversarial Network)：生成器负责造样本，判别器负责区分真假，两者对抗训练。 | [P19][p19], [P20][p20] |
| Leaky ReLU | $z \ge 0$ 时输出 $z$，$z < 0$ 时输出 $\alpha z$（如 $\alpha = 0.01$），负半轴保留少量信号与梯度。 | [P21][p21] |
| CReLU | Concatenated ReLU：同时输出 $\operatorname{ReLU}(z)$ 与 $\operatorname{ReLU}(-z)$，保留 $z$ 的正负两半。 | [P21][p21] |
| PCGrad | Projecting Conflicting Gradients：梯度冲突时，从每个任务的梯度中减去它在对方方向上的投影。 | [P21][p21] |
| GEMV / GEMM | BLAS 中矩阵乘向量 / 矩阵乘矩阵的例程名。单个样本的线性层是 GEMV，凑成一批就成了 GEMM。 | [P22][p22], [P31][p31], [P38][p38], [推理][inference] |
| all-reduce | 多个设备各持有一个数组，运算后每个设备都得到所有数组之和；数据并行用它汇总梯度。 | [P22][p22] |
| SyncBatchNorm | 跨多块 GPU 统一计算批统计量的 Batch Normalization；默认的 BN 只用本卡的子批次。 | [P22][p22] |
| SAE | Sparse Autoencoder（稀疏自编码器）：把激活映射到更宽的稀疏表示再线性重构，常用于可解释性中拆解特征。 | [P23][p23], [P42][p42] |
| LoRA | Low-Rank Adaptation：用低秩矩阵乘积 $\mathbf{B}\mathbf{A}$ 表示权重增量 $\Delta\mathbf{W}$，以极少可训练参数微调大模型。 | [P23][p23], [P31][p31], [P37][p37], [P42][p42], [P45][p45] |
| argmax | 取最大值所在的索引；分类网络通常用它把 logits 转为离散预测类别。 | [P24][p24] |
| MoE | Mixture of Experts（混合专家架构）：用路由器根据 token 与各专家的点积得分分发计算。 | [P24][p24], [P27][p27], [推理][inference] |
| im2col | 把卷积层的所有滑动局部窗口展开为矩阵的行，从而把卷积转化为一次高算术强度的 GEMM 矩阵乘法。 | [P26][p26] |
| Implicit GEMM | 不显式写出 im2col 矩阵、在矩阵乘法内部按需读取窗口的卷积实现。 | [P26][p26] |
| Dropout | 训练时随机生成 $0/1$ 掩码向量 $\mathbf{m}$ 并计算 $\mathbf{m}\odot\mathbf{x}/(1-p)$，随机屏蔽部分神经元以防止过拟合。 | [P28][p28], [P49][p49] |
| LSTM | Long Short-Term Memory（长短期记忆网络）：用遗忘门、输入门和输出门三组 Hadamard 门控维护长程记忆的循环网络。 | [P28][p28] |
| KV Cache | 自回归生成时把历史 token 算好的 Key 与 Value 向量缓存在显存中，每生成新词只算当前词的 Query 与其做点积。 | [P30][p30], [推理][inference] |

---

[p16]: ./16-compute-dot-product-of-two-2d-vectors.md
[p17]: ./17-interpret-dot-product-as-similarity.md
[p18]: ./18-dot-product-in-a-single-neuron.md
[p19]: ./19-zero-dot-product-orthogonal-inputs.md
[p20]: ./20-maximum-dot-product-parallel-inputs.md
[p21]: ./21-dot-product-with-negative-weights.md
[p22]: ./22-batch-dot-product-across-four-inputs.md
[p23]: ./23-reconstruct-input-signal-using-dot-product.md
[p24]: ./24-compare-two-dot-products-choose-larger.md
[p25]: ./25-dot-product-in-cosine-similarity-formula.md
[p26]: ./26-apply-dot-product-to-image-pixel-row.md
[p27]: ./27-weighted-voting-3-inputs-3-weights.md
[p28]: ./28-dot-product-vs-element-wise-multiplication.md
[p29]: ./29-compute-attention-score-using-dot-product.md
[p30]: ./30-multi-head-dot-product-simplified.md
[p31]: ../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md
[p32]: ../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md
[p33]: ../chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md
[p34]: ../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md
[p37]: ../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md
[p38]: ../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md
[p39]: ../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md
[p42]: ../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md
[p45]: ../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md
[p46]: ../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md
[p48]: ../chapter-04-linear-layers/48-add-bias-term-to-a-linear-layer.md
[p49]: ../chapter-04-linear-layers/49-stack-two-linear-layers.md
[p50]: ../chapter-04-linear-layers/50-count-total-parameters-in-a-linear-layer.md
[p51]: ../chapter-04-linear-layers/51-visualize-weight-matrix-as-a-heatmap.md
[p58]: ../chapter-04-linear-layers/58-compute-output-for-batch-of-3-inputs.md
[cnn]: ../ai-primers/convolutional-neural-networks.md
[neuron]: ../ai-primers/neuron-forward-pass.md
[inference]: ../ai-primers/llm-inference.md
