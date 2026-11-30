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
| $\operatorname{sign}(\mathbf{w})$ | 逐分量取符号：正为 $1$、负为 $-1$、零为 $0$ | [P20][p20] |
| $s,\ \tau$ | Softmax 之前 logit 的缩放系数与温度，$s = 1/\tau$ | [P20][p20] |
| $\mathbf{w}^{+},\ \mathbf{w}^{-}$ | 权重的正部 $\max(\mathbf{w}, 0)$ 与负部 $\max(-\mathbf{w}, 0)$（逐分量），$\mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$ | [P21][p21] |
| $\mathbf{g}_1,\ \mathbf{g}_2$ | 两个任务的损失对共享参数的梯度 | [P21][p21] |

## 基础概念与运算 (Foundations & Basic Operations)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 指数函数 (Exponential Function) | $e^t$（$e \approx 2.71828$）恒为正、单调递增，$e^0 = 1$，$e^{-t} = 1/e^t$。Sigmoid 与 Softmax 都建立在它之上。 | [P18][p18] |
| 自然对数 (Natural Logarithm) | 指数函数的反函数 $\ln$，满足 $\ln(e^t) = t$。 | [P18][p18] |
| 正部与负部 (Positive & Negative Part) | $\mathbf{w}^{+} = \max(\mathbf{w}, 0)$、$\mathbf{w}^{-} = \max(-\mathbf{w}, 0)$，两者都非负且 $\mathbf{w} = \mathbf{w}^{+} - \mathbf{w}^{-}$。输入非负时，点积等于推高的总量减去拉低的总量。 | [P21][p21] |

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
| 叉积 (Cross Product) | 三维中 $\mathbf{a}\times\mathbf{b}$ 是同时垂直于两者的向量，长度为 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\sin\theta$，即两者张成的平行四边形面积。 | [P17][p17] |
| 两两余弦的下限 (Lower Bound on Pairwise Cosine) | $k$ 个单位向量两两余弦都等于 $c$ 时，$c \ge -1/(k-1)$。所以很多向量无法两两“对立”，最多接近两两正交。 | [P17][p17] |
| 勾股定理 (Pythagorean Theorem) | $\mathbf{a}\perp\mathbf{b}$ 时 $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + \lVert\mathbf{b}\rVert^2$，对两个向量这是充要条件。相加的是平方长度，长度本身不相加（$5$ 而不是 $7$）。 | [P19][p19] |
| 极化恒等式 (Polarization Identity) | $\mathbf{a}\cdot\mathbf{b} = \tfrac{1}{4}(\lVert\mathbf{a}+\mathbf{b}\rVert^2 - \lVert\mathbf{a}-\mathbf{b}\rVert^2)$：只用长度就能算出点积。点积为 $0$ 当且仅当平行四边形的两条对角线等长。 | [P19][p19] |
| 共线 / 同向 / 反向 (Collinear / Same / Opposite Direction) | $\mathbf{b} = c\,\mathbf{a}$（$c \ne 0$）；$c > 0$ 为同向（$\theta = 0^\circ$），$c < 0$ 为反向（$\theta = 180^\circ$）。“平行”可能只指同向，也可能两者都算。 | [P20][p20] |
| 稳健夹角公式 (Robust Angle Formula) | $\theta = 2\operatorname{atan2}(\lVert\hat{\mathbf{u}} - \hat{\mathbf{v}}\rVert,\ \lVert\hat{\mathbf{u}} + \hat{\mathbf{v}}\rVert)$，适用于任意维度；小夹角时比 $\arccos$ 精确得多。 | [P20][p20] |
| 弦长与半角公式 (Chord Length & Half-Angle Formula) | 夹角为 $\theta$ 的单位向量满足 $\lVert\hat{\mathbf{u}} - \hat{\mathbf{v}}\rVert = 2\sin(\theta/2)$，由此 $1 - \cos\theta = 2\sin^2(\theta/2)$。 | [P20][p20] |
| 小角度近似 (Small-Angle Approximation) | $\theta$（弧度）很小时 $1 - \cos\theta \approx \theta^2/2$，所以余弦分辨不出很小的夹角。 | [P20][p20] |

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
| 帕塞瓦尔恒等式 (Parseval's Identity) | 在标准正交基 $\{\hat{\mathbf{q}}_i\}$ 下，$\lVert\mathbf{v}\rVert^2 = \sum_i(\mathbf{v}\cdot\hat{\mathbf{q}}_i)^2$：平方长度可以按正交方向拆分。 | [P19][p19] |
| 解释方差比例 (Explained Variance Ratio) | PCA 中沿某个主成分的方差占总方差的比例；主成分两两正交，所以各比例之和为 $1$。 | [P19][p19] |
| 非负矩阵分解 (Non-negative Matrix Factorization, NMF) | 把非负数据分解为非负成分的非负组合。成分只能相加、不能抵消，因而倾向于学到局部的“部件”。 | [P21][p21] |

## 神经元与前向计算 (Neurons & Forward Pass)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 矩阵乘法 (Matrix Multiplication) | $\mathbf{C} = \mathbf{A}\mathbf{B}$ 的元素 $C_{ij}$ 是 $\mathbf{A}$ 第 $i$ 行与 $\mathbf{B}$ 第 $j$ 列的点积。 | [P16][p16] |
| 等值线 (Level Set) | 使 $\mathbf{w}\cdot\mathbf{x}$ 取同一个值的所有输入，是一个与 $\mathbf{w}$ 垂直的超平面；同一条等值线上的输入对神经元来说无法区分。 | [P16][p16], [神经元][neuron] |
| 模板匹配 (Template Matching) | 把权重向量看作神经元要寻找的模式：输入长度固定时，与 $\mathbf{w}$ 越同向，点积越大。 | [P18][p18], [P20][p20] |
| 归一化互相关 (Normalized Cross-Correlation, NCC) | 模板匹配时把图像块与模板都除以各自的长度再做点积，即改用余弦，消除对比度的影响。 | [P20][p20] |
| 激活最大化 (Activation Maximization) | 在限定输入长度等条件下寻找使某个单元输出最大的输入；对第一层单元，答案与权重向量同向。 | [P20][p20] |
| 多义神经元 (Polysemantic Neuron) | 对多种互不相关的输入都有强响应的神经元，所以“一个神经元检测一种特征”只是理想化。 | [P20][p20] |
| 兴奋性 / 抑制性连接 (Excitatory / Inhibitory Connection) | 使下游神经元更容易 / 更难被激活的连接。在人工网络中，正 / 负权重只在输入非负时才总是起这种作用。 | [P21][p21] |
| 戴尔原则 (Dale's Principle) | 生物神经元在所有突触上释放相同的递质，对下游的作用大体全是兴奋性或全是抑制性；人工神经元不受此限。 | [P21][p21] |
| 零和卷积核 (Zero-Sum Kernel) | 权重之和为 $0$，即 $\mathbf{w}\perp\mathbf{1}$：对整体亮度不敏感、只对变化敏感，如 $[-1, 0, 1]$ 与 Sobel 算子。 | [P21][p21] |
| 中心-周边感受野 (Center-Surround Receptive Field) | 中心兴奋、周边抑制的感受野，对均匀的光照几乎没有反应，与零和卷积核思路相同。 | [P21][p21] |
| 激活门槛 (Activation Threshold) | 输入在 $\mathbf{w}$ 方向上的投影越过 $-b/\lVert\mathbf{w}\rVert$ 时，Sigmoid 输出才大于 $0.5$。 | [P18][p18] |
| 逻辑回归 (Logistic Regression) | 单个 Sigmoid 神经元构成的二分类模型，$a = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$ 被解释为属于正类的概率。 | [P18][p18] |
| 几率 / 对数几率 (Odds / Log-odds) | 几率 $a/(1 - a)$ 是正负两类的可能性之比，对 Sigmoid 输出恒等于 $e^{z}$；所以对数几率恰好等于 $z$。 | [P18][p18] |

## 正则化与训练稳定性 (Regularization & Training Stability)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 饱和 (Saturation) | 激活函数在 $\lvert z\rvert$ 很大时几乎水平，斜率趋近于 $0$，导致梯度消失。 | [P18][p18], [P21][p21] |
| 死亡 ReLU (Dying ReLU) | 对所有训练样本都有 $z < 0$ 的 ReLU 神经元：输出与斜率恒为 $0$，权重得不到任何更新。 | [P18][p18] |
| 正交正则化 (Orthogonal Regularization) | 惩罚权重向量两两之间的点积，使它们接近两两正交。它约束的是权重的几何关系，不是输入数据的统计关系。 | [P19][p19] |
| 最速下降 (Steepest Descent) | 长度相同的小步中，沿 $-\nabla L$ 走损失下降最快（柯西-施瓦茨的等号情形），这是梯度下降的依据。 | [P20][p20] |
| 对抗样本 (Adversarial Example) | 对输入施加难以察觉、但与权重或梯度方向对齐的扰动，使模型输出出错。 | [P20][p20] |
| 利普希茨常数 (Lipschitz Constant) | 输出变化与输入变化之比的上限；对 $\mathbf{w}\cdot\mathbf{x}$ 而言就是 $\lVert\mathbf{w}\rVert$。 | [P20][p20] |
| 谱归一化 (Spectral Normalization) | 把权重矩阵除以它对向量长度的最大放大倍数（谱范数），以限制网络对输入扰动的敏感度。 | [P20][p20] |
| 交叉熵损失 (Cross-Entropy Loss) | 分类训练常用的损失，对一个样本等于 $-\ln p$（$p$ 为正确类的概率）；$p$ 越接近 $1$，损失越接近 $0$。 | [P20][p20] |
| 多任务学习 (Multi-Task Learning) | 用同一组共享参数同时优化多个任务的损失。 | [P21][p21] |
| 梯度冲突 (Gradient Conflict) | 两个任务的梯度点积为负：沿一个任务的负梯度走一小步，另一个任务的损失就会上升。 | [P21][p21] |

## 深度学习架构中的向量 (Vectors in Deep Learning Architectures)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 最大内积搜索 (Maximum Inner Product Search, MIPS) | 不归一化，按原始内积检索；模型用内积训练、长度本身带有信息时使用。 | [P17][p17] |
| 各向异性 (Anisotropy) | 嵌入集中在较窄的锥形区域内，使无关样本的余弦相似度也明显大于 $0$。所以相似度阈值不能跨模型照搬。 | [P17][p17] |
| 分布假说 (Distributional Hypothesis) | 出现在相似上下文中的词含义相近；所以反义词的嵌入余弦往往较高，而不是负数。 | [P17][p17] |
| 对比学习 (Contrastive Learning) | 把匹配的样本对拉近、把不匹配的样本对推远的训练方法。 | [P17][p17] |
| 温度 (Temperature) | Softmax 之前把 logit 除以 $\tau$。余弦 logit 只在 $[-1, 1]$ 中，需除以较小的 $\tau$ 才能给出有把握的概率。 | [P20][p20] |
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
| 平行 vs. 同向 | 平行（共线）包括同向与反向。长度为 $3$、$5$ 时，同向的点积最大，为 $15$；反向的点积最小，为 $-15$。 | [P20][p20] |
| 点积最大 vs. 方向最一致 | 只有长度固定时两者才一致：$[6, 8]$ 与 $[3, 0]$ 的点积 $18$ 大于同向的 $[5, 0]$ 的 $15$。余弦为 $1$ 也不说明两个向量相等。 | [P20][p20] |
| 负权重 vs. 负贡献 | 一项的符号由 $x_i$ 与 $w_i$ 共同决定，负输入乘负权重是正贡献。只有输入非负时，负权重才一定带来负贡献。 | [P21][p21] |
| 负权重 vs. 零权重 | 零权重才是“忽略”：输入怎么变，$z$ 都不变。负权重是在使用这个输入，把它当作反向的证据。 | [P21][p21] |
| 钝角 vs. 反向 | 点积为负只说明 $\theta > 90^\circ$；离反向多近要看余弦，如 $\cos\theta \approx -0.992$ 对应 $172.87^\circ$。 | [P21][p21] |
| 点积为负 vs. 神经元沉默 | 输出还取决于偏置与激活函数：偏置足够大时 $z > 0$；tanh 输出接近 $-1$，是强烈的负信号。 | [P21][p21] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| SiLU (Swish) | $z\,\sigma(z)$；LLaMA 等模型的 SwiGLU 前馈层以它为门控部件。 | [P18][p18] |
| bias trick | 在输入末尾追加常数 $1$、在权重末尾追加 $b$，把 $\mathbf{w}\cdot\mathbf{x} + b$ 写成一次点积 $\tilde{\mathbf{w}}\cdot\tilde{\mathbf{x}}$。 | [P18][p18] |
| unembedding | 语言模型输出层的矩阵 $\mathbf{W}_U$：第 $k$ 行与最后的隐藏向量的点积就是第 $k$ 个词的 logit。 | [P16][p16] |
| FLOPs | 浮点运算次数 (Floating-Point Operations)，衡量计算量；1 次乘加通常计为 2 FLOPs。 | [P16][p16] |
| FGSM | Fast Gradient Sign Method：$\boldsymbol{\delta} = \varepsilon\operatorname{sign}(\nabla_{\mathbf{x}}L)$，每个分量改动不超过 $\varepsilon$ 时最坏的扰动方向。 | [P20][p20] |
| GAN | 生成对抗网络 (Generative Adversarial Network)：生成器负责造样本，判别器负责区分真假，两者对抗训练。 | [P19][p19], [P20][p20] |
| Leaky ReLU | $z \ge 0$ 时输出 $z$，$z < 0$ 时输出 $\alpha z$（如 $\alpha = 0.01$），负半轴保留少量信号与梯度。 | [P21][p21] |
| CReLU | Concatenated ReLU：同时输出 $\operatorname{ReLU}(z)$ 与 $\operatorname{ReLU}(-z)$，保留 $z$ 的正负两半。 | [P21][p21] |
| PCGrad | Projecting Conflicting Gradients：梯度冲突时，从每个任务的梯度中减去它在对方方向上的投影。 | [P21][p21] |

---

[p16]: ./16-compute-dot-product-of-two-2d-vectors.md
[p17]: ./17-interpret-dot-product-as-similarity.md
[p18]: ./18-dot-product-in-a-single-neuron.md
[p19]: ./19-zero-dot-product-orthogonal-inputs.md
[p20]: ./20-maximum-dot-product-parallel-inputs.md
[p21]: ./21-dot-product-with-negative-weights.md
[neuron]: ../ai-primers/neuron-forward-pass.md
