# 第 4 章术语表 (Chapter 4 Glossary)

收录第 4 章首次系统讲解的术语、符号与易混淆概念。每条只给出一两句定义，推导与例子见“出处”中的文章。全连接层、偏置、仿射变换、线性坍塌、超平面等在第 1 章已经出现的术语，见 [第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md)；GEMV/GEMM、置换等变等在第 2 章已经出现的术语，见 [第 2 章术语表](../chapter-02-dot-product/GLOSSARY.md)；零空间、完全二分图、权重绑定等在第 3 章已经出现的术语，见 [第 3 章术语表](../chapter-03-matrix-multiplication/GLOSSARY.md)；使用说明与翻译约定见 [术语表索引](../GLOSSARY.md)。

* [符号速查 (Notation Quick Reference)](#符号速查-notation-quick-reference)
* [线性层 (Linear Layers)](#线性层-linear-layers)
* [易混淆概念对照 (Commonly Confused Pairs)](#易混淆概念对照-commonly-confused-pairs)
* [保留英文的术语 (Terms Kept in English)](#保留英文的术语-terms-kept-in-english)

---

## 符号速查 (Notation Quick Reference)

| 符号 | 含义 | 出处 |
| --- | --- | --- |
| $n_{\text{in}},\ n_{\text{out}}$ | 线性层的输入维度与输出维度（输出神经元数） | [P46][p46] |
| $P = n_{\text{in}}n_{\text{out}} + n_{\text{out}}$ | 带偏置线性层的参数量，等于 $n_{\text{out}}(n_{\text{in}} + 1)$ | [P46][p46] |
| $C \approx 6PD$ | 训练总计算量（FLOPs）的估算：$P$ 个参数，$D$ 个训练 token | [P46][p46] |
| $\partial\mathbf{z}/\partial\mathbf{x} = \mathbf{W}$ | 线性层输出对输入的雅可比矩阵，对任意改变量 $\Delta\mathbf{x}$ 精确成立 | [P47][p47] |
| $\mathbf{x}_0 = -b\,\mathbf{w}/\lVert\mathbf{w}\rVert^2$ | 决策边界上离原点最近的点，原点到边界的距离为 $\lvert b\rvert/\lVert\mathbf{w}\rVert$ | [P48][p48] |
| $r(m + n - r)$ | 秩不超过 $r$ 的 $m \times n$ 矩阵的自由度；$3 \to 2 \to 3$ 的两层合并后为 $2 \times 4 = 8$ | [P49][p49] |
| $12d^2 + 13d$ | GPT-2 风格 Transformer 块的参数量（$d$ 为隐藏维度），其中 $d^2$ 项全部来自线性层 | [P50][p50] |
| $\mathbf{J} = \operatorname{diag}(\sigma'(\mathbf{z}))\,\mathbf{W}$ | 线性层接逐元素激活对输入的局部雅可比矩阵，只在当前 $\mathbf{x}$ 附近小扰动下近似成立 | [P52][p52] |
| $\mathbf{W}^+ = \mathbf{W}^T(\mathbf{W}\mathbf{W}^T)^{-1}$ | 行满秩宽矩阵的右伪逆，把 $\mathbf{z} - \mathbf{b}$ 映回 $\operatorname{row}(\mathbf{W})$ 中模长最小的原像 | [P53][p53] |
| $\mathbf{R}(\theta)$ | 二维逆时针旋转矩阵 $\begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}$，满足 $\mathbf{R}^T\mathbf{R}=\mathbf{I}$ 且 $\det=+1$ | [P56][p56] |
| $\mathbf{W}^+ = (\mathbf{W}^T\mathbf{W})^{-1}\mathbf{W}^T$ | 列满秩瘦高矩阵的左伪逆，无损还原合法输出对应的输入，并对平面外目标给出最小二乘解 | [P57][p57] |
| $\mathbf{1}_N\mathbf{b}^T$ | 把偏置向量复制 $N$ 行的秩 $1$ 外积矩阵，是代码广播 `X @ W.T + b` 的严格矩阵代数写法 | [P58][p58] |
| $\tilde{\mathbf{L}}_i = \begin{bmatrix} \mathbf{W}_i & \mathbf{b}_i \\ \mathbf{0}^T & 1 \end{bmatrix}$ | 线性层的齐次增广矩阵，使仿射复合 $L_2 \circ L_1$ 化为单次矩阵乘法 $\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1$ | [P59][p59] |

## 线性层 (Linear Layers)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 偏置节点 (Bias Node) | 连线图中恒输出 $1$ 的源节点，它连向 $z_i$ 的边的权重就是偏置 $b_i$。 | [P46][p46] |
| 优化器状态 (Optimizer States) | 优化器为每个参数额外保存的量，如 Adam 的一阶矩 $m$ 与二阶矩 $v$。 | [P46][p46] |
| 混合精度训练 (Mixed-Precision Training) | 前向与反向用 BF16/FP16，参数更新在 FP32 主副本上做；配 Adam 时每个参数约占 $16$ 字节。 | [P46][p46] |
| 有效自由度 (Effective Degrees of Freedom) | 真正能改变模型预测的独立参数个数；二分类的两个 logit 共 $8$ 个参数，只有 $4$ 个有效。 | [P46][p46], [P49][p49], [P59][p59] |
| 分段线性 (Piecewise Linear) | 在若干区域内各自是线性（仿射）的函数。ReLU 层在各 $z_i$ 不变号的区域内线性，跨区域时雅可比改变。 | [P47][p47] |
| 先验偏置初始化 (Prior Bias Initialization) | 把输出层偏置设为 $\ln\big(\pi/(1-\pi)\big)$，使初始预测等于正类比例 $\pi$，初始损失降到先验的熵。 | [P48][p48] |
| 左零向量 (Left Null Vector) | 满足 $\mathbf{u}^T\mathbf{W} = \mathbf{0}^T$ 的非零向量；仿射层的输出总满足 $\mathbf{u}\cdot\mathbf{z} = \mathbf{u}\cdot\mathbf{b}$，落在一个固定平面上。 | [P49][p49] |
| 深度线性网络 (Deep Linear Network) | 层间没有非线性的多层线性网络；表达的函数与单层相同或更受限，训练动力学却不同。 | [P49][p49] |
| 鞍点 (Saddle Point) | 梯度为零、但沿某些方向上升沿另一些方向下降的点（Hessian 特征值有正有负），如 $\tfrac{1}{2}(w_1w_2 - 1)^2$ 的原点。 | [P49][p49] |
| 参数清单 (Parameter Inventory) | 按参数张量逐行列出名字、形状与元素个数，求和得到总参数量；共享的张量只计一次。 | [P50][p50] |
| 热图 (Heatmap) | 用颜色表示矩阵每个元素正负与大小的图；权重热图的行是输出神经元、列是输入特征。 | [P51][p51] |
| 发散色图 (Diverging Colormap) | 中心为白色、两侧分别加深成两种颜色的色图；画权重时上下限须关于 $0$ 对称，白色才代表 $0$。 | [P51][p51] |
| 隐藏单元的置换对称性 (Permutation Symmetry of Hidden Units) | 同时置换第一层权重的行、偏置与下一层权重的列，网络输出不变；$h$ 个隐藏单元有 $h!$ 种等价排列。 | [P51][p51] |
| 融合算子 (Fused Kernel) | 把矩阵乘、加偏置与激活合并在片上缓存完成，减少中间结果读写主显存的带宽开销。 | [P52][p52] |
| 多标签分类 (Multi-label Classification) | 各个类别互不排斥的分类任务，输出层通常用独立的 Sigmoid，各输出之和不必为 $1$。 | [P52][p52] |
| 行空间 (Row Space) | 权重矩阵 $\mathbf{W}$ 各行张成的子空间 $\operatorname{row}(\mathbf{W})$；只有输入在该空间上的分量能影响线性层输出。 | [P53][p53] |
| 右伪逆 (Right Pseudoinverse) | 对行满秩降维矩阵 $\mathbf{W}$，$\mathbf{W}^+ = \mathbf{W}^T(\mathbf{W}\mathbf{W}^T)^{-1}$ 满足 $\mathbf{W}\mathbf{W}^+ = \mathbf{I}$，给出模长最小的原像重构。 | [P53][p53] |
| 凸包 (Convex Hull) | 点集所有凸组合构成的最小凸集合 $\operatorname{conv}(S)$；两类点无偏置可分当且仅当 $\mathbf{0} \notin \operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$。 | [P54][p54] |
| 块对角矩阵 (Block-Diagonal Matrix) | 主对角线上放置若干小矩阵块、其余位置全为 $0$ 的分块矩阵；分组共享权重可写成相同块的块对角形式。 | [P55][p55] |
| 剪切 (Shearing) | 沿某一轴按另一坐标比例错移的线性变换（如 $\begin{bmatrix} 1 & k \\ 0 & 1 \end{bmatrix}$），行列式为 $1$ 保面积但改变长度与夹角。 | [P56][p56] |
| 超定方程组 (Overdetermined System) | 方程个数多于未知数的线性方程组（如升维层 $2 \to 5$ 反解输入）；一般目标无精确解，用左伪逆求最小二乘解。 | [P57][p57] |
| 欠定方程组 (Underdetermined System) | 方程个数少于未知数的线性方程组（如降维层 $5 \to 2$ 反解输入）；行满秩时有无穷多解，用右伪逆选最小范数解。 | [P57][p57] |
| 过完备 / 欠完备表示 (Overcomplete / Undercomplete Representation) | 隐藏表示维度大于输入维度称过完备（如 FFN 升维与 SAE），小于输入维度称欠完备（如自编码器瓶颈）。 | [P57][p57] |
| 仿射组合 (Affine Combination) | 系数之和为 $1$ 的线性组合 $\sum_k \lambda_k\mathbf{x}_k$（系数可正可负）；仿射层 $f(\mathbf{x})=\mathbf{W}\mathbf{x}+\mathbf{b}$ 只与仿射组合直接可交换。 | [P58][p58] |
| 齐次增广矩阵 (Homogeneous Matrix) | 在权重与偏置下方补一行 $[\mathbf{0}^T, 1]$ 的分块矩阵，把仿射映射的复合统一表示为矩阵相乘。 | [P59][p59] |
| 基向量探针 (Basis Probe) | 先喂全零向量读出偏置 $\mathbf{b}$，再喂标准基 $\hat{\mathbf{e}}_j$ 并减去 $\mathbf{b}$ 直接抽出权重矩阵第 $j$ 列，用于零算术排查转置与加载错误。 | [P60][p60] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 线性层 vs. 线性变换 vs. 线性模型 | 线性层是网络中计算 $\mathbf{W}\mathbf{x}+\mathbf{b}$ 的一层，带偏置时是仿射变换；线性变换是 $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$；线性模型是用仿射函数做预测的整个模型。 | [P46][p46] |
| 推理显存 vs. 训练显存 | 推理只存权重（$P \times$ 每个参数的字节数）；训练还要存梯度、优化器状态与激活，混合精度 Adam 不计激活就约 $16$ 字节/参数。 | [P46][p46], [推理][inference] |
| 线性层的雅可比 vs. ReLU 层的雅可比 | 线性层的 $\partial\mathbf{z}/\partial\mathbf{x} = \mathbf{W}$ 处处相同；ReLU 层为 $\operatorname{diag}(\mathbf{1}[\mathbf{z} > 0])\,\mathbf{W}$，只在各 $z_i$ 不变号的区域内成立。 | [P47][p47] |
| `nn.Linear` 的输出 vs. Keras `Dense(activation=...)` 的输出 | 前者总是预激活值 $\mathbf{z}$；后者在 `activation` 不为空时已经过激活函数，输出 $\mathbf{a}$。 | [P47][p47] |
| 沿坐标轴的平移 vs. 沿法向的距离 | 偏置 $b$ 使边界沿第 $j$ 个坐标轴移动 $\lvert b/w_j\rvert$，沿法向只移动 $\lvert b\rvert/\lVert\mathbf{w}\rVert$；本题分别为 $1$ 与 $1/\sqrt{2}$。 | [P48][p48] |
| 函数等价 vs. 训练等价 | 无激活的多层与单层表达同一类函数，但损失在参数空间中非凸、有鞍点，梯度下降的过程不同。 | [P49][p49] |
| Dropout、推理 BatchNorm vs. 激活、归一化、门控 | 前两者对输入是线性（仿射）的，夹在两层之间挡不住线性坍塌；后三者是非线性的，能打断坍塌。 | [P49][p49] |
| 可学习的位置嵌入 vs. 正弦位置编码、RoPE | 前者是 $T \times d$ 的参数矩阵，计入参数量；后两者按公式计算，没有参数。 | [P50][p50] |
| 权重 $W_{ij}$ vs. 贡献 $W_{ij}x_j$ | 前者是灵敏度 $\partial z_i/\partial x_j$，与样本无关；后者是某个样本上的实际贡献，正负还取决于 $x_j$。 | [P51][p51] |
| 发散色图 vs. 顺序色图 | 发散色图以 $0$ 为白色、正负各用一种颜色，适合权重；顺序色图（如 viridis）亮度单调变化，适合非负数据。 | [P51][p51] |
| 初始权重 vs. 学到的权重 | 前者是训练前的随机抽样，热图没有结构；后者是训练更新后的值。画二者之差 $\Delta\mathbf{W}$，只看训练改了什么。 | [P51][p51] |
| 权重热图 vs. 注意力热图 | 前者画训练后固定的参数 $\mathbf{W}$，与输入无关；后者画注意力权重 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})$，是每个输入现算的激活值。 | [P51][p51] |
| 独立 Sigmoid vs. Softmax | 前者逐元素映射到 $(0, 1)$，互不排斥且和不必为 $1$；后者输出概率分布，总和恒为 $1$ 且只看 logit 之差。 | [P52][p52] |
| 前向手算的中间量 vs. 反向须缓存的张量 | 手算常写出 $\mathbf{u}=\mathbf{W}\mathbf{x}$，但反向穿过加偏置时不需要它；训练只须缓存 $\mathbf{x}$ 与 $\mathbf{a}$（或 $\mathbf{z}$）。 | [P52][p52] |
| 用 $\mathbf{W}^T$ 解码 vs. 用右伪逆 $\mathbf{W}^+$ 重构 | 仅当 $\mathbf{W}\mathbf{W}^T = \mathbf{I}$ 时二者相同；对一般行满秩矩阵，直接乘 $\mathbf{W}^T$ 连原输出 $\mathbf{z}$ 都映射不回去。 | [P53][p53] |
| 降维“一定不可恢复” vs. “低维先验下可恢复” | 在全空间 $\mathbb{R}^4$ 中 $4 \to 2$ 有 $2$ 维零空间导致多对一；若真实输入受限于 $\operatorname{row}(\mathbf{W})$ 或稀疏先验，则可能无损恢复。 | [P53][p53] |
| 关于原点不对称 vs. 原点不可分 | 无偏置分界线过原点，只看两类是否能被过原点的直线放进两侧；第一象限内两个非对称扇区无需偏置也能分开。 | [P54][p54] |
| BatchNorm 前的偏置 vs. LayerNorm 前的偏置 | BatchNorm 沿批维度减均值，完全抵消逐通道偏置 $b_c$；LayerNorm 沿特征维度减均值，只抵消均值 $\bar{b}$ 而保留各维之差 $b_i - \bar{b}$。 | [P54][p54] |
| 权重共享 vs. 权重绑定 | 权重共享把同一套 $(\mathbf{W},\mathbf{b})$ 同向复用到多组输入、图块或时间步；权重绑定让方向相反的两层共用同一矩阵及其转置（如嵌入与输出头）。 | [P55][p55] |
| 旋转 ($\det = +1$) vs. 反射 ($\det = -1$) | 二者都是保长保夹角的正交矩阵（$\mathbf{Q}^T\mathbf{Q}=\mathbf{I}$），但旋转保持左右手性，反射翻转手性。 | [P56][p56] |
| 超定 ($m > n$) vs. 欠定 ($m < n$) | 按输出方程数 $m$ 与输入未知数 $n$ 对比：$2 \to 5$ 升维是超定，$5 \to 2$ 降维是欠定，勿按输入少输出多反过来叫。 | [P57][p57] |
| 沙漏瓶颈 ($5 \to 2 \to 5$) vs. 倒置瓶颈 ($2 \to 5 \to 2$) | 前者先压窄以提炼低维编码或低秩增量；后者先升维配合非线性切分、再压回原维度（如 Transformer FFN）。 | [P57][p57] |
| 行偏置 `(m,)` vs. 列偏置 `(m, 1)` | 在 `(N, m)` 批输出上加 `(m,)` 沿样本维正确广播；误加 `(m, 1)` 在 $N=m$ 时不报错却把偏置按列错加到各样本上。 | [P58][p58] |
| 流水线顺序 vs. 复合算子顺序 | 数据流图与行批矩阵从左往右写（`L1` 在前）；函数复合 $L_2 \circ L_1$ 与列向量矩阵按 $\mathbf{W}_2\mathbf{W}_1$ 从右往左相乘。 | [P59][p59] |
| 按行重塑 `buf.reshape(m, n)` vs. 转置重塑 `buf.reshape(n, m).T` | 结果形状同为 `(m, n)`，但前者按行填充、后者按列填充，混用会静默打乱非对称扁平权重的元素位置。 | [P60][p60] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| Adam | 为每个参数维护梯度的滑动平均 $m$ 与梯度平方的滑动平均 $v$，按 $m/\sqrt{v}$ 调整步长的优化器。 | [P46][p46] |
| buffer | PyTorch 中随模型保存、但不由梯度更新的张量，如 BatchNorm 的 `running_mean`；不计入 `parameters()`。 | [P46][p46] |
| BF16 (bfloat16) | 16 位浮点格式：指数位与 FP32 相同，只有 8 位有效二进制位（约 2–3 位十进制有效数字）。 | [P46][p46], [P47][p47] |
| addmm | PyTorch 中计算 $\beta\mathbf{C} + \alpha\mathbf{A}\mathbf{B}$ 的算子；`nn.Linear` 对二维输入用它在同一次 GEMM 中加上偏置。 | [P47][p47] |
| Gradient × Input | 用 $\frac{\partial y}{\partial x_j}\,x_j$ 衡量输入 $j$ 对输出的贡献；线性层中就是 $W_{ij}x_j$，深层网络中随输入变化（显著性图）。 | [P51][p51] |
| TF32 (TensorFloat-32) | NVIDIA Ampere 及更新 GPU 加速 FP32 矩阵乘的内部格式：指数位同 FP32，尾数仅 10 位（相对误差约 $10^{-3}$）。 | [P60][p60] |

[p46]: ./46-design-a-linear-layer-3-inputs-2-outputs.md
[p47]: ./47-compute-pre-activation-output-z-wx-plus-b.md
[p48]: ./48-add-bias-term-to-a-linear-layer.md
[p49]: ./49-stack-two-linear-layers.md
[p50]: ./50-count-total-parameters-in-a-linear-layer.md
[p51]: ./51-visualize-weight-matrix-as-a-heatmap.md
[p52]: ./52-forward-pass-through-a-single-linear-layer.md
[p53]: ./53-transform-4d-input-to-2d-output.md
[p54]: ./54-linear-layer-without-bias-center-constraint.md
[p55]: ./55-shared-weight-layer.md
[p56]: ./56-linear-layer-as-geometric-rotation.md
[p57]: ./57-underdetermined-vs-overdetermined-layers.md
[p58]: ./58-compute-output-for-batch-of-3-inputs.md
[p59]: ./59-layer-composition-l2-after-l1.md
[p60]: ./60-verify-linear-layer-output-by-hand.md
[inference]: ../ai-primers/llm-inference.md
