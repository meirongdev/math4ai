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
| $\ker(\mathbf{W})$ | 矩阵 $\mathbf{W}$ 的零空间，满足 $\mathbf{W}\mathbf{n} = \mathbf{0}$ 的输入集合 | [P34][p34] |
| $\mathbf{I}_n$ | $n \times n$ 单位矩阵，满足 $(\mathbf{I}_n)_{ij} = \delta_{ij}$ 与 $\mathbf{I}_n\mathbf{x} = \mathbf{x}$ | [P36][p36] |
| $\mathbf{0}$ | 零向量（或零矩阵），所有元素均为 $0$；满足 $\mathbf{W}\mathbf{0} = \mathbf{0}$ | [P37][p37] |
| $\operatorname{nnz}(\mathbf{W})$ | 矩阵 $\mathbf{W}$ 中非零元素的个数 | [P44][p44] |

## 矩阵与矩阵乘法 (Matrices & Matrix Multiplication)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 矩阵 (Matrix) | 按 $m$ 行 $n$ 列排列的数表，形状记作 $m \times n$。列向量可看作 $n \times 1$ 的矩阵。 | [P31][p31] |
| 方阵 (Square Matrix) | 行数与列数相等的矩阵；迹、行列式与逆矩阵只对方阵定义。 | [P31][p31] |
| 矩形矩阵 / 非方阵 (Rectangular Matrix) | 行数与列数可以不等的 $m \times n$ 矩阵；非方阵没有迹与行列式，交换顺序时常连形状都不相容。 | [P32][p32] |
| 形状相容 (Shape Compatibility) | $\mathbf{A}$ 的列数等于 $\mathbf{B}$ 的行数时 $\mathbf{A}\mathbf{B}$ 才有定义：$(m \times n)(n \times p)$ 得 $m \times p$，内侧维度在求和中消掉。 | [P31][p31], [P32][p32], [P33][p33] |
| 非交换性 (Non-commutativity) | 一般 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$，交换后形状可能改变，甚至无法相乘。乘法的顺序对应线性变换（层）的先后。 | [P31][p31], [P32][p32] |
| 矩阵乘法结合律 (Associativity of Matrix Multiplication) | $(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，结果相同，但两种计算顺序的代价可能相差很大。 | [P31][p31], [P42][p42] |
| 外积展开 (Outer-Product Expansion) | $\mathbf{A}\mathbf{B} = \sum_k \mathbf{A}_{:,k}\mathbf{B}_{k,:}$，把矩阵乘积写成 $n$ 个秩不超过 $1$ 的外积之和。 | [P31][p31], [P32][p32], [P45][p45] |
| 秩的上界 / 信息瓶颈 (Rank Bottleneck) | $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le \min(m, n, p)$；内侧维度 $n$ 较小会把输出矩阵限制在至多 $n$ 维的子空间内。 | [P32][p32], [P34][p34], [P49][p49] |
| 零空间 (Nullspace / Kernel) | 满足 $\mathbf{W}\mathbf{n} = \mathbf{0}$ 的输入向量集合 $\ker(\mathbf{W})$；$\mathbf{x}$ 沿零空间偏移，输出 $\mathbf{W}\mathbf{x}$ 不变。 | [P34][p34], [P49][p49], [P53][p53] |
| 秩-零度定理 (Rank-Nullity Theorem) | $\operatorname{rank}(\mathbf{W}) + \dim\ker(\mathbf{W}) = n_{\text{in}}$；输入维度等于有效输出维数加上被压缩丢失的维数。 | [P34][p34], [P53][p53] |
| 有损压缩 / 多对一 (Lossy Compression / Many-to-One) | $\dim\ker(\mathbf{W}) > 0$ 时不同输入映射到同一输出，无法由输出唯一还原输入。 | [P34][p34], [P53][p53] |
| 乘积的转置 (Transpose of a Product) | $(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$，顺序必须反过来。`nn.Linear` 的 $\mathbf{X}\mathbf{W}^T$ 就是 $(\mathbf{W}\mathbf{X}^T)^T$。 | [P31][p31], [P32][p32], [P35][p35] |
| 转置的对合性 (Involution of Transpose) | $(\mathbf{W}^T)^T = \mathbf{W}$：连续转置两次还原成原矩阵。 | [P35][p35] |
| 对称矩阵 (Symmetric Matrix) | 满足 $\mathbf{A}^T = \mathbf{A}$ 的方阵，如格拉姆矩阵 $\mathbf{X}^T\mathbf{X}$ 或 $\mathbf{W}\mathbf{W}^T$。 | [P35][p35] |
| 迹 (Trace) | 方阵主对角线元素之和。即使 $\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$，也有 $\operatorname{tr}(\mathbf{A}\mathbf{B}) = \operatorname{tr}(\mathbf{B}\mathbf{A})$。 | [P31][p31] |
| 行列式的乘法性 (Multiplicativity of the Determinant) | $\det(\mathbf{A}\mathbf{B}) = \det(\mathbf{A})\det(\mathbf{B})$：先后两次变换，面积的放大倍数相乘。 | [P31][p31] |
| 单位矩阵 (Identity Matrix) | 主对角线为 $1$、其余为 $0$ 的 $n \times n$ 方阵 $\mathbf{I}_n$，保持任何相容向量或矩阵不变。 | [P36][p36] |
| 单位元 (Identity Element) | 与任何元素运算都不改变它的元素：加法的 $0$、乘法的 $1$、矩阵乘法的 $\mathbf{I}_n$。 | [P36][p36] |
| 主对角线 (Main Diagonal) | 矩阵中行号等于列号（$i = j$）的元素位置，如 $A_{11}, A_{22}, \dots, A_{nn}$。 | [P36][p36] |
| 置换矩阵 (Permutation Matrix) | 每行每列恰有一个 $1$、其余为 $0$ 的方阵，只重排分量顺序；单位矩阵是不移动任何位置的特例。 | [P36][p36] |
| 零矩阵 (Zero Matrix) | 所有元素都为 $0$ 的矩阵；任何矩阵左乘或右乘零矩阵都只得到零矩阵，且无法还原原矩阵。 | [P37][p37] |
| 信息湮灭 (Information Collapse) | 如 $\mathbf{W}\mathbf{0} = \mathbf{0}$ 将不同权重矩阵一律压成同一个零向量，使输出彻底丢失权重信息。 | [P37][p37] |
| 完全二分图 (Complete Bipartite Graph) | 两节点集之间每对节点皆有边相连的图；$n$ 输入、$m$ 输出的全连接层含 $nm$ 条权重边。 | [P39][p39] |
| 参数量 (Parameter Count) | 模型中可学习标量的总数；$n$ 输入、$m$ 输出的线性层为 $nm + m$，`bias=False` 时为 $nm$。 | [P39][p39], [P46][p46], [P50][p50] |
| 特征混合 / 通道混合 (Feature Mixing / Channel Mixing) | 通过矩阵乘法把同一位置内部的多个特征分量线性加权重组，生成新特征表示的操作。 | [P41][p41] |
| 一阶泰勒近似 (First-Order Taylor Approximation) | 在基准点附近用切平面 $f(\mathbf{x}_0) + \nabla f \cdot \Delta\mathbf{x}$ 局部近似非线性函数；离基准点越远误差越大。 | [P41][p41] |
| 分块矩阵乘法 (Block Matrix Multiplication) | 把矩阵切成子块，把子块当作元素做行乘列：$\mathbf{C}_{IJ} = \sum_K \mathbf{A}_{IK}\mathbf{B}_{KJ}$；要求相容分块。 | [P43][p43] |
| 相容分块 (Compatible Partitioning) | 对 $\mathbf{A}\mathbf{B}$ 分块时要求 $\mathbf{A}$ 的列划分宽度与 $\mathbf{B}$ 的行划分高度一一相等，才能按子矩阵行乘列相乘。 | [P43][p43] |
| 秩 1 矩阵 (Rank-1 Matrix) | 所有非零行（或非零列）彼此成比例的矩阵，总可写成单个外积 $\mathbf{a}\mathbf{b}^T$；存 $m\times n$ 矩阵仅需 $m+n$ 个数。 | [P45][p45] |
| 奇异值分解 (Singular Value Decomposition, SVD) | 把矩阵分解为按奇异值 $\sigma_k$ 加权的正交外积之和 $\sum_k \sigma_k \mathbf{u}_k \mathbf{v}_k^T$，截断保留前 $r$ 项即最佳低秩近似。 | [P45][p45] |

## 计算与实现 (Computation & Implementation)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 行优先 (Row-Major) | 按行把矩阵元素连续存入内存，是 NumPy 与 PyTorch 的默认方式；同一列的相邻元素相隔一整行。 | [P31][p31] |
| 批维度 (Batch Dimension) | 高维张量前几维（如 `(B, T)`）在 `matmul` 中按批并行保留，仅最后两维参与 $(m \times n)(n \times p)$ 相乘。 | [P32][p32] |
| 内存步幅 (Stride) | 多维数组沿各维度跳一格需跨过的字节数；`.T` 只交换步幅、不复制数据，常得到非连续视图。 | [P35][p35] |
| 分块转置 (Tiled Transpose) | 把大矩阵切进 L1 Cache 或共享内存小块连续读写、片上换位再写回的物理转置算法。 | [P35][p35] |
| 权重绑定 (Weight Tying) | 语言模型把输入词嵌入矩阵 $\mathbf{E}$ 转置为 $\mathbf{E}^T$ 直接用作输出层权重以大幅省参的架构技巧。 | [P35][p35], [P50][p50] |
| 分块 GEMM (Tiled GEMM) | GPU 上的分块矩阵乘法实现：把子块装入共享内存与寄存器反复复用，减少 HBM 访问、提高算术强度。 | [P38][p38], [P43][p43] |
| 拐点 (Ridge Point) | 峰值算力除以显存带宽；算术强度低于它为内存受限、高于它为计算受限（A100 FP16 约 $156$ FLOP/byte）。 | [P38][p38], [推理][inference] |
| 量化 (Quantization) | 用低位整数或浮点数加缩放系数近似存储权重或激活，减少显存与读取量；每组数各用一个缩放系数，离群值只影响所在的组。 | [P43][p43], [推理][inference] |
| 梯度累积 (Gradient Accumulation) | 显存受限时把大批量拆成微批次依次反传并累加梯度后再更新；损失按样本求和或按微批次数缩放时才等于整批梯度。 | [P38][p38] |
| 临界批大小 (Critical Batch Size) | 超过它后再加大批大小，收敛所需步数几乎不再减少，只带来边际收益。 | [P38][p38] |
| 填充浪费 (Padding Waste) | 同批变长序列补齐到最长长度后，填充位置不进损失，却照样参与矩阵乘法并占用显存。 | [P38][p38] |
| Kernel 启动开销 (Kernel Launch Overhead) | 每在 GPU 上发起一次算子的固定耗时（约数微秒），小矩阵时可能超过计算本身。 | [P38][p38] |
| 计算图 (Computational Graph) | 将计算拆解为变量节点与数据依赖有向边的有向无环图，反向传播沿图逆序自动求导。 | [P40][p40], [P52][p52] |
| 信用分配 (Credit Assignment) | 确定每个参数对损失应负多大责任；线性层中 $\partial L/\partial W_{ij} = \delta_i x_j$ 把误差分给对应的连接边。 | [P40][p40] |
| 结构化剪枝 (Structured Pruning) | 直接移除权重矩阵整行（神经元）或整列（输入通道）以缩减维度、真实加速推理的压缩方法。 | [P40][p40], [P44][p44] |
| 张量并行 (Tensor Parallelism) | 把一层权重按列或按行切到多张 GPU 上分别相乘；按行切时各卡的部分积须再用 all-reduce 求和。 | [P43][p43] |
| 权重合并 / 结构重参数化 (Weight Merging / Reparameterization) | 部署前把相邻、中间没有非线性的矩阵运算（如 LoRA 的 $\mathbf{W}_0 + \mathbf{B}\mathbf{A}$）离线合成一个矩阵；两层 $\mathbf{W}_2\mathbf{W}_1$ 只在 $mn < k(n+m)$ 时更省。 | [P42][p42], [P59][p59] |
| CSR 格式 (Compressed Sparse Row) | 用 `values`、`col_indices` 与 `row_ptr` 仅存非零元素的稀疏格式，稀疏度不够高时反而比稠密更占空间。 | [P44][p44] |
| 2:4 半结构化稀疏 (2:4 Semi-Structured Sparsity) | 每连续 $4$ 个权重恰好保留 $2$ 个（固定 $50\%$ 稀疏），每个保留值配 $2$ bit 位置索引，可被稀疏 Tensor Core 加速。 | [P44][p44] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| $\mathbf{A}\mathbf{B}$ vs. $\mathbf{B}\mathbf{A}$ | 一般不相等，P31 中两者的四个元素各不相同；但两者的迹与行列式总是相同。 | [P31][p31] |
| 行乘列 $\mathbf{A}\mathbf{B}$ vs. 行乘行 $\mathbf{A}\mathbf{B}^T$ | 矩阵乘法用 $\mathbf{A}$ 的行配 $\mathbf{B}$ 的列。误用 $\mathbf{B}$ 的行算出的是 $\mathbf{A}\mathbf{B}^T$，$\mathbf{Q}\mathbf{K}^T$ 中的转置是显式写出的。 | [P31][p31] |
| $(\mathbf{A}\mathbf{B})^T$ vs. $\mathbf{A}^T\mathbf{B}^T$ | 前者等于 $\mathbf{B}^T\mathbf{A}^T$；后者等于 $(\mathbf{B}\mathbf{A})^T$，一般是另一个矩阵。 | [P31][p31] |
| 矩阵乘法 `@` vs. 逐元素乘法 `*` vs. 点积 | `@` 是矩阵乘法（1D 时退化为点积），要求内侧相等；`*` 是逐元素乘法（Hadamard 积），切勿因口语把 `*` 叫“点乘”而与点积混淆。 | [P31][p31], [P33][p33] |
| 矩阵乘向量 $\mathbf{W}\mathbf{x}$ vs. 矩阵乘矩阵 $\mathbf{W}\mathbf{X}$ | 前者是一层神经元处理一个输入（GEMV）；后者把一批输入并排成列，一次算出整批输出（GEMM）。 | [P31][p31] |
| 行样本约定 $\mathbf{X}\mathbf{W}_{\text{row}}$ vs. 列样本约定 $\mathbf{W}\mathbf{X}_{\text{col}}$ | 前者每行是一个样本（$N \times d_{\text{in}}$ 乘 $d_{\text{in}} \times d_{\text{out}}$），后者每列是一个样本；两者互为转置。 | [P32][p32], [P38][p38] |
| `nn.Linear(in, out)` vs. `X @ W` | PyTorch 把权重存成 `(out, in)` 并在前向时算 `X @ W.T`，而 Keras `Dense` 直接存成 `(in, out)`。 | [P32][p32], [P39][p39] |
| PyTorch `nn.Linear(512, 256)` vs. Keras `Dense(256)` | `nn.Linear` 传 `(in, out)` 并存 `(256, 512)`；Keras `Dense` 首参即 `units=256`（次参为激活函数）并存 `(512, 256)`。 | [P39][p39] |
| 输出回溯 $\mathbf{W}_{i,:}$ vs. 输入前推 $\mathbf{W}_{:,j}$ | 输出 $z_i$ 只用第 $i$ 行（权重梯度 $\delta_i \mathbf{x}^T$）；输入 $x_j$ 喂给所有输出，梯度须沿第 $j$ 列求和（$\mathbf{W}^T\boldsymbol{\delta}$）。 | [P40][p40] |
| Token 混合 vs. 通道混合 (Token Mixing vs. Channel Mixing) | 前者沿序列或空间轴跨位置汇集信息（自注意力、空间卷积）；后者沿特征轴在单位置内重组维度（FFN、$1\times 1$ 卷积）。 | [P41][p41] |
| 原始权重大小 vs. 标准化特征贡献 | 未做按列标准化时 $\lvert W_{ij}\rvert$ 受量纲支配（如米换厘米差 $100$ 倍）；标准化后才大致反映每标准差的贡献。 | [P41][p41] |
| 编码器 / 解码器 vs. 维度压缩 / 扩张 | 仅瓶颈自编码器符合“编码压缩、解码扩张”；SAE 编码反而大幅扩维，CNN 编码则空间压缩而通道扩张。 | [P42][p42] |
| 输出分块独立 vs. 块内 $K$ 维累加 | 不同输出块 $\mathbf{C}_{IJ}$ 互不干扰可并行；但同一 $\mathbf{C}_{IJ}$ 内沿 $K$ 切出的各块乘积必须相加合并。 | [P43][p43] |
| 理论乘法减少 vs. 实际推理加速 | 把矩阵元素置零只减少理论乘加数；不改用稀疏存储/内核或结构化剪枝时，稠密矩阵依然全量存储和计算。 | [P44][p44] |
| 一维 `a @ b.T` vs. `np.outer` / `torch.outer` | 一维数组 `.T` 仍是一维，`a @ b.T` 会算出标量内积；外积须调用 `outer` 或扩维成 `(m, 1) @ (1, p)`。 | [P45][p45] |
| 批大小 $m$ vs. 神经元数 $p$ | 在 $\mathbf{X}\mathbf{W}$ 中，$m$ 是样本数、$p$ 才是神经元数；维度规则约束层间接口对齐，不限制单层神经元数。 | [P32][p32] |
| `(1, 1)` 矩阵 vs. `()` 标量 vs. `(1,)` 向量 | `(1, 6) @ (6, 1)` 在代码里得到二维 `(1, 1)` 数组而非零维标量 `()`；与 `(6,)` 相加会广播成 `(1, 6)`。 | [P33][p33] |
| 形状报错 vs. 静默算错 | 维度不等会触发运行期报错；当批大小等于特征维、方阵忘写转置或误用 `*` 广播时，程序不报错却算出错误数值。 | [P33][p33], [P60][p60] |
| 线性升维 vs. 非线性升维 | 纯线性升维把输入困在原维度平面里，秩不增加；配合 ReLU 等非线性激活函数才能弯曲空间提升表达力。 | [P34][p34] |
| $\mathbf{W}\mathbf{x}$ 直接换位 vs. 同时转置 $\mathbf{x}^T\mathbf{W}^T$ | 直接把 $\mathbf{W}\mathbf{x}$ 换成 $\mathbf{x}\mathbf{W}$ 会形状报错或违背非交换律；只有双方同时转置（即 `X @ W.T`）才等价。 | [P34][p34] |
| 二维 `.T` vs. 高维 `.transpose(-2, -1)` | `.T` 会把三维以上张量的全部维度倒序；高维张量只转置最后两维须用 `.transpose(-2, -1)` 或 `.mT`。 | [P35][p35] |
| 转置 `.T` vs. 重排 `reshape` | `.T` 互换行列索引（得 `[[1,4],[2,5],[3,6]]`）；`reshape(3,2)` 按内存顺序硬切（得 `[[1,2],[3,4],[5,6]]`）。 | [P35][p35] |
| 单位矩阵 $\mathbf{I}_n$ vs. 置换矩阵 $\mathbf{P}$ | 两者每行每列都只有一个 $1$；但 $\mathbf{I}_n$ 的 $1$ 严格在主对角线上，$\mathbf{P}$ 会打乱分量位置。 | [P36][p36] |
| `np.eye(n)` vs. `np.ones((n, n))` vs. `np.eye(m, n)` | `eye(n)` 是单位矩阵；`ones` 全为 $1$（算总和）；非方阵 `eye(m, n)` 会截断或补零，不是恒等变换。 | [P36][p36] |
| 概念上的 $\mathbf{I}\mathbf{x}$ vs. 残差实现 `+ x` | 数学把跳连写成 $\mathbf{I}\mathbf{x}$ 以得到雅可比 $\mathbf{I} + \mathbf{J}_F$；代码只做 $O(d)$ 加法，不存也不乘 $\mathbf{I}$。 | [P36][p36] |
| 隐藏层权重 $\mathbf{W}=0$ vs. 偏置 $\mathbf{b}=0$ / LoRA $\mathbf{B}=0$ | 全网用同一常数（含 $0$）初始化时无法打破对称性，$\mathbf{W}=0$ 还会截断上游梯度；只把 $\mathbf{b}$ 或 LoRA 的 $\mathbf{B}$ 置零可正常学习。 | [P37][p37] |
| 零输入卡住权重梯度 vs. 穿透梯度 | $\mathbf{x}=\mathbf{0}$ 使本层权重梯度 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T=\mathbf{0}$；但若 $\mathbf{W}\ne\mathbf{0}$ 且 $\sigma'(0)\ne 0$，梯度仍可穿回 $\mathbf{x}$。 | [P37][p37] |
| Prefill vs. Decode | Prefill 一次处理整段提示词形成长矩阵 GEMM（计算受限）；Decode 逐词生成每次每请求只算 1 个 token，需凑批提速。 | [P38][p38], [推理][inference] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| `@` / matmul | Python 的矩阵乘法运算符；`1D @ 1D` 为点积，`2D` 为矩阵乘法，`3D+` 为批量矩阵乘法，勿与逐元素 `*` 混淆。 | [P31][p31], [P33][p33] |
| einops / jaxtyping | 显式声明和变换具名张量维度（如 `rearrange`、`Float[Tensor, "B T D"]`）的工程工具，帮助尽早捕获轴错位。 | [P33][p33] |
| Tensor Core | GPU 上专为小矩阵块乘加设计的硬件单元，需足够大的批维度与矩阵尺寸才能发挥峰值算力。 | [P38][p38] |
| Continuous Batching | 按生成步调度请求：完成的请求随时退出、新请求随时加入，让 Decode 阶段的批次保持满载。 | [P38][p38], [推理][inference] |
| Online Softmax | 沿 Key 分块逐块维护局部最大值与指数和缩放因子，一次遍历即可精确算出 Softmax 的分块归约算法。 | [P43][p43] |
| FlashAttention | 将分块矩阵乘法与 Online Softmax 融合在 GPU SRAM 中的注意力算法，避免在显存中物化 $O(T^2)$ 注意力矩阵；省的是 HBM 读写而非 FLOPs。 | [P43][p43] |

[p31]: ./31-multiply-2x2-matrices.md
[p32]: ./32-multiply-3x2-by-2x4-weight-matrix.md
[p33]: ./33-identify-valid-vs-invalid-matrix-shapes.md
[p34]: ./34-layer-wise-matrix-transform-of-input.md
[p35]: ./35-transpose-a-weight-matrix.md
[p36]: ./36-identity-matrix-no-transformation.md
[p37]: ./37-matrix-times-a-zero-vector.md
[p38]: ./38-multiply-batch-of-4-inputs-by-weight-matrix.md
[p39]: ./39-linear-layer-as-a-matrix-equation.md
[p40]: ./40-trace-single-output-neuron-back-to-inputs.md
[p41]: ./41-matrix-multiplication-as-feature-mixing.md
[p42]: ./42-compute-output-shape-after-two-layer-multiplications.md
[p43]: ./43-block-matrix-multiplication.md
[p44]: ./44-sparse-matrix-zero-weights.md
[p45]: ./45-reconstruct-matrix-from-outer-product.md
[p46]: ../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md
[p49]: ../chapter-04-linear-layers/49-stack-two-linear-layers.md
[p50]: ../chapter-04-linear-layers/50-count-total-parameters-in-a-linear-layer.md
[p52]: ../chapter-04-linear-layers/52-forward-pass-through-a-single-linear-layer.md
[p53]: ../chapter-04-linear-layers/53-transform-4d-input-to-2d-output.md
[p59]: ../chapter-04-linear-layers/59-layer-composition-l2-after-l1.md
[p60]: ../chapter-04-linear-layers/60-verify-linear-layer-output-by-hand.md
[inference]: ../ai-primers/llm-inference.md
