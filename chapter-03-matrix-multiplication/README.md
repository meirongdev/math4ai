# 第 3 章：矩阵乘法 (Chapter 3: Matrix Multiplication)

如果说点积是一个神经元内部的运算，矩阵乘法 (Matrix Multiplication) 就是一整层神经元的运算：把权重矩阵 $\mathbf{W}$ 乘以输入向量 $\mathbf{x}$，就一次算出了这一层每个神经元的点积；再把一批输入并排成矩阵，就算出了这一层对整批输入的全部点积。本章从手算矩阵乘法与形状规则出发，经逐层映射、转置、单位/零/稀疏矩阵、批处理与分块 GEMM，最终抵达多层形状追踪与外积低秩分解，共 15 道 Problem。

**核心规则 (Key Rule)**：

$$(m \times n)\,(n \times p) = (m \times p), \qquad C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$$

结果中的每个元素，都是 $\mathbf{A}$ 的一行与 $\mathbf{B}$ 的一列的一次点积。

本章的术语、符号与易混淆概念见 [第 3 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)，上一章见 [第 2 章：点积](../chapter-02-dot-product/README.md)，下一章见 [第 4 章：线性层](../chapter-04-linear-layers/README.md)。

---

## 与前两章的衔接 (Where Chapters 1–2 Already Used It)

前两章已经在多处用到矩阵乘法，本章在这些基础上系统地展开：

| 前文位置 | 用到了什么 | 本章展开 |
| --- | --- | --- |
| [P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3 | 一层神经元 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$：输出的第 $i$ 个分量是 $\mathbf{W}$ 的第 $i$ 行与 $\mathbf{x}$ 的点积（行视角） | [P34](./34-layer-wise-matrix-transform-of-input.md)、[P39](./39-linear-layer-as-a-matrix-equation.md)、[P40](./40-trace-single-output-neuron-back-to-inputs.md) |
| [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) | 同一个输入送进多个神经元相互比较，$\mathbf{z} = \mathbf{W}\mathbf{x}$ | [P31](./31-multiply-2x2-matrices.md) AI 拓展 §1（一批输入并排成矩阵） |
| [P13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3 | $\mathbf{W}\mathbf{x} = \sum_j x_j\mathbf{W}_{:,j}$：输出是 $\mathbf{W}$ 各列的线性组合（列视角） | [P31](./31-multiply-2x2-matrices.md) 概念入门 §2 |
| [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 | $C_{ij}$ 是行与列的点积；乘加 (MAC) 与 FLOPs | [P31](./31-multiply-2x2-matrices.md)、[P43](./43-block-matrix-multiplication.md) |
| [P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6 | 一批输入经过一层：$\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{b}$（`nn.Linear` 的约定） | [P35](./35-transpose-a-weight-matrix.md)、[P39](./39-linear-layer-as-a-matrix-equation.md) |
| [P22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §1、[P22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §1 | $\mathbf{z} = \mathbf{X}\mathbf{w}$ 的形状与记号；批量为什么在 GPU 上快 | [P32](./32-multiply-3x2-by-2x4-weight-matrix.md)、[P38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)、[P42](./42-compute-output-shape-after-two-layer-multiplications.md) |
| [P23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2 | 内积 $\mathbf{a}^T\mathbf{b}$ 与外积 $\mathbf{a}\mathbf{b}^T$，投影矩阵 $\mathbf{U}_k\mathbf{U}_k^T$ | [P31](./31-multiply-2x2-matrices.md) Step 7、[P45](./45-reconstruct-matrix-from-outer-product.md) |
| [P28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) 概念入门 §2、[P28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §3 | Hadamard 积写成 $\operatorname{diag}(\mathbf{a})\,\mathbf{b}$；`(N, 1) * (1, N)` 广播成外积的陷阱 | [P33](./33-identify-valid-vs-invalid-matrix-shapes.md)、[P36](./36-identity-matrix-no-transformation.md) |
| [P13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) Step 4、[P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1、§3 | 标准正交基的格拉姆矩阵等于 $\mathbf{I}$；残差连接 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 与雅可比 $\mathbf{I} + \mathbf{J}_F$ | [P36](./36-identity-matrix-no-transformation.md) |
| [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)、[P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3、[P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6 | 零向量 $\mathbf{0}$；初始化尺度与对称性破缺；输入为零时由偏置决定输出 | [P37](./37-matrix-times-a-zero-vector.md) |
| [P26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) AI 拓展 §2 | `im2col` 把滑动窗口卷积展开成一次 GEMM | [P38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)（GEMM 的算术强度） |
| [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1、[P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1 | $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ 投影与非对称的 $\mathbf{Q}\mathbf{K}^T$；多头的张量形状与 $\mathbf{W}_O$ | [P32](./32-multiply-3x2-by-2x4-weight-matrix.md)（三维张量的形状）、[P45](./45-reconstruct-matrix-from-outer-product.md)（$\mathbf{P}\mathbf{V}$ 是外积之和） |
| [P8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)、[P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) | 按列 Z-score 标准化；相加与拼接两种特征融合 | [P41](./41-matrix-multiplication-as-feature-mixing.md) |
| [P9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)、[P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) | L1 正则化诱导零权重；$L_0$“范数”数非零元 | [P44](./44-sparse-matrix-zero-weights.md) |

---

## 本章小结 (Chapter Summary)

| # | 要点 | 核心结论（含工程边界） | 对应 Problem |
| --- | --- | --- | --- |
| 1 | **行乘列规则 (Row-Column Rule)** | $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$，同一乘积有行视角、列视角与外积之和三种读法；一般不满足交换律（$\mathbf{A}\mathbf{B}\ne\mathbf{B}\mathbf{A}$），且须防止误把 `@` 写成 `*` 静默广播。 | [P31](./31-multiply-2x2-matrices.md)、[P32](./32-multiply-3x2-by-2x4-weight-matrix.md) |
| 2 | **维度规则 (Dimension Rule)** | $(m\times n)(n\times p)=(m\times p)$：内侧维度 $n$ 必须相等（并限制输出秩 $\le n$），外侧留下结果形状；`(1, 6) @ (6, 1)` 在代码里得到 `(1, 1)` 而非标量 `()`，`batch == dim` 时写反不报错。 | [P32](./32-multiply-3x2-by-2x4-weight-matrix.md)、[P33](./33-identify-valid-vs-invalid-matrix-shapes.md) |
| 3 | **线性层变换 (Layer Transform)** | $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 将 $n$ 输入映射到 $m$ 输出（共 $nm+m$ 参数）；数学上是**仿射变换**，隐藏层须接非线性激活，大模型常设 `bias=False`；`nn.Linear(in, out)` 存 `(out, in)` 而 Keras `Dense(units)` 存 `(in, out)`。 | [P34](./34-layer-wise-matrix-transform-of-input.md)、[P39](./39-linear-layer-as-a-matrix-equation.md)、[P40](./40-trace-single-output-neuron-back-to-inputs.md) |
| 4 | **转置 (Transpose)** | $\mathbf{W}^T$ 互换行列并满足 $(\mathbf{W}^T)^T=\mathbf{W}$、$(\mathbf{A}\mathbf{B})^T=\mathbf{B}^T\mathbf{A}^T$；是输入反传 $\mathbf{W}^T\boldsymbol{\delta}$ 与权重梯度 $\boldsymbol{\delta}\mathbf{x}^T$ 的核心（行样本 `X @ W.T` 时输入反传用回 `W`），高维张量须用 `.transpose(-2, -1)` 勿用 `.T`。 | [P35](./35-transpose-a-weight-matrix.md)、[P38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)、[P40](./40-trace-single-output-neuron-back-to-inputs.md) |
| 5 | **单位矩阵 (Identity)** | $\mathbf{I}_n\mathbf{x}=\mathbf{x}$（非方阵与置换矩阵均不保持原向量）；在残差连接中提供 $\mathbf{I}+\mathbf{J}_F$ 梯度高速路，但代码中写为 $O(d)$ 的 `+ x` 而非矩阵乘，且输入输出异形时须改用投影捷径 $\mathbf{W}_s\mathbf{x}$。 | [P36](./36-identity-matrix-no-transformation.md) |
| 6 | **零矩阵与零输入 (Zero)** | $\mathbf{W}\mathbf{0}=\mathbf{0}$ 抹除线性项，但含偏置或 Sigmoid 等非零激活时输出非零；$\mathbf{x}=\mathbf{0}$ 清零本层权重梯度，但线性/$\tanh$ 层仍可穿透输入梯度；整个网络用同一常数（含全零）初始化时无法打破对称性，而只把偏置或 LoRA 的 $\mathbf{B}$ 置零是安全的。 | [P37](./37-matrix-times-a-zero-vector.md) |
| 7 | **批处理与分块 (Batching & Tiling)** | 样本按行叠成 $\mathbf{X}\mathbf{W}$ 不减少总乘加，提速源自同一份权重被 $N$ 个样本复用（算术强度随 $N$ 上升）；分块 GEMM 在片上实现这种复用，一级 $b\times b$ 分块约把 HBM 流量减少 $b$ 倍；Transformer 注意力还须搭配 Online Softmax（FlashAttention）。 | [P38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)、[P43](./43-block-matrix-multiplication.md) |
| 8 | **特征混合 (Feature Mixing)** | 每行权重将旧特征重组成新表示（如 `BMI-like`），训练由下游损失自动调权；须先按列做 Z-score 标准化才能用 $\lvert W_{ij}\rvert$ 比较贡献，且必须配非线性激活交替才能真正逐层抽象（如 Channel Mixing vs. Token Mixing）。 | [P41](./41-matrix-multiplication-as-feature-mixing.md) |
| 9 | **多层形状追踪 (Shape Tracking)** | 列向量串联写成反序左乘 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$；无非线性激活时多层会线性坍塌成单层；离线合并 $\mathbf{W}_2\mathbf{W}_1$ 只在 $mn < k(m+n)$ 时减少计算，LoRA 合并 $\mathbf{W}+\mathbf{B}\mathbf{A}$ 则是为了不增加推理开销；压缩/扩张并不机械等价于编码器/解码器（SAE、CNN、Transformer 各有不同）。 | [P32](./32-multiply-3x2-by-2x4-weight-matrix.md)、[P42](./42-compute-output-shape-after-two-layer-multiplications.md) |
| 10 | **稀疏性与剪枝 (Sparsity & Pruning)** | 将权重置零可减少理论乘法（$\operatorname{nnz}$）与加法（$\operatorname{nnz}-r_{\text{nz}}$）；但普通稠密存储既不省内存也不提速，低稀疏度 CSR 索引开销反超稠密，且现代 LLM 一次性剪枝约止步于 $50\%$ 非结构化稀疏，同为 $50\%$ 的 2:4 掉点更多。 | [P44](./44-sparse-matrix-zero-weights.md) |
| 11 | **外积与低秩分解 (Outer Product)** | $\mathbf{a}\mathbf{b}^T$（或 $\mathbf{a}\otimes\mathbf{b}$）生成秩 $1$ 矩阵（含零向量为秩 $0$），是 SVD 最佳低秩近似与 LoRA 的基础；整段注意力输出 $\mathbf{P}\mathbf{V}=\sum_j \mathbf{P}_{:,j}\mathbf{v}_j^T$ 是各列权重与 Value 行的外积之和，一维数组勿误写 `a @ b.T`。 | [P31](./31-multiply-2x2-matrices.md)、[P45](./45-reconstruct-matrix-from-outer-product.md) |

---

## 知识图谱与学习路径 (Knowledge Graph & Learning Path)

本章 15 篇文章沿“**乘法规则与形状追踪 → 逐层变换、混合与归因 → 转置、特殊矩阵与剪枝 → 批处理、分块与低秩结构**”四条主线展开：

```mermaid
flowchart LR
    subgraph G1["1. 乘法规则与形状追踪"]
        P31["P31 2x2乘法与四种视角"] --> P32["P32 非方阵行样本与秩瓶颈"]
        P32 --> P33["P33 形状相容与静默Bug"]
        P33 --> P42["P42 两层形状追踪与线性坍塌"]
    end

    subgraph G2["2. 逐层映射、混合与归因"]
        P31 --> P34["P34 逐层变换 Wx 与零空间"]
        P34 --> P39["P39 全连接层矩阵方程与参数量"]
        P39 --> P40["P40 单输出回溯与反向归因"]
        P39 --> P41["P41 特征混合与Channel Mixing"]
    end

    subgraph G3["3. 转置、特殊矩阵与剪枝"]
        P31 --> P35["P35 权重转置与反向传播"]
        P34 --> P36["P36 单位矩阵与残差连接"]
        P34 --> P37["P37 零向量、梯度穿透与对称破缺"]
        P37 --> P44["P44 稀疏矩阵、CSR与2:4剪枝"]
        P40 --> P44
    end

    subgraph G4["4. 批处理、分块与低秩结构"]
        P32 --> P38["P38 批量矩阵乘与GPU算术强度"]
        P35 --> P38
        P38 --> P43["P43 分块乘法、Tiled GEMM与FlashAttention"]
        P31 --> P45["P45 外积构造秩1、SVD/LoRA与注意力PV"]
        P40 --> P45
    end
```

### 建议学习路径 (Learning Path)

1. **筑基规则与形状感（P31–P33、P42）**：先吃透行乘列定义与四种视角（P31），切入框架常用的非方阵行样本约定（P32），扫清广播与静默形状 Bug（P33），再串起多层反序左乘、结合律代价差与推理合并（P42）。
2. **理解神经层的数学与语义（P34、P39–P41）**：从单一 $3\text{D}\to 2\text{D}$ 映射与零空间出发（P34），建立拓扑连线图到 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$ 与参数计数的精确对应（P39），顺着计算图回溯单个输出弄懂外积梯度归因（P40），再从表征视角把握特征混合与通道/位置混合分工（P41）。
3. **转置、特殊矩阵与稀疏部署（P35–P37、P44）**：掌握转置在反向传播与内存步幅中的真实行为（P35），看清单位矩阵如何支撑残差跳连（P36）、零输入/零初始化如何影响梯度（P37），最后把置零操作推进到 CSR 盈亏线、2:4 半结构化稀疏与结构化剪枝（P44）。
4. **冲刺 GPU 系统优化与低秩分解（P38、P43、P45）**：理解批量计算从 GEMV 到 GEMM 的算术强度跃升（P38），用分块矩阵乘法打通片上 SRAM、FlashAttention 与张量并行（P43），最后用外积重构收束全章——串联起秩 $1$ 外积之和、SVD/LoRA 低秩压缩与注意力输出矩阵展开（P45）。

---

## Problem 索引 (Problem Index)

| Problem | 主题 | 难度 |
| --- | --- | --- |
| [31](./31-multiply-2x2-matrices.md) | 2×2 矩阵相乘：行乘列的点积，定义的来历与形状规则，列视角、行视角与外积之和，以及非交换性与层的先后 | Beginner |
| [32](./32-multiply-3x2-by-2x4-weight-matrix.md) | 3×2 矩阵乘以 2×4 权重矩阵：非方阵形状规则、行样本批处理约定、内侧维度的秩瓶颈与多层形状追踪 | Intermediate |
| [33](./33-identify-valid-vs-invalid-matrix-shapes.md) | 判断矩阵形状是否相容并预测输出形状：内侧判合法、外侧定形状，内积/外积与同形陷阱，以及静默算错与预防 | Beginner |
| [34](./34-layer-wise-matrix-transform-of-input.md) | 权重矩阵对输入向量的逐层变换：行/列双重视角、$3\text{D}\to 2\text{D}$ 降维与零空间，以及线性升维为何需配合激活函数 | Intermediate |
| [35](./35-transpose-a-weight-matrix.md) | 权重矩阵的转置：行列互换与对合性 $(\mathbf{W}^T)^T = \mathbf{W}$、反向传播与 `nn.Linear` 对称关系，以及零拷贝步幅与 `.transpose(-2, -1)` | Beginner |
| [36](./36-identity-matrix-no-transformation.md) | 单位矩阵与恒等变换：$\mathbf{I}_3\mathbf{x} = \mathbf{x}$ 的行/列双重视角、置换矩阵对比，以及残差连接与恒等初始化的工程边界 | Beginner |
| [37](./37-matrix-times-a-zero-vector.md) | 矩阵乘以零向量：$\mathbf{W}\mathbf{0} = \mathbf{0}$ 的信息湮灭、偏置/非零激活修正，以及零输入梯度流向与零初始化边界 | Beginner |
| [38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md) | 4 个输入样本批量乘以权重矩阵：行线性组合与列点积双视角、GEMV 到分块 GEMM 的算术强度跃升、批量反向传播与微批次梯度累积 | Intermediate |
| [39](./39-linear-layer-as-a-matrix-equation.md) | 线性层的矩阵方程表示：网络图到 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$ 的下标与形状映射、通用参数计数 $nm+m$、仿射变换本质与 PyTorch/Keras API 对照 | Intermediate |
| [40](./40-trace-single-output-neuron-back-to-inputs.md) | 从单个输出神经元回溯输入：$\mathbf{W}$ 行归属与计算图依赖、外积权重归因 $\boldsymbol{\delta}\mathbf{x}^T$ vs. $\mathbf{W}^T\boldsymbol{\delta}$ 及 Softmax/CNN 边界 | Intermediate |
| [41](./41-matrix-multiplication-as-feature-mixing.md) | 把矩阵乘法理解为特征混合：`[Height, Weight, Age]` 合成 `[BMI-like, Risk]`、Z-score 量纲陷阱、线性坍塌与 Channel/Token Mixing 分工 | Intermediate |
| [42](./42-compute-output-shape-after-two-layer-multiplications.md) | 两层矩阵乘法后的输出形状追踪：$4\text{D}\to 3\text{D}\to 2\text{D}$ 反序左乘、结合律 MACs 差异、线性坍塌融合与编码器/解码器维度边界 | Intermediate |
| [43](./43-block-matrix-multiplication.md) | 分块矩阵乘法：$4\times 4$ 切为 $2\times 2$ 子块相乘、相容分块条件、HBM 流量缩减、FlashAttention 与张量并行 | Expert |
| [44](./44-sparse-matrix-zero-weights.md) | 稀疏矩阵与零权重：$\operatorname{nnz}$ 乘加精确计数、CSR 存储盈亏线、2:4 半结构化稀疏与 CNN/LLM 剪枝边界 | Intermediate |
| [45](./45-reconstruct-matrix-from-outer-product.md) | 从外积重构矩阵：$\mathbf{a}\mathbf{b}^T$ 构造秩 $1$ 矩阵、行列比例与迹恒等式、SVD/LoRA 低秩分解及注意力 $\mathbf{P}\mathbf{V}$ 外积展开 | Expert |
