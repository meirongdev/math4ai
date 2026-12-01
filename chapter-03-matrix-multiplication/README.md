# 第 3 章：矩阵乘法 (Chapter 3: Matrix Multiplication)

如果说点积是一个神经元内部的运算，矩阵乘法 (Matrix Multiplication) 就是一整层神经元的运算：把权重矩阵 $\mathbf{W}$ 乘以输入向量 $\mathbf{x}$，就一次算出了这一层每个神经元的点积；再把一批输入并排成矩阵，就算出了这一层对整批输入的全部点积。本章从手算矩阵乘法与形状规则出发，经逐层映射、转置、单位/零/稀疏矩阵、批处理与分块 GEMM，最终抵达多层形状追踪与外积低秩分解，共 15 道 Problem。

**核心规则 (Key Rule)**：

$$(m \times n)\,(n \times p) = (m \times p), \qquad C_{ij} = \sum_{k=1}^{n} A_{ik}B_{kj} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$$

结果中的每个元素，都是 $\mathbf{A}$ 的一行与 $\mathbf{B}$ 的一列的一次点积。

本章的术语、符号与易混淆概念见 [第 3 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)，上一章见 [第 2 章：点积](../chapter-02-dot-product/README.md)。

---

## 与前两章的衔接 (Where Chapters 1–2 Already Used It)

前两章已经在多处用到矩阵乘法，本章会在这些基础上系统地展开：

* **矩阵乘向量的行视角**：[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3 把一层神经元写成 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，输出的第 $i$ 个分量是 $\mathbf{W}$ 的第 $i$ 行与 $\mathbf{x}$ 的点积；[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) 用 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 让同一个输入送进多个神经元相互比较（把一批输入并排成矩阵、得到矩阵乘矩阵，见 [Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1；用 $2 \times 3$ 矩阵把 $3$ 维输入逐层压缩成 $2$ 维向量并分析零空间，见 [Problem 34](./34-layer-wise-matrix-transform-of-input.md)；把 $3\to 2$ 全连接层连线图精确映射为 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$、推导通用参数公式 $nm+m$ 并对照 `nn.Linear` 与 Keras `Dense`，见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md)；沿计算图回溯单个输出 $z_1$ 对应的权重行与反向传播外积归因边界，见 [Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)）；
* **矩阵乘向量的列视角**：[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3 由 $\mathbf{W}\hat{\mathbf{e}}_j = \mathbf{W}_{:,j}$ 得到 $\mathbf{W}\mathbf{x} = \sum_j x_j\mathbf{W}_{:,j}$，即输出是 $\mathbf{W}$ 各列的线性组合（用它推出矩阵乘矩阵的定义，见 [Problem 31](./31-multiply-2x2-matrices.md) 概念入门 §2）；
* **从点积到矩阵乘矩阵**：[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 指出 $C_{ij}$ 是行与列的点积、$(m \times n)$ 乘 $(n \times p)$ 要做 $m \cdot p$ 次 $n$ 维点积，并介绍乘加 (MAC) 与 FLOPs（手算 $2 \times 2$ 的完整例子、四种计算视角与非交换性见 [Problem 31](./31-multiply-2x2-matrices.md)；$4\times 4$ 相容分块乘法、SRAM/HBM 带宽缩减、FlashAttention 与分布式张量并行见 [Problem 43](./43-block-matrix-multiplication.md)）；
* **批量与整层**：[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6 把一批输入经过一层神经元写成 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{b}$（PyTorch `nn.Linear` 的约定，转置本身的性质、步幅实现与反向传播中的 $\mathbf{W}^T$ 见 [Problem 35](./35-transpose-a-weight-matrix.md)）；[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) 概念入门 §1 讲 $\mathbf{z} = \mathbf{X}\mathbf{w}$ 的形状与记号，Problem 22 AI 拓展 §1 解释批量为什么在 GPU 上快（权重复用与算术强度，非方阵行样本批输入乘以权重矩阵与多层形状追踪见 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md)；列向量两层串联的反序追踪、结合律计算量差与编码器/解码器维度模式见 [Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md)；把 $4$ 个 $3$ 维输入叠成矩阵一次性乘以 $3\times 2$ 权重矩阵、从 GEMV 到分块 GEMM 与 Tensor Core 的算术强度分析以及批内反向梯度聚合见 [Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)）；
* **外积与投影矩阵**：[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) 概念入门 §2 对比内积 $\mathbf{a}^T\mathbf{b}$ 与外积 $\mathbf{a}\mathbf{b}^T$，得到投影矩阵 $\mathbf{U}_k\mathbf{U}_k^T$（把矩阵乘积拆成外积之和，见 [Problem 31](./31-multiply-2x2-matrices.md) Step 7；从两个向量构造秩 $1$ 外积矩阵、SVD/LoRA 低秩压缩与注意力 $\mathbf{P}\mathbf{V}$ 外积之和，见 [Problem 45](./45-reconstruct-matrix-from-outer-product.md)）；[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §3 讲 `(N, 1) * (1, N)` 广播悄悄变成外积的陷阱（形状 `(1×n)(n×1)` 与 `(m×1)(1×p)` 的对照以及广播静默算错，见 [Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）；
* **对角矩阵**：[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) 概念入门 §2 把 Hadamard 积写成对角矩阵乘法 $\operatorname{diag}(\mathbf{a})\,\mathbf{b}$，并与“行乘列”对比；
* **标准基矩阵、单位矩阵与残差连接**：[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) Step 4 得到标准正交基的格拉姆矩阵等于 $\mathbf{I}$，[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1、§3 把残差连接写成 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$（雅可比 $\mathbf{I} + \mathbf{J}_F$）并把相加写成权重取 $\mathbf{I}$ 的融合特例（系统剖析单位矩阵的乘向量性质、置换矩阵对比与工程中的跳连/初始化应用，见 [Problem 36](./36-identity-matrix-no-transformation.md)）；
* **零向量、偏置默认输出与对称性破缺**：[Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) 介绍了缩放为 $0$ 得到的零向量 $\mathbf{0}$，[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3 讲解初始化尺度与对称性破缺，[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6 说明输入为零向量时由偏置决定默认输出（推广到矩阵乘零向量的信息湮灭、全零输入的梯度流向与 LoRA/偏置零初始化边界，见 [Problem 37](./37-matrix-times-a-zero-vector.md)）；
* **卷积即矩阵乘法**：[Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) AI 拓展 §2 用 `im2col` 把滑动窗口卷积展开成一次 GEMM；
* **注意力中的矩阵乘法**：[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1 用 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ 投影出 Query、Key、Value，并说明分数矩阵 $\mathbf{Q}\mathbf{K}^T$ 为什么是非对称的；[Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1 追踪多头注意力的张量形状与 $\mathbf{W}_O$ 输出投影。
* **特征空间缩放、融合与通道混合**：[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md) 用按列 Z-score 标准化消除异质特征量纲差异，[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) 比较相加与拼接两种特征融合（把原始指标 `[Height, Weight, Age]` 线性混合成 `[BMI-like, Risk]`、揭示量纲陷阱、一阶泰勒线性边界与非线性交替抽象，以及架构中的 Channel Mixing vs. Token Mixing，见 [Problem 41](./41-matrix-multiplication-as-feature-mixing.md)）。
* **稀疏权重、L1 与模型剪枝**：[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md) 阐述 L1 正则化如何诱导出零权重，[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) 介绍度量非零元个数的 $L_0$“范数”（定量对比 $3\times 3$ 稠密与稀疏矩阵的乘加次数、CSR 索引盈亏线、2:4 半结构化稀疏与 CNN/LLM 剪枝边界，见 [Problem 44](./44-sparse-matrix-zero-weights.md)）。

---

## 本章小结 (Chapter Summary)

| # | 要点 | 核心结论（含工程边界） | 对应 Problem |
| --- | --- | --- | --- |
| 1 | **行乘列规则 (Row-Column Rule)** | $C_{ij} = \mathbf{A}_{i,:}\cdot\mathbf{B}_{:,j}$，同一乘积有行视角、列视角与外积之和三种读法；一般不满足交换律（$\mathbf{A}\mathbf{B}\ne\mathbf{B}\mathbf{A}$），且须防止误把 `@` 写成 `*` 静默广播。 | [P31](./31-multiply-2x2-matrices.md)、[P32](./32-multiply-3x2-by-2x4-weight-matrix.md) |
| 2 | **维度规则 (Dimension Rule)** | $(m\times n)(n\times p)=(m\times p)$：内侧维度 $n$ 必须相等（并限制输出秩 $\le n$），外侧留下结果形状；`(1, 6) @ (6, 1)` 在代码里得到 `(1, 1)` 而非标量 `()`，`batch == dim` 时写反不报错。 | [P32](./32-multiply-3x2-by-2x4-weight-matrix.md)、[P33](./33-identify-valid-vs-invalid-matrix-shapes.md) |
| 3 | **线性层变换 (Layer Transform)** | $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 将 $n$ 输入映射到 $m$ 输出（共 $nm+m$ 参数）；数学上是**仿射变换**，隐藏层须接非线性激活，大模型常设 `bias=False`；`nn.Linear(in, out)` 存 `(out, in)` 而 Keras `Dense(units)` 存 `(in, out)`。 | [P34](./34-layer-wise-matrix-transform-of-input.md)、[P39](./39-linear-layer-as-a-matrix-equation.md)、[P40](./40-trace-single-output-neuron-back-to-inputs.md) |
| 4 | **转置 (Transpose)** | $\mathbf{W}^T$ 互换行列并满足 $(\mathbf{W}^T)^T=\mathbf{W}$、$(\mathbf{A}\mathbf{B})^T=\mathbf{B}^T\mathbf{A}^T$；是输入反传 $\mathbf{W}^T\boldsymbol{\delta}$ 与权重梯度 $\boldsymbol{\delta}\mathbf{x}^T$ 的核心（行样本 `X @ W.T` 时输入反传用回 `W`），高维张量须用 `.transpose(-2, -1)` 勿用 `.T`。 | [P35](./35-transpose-a-weight-matrix.md)、[P38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)、[P40](./40-trace-single-output-neuron-back-to-inputs.md) |
| 5 | **单位矩阵 (Identity)** | $\mathbf{I}_n\mathbf{x}=\mathbf{x}$（非方阵与置换矩阵均不保持原向量）；在残差连接中提供 $\mathbf{I}+\mathbf{J}_F$ 梯度高速路，但代码中写为 $O(d)$ 的 `+ x` 而非矩阵乘，且输入输出异形时须改用投影捷径 $\mathbf{W}_s\mathbf{x}$。 | [P36](./36-identity-matrix-no-transformation.md) |
| 6 | **零矩阵与零输入 (Zero)** | $\mathbf{W}\mathbf{0}=\mathbf{0}$ 抹除线性项，但含偏置或 Sigmoid 等非零激活时输出非零；$\mathbf{x}=\mathbf{0}$ 清零本层权重梯度，但线性/$\tanh$ 层仍可穿透输入梯度；隐藏层全零初始化会破坏对称性，而偏置与 LoRA $\mathbf{B}=0$ 安全。 | [P37](./37-matrix-times-a-zero-vector.md) |
| 7 | **批处理与分块 (Batching & Tiling)** | 样本按行叠成 $\mathbf{X}\mathbf{W}$ 不减少总乘加，提速源自片上 SRAM 分块矩阵乘法（Tiled GEMM）复用权重、把 HBM 访存砍掉约 $b$ 倍并喂饱 Tensor Core；Transformer 注意力还须搭配 Online Softmax（FlashAttention）。 | [P38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)、[P43](./43-block-matrix-multiplication.md) |
| 8 | **特征混合 (Feature Mixing)** | 每行权重将旧特征重组成新表示（如 `BMI-like`），训练由下游损失自动调权；须先按列做 Z-score 标准化才能用 $\lvert W_{ij}\rvert$ 比较贡献，且必须配非线性激活交替才能真正逐层抽象（如 Channel Mixing vs. Token Mixing）。 | [P41](./41-matrix-multiplication-as-feature-mixing.md) |
| 9 | **多层形状追踪 (Shape Tracking)** | 列向量串联写成反序左乘 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$；无非线性激活时多层会线性坍塌成单层（训练要避免，但推理与 LoRA 可离线合并加速）；压缩/扩张并不机械等价于编码器/解码器（SAE、CNN、Transformer 各有不同）。 | [P32](./32-multiply-3x2-by-2x4-weight-matrix.md)、[P42](./42-compute-output-shape-after-two-layer-multiplications.md) |
| 10 | **稀疏性与剪枝 (Sparsity & Pruning)** | 将权重置零可减少理论乘法（$\operatorname{nnz}$）与加法（$\operatorname{nnz}-r_{\text{nz}}$）；但普通稠密存储既不省内存也不提速，低稀疏度 CSR 索引开销反超稠密，且现代 LLM 一次性剪枝约止步于 $50\%$ 或 2:4 半结构化稀疏。 | [P44](./44-sparse-matrix-zero-weights.md) |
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
4. **冲刺 GPU 系统优化与低秩分解（P38、P43、P45）**：理解批量计算从 GEMV 到 GEMM 的算术强度跃升（P38），用分块矩阵乘法打通片上 SRAM、FlashAttention 与张量并行（P43），最后用外积重构收束全章——串联起秩 $1$ 积木、SVD/LoRA 低秩压缩与注意力输出矩阵展开（P45）。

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
| [43](./43-block-matrix-multiplication.md) | 分块矩阵乘法：$4\times 4$ 切为 $2\times 2$ 子块相乘、相容分块条件、GPU SRAM 带宽缩减、FlashAttention 与张量并行 | Expert |
| [44](./44-sparse-matrix-zero-weights.md) | 稀疏矩阵与零权重：$\operatorname{nnz}$ 乘加精确计数、CSR 存储盈亏线、2:4 半结构化稀疏与 CNN/LLM 剪枝边界 | Intermediate |
| [45](./45-reconstruct-matrix-from-outer-product.md) | 从外积重构矩阵：$\mathbf{a}\mathbf{b}^T$ 构造秩 $1$ 矩阵、行列比例与迹恒等式、SVD/LoRA 低秩分解及注意力 $\mathbf{P}\mathbf{V}$ 外积展开 | Expert |
