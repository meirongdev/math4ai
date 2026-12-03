# 神经网络背后的数学：从标量到矩阵与深度学习的进阶之路 (Math4AI: Mathematics Behind Neural Networks)

本仓库旨在为 AI 研究者和工程师提供一份精炼的数学知识库，专注于支撑现代深度学习理论的基础数学概念。当前仓库内容基于 ***Mathematics Behind Neural Networks*** 一书的章节与练习脉络进行系统化扩展学习（补全推导过程、工程边界、数值验算与 PyTorch/NumPy 代码实现），后续将继续跟进学习该书的其他章节。

## 如何阅读 (How to Read)

*   **没有神经网络基础**：先读 [神经元为什么这样计算](./ai-primers/neuron-forward-pass.md) → [卷积神经网络入门](./ai-primers/convolutional-neural-networks.md) §1（层与参数）→ [反向传播入门](./ai-primers/backpropagation.md)（参数怎样学出来），再从第 1 章开始。
*   **每篇文章结构相同**：核心概念入门 → 数学符号说明 → 实践练习（逐步解析）→ AI 工程深入与拓展 → 核心要点。只想看结论，读文末的核心要点。
*   **遇到不认识的术语**：查 [术语表索引](./GLOSSARY.md)，每个术语有一两句定义，并链接到讲解它的文章；容易混淆的概念另有对照表。
*   **数值都经过验算**：每道题的数值都由 [`verify/`](./verify/) 下对应的 NumPy 脚本重新计算并断言。

## 全书目录 (Book Contents)

主线参考书（见 [参考资料](#参考资料-reference)）的全部章节，按书中顺序排列。已开始的章节链接到本仓库对应的章节，尚未开始的标为 —。书中每章末尾另有一节总结 (Summary)。

| 章 | 主题 | 本仓库 |
| --- | --- | --- |
| 1 | 标量与向量 (Scalars and Vectors) | [第 1 章：向量基石](./chapter-01-vector-foundations/README.md) |
| 2 | 点积 (Dot Product) | [第 2 章：点积](./chapter-02-dot-product/README.md) |
| 3 | 矩阵乘法 (Matrix Multiplication) | [第 3 章：矩阵乘法](./chapter-03-matrix-multiplication/README.md) |
| 4 | 线性层 (Linear Layers) | [第 4 章：线性层](./chapter-04-linear-layers/README.md) |
| 5 | 激活函数 (Activation Functions) | — |
| 6 | 人工神经元 (Artificial Neuron) | — |
| 7 | 连接与权重 (Connections and Weights) | — |
| 8 | 隐藏层 (Hidden Layers) | — |
| 9 | 导数与梯度 (Derivatives and Gradients) | — |
| 10 | 链式法则与反向传播 (Chain Rule and Backpropagation) | — |
| 11 | 优化 (Optimization) | — |
| 12 | 损失函数 (Loss Functions) | — |
| 13 | 概率基础 (Probability Foundations) | — |
| 14 | Softmax 与输出分布 (Softmax and Output Distributions) | — |
| 15 | 深度学习中的统计学 (Statistics for Deep Learning) | — |
| 16 | 宽网络与深网络 (Wide and Deep Networks) | — |
| 17 | 卷积神经网络的数学 (Convolutional Neural Networks Math) | — |
| 18 | 序列模型与 RNN (Sequence Models and RNNs) | — |
| 19 | Transformer 与注意力机制 (Transformers and Attention) | — |
| 20 | 嵌入与表示 (Embeddings and Representations) | — |
| 21 | 综合运用 (Putting It All Together) | — |

正文之前是前言 (Preface) 与使用说明：适用读者 (Who This Book Is For)、阅读方法 (How to Read This Book)、使用方法 (How to Use This Book)、题目结构 (Problem Structure)、难度说明 (Difficulty Guide) 与建议学习路径 (Suggested Study Paths)。正文之后是五个附录：

*   **附录 A：数学符号 (Mathematical Notation)**：标量、向量与矩阵，运算，微积分与梯度，激活函数，概率与统计，网络结构。
*   **附录 B：关键公式速查 (Key Formulas Reference)**：线性代数、激活函数、损失函数、反向传播、优化、卷积网络、Transformer、RNN 与 LSTM。
*   **附录 C：术语表 (Glossary)**：按字母顺序排列。
*   **附录 D：延伸阅读 (Further Reading)**：奠基论文、教材、在线资源。
*   **附录 E：按主题的题目索引 (Problem Index by Topic)**：激活函数、反向传播、卷积网络、嵌入、梯度与优化、损失函数、矩阵运算、概率与统计、RNN 与 LSTM、Transformer、归一化。

## 第 1 章：向量基石 (Chapter 1: Vector Foundations)

本章的 15 篇文章位于 [`chapter-01-vector-foundations/`](./chapter-01-vector-foundations/)，章节小结与学习路径见 [第 1 章小结](./chapter-01-vector-foundations/README.md)。本章包含以下知识模块：

### 1. 基础概念 (Foundational Concepts)
*   **[标量与向量](./chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md)**: 区分标量与向量，建立神经网络信号的直觉。

### 2. 基础运算 (Basic Operations)
*   **[向量加法](./chapter-01-vector-foundations/02-vector-addition-combining-signals.md)**: 逐元素求和：多路信号如何汇聚。
*   **[向量减法](./chapter-01-vector-foundations/03-vector-subtraction-measuring-displacement.md)**: 用差向量测量特征空间中的位移。
*   **[标量与向量的乘法](./chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)**: 权重如何放大、缩小或翻转一个信号。
*   **[多个特征向量相加](./chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)**: 多路特征融合、叠加与抵消，以及残差连接中的向量相加。

### 3. 向量的度量与相似度 (Vector Metrics & Similarity)
*   **[向量模长与 L2 范数](./chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)**: 衡量向量大小，以及 L2 权重衰减与梯度裁剪。
*   **[向量归一化](./chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)**: 单位向量、零向量的边界，以及与 LayerNorm/RMSNorm 的区别。
*   **[向量夹角与余弦相似度](./chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)**: 夹角与余弦相似度，以及它们在注意力打分中的作用。
*   **[比较 L1 与 L2 范数](./chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)**: 曼哈顿距离与欧几里得距离，L1 稀疏性与 L2 权重衰减。
*   **[哪个向量离原点更近](./chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)**: 用 L1/L2 比较远近，数值的均匀度与权重初始化的方差尺度。

### 4. 特征空间与多维数据表示 (Feature Spaces & Data Representation)
*   **[特征空间中的向量表示](./chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)**: 把表格数据看成空间中的点，以及尺度控制的三个层面。
*   **[绘制三维输入向量](./chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)**: RGB 像素作为三维向量，亮度与色调，以及图像张量的布局。

### 5. 向量投影与正交分解 (Projection & Orthogonal Decomposition)
*   **[向量投影与正交分解](./chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)**: 标量投影、向量投影与正交残差，以及注意力中的投影直觉。

### 6. 线性组合与神经元计算 (Linear Combinations & Neuron Computation)
*   **[线性组合与神经元输入](./chapter-01-vector-foundations/12-linear-combination-neuron-input.md)**: 加权求和加偏置，以及非线性激活为何不可缺少。

### 7. 基底与坐标系 (Basis & Coordinate Systems)
*   **[识别二维空间中的基向量](./chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)**: 标准正交基与坐标唯一性，One-Hot 与嵌入查表的基底视角。

## 第 2 章：点积 (Chapter 2: Dot Product)

本章的 15 篇文章位于 [`chapter-02-dot-product/`](./chapter-02-dot-product/)，章节小结、知识图谱与学习路径见 [第 2 章小结](./chapter-02-dot-product/README.md)。本章包含以下知识模块：

### 1. 点积的定义与计算 (Definition & Computation)
*   **[两个二维向量的点积](./chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)**: 手算点积，证明代数形式与几何形式相等，看清长度的影响。

### 2. 点积与相似度 (Dot Product as Similarity)
*   **[把点积理解为相似度](./chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)**: 由符号判断夹角，按余弦排序，长度干扰与“负相似 ≠ 反义”。

### 3. 神经元中的点积 (Dot Product in Neurons)
*   **[单个神经元中的点积](./chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)**: 点积、偏置、Sigmoid 的完整前向计算，饱和、log-odds 与 bias trick。

### 4. 正交与勾股定理 (Orthogonality & the Pythagorean Theorem)
*   **[点积为零：正交的输入](./chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)**: 点积为零与勾股定理，正交、不相关与独立的区别。

### 5. 平行与柯西-施瓦茨不等式 (Parallel Vectors & the Cauchy–Schwarz Inequality)
*   **[点积最大：平行的输入](./chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md)**: 柯西-施瓦茨不等式，同向时点积最大，模板匹配与对抗样本。

### 6. 负点积与负权重 (Negative Dot Products & Negative Weights)
*   **[负权重下的点积](./chapter-02-dot-product/21-dot-product-with-negative-weights.md)**: 负权重如何改变点积的符号，抑制、忽略与梯度冲突。

### 7. 批量点积与矩阵乘向量 (Batched Dot Products & Matrix-Vector Products)
*   **[对一批输入计算点积](./chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)**: 把一批点积写成 $\mathbf{z}=\mathbf{X}\mathbf{w}$，以及批量的梯度与算术强度。

### 8. 投影与信号重构 (Projection & Signal Reconstruction)
*   **[用点积重构输入信号](./chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)**: 用投影编码并重构信号，最佳逼近、PCA 与线性自编码器。

### 9. 比较多个点积：一个输入，多个神经元 (Comparing Dot Products: One Input, Many Neurons)
*   **[比较两个点积，选出较大者](./chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)**: 用差向量比较两个神经元的输出，Softmax、余弦分类器与间隔。

### 10. 余弦相似度：用范数归一化点积 (Cosine Similarity: Normalizing Dot Product by Norms)
*   **[余弦相似度公式中的点积](./chapter-02-dot-product/25-dot-product-in-cosine-similarity-formula.md)**: 点积除以模长之积得余弦，尺度不变性与向量检索的预归一化。

### 11. 局部点积与卷积滤波 (Local Dot Products & Convolutional Filtering)
*   **[对图像像素行计算点积](./chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md)**: 像素行与卷积核的点积，直流项与对比项，互相关与卷积。

### 12. 加权投票与凸组合 (Weighted Voting & Convex Combinations)
*   **[加权投票：三个输入与三个权重](./chapter-02-dot-product/27-weighted-voting-3-inputs-3-weights.md)**: 凸组合加权投票，权重与实际选票的区别，集成与 MoE。

### 13. 点积 vs. 逐元素乘法 (Dot Product vs. Element-wise Multiplication)
*   **[点积 vs. 逐元素乘法](./chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)**: Hadamard 积与点积的区别，门控结构与广播陷阱。

### 14. 注意力机制中的点积 (Dot Product in Attention Mechanisms)
*   **[用点积计算注意力分数](./chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)**: Query 与 Key 的点积打分，$\sqrt{d_k}$ 缩放、因果掩码与 Value 聚合。
*   **[多头点积（简化版）](./chapter-02-dot-product/30-multi-head-dot-product-simplified.md)**: 简化多头点积，各头独立 Softmax 的作用，以及 MQA/GQA。

## 第 3 章：矩阵乘法 (Chapter 3: Matrix Multiplication)

本章的 15 篇文章位于 [`chapter-03-matrix-multiplication/`](./chapter-03-matrix-multiplication/)，章节小结、知识图谱与学习路径见 [第 3 章小结](./chapter-03-matrix-multiplication/README.md)。本章包含以下知识模块：

### 1. 矩阵乘法的定义与计算 (Definition & Computation)
*   **[2×2 矩阵相乘](./chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)**: 手算 2×2 矩阵乘法，四种视角、形状规则与非交换性。

### 2. 维度规则与神经网络形状 (Dimension Rules & Neural Network Shapes)
*   **[3×2 矩阵乘以 2×4 权重矩阵](./chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md)**: 非方阵相乘，批大小、接口维度与神经元数的分工。
*   **[判断矩阵形状是否相容并预测输出形状](./chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md)**: 判断形状是否相容，内积与外积，以及不报错的形状 Bug。
*   **[两层矩阵乘法后的输出形状追踪](./chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md)**: 追踪两层乘法的形状，结合律、线性坍塌与合并权重的代价。

### 3. 逐层线性变换与维度映射 (Layer-wise Linear Transforms & Dimension Mapping)
*   **[权重矩阵如何对输入向量做逐层变换](./chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md)**: $\mathbf{W}\mathbf{x}$ 把 3 维压到 2 维，行视角、列视角与零空间。
*   **[线性层的矩阵方程表示](./chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md)**: 全连接层写成 $\mathbf{W}\mathbf{x}+\mathbf{b}$，参数量与框架的存储布局。
*   **[从单个输出神经元回溯输入](./chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md)**: 从一个输出回溯输入，权重梯度与输入梯度的行列对称性。
*   **[把矩阵乘法理解为特征混合](./chapter-03-matrix-multiplication/41-matrix-multiplication-as-feature-mixing.md)**: 矩阵乘法作为特征混合，通道混合与非线性的作用。

### 4. 转置与反向传播 (Transpose & Backpropagation)
*   **[权重矩阵的转置](./chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md)**: 转置的计算与含义，反向传播中的 $\mathbf{W}^T$ 与 Weight Tying。

### 5. 特殊矩阵与恒等变换 (Special Matrices & Identity Transformations)
*   **[单位矩阵：不改变向量的恒等变换](./chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md)**: $\mathbf{I}\mathbf{x}=\mathbf{x}$ 的行列视角，置换矩阵与残差连接。
*   **[矩阵乘以零向量](./chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md)**: $\mathbf{W}\mathbf{0}=\mathbf{0}$，零输入卡住梯度，全零初始化为何失效。
*   **[稀疏矩阵与零权重](./chapter-03-matrix-multiplication/44-sparse-matrix-zero-weights.md)**: 置零权重后的稀疏度与计算量，CSR 存储与 2:4 稀疏。

### 6. 批处理与并行计算 (Batch Processing & Parallel Computation)
*   **[4 个输入样本批量乘以权重矩阵](./chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md)**: 一批输入一次乘权重矩阵，GPU 提速的真正原因与梯度累积。
*   **[分块矩阵乘法](./chapter-03-matrix-multiplication/43-block-matrix-multiplication.md)**: 分块矩阵乘法，片上缓存分块与 FlashAttention。

### 7. 外积与低秩分解 (Outer Products & Low-Rank Factorization)
*   **[从外积重构矩阵](./chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md)**: 外积构成秩 1 矩阵，SVD 低秩近似与 LoRA。

## 第 4 章：线性层 (Chapter 4: Linear Layers)

本章的 15 篇文章位于 [`chapter-04-linear-layers/`](./chapter-04-linear-layers/)，章节小结、知识图谱与学习路径见 [第 4 章小结](./chapter-04-linear-layers/README.md)。本章包含以下知识模块：

### 1. 线性层的设计与参数量 (Designing a Linear Layer & Counting Parameters)
*   **[设计一个线性层：3 个输入、2 个输出](./chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md)**: 线性层的设计决定与参数量，换算显存、FLOPs 与有效参数。
*   **[统计线性层的全部参数](./chapter-04-linear-layers/50-count-total-parameters-in-a-linear-layer.md)**: 参数清单法，Transformer 块的参数公式，GPT-2 与 LLaMA-7B 的参数分布。
*   **[权重共享线性层](./chapter-04-linear-layers/55-shared-weight-layer.md)**: 分组参数复用与块对角等价，等变性与梯度汇总。

### 2. 前向计算 (Forward Computation)
*   **[计算线性层的预激活输出 z = Wx + b](./chapter-04-linear-layers/47-compute-pre-activation-output-z-wx-plus-b.md)**: 手算前向与验算，雅可比 $\mathbf{W}$、框架写法与 BF16 误差。
*   **[追踪单层的完整前向传播](./chapter-04-linear-layers/52-forward-pass-through-a-single-linear-layer.md)**: 从输入到 Sigmoid 输出的完整信号流，前向缓存与局部雅可比。
*   **[计算 3 个输入样本的批量输出](./chapter-04-linear-layers/58-compute-output-for-batch-of-3-inputs.md)**: 带偏置批量前向 $\mathbf{X}\mathbf{W}^T+\mathbf{1}_N\mathbf{b}^T$，仿射组合与广播陷阱。
*   **[手算核对线性层的输出](./chapter-04-linear-layers/60-verify-linear-layer-output-by-hand.md)**: 分阶段校验与逆矩阵回代，方阵静默 Bug 指纹与基向量探针。

### 3. 偏置与决策边界 (Bias & Decision Boundaries)
*   **[给线性层加上偏置](./chapter-04-linear-layers/48-add-bias-term-to-a-linear-layer.md)**: 偏置平移决策边界，无偏置网络的射线限制，偏置的初始化与衰减。
*   **[无偏置线性层的原点约束](./chapter-04-linear-layers/54-linear-layer-without-bias-center-constraint.md)**: 原点约束与凸包可分判据，去中心化与 BN/LN 对偏置的差异。

### 4. 叠加线性层与线性坍塌 (Stacking Linear Layers & Linear Collapse)
*   **[叠加两个线性层](./chapter-04-linear-layers/49-stack-two-linear-layers.md)**: 无激活的两层坍塌为一层，瓶颈限制秩，低秩分解与训练动力学。
*   **[两层复合 L₂ ∘ L₁ 与维度追踪](./chapter-04-linear-layers/59-layer-composition-l2-after-l1.md)**: 齐次增广矩阵乘法，省参临界值与 ReLU 分段线性腔室。

### 5. 读懂权重矩阵 (Reading Weight Matrices)
*   **[把权重矩阵画成热图](./chapter-04-linear-layers/51-visualize-weight-matrix-as-a-heatmap.md)**: 对称色标与行列读法，灵敏度与贡献之别，热图能说明什么。

### 6. 升维、降维与信息流 (Dimension Expansion, Reduction & Information Flow)
*   **[把 4 维输入降到 2 维输出](./chapter-04-linear-layers/53-transform-4d-input-to-2d-output.md)**: $4 \to 2$ 降维与 $2$ 维零空间平面，右伪逆与真正的压缩架构。
*   **[升维层与降维层的信息流比较](./chapter-04-linear-layers/57-underdetermined-vs-overdetermined-layers.md)**: 超定与欠定对偶，左右伪逆，沙漏瓶颈与倒置瓶颈。

### 7. 线性层的几何视角 (Geometric View of Linear Layers)
*   **[把线性层看作几何旋转](./chapter-04-linear-layers/56-linear-layer-as-geometric-rotation.md)**: $45^\circ$ 旋转与保长性，$\det=\pm 1$、剪切与 SVD 几何分解。

## AI 背景知识 (AI Primers)

位于 [`ai-primers/`](./ai-primers/)，与数学文章分开存放：不编号，专门解释数学文章中提到、但没有展开的 AI 概念。索引见 [AI 背景知识说明](./ai-primers/README.md)。

*   **[神经元为什么这样计算](./ai-primers/neuron-forward-pass.md)**: 零基础：加权求和、偏置与激活函数各管什么，以及 XOR。
*   **[反向传播入门](./ai-primers/backpropagation.md)**: 零基础：手算两层网络的前向、损失、链式法则与参数更新。
*   **[卷积神经网络入门](./ai-primers/convolutional-neural-networks.md)**: 通道、卷积核的滑动点积、权重共享，以及 CNN 的形状变化。
*   **[大模型推理入门](./ai-primers/llm-inference.md)**: 逐 token 生成、解码策略、KV Cache、速度上限与加速方法及其发展史。

## 配套阅读指南 (Reading Guides)

位于 [`reading-guides/`](./reading-guides/)：把一本外部书籍各章用到的数学，对照到本仓库的文章与小节，并列出尚未覆盖的缺口。

*   **[*Build a Large Language Model (From Scratch)* 数学对照](./reading-guides/build-a-large-language-model-from-scratch.md)**: 各章所需数学与本仓库文章的对照，以及缺口。

## 参考资料 (Reference)
*   **主线参考书目**：T Aadhya, ***Mathematics Behind Neural Networks: 400 Illustrated Exercises from Algebra to Transformers***（2026）— 本仓库目前所有章节的 Problem 脉络均基于该书展开与延伸，并在此基础上补充完整数学推导、AI 工程边界与代码实测；后续将继续按该书推进新章节，全书章节见 [全书目录](#全书目录-book-contents)。
*   **[术语表 (Glossary)](./GLOSSARY.md)**: 按章拆分的术语表入口（每章与 AI 背景知识各一份），收录核心术语、符号与易混淆概念，每条一两句定义，中英对照并标注出处；没有合适中文译法的术语（如 building blocks、logit）保留英文。

---
*注：本仓库内容持续更新中。*
