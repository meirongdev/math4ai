# 第 4 章：线性层 (Chapter 4: Linear Layers)

线性层 (Linear Layer) 是神经网络最基本的组成部分之一：把输入向量乘以权重矩阵、再加上偏置，得到输出向量。全连接层（不含激活函数的部分）、注意力中的 Query/Key/Value 投影与输出投影 $\mathbf{W}_O$、语言模型把隐藏向量映射成词表 logit 的输出头 (LM Head)，都是线性层；输入端的词嵌入查表在数学上等价于 One-Hot 向量乘嵌入矩阵（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §2），实现上是按行取值。本章共 15 道 Problem，从零设计线性层、计算参数量、手算前向传播，从几何角度看线性层对输入空间做了什么，并说明层与层之间没有激活函数时，多层线性层为什么只相当于一层。

**核心公式 (Key Formula)**：

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad \mathbf{W} \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in}}},\quad \mathbf{x} \in \mathbb{R}^{n_{\text{in}}},\quad \mathbf{b}, \mathbf{z} \in \mathbb{R}^{n_{\text{out}}}$$

$\mathbf{W}$ 的每一行是一个输出神经元的权重。参数量为 $n_{\text{in}}n_{\text{out}} + n_{\text{out}}$（权重加偏置；许多大模型的线性层不设偏置，只有 $n_{\text{in}}n_{\text{out}}$）。单个输入写成列向量时，输出形状为 $n_{\text{out}} \times 1$；$N$ 个样本按行堆叠成 $\mathbf{X} \in \mathbb{R}^{N \times n_{\text{in}}}$ 时写作 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T$，输出形状为 $N \times n_{\text{out}}$（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §3）。含偏置时它在数学上是仿射变换，工程上仍习惯叫线性层（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §2）。

本章的术语、符号与易混淆概念见 [第 4 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)，上一章见 [第 3 章：矩阵乘法](../chapter-03-matrix-multiplication/README.md)，下一章将进入第 5 章：激活函数（第二部分：神经元剖析）。

---

## 与前三章的衔接 (Where Chapters 1–3 Already Used It)

前三章已经多处用到线性层：[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 讲过下标约定、参数量、仿射本质与框架的存储布局，[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 讲过线性坍塌。本章在这些基础上展开：

| 前文位置 | 用到了什么 | 本章展开 |
| --- | --- | --- |
| [P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 概念入门 §2、[P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §2–§3 | 偏置让决策边界离开原点；只有线性组合不够，须接非线性激活；$\mathbf{w}\cdot\mathbf{x}+b=0$ 是超平面，整层写成 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$ | [P48](./48-add-bias-term-to-a-linear-layer.md) 概念入门 §1（偏置把边界平移 $\lvert b\rvert/\lVert\mathbf{w}\rVert$）；[P54](./54-linear-layer-without-bias-center-constraint.md)、[P56](./56-linear-layer-as-geometric-rotation.md)（原点约束与几何变换）；[P49](./49-stack-two-linear-layers.md) AI 拓展 §3（什么能打断线性坍塌） |
| [神经元为什么这样计算](../ai-primers/neuron-forward-pass.md) | 加权求和、偏置、激活函数各管什么；XOR 说明为什么必须有激活函数 | [P48](./48-add-bias-term-to-a-linear-layer.md) Step 5、[P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §1（无偏置时同一射线上的点同号，深层 ReLU 网络也一样）；[P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §2（激活函数不属于线性层）；[P49](./49-stack-two-linear-layers.md) AI 拓展 §3；[P54](./54-linear-layer-without-bias-center-constraint.md)（凸包可分判据、数据中心化与 BN/LN 对偏置的差异） |
| [P1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) 概念入门 §3 | 参数由训练学出，超参数由人事先设定 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §2（设计一个线性层要定下哪些量） |
| [P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3 | Xavier 与 He 初始化的方差 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §1（PyTorch 默认初始化的方差只有 He 的 $1/6$） |
| [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 | 乘加 (MAC) 与 FLOPs | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §3（每个权重每个样本一次乘加，训练约 $6P$） |
| [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §3 | ReLU 的正齐次性 $\operatorname{ReLU}(c\,\mathbf{x}) = c\,\operatorname{ReLU}(\mathbf{x})$ | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §1（无偏置的 ReLU 网络整体正齐次） |
| [P5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §1 | L2 权重衰减 | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §4（偏置通常不做权重衰减） |
| [P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1 | 雅可比矩阵 $\mathbf{J}_F$ 与残差连接的 $\mathbf{I} + \mathbf{J}_F$ | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1（线性层的雅可比就是 $\mathbf{W}$，ReLU 层只是分段线性） |
| [P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5–§6 | Bias Trick 把偏置并入权重；一批输入经过一层：$\mathbf{Z}=\mathbf{X}\mathbf{W}^T+\mathbf{b}$ | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §2（常数特征代替偏置）；[P47](./47-compute-pre-activation-output-z-wx-plus-b.md)：手算前向传播；[P52](./52-forward-pass-through-a-single-linear-layer.md)（整层接 Sigmoid 的完整信号流、批量与局部雅可比）；[P58](./58-compute-output-for-batch-of-3-inputs.md)（外积 $\mathbf{1}_N\mathbf{b}^T$、广播陷阱与仿射叠加） |
| [P21](../chapter-02-dot-product/21-dot-product-with-negative-weights.md) AI 拓展 §1 | 负权重只在输入非负时才总是起抑制作用 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md) AI 拓展 §1（热图画的是灵敏度，贡献还要乘上输入） |
| [P22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5 | 浮点求和顺序不同，结果可能在最后几位不同（批量不变性） | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §3（同一个前向在 FP32 与 BF16 下的结果） |
| [P23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3 | 线性自编码器学到 PCA 投影 | [P49](./49-stack-two-linear-layers.md) AI 拓展 §1（$3 \to 2 \to 3$ 就是线性自编码器的形状） |
| [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §1 | Softmax 只看 logit 之差，两类 Softmax 就是逻辑回归 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §4（两个 logit 的输出层只有 4 个有效参数） |
| [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1、[P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1 | $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V$ 三套投影；多头输出拼接后经 $\mathbf{W}_O$ 投影 | [P49](./49-stack-two-linear-layers.md) AI 拓展 §1（$\mathbf{W}_Q^T\mathbf{W}_K$ 的秩不超过每头维度 $d_k$）；[P50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §1（头数不影响参数量） |
| [反向传播入门](../ai-primers/backpropagation.md) §4.2 | 训练要保留各层激活，所以比推理占更多显存 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2（梯度与优化器状态：混合精度 Adam 约 16 字节/参数）；[P52](./52-forward-pass-through-a-single-linear-layer.md) Step 6、[P52](./52-forward-pass-through-a-single-linear-layer.md) AI 拓展 §1（计算图中保留 $\mathbf{x}$、$\mathbf{a}$ 而释放 $\mathbf{W}\mathbf{x}$） |
| [P31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) Step 8 | 列和校验 $\mathbf{1}^T(\mathbf{A}\mathbf{B}) = (\mathbf{1}^T\mathbf{A})\mathbf{B}$ | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 7（用一次点积校验两个输出）；[P60](./60-verify-linear-layer-output-by-hand.md)（分阶段校验和、逆矩阵回代与基向量探针排障） |
| [P32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3 | 内侧维度是秩的瓶颈 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le n$ | [P49](./49-stack-two-linear-layers.md) Step 7–8（瓶颈在输入、输出两侧的限制与有效自由度）；[P57](./57-underdetermined-vs-overdetermined-layers.md)（升维超定与降维欠定的对偶、沙漏瓶颈 vs. 倒置瓶颈） |
| [P34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) | $\mathbf{W}\mathbf{x}$ 的行/列视角，$3\text{D}\to 2\text{D}$ 降维与零空间，升维须配合激活函数 | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 6–7（用乘积表做列视角与校验和验算）；[P49](./49-stack-two-linear-layers.md) Step 7（合并后的零空间）；[P53](./53-transform-4d-input-to-2d-output.md)（$4\text{D} \to 2\text{D}$ 的 $2$ 维零空间平面、行空间与右伪逆） |
| [P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4 | 权重绑定：输出头复用词嵌入矩阵 | [P50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §2（绑定与不绑定时 GPT-2 small 的参数量）；[P55](./55-shared-weight-layer.md) 概念入门 §2（区分权重共享与权重绑定） |
| [P37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) 概念入门 §2、[P37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) AI 拓展 §1 | 全零输入时输出由偏置决定；隐藏层权重为什么不能全零初始化 | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §3（输出层偏置初始化为先验的 log-odds）；[P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §1（`nn.Linear` 的默认初始化）；[P51](./51-visualize-weight-matrix-as-a-heatmap.md) AI 拓展 §3（热图中几行相同说明对称性未打破） |
| [P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) | 网络连线图到 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$ 的下标约定，参数量 $nm+m$，仿射本质，`nn.Linear` 与 Keras 的存储布局 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md)：设计决定、偏置节点，以及参数量换算显存与计算量；[P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §2（框架实际执行的计算）；[P50](./50-count-total-parameters-in-a-linear-layer.md)（参数清单，推广到整个模型）；[P51](./51-visualize-weight-matrix-as-a-heatmap.md) 概念入门 §1（热图的行是输出、列是输入） |
| [P40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) | 输出 $i$ 只依赖 $\mathbf{W}$ 的第 $i$ 行；权重梯度 $\boldsymbol{\delta}\mathbf{x}^T$ 与输入梯度 $\mathbf{W}^T\boldsymbol{\delta}$ | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §3（反向传播约是前向的 $2$ 倍计算量）；[P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1（$\partial z_i/\partial W_{ij} = x_j$）；[P52](./52-forward-pass-through-a-single-linear-layer.md) Step 6（逆穿 Sigmoid、加偏置与线性层的梯度）；[P55](./55-shared-weight-layer.md) AI 拓展 §2（共享权重上多组输入的外积梯度之和） |
| [P41](../chapter-03-matrix-multiplication/41-matrix-multiplication-as-feature-mixing.md) 概念入门 §3 | 权重大小只在输入同尺度时可比，Z-score 标准化 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md) AI 拓展 §2（画 $W_{ij}\sigma_j$ 而不是 $W_{ij}$） |
| [P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2、[P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §2 | 线性坍塌（含偏置的多层也坍塌为一层仿射变换）；合并 $\mathbf{W}_2\mathbf{W}_1$ 何时省算力；窄瓶颈只能表达低秩映射 | [P49](./49-stack-two-linear-layers.md)：$3 \to 2 \to 3$ 合并后秩至多为 $2$，输出平面与有效自由度；[P50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §1（前馈层占块参数的 $2/3$）；[P59](./59-layer-composition-l2-after-l1.md)（齐次矩阵乘法、省参阈值 $k < mn/(m+n+1)$ 与 ReLU 腔室） |
| [P44](../chapter-03-matrix-multiplication/44-sparse-matrix-zero-weights.md) | 结构化剪枝删除整行、整列 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md) Step 7（行范数与列范数） |
| [P45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1 | SVD 与 LoRA：$d\to r\to d$ 的窄瓶颈乘积秩不超过 $r$ | [P49](./49-stack-two-linear-layers.md) AI 拓展 §1（有意不加激活的低秩分解）；[P56](./56-linear-layer-as-geometric-rotation.md) AI 拓展 §1（用 SVD 把一般矩阵拆成旋转/反射与沿轴缩放） |
| [P13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4 | 正交矩阵 $\mathbf{Q}^T\mathbf{Q}=\mathbf{I}$ 保长保角、RoPE 旋转与 `orthogonal_` 初始化 | [P56](./56-linear-layer-as-geometric-rotation.md)（二维旋转矩阵、$\det=+1$ 旋转 vs. $\det=-1$ 反射与线性变换分类） |
| [P38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) | 批量无偏置乘法与 GPU 算术强度、梯度累积 | [P58](./58-compute-output-for-batch-of-3-inputs.md)（加入偏置后的批量计算、`(B, T, d)` 序列批次与 $n_{\text{in}}+1$ 个样本反解参数） |

---

## 本章小结 (Chapter Summary)

| # | 要点 | 核心结论（含工程边界） | 对应 Problem |
| --- | --- | --- | --- |
| 1 | **线性层 (Linear Layer)** | $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$：每行权重对应一个输出神经元；含非零偏置时数学上是仿射变换，许多大模型设 `bias=False`；框架按行样本写 `X @ W.T + b`，并把偏置融合进 `addmm`。 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md)、[P47](./47-compute-pre-activation-output-z-wx-plus-b.md)、[P52](./52-forward-pass-through-a-single-linear-layer.md) |
| 2 | **参数量 (Parameter Count)** | $n_{\text{in}}n_{\text{out}}+n_{\text{out}}$（`bias=True`；$1024\to1024$ 为 $1{,}049{,}600$，无偏置为 $1{,}048{,}576$）；参数量给出权重显存与每词元约 $2P$ FLOPs（训练约 $6P$），不等于训练显存（混合精度 Adam 约 $16$ 字节/参数，另加激活）或有效自由度。 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md)、[P50](./50-count-total-parameters-in-a-linear-layer.md)、[P51](./51-visualize-weight-matrix-as-a-heatmap.md) |
| 3 | **偏置 (Bias)** | 把决策边界沿法向平移 $\lvert b\rvert/\lVert\mathbf{w}\rVert$、斜率不变，仍是平坦超平面（解不了 XOR）；无偏置可分的充要条件是 $\mathbf{0}\notin\operatorname{conv}(\mathcal{C}_+\cup(-\mathcal{C}_-))$，深层无偏置网络仍把边界钉在原点。 | [P48](./48-add-bias-term-to-a-linear-layer.md)、[P54](./54-linear-layer-without-bias-center-constraint.md) |
| 4 | **线性坍塌 (Linear Collapse)** | 无激活的两层合并为仿射层 $\mathbf{W}_2\mathbf{W}_1\mathbf{x}+(\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2)$，秩 $\le k$；仅当 $k<mn/(m+n+1)$ 时省参数（LoRA），LayerNorm、门控、Softmax 能打断坍塌，Dropout、推理态 BatchNorm 与残差 `+ x` 不能。 | [P49](./49-stack-two-linear-layers.md)、[P59](./59-layer-composition-l2-after-l1.md) |
| 5 | **前向传播 (Forward Pass)** | 输入 $\to$ 乘 $\mathbf{W}$ $\to$ 加 $\mathbf{b}$ $\to$ 激活 $\to$ 输出；线性层本身止于 $\mathbf{z}$，输出头可不接激活；反向传播缓存 $\mathbf{x}$ 与 $\mathbf{a}$（或 $\mathbf{z}$），不必保留 $\mathbf{W}\mathbf{x}$。 | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md)、[P52](./52-forward-pass-through-a-single-linear-layer.md) |
| 6 | **降维与升维 (Compression vs. Expansion)** | $5\to2$ 的降维层有 $3$ 维零空间，原输入无法唯一还原（伪逆只恢复行空间分量）；$2\to5$ 的升维层无激活时输出至多张成 $2$ 维子空间；倒置瓶颈（$d\to4d\to d$）先升后降。 | [P53](./53-transform-4d-input-to-2d-output.md)、[P57](./57-underdetermined-vs-overdetermined-layers.md) |
| 7 | **权重共享 (Weight Sharing)** | 两组 $3\to2$ 从 $16$ 参降到 $8$ 参；共享带来的是**等变性**（不变性还需池化），只省参数与显存、不减每组 FLOPs，且不同于转置式权重绑定。 | [P55](./55-shared-weight-layer.md) |
| 8 | **几何变换 (Geometric View)** | 旋转保长保点积（$\det=+1$），反射 $\det=-1$；方阵无偏置映射还含剪切，一般 $m\times n$ 层是 SVD（正交、缩放/投影、正交）加平移 $\mathbf{b}$；纯旋转不改变线性可分性。 | [P56](./56-linear-layer-as-geometric-rotation.md)、[P57](./57-underdetermined-vs-overdetermined-layers.md) |
| 9 | **批处理 (Batch Processing)** | $\mathbf{Z}=\mathbf{X}\mathbf{W}^T+\mathbf{1}_N\mathbf{b}^T$；总 FLOPs 不变，提速来自 SRAM 中权重复用（GEMV 变 GEMM）；序列模型按 `B * T` 个词元批处理，$N=m$ 时误用 `(m, 1)` 偏置会静默广播出错。 | [P58](./58-compute-output-for-batch-of-3-inputs.md) |
| 10 | **手算核对 (Manual Verification)** | 需要独立路径：列视角、两阶段校验和、$\mathbf{W}^{-1}(\mathbf{z}-\mathbf{b})$ 回代；方阵层的转置、`reshape` 与漏载偏置错误不报形状异常，实际排障用非方阵微缩测试、全零/标准基探针、`strict=True` 与带 TF32 容差的钩子。 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md)、[P60](./60-verify-linear-layer-output-by-hand.md) |

---

## 知识图谱与学习路径 (Knowledge Graph & Learning Path)

本章 15 篇文章沿“**层的设计与参数清单 → 前向信号流、批处理与核对 → 偏置约束、权重热图与几何变换 → 升降维对偶、函数复合与线性坍塌**”四条主线展开：

```mermaid
flowchart LR
    subgraph G1["1. 层的设计、参数清单与权重共享"]
        P46["P46 设计线性层与参数量"] --> P50["P50 参数清单与Transformer块"]
        P46 --> P55["P55 权重共享"]
    end

    subgraph G2["2. 前向信号流、批处理与核对排障"]
        P47["P47 预激活 z=Wx+b"] --> P52["P52 单层前向与缓存"]
        P47 --> P58["P58 批量输出"]
        P58 --> P60["P60 手算核对与Bug指纹"]
        P47 --> P60
    end

    subgraph G3["3. 偏置约束、权重热图与几何变换"]
        P48["P48 偏置与边界平移"] --> P54["P54 无偏置与凸包判据"]
        P47 --> P51["P51 权重热图"]
        P54 --> P56["P56 旋转与几何变换"]
    end

    subgraph G4["4. 升降维对偶、函数复合与线性坍塌"]
        P53["P53 4D到2D降维"] --> P57["P57 升维与降维对比"]
        P49["P49 两层叠加与坍塌"] --> P59["P59 复合与齐次增广"]
        P57 --> P59
    end

    P46 --> P47
    P46 --> P48
    P47 --> P53
    P47 --> P49
```

### 建议学习路径 (Learning Path)

1. **打好层的骨架**：[P46](./46-design-a-linear-layer-3-inputs-2-outputs.md)、[P47](./47-compute-pre-activation-output-z-wx-plus-b.md)、[P50](./50-count-total-parameters-in-a-linear-layer.md)，掌握 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$、参数量与参数清单。
2. **信号流与核对**：[P52](./52-forward-pass-through-a-single-linear-layer.md)、[P58](./58-compute-output-for-batch-of-3-inputs.md)、[P60](./60-verify-linear-layer-output-by-hand.md)，从单个样本到批处理，再学会独立路径核对。
3. **偏置、热图与几何**：[P48](./48-add-bias-term-to-a-linear-layer.md)、[P54](./54-linear-layer-without-bias-center-constraint.md)、[P51](./51-visualize-weight-matrix-as-a-heatmap.md)、[P56](./56-linear-layer-as-geometric-rotation.md)，理解偏置的平移作用、无偏置的原点约束与旋转等几何变换。
4. **升降维与坍塌**：[P53](./53-transform-4d-input-to-2d-output.md)、[P57](./57-underdetermined-vs-overdetermined-layers.md)、[P55](./55-shared-weight-layer.md)、[P49](./49-stack-two-linear-layers.md)、[P59](./59-layer-composition-l2-after-l1.md)，对比压缩与扩张，再看无激活叠层为何坍塌，为下一章的激活函数做准备。

---

## Problem 索引 (Problem Index)

| Problem | 主题 | 难度 |
| --- | --- | --- |
| [46](./46-design-a-linear-layer-3-inputs-2-outputs.md) | 设计 3 输入、2 输出的线性层：线性层与线性变换、线性模型的区别，设计决定与偏置节点，参数量 $n_{\text{out}}(n_{\text{in}}+1)$，以及换算显存、FLOPs 与有效参数 | Beginner |
| [47](./47-compute-pre-activation-output-z-wx-plus-b.md) | 计算预激活输出 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$：乘积表的行/列读法与校验和、接上激活函数、雅可比 $\partial\mathbf{z}/\partial\mathbf{x} = \mathbf{W}$ 与 ReLU 的分段线性、框架写法与 BF16 误差 | Beginner |
| [48](./48-add-bias-term-to-a-linear-layer.md) | 给线性层加上偏置：边界沿坐标轴移 $1$、沿法向移 $1/\sqrt{2}$，无偏置时射线上同号，深层无偏置网络、偏置的其他来源、先验初始化与权重衰减 | Beginner |
| [49](./49-stack-two-linear-layers.md) | 叠加两个线性层：无激活时坍塌为 $\mathbf{W}_2\mathbf{W}_1\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$，$3 \to 2 \to 3$ 合并后秩至多为 $2$（零空间、输出平面、有效自由度 $11$），低秩分解、训练动力学与什么能打断坍塌 | Intermediate |
| [50](./50-count-total-parameters-in-a-linear-layer.md) | 统计线性层的全部参数：$3 \to 4$ 的参数清单（$16$ 个），Transformer 块的 $12d^2 + 13d$，GPT-2 small 与 LLaMA-7B 的完整清单及“参数主要在线性层”的条件 | Beginner |
| [51](./51-visualize-weight-matrix-as-a-heatmap.md) | 把权重矩阵画成热图：行是输出、列是输入，对称发散色标（不对称时白色落在 $0.1$），最强/最弱/抑制性连接与行列范数，灵敏度与贡献之别、输入尺度、隐藏单元的置换对称性 | Beginner |
| [52](./52-forward-pass-through-a-single-linear-layer.md) | 追踪单层的完整前向传播：$\mathbf{x} \to \mathbf{W}\mathbf{x} \to \mathbf{z} \to \sigma(\mathbf{z})$ 四步信号流与校验和、逆向走一遍反向传播、前向缓存与算子融合、多标签 Sigmoid 与 Softmax、局部雅可比 | Intermediate |
| [53](./53-transform-4d-input-to-2d-output.md) | 把 $4$ 维输入降到 $2$ 维输出：$10$ 个参数与前向计算、$2$ 维零空间平面与可恢复的条件、行空间与右伪逆拆解（保留 $37.49\%$ vs. 丢失 $62.51\%$）、为什么不能用 $\mathbf{W}^T$ 解码、自编码器/瓶颈与 Transformer 真实结构 | Intermediate |
| [54](./54-linear-layer-without-bias-center-constraint.md) | 无偏置线性层的原点约束：沿用 $\mathbf{w}=[1,-1]$ 厘清“关于原点不对称”与真正不可分的凸包判据 $\mathbf{0} \notin \operatorname{conv}(\mathcal{C}_+\cup(-\mathcal{C}_-))$、数据去中心化何时依然失效、BatchNorm 抵消偏置而 LayerNorm 不抵消的原因、多分类角锥划分 | Intermediate |
| [55](./55-shared-weight-layer.md) | 权重共享线性层：两组 $3 \to 2$ 从 $16$ 参降到 $8$ 参（全耦合为 $28$）、块对角与批处理等价、权重共享 vs. 权重绑定、共享只省参不减分组 FLOPs、等变性 vs. 不变性，以及多组梯度之和 | Intermediate |
| [56](./56-linear-layer-as-geometric-rotation.md) | 把线性层看作几何旋转：$45^\circ$ 旋转三个向量（保长保点积）、$\det=+1$ 旋转与 $\det=-1$ 反射的区别、`atan2` 全象限角检验、二维变换分类与 SVD 分解，以及纯旋转为什么不提高线性可分性 | Intermediate |
| [57](./57-underdetermined-vs-overdetermined-layers.md) | 升维层与降维层的信息流比较：$2 \to 5$（超定反解 / 过完备、零空间为 $0$、左伪逆无损还原与最小二乘）vs. $5 \to 2$（欠定反解 / 欠完备、$3$ 维零空间），沙漏瓶颈 $5 \to 2 \to 5$ 与倒置瓶颈 $2 \to 5 \to 2$，以及编码器–解码器不必对称的工程边界 | Intermediate |
| [58](./58-compute-output-for-batch-of-3-inputs.md) | 计算 $3$ 个输入样本的批量输出：逐个手算与 $\mathbf{Z}=\mathbf{X}\mathbf{W}^T+\mathbf{1}_3\mathbf{b}^T$、跨样本行和校验、$\mathbf{x}_3 = 3\mathbf{x}_1 - 0.5\mathbf{x}_2$ 的仿射偏置修正、`(B, T, d)` 序列批处理与 `N = m` 时的列偏置静默广播陷阱 | Intermediate |
| [59](./59-layer-composition-l2-after-l1.md) | 两层复合 $L_2 \circ L_1$：$3 \to 2 \to 4$ 化为 $\mathbf{W}'=\mathbf{W}_2\mathbf{W}_1$（$4\times 3$、秩 $\le 2$）与 $\mathbf{b}'=\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2$、齐次增广矩阵单次相乘、$20$ vs. $16$ 参（有效自由度 $14$）与省参阈值 $k < mn/(m+n+1)$、插入 ReLU 后的 $4$ 个局部线性腔室与结构重参数化 | Expert |
| [60](./60-verify-linear-layer-output-by-hand.md) | 手算核对线性层的输出：$\mathbf{u}=[-0.7, 1.1]^T \to \mathbf{z}=[-0.6, 0.8]^T$ 的列视角、两阶段校验和与 $\mathbf{W}^{-1}(\mathbf{z}-\mathbf{b})$ 回代核对，方阵层四类静默 Bug 指纹与 `reshape` 错位，全零/标准基探针、非方阵微缩测试与 TF32 容差 | Beginner |
