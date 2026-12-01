# 第 4 章：线性层 (Chapter 4: Linear Layers)

线性层 (Linear Layer) 是神经网络最基本的组成部分之一：把输入向量乘以权重矩阵、再加上偏置，得到输出向量。全连接层（不含激活函数的部分）、注意力中的 Query/Key/Value 投影与输出投影 $\mathbf{W}_O$、语言模型把隐藏向量映射成词表 logit 的输出头 (LM Head)，都是线性层；输入端的词嵌入查表在数学上等价于 One-Hot 向量乘嵌入矩阵（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §2），实现上是按行取值。本章从零设计线性层、计算参数量、手算前向传播，从几何角度看线性层对输入空间做了什么，并说明层与层之间没有激活函数时，多层线性层为什么只相当于一层。

> **状态**：编写中，文章将陆续加入本目录。本章的 Problem 编号从 46 开始。

**核心公式 (Key Formula)**：

$$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}, \qquad \mathbf{W} \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in}}},\quad \mathbf{x} \in \mathbb{R}^{n_{\text{in}}},\quad \mathbf{b}, \mathbf{z} \in \mathbb{R}^{n_{\text{out}}}$$

$\mathbf{W}$ 的每一行是一个输出神经元的权重。参数量为 $n_{\text{in}}n_{\text{out}} + n_{\text{out}}$（权重加偏置；许多大模型的线性层不设偏置，只有 $n_{\text{in}}n_{\text{out}}$）。单个输入写成列向量时，输出形状为 $n_{\text{out}} \times 1$；$N$ 个样本按行堆叠成 $\mathbf{X} \in \mathbb{R}^{N \times n_{\text{in}}}$ 时写作 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T$，输出形状为 $N \times n_{\text{out}}$（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §3）。含偏置时它在数学上是仿射变换，工程上仍习惯叫线性层（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §2）。

本章的术语、符号与易混淆概念见 [第 4 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)，上一章见 [第 3 章：矩阵乘法](../chapter-03-matrix-multiplication/README.md)。

---

## 与前三章的衔接 (Where Chapters 1–3 Already Used It)

前三章已经多处用到线性层：[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 讲过下标约定、参数量、仿射本质与框架的存储布局，[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 讲过线性坍塌。本章在这些基础上展开：

| 前文位置 | 用到了什么 | 本章展开 |
| --- | --- | --- |
| [P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 概念入门 §2、[P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §2–§3 | 偏置让决策边界离开原点；只有线性组合不够，须接非线性激活；$\mathbf{w}\cdot\mathbf{x}+b=0$ 是超平面，整层写成 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$ | [P48](./48-add-bias-term-to-a-linear-layer.md) 概念入门 §1（偏置把边界平移 $\lvert b\rvert/\lVert\mathbf{w}\rVert$）；几何解释；[P49](./49-stack-two-linear-layers.md) AI 拓展 §3（什么能打断线性坍塌） |
| [神经元为什么这样计算](../ai-primers/neuron-forward-pass.md) | 加权求和、偏置、激活函数各管什么；XOR 说明为什么必须有激活函数 | [P48](./48-add-bias-term-to-a-linear-layer.md) Step 5、[P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §1（无偏置时同一射线上的点同号，深层 ReLU 网络也一样）；[P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §2（激活函数不属于线性层）；[P49](./49-stack-two-linear-layers.md) AI 拓展 §3 |
| [P1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) 概念入门 §3 | 参数由训练学出，超参数由人事先设定 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §2（设计一个线性层要定下哪些量） |
| [P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3 | Xavier 与 He 初始化的方差 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §1（PyTorch 默认初始化的方差只有 He 的 $1/6$） |
| [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §2 | 乘加 (MAC) 与 FLOPs | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §3（每个权重每个样本一次乘加，训练约 $6P$） |
| [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §3 | ReLU 的正齐次性 $\operatorname{ReLU}(c\,\mathbf{x}) = c\,\operatorname{ReLU}(\mathbf{x})$ | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §1（无偏置的 ReLU 网络整体正齐次） |
| [P5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §1 | L2 权重衰减 | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §4（偏置通常不做权重衰减） |
| [P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1 | 雅可比矩阵 $\mathbf{J}_F$ 与残差连接的 $\mathbf{I} + \mathbf{J}_F$ | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1（线性层的雅可比就是 $\mathbf{W}$，ReLU 层只是分段线性） |
| [P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5–§6 | Bias Trick 把偏置并入权重；一批输入经过一层：$\mathbf{Z}=\mathbf{X}\mathbf{W}^T+\mathbf{b}$ | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §2（常数特征代替偏置）；[P47](./47-compute-pre-activation-output-z-wx-plus-b.md)：手算前向传播 |
| [P21](../chapter-02-dot-product/21-dot-product-with-negative-weights.md) AI 拓展 §1 | 负权重只在输入非负时才总是起抑制作用 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md) AI 拓展 §1（热图画的是灵敏度，贡献还要乘上输入） |
| [P22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5 | 浮点求和顺序不同，结果可能在最后几位不同（批量不变性） | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §3（同一个前向在 FP32 与 BF16 下的结果） |
| [P23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3 | 线性自编码器学到 PCA 投影 | [P49](./49-stack-two-linear-layers.md) AI 拓展 §1（$3 \to 2 \to 3$ 就是线性自编码器的形状） |
| [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §1 | Softmax 只看 logit 之差，两类 Softmax 就是逻辑回归 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §4（两个 logit 的输出层只有 4 个有效参数） |
| [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §1、[P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1 | $\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V$ 三套投影；多头输出拼接后经 $\mathbf{W}_O$ 投影 | [P49](./49-stack-two-linear-layers.md) AI 拓展 §1（$\mathbf{W}_Q^T\mathbf{W}_K$ 的秩不超过每头维度 $d_k$）；[P50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §1（头数不影响参数量） |
| [反向传播入门](../ai-primers/backpropagation.md) §4.2 | 训练要保留各层激活，所以比推理占更多显存 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2（梯度与优化器状态：混合精度 Adam 约 16 字节/参数） |
| [P31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) Step 8 | 列和校验 $\mathbf{1}^T(\mathbf{A}\mathbf{B}) = (\mathbf{1}^T\mathbf{A})\mathbf{B}$ | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 7（用一次点积校验两个输出） |
| [P32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3 | 内侧维度是秩的瓶颈 $\operatorname{rank}(\mathbf{A}\mathbf{B}) \le n$ | [P49](./49-stack-two-linear-layers.md) Step 7–8（瓶颈在输入、输出两侧的限制与有效自由度） |
| [P34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) | $\mathbf{W}\mathbf{x}$ 的行/列视角，$3\text{D}\to 2\text{D}$ 降维与零空间，升维须配合激活函数 | [P47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 6–7（用乘积表做列视角与校验和验算）；[P49](./49-stack-two-linear-layers.md) Step 7（合并后的零空间）；几何解释 |
| [P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4 | 权重绑定：输出头复用词嵌入矩阵 | [P50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §2（绑定与不绑定时 GPT-2 small 的参数量） |
| [P37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) 概念入门 §2、[P37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) AI 拓展 §1 | 全零输入时输出由偏置决定；隐藏层权重为什么不能全零初始化 | [P48](./48-add-bias-term-to-a-linear-layer.md) AI 拓展 §3（输出层偏置初始化为先验的 log-odds）；[P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §1（`nn.Linear` 的默认初始化）；[P51](./51-visualize-weight-matrix-as-a-heatmap.md) AI 拓展 §3（热图中几行相同说明对称性未打破） |
| [P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) | 网络连线图到 $\mathbf{z}=\mathbf{W}\mathbf{x}+\mathbf{b}$ 的下标约定，参数量 $nm+m$，仿射本质，`nn.Linear` 与 Keras 的存储布局 | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md)：设计决定、偏置节点，以及参数量换算显存与计算量；[P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §2（框架实际执行的计算）；[P50](./50-count-total-parameters-in-a-linear-layer.md)（参数清单，推广到整个模型）；[P51](./51-visualize-weight-matrix-as-a-heatmap.md) 概念入门 §1（热图的行是输出、列是输入） |
| [P40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) | 输出 $i$ 只依赖 $\mathbf{W}$ 的第 $i$ 行；权重梯度 $\boldsymbol{\delta}\mathbf{x}^T$ 与输入梯度 $\mathbf{W}^T\boldsymbol{\delta}$ | [P46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §3（反向传播约是前向的 $2$ 倍计算量）；[P47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1（$\partial z_i/\partial W_{ij} = x_j$） |
| [P41](../chapter-03-matrix-multiplication/41-matrix-multiplication-as-feature-mixing.md) 概念入门 §3 | 权重大小只在输入同尺度时可比，Z-score 标准化 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md) AI 拓展 §2（画 $W_{ij}\sigma_j$ 而不是 $W_{ij}$） |
| [P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2、[P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §2 | 线性坍塌（含偏置的多层也坍塌为一层仿射变换）；合并 $\mathbf{W}_2\mathbf{W}_1$ 何时省算力；窄瓶颈只能表达低秩映射 | [P49](./49-stack-two-linear-layers.md)：$3 \to 2 \to 3$ 合并后秩至多为 $2$，输出平面与有效自由度；[P50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §1（前馈层占块参数的 $2/3$） |
| [P44](../chapter-03-matrix-multiplication/44-sparse-matrix-zero-weights.md) | 结构化剪枝删除整行、整列 | [P51](./51-visualize-weight-matrix-as-a-heatmap.md) Step 7（行范数与列范数） |
| [P45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1 | SVD 与 LoRA：$d\to r\to d$ 的窄瓶颈乘积秩不超过 $r$ | [P49](./49-stack-two-linear-layers.md) AI 拓展 §1（有意不加激活的低秩分解） |

---

## 本章小结 (Chapter Summary)

（待本章文章完成后补充，格式同[第 3 章小结](../chapter-03-matrix-multiplication/README.md#本章小结-chapter-summary)。）

---

## 知识图谱与学习路径 (Knowledge Graph & Learning Path)

（待本章文章完成后补充。）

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
