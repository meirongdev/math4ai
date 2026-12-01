# 数学对照：*Build a Large Language Model (From Scratch)* (Math Map)

[*Build a Large Language Model (From Scratch)*](https://github.com/rasbt/LLMs-from-scratch)（Sebastian Raschka，Manning，2024）用 PyTorch 从零实现一个 GPT-2 规模的模型：文本处理、注意力、模型结构、预训练、分类微调与指令微调。全书以代码为主，用到的数学集中在三处：**矩阵与张量形状**、**点积注意力与 Softmax**、**交叉熵损失与训练**。

本文按书的章节列出每一部分用到的数学，以及本仓库在哪里讲。覆盖程度分三档：

- ✅ **已覆盖**：本仓库有完整的讲解与算例。
- ◐ **部分覆盖**：提到或用到，但没有系统展开。
- ✗ **未覆盖**：本仓库目前没有，书中会在代码层面讲解。

书的内容按 Manning 2024 年英文版的章节写；本仓库的位置写到 Problem 和小节，更新文章时需同步本表（见本文末尾“维护说明”）。

---

## 总览 (Overview)

| 书的章节 | 主要用到的数学 | 覆盖 | 读书前建议先读 |
| --- | --- | --- | --- |
| 第 1 章 理解大语言模型 | 无 | — | — |
| 第 2 章 处理文本数据 | 嵌入查表、向量相加、张量形状 | ✅ | [P13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §2、[P32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §3 |
| 第 3 章 实现注意力机制 | 点积、Softmax、矩阵乘法、$1/\sqrt{d_k}$ 缩放、因果掩码、多头拆分 | ✅ | [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)、[P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)、[P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md)、[P31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) |
| 第 4 章 从零实现 GPT 模型 | LayerNorm、GELU、前馈层形状、残差连接、参数量 | ✅ | [P6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md) AI 拓展 §2、[P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1、[P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) |
| 第 5 章 在无标注数据上预训练 | 交叉熵、困惑度、优化器、温度与 top-k 采样 | ◐ | [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)、[反向传播入门](../ai-primers/backpropagation.md) |
| 第 6 章 分类微调 | 分类头、Softmax 与 argmax、准确率 | ✅ | [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) |
| 第 7 章 指令微调 | 损失掩码 | ◐ | [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)（掩码） |
| 附录 A PyTorch 入门 | 张量、计算图、自动求导、训练循环 | ✅ | [反向传播入门](../ai-primers/backpropagation.md)、[P40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) |
| 附录 D 训练循环增强 | 学习率预热、余弦衰减、梯度裁剪 | ◐ | [P5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §2 |
| 附录 E LoRA | 低秩分解、零初始化 | ✅ | [P45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1 |

---

## 第 2 章 处理文本数据 (Working with Text Data)

分词与 BPE 是文本处理，不涉及数学。从 token ID 到向量这一步才用到线性代数。

| 书中内容 | 用到的数学 | 本仓库 | 覆盖 |
| --- | --- | --- | --- |
| Token 嵌入层 (`nn.Embedding`) | 查表等于 One-Hot 向量乘嵌入矩阵，取出第 $k$ 行 | [P13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §2 | ✅ |
| 位置嵌入与 token 嵌入相加 | 逐元素相加；相加与拼接的区别 | [P2](../chapter-01-vector-foundations/02-vector-addition-combining-signals.md)、[P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §3 | ✅ |
| 批次张量 `(B, T, d)` | 张量与形状；三维张量的批量矩阵乘法 | [P1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) AI 拓展 §2、[P32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §3 | ✅ |

---

## 第 3 章 实现注意力机制 (Coding Attention Mechanisms)

本章是本仓库覆盖最完整的部分，第 2、3 章的大多数文章都在为它铺路。

| 书中内容 | 用到的数学 | 本仓库 | 覆盖 |
| --- | --- | --- | --- |
| 简化自注意力：用点积算注意力分数 | 点积的定义与几何意义；点积作为相似度 | [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)、[P17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §1–§2 | ✅ |
| 把分数归一化成注意力权重 | Softmax 的定义、饱和与只看相对大小 | [P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2、[P17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §2 | ✅ |
| 上下文向量 = 注意力权重对输入的加权和 | 凸组合（权重非负、和为 $1$） | [P27](../chapter-02-dot-product/27-weighted-voting-3-inputs-3-weights.md) 概念入门 §2、[P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) 概念入门 §2 | ✅ |
| 可训练的 $\mathbf{W}_q, \mathbf{W}_k, \mathbf{W}_v$ | 矩阵乘法、批量 `X @ W`、`nn.Linear` 的权重布局 | [P31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)、[P38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md)、[P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1 | ✅ |
| 除以 $\sqrt{d_k}$ 的缩放点积注意力 | 点积方差随维度增长；缩放点积不等于余弦 | [P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2、[P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) 概念入门 §2、[P7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) AI 拓展 §2 | ✅ |
| 因果注意力：用 $-\infty$ 遮住未来位置 | 掩码要在 Softmax 之前加 $-\infty$，乘 $0$ 不行 | [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §2、[P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2 | ✅ |
| 对注意力权重做 Dropout | 随机置零与 $1/(1-p)$ 补偿缩放 | [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §1、[P28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §2 | ✅ |
| 多头注意力：拆头、`view`、`transpose`、输出投影 | 子空间拆分、各头独立 Softmax、$\mathbf{W}_O$ | [P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md)、[P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §3、[P33](../chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md) AI 拓展 §2 | ✅ |
| `attn_weights @ values` | 注意力输出 $\mathbf{P}\mathbf{V}$ 是外积之和 | [P45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §2 | ✅ |

延伸：书的正文没有展开的 KV Cache、MQA/GQA 与 QK-Norm，见 [P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §2 与 [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §3。

---

## 第 4 章 从零实现 GPT 模型 (Implementing a GPT Model from Scratch)

| 书中内容 | 用到的数学 | 本仓库 | 覆盖 |
| --- | --- | --- | --- |
| LayerNorm：减均值、除以标准差，再乘 `scale` 加 `shift` | 均值、方差与标准差；LayerNorm / RMSNorm / BatchNorm 的区别；$\epsilon$ 防止除以零 | [P6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md) 概念入门 §2、[P6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md) AI 拓展 §2 | ✅ |
| LayerNorm 用有偏方差（除以 $n$，`unbiased=False`） | 除以 $n$ 与除以 $n-1$ 的区别 | [P19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md) AI 拓展 §2（协方差定义处的一句说明） | ◐ |
| GELU 激活函数 | $\operatorname{GELU}(z) = z\,\Phi(z)$；为什么需要非线性 | [P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §2、[P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §2 | ◐（书中用的 tanh 近似式本仓库没有） |
| 前馈层：$d \to 4d \to d$ | 两层矩阵乘法的形状追踪；没有激活时会线性坍塌 | [P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) | ✅ |
| 残差连接 (shortcut connections) | $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$，梯度多一条 $\mathbf{I}$ 直通路；梯度消失 | [P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1、[P36](../chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md)、[反向传播入门](../ai-primers/backpropagation.md) §4.3 | ✅ |
| Transformer 块（Pre-LN 串联） | $\mathbf{h} = \mathbf{x} + \operatorname{Attn}(\operatorname{LN}(\mathbf{x}))$，$\mathbf{x}' = \mathbf{h} + \operatorname{MLP}(\operatorname{LN}(\mathbf{h}))$ | [P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1 | ✅ |
| 参数量统计与权重绑定（约 1.63 亿 vs. 1.24 亿） | 线性层参数量 $nm + m$；输出头复用嵌入矩阵 | [P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §3、[P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4、[P50](../chapter-04-linear-layers/50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §2（逐项清单：两个数分别来自绑定与不绑定输出头） | ✅ |
| 模型占用的内存 | 参数个数 × 每个数的字节数 | [P38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1、[P46](../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2（训练还要存梯度与优化器状态） | ✅ |
| 贪心解码：取概率最大的 token | Softmax 后取 argmax | [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §1 | ✅ |
| 权重初始化 | 初始化尺度与方差 | [P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §3、[P37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) AI 拓展 §1 | ✅ |

---

## 第 5 章 在无标注数据上预训练 (Pretraining on Unlabeled Data)

本仓库的缺口主要在这一章：概率分布与采样、语言模型损失、优化器。

| 书中内容 | 用到的数学 | 本仓库 | 覆盖 |
| --- | --- | --- | --- |
| 文本生成损失：交叉熵 | 交叉熵与 Softmax 的梯度 $\mathbf{p} - \mathbf{y}$ | [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §3、[P20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3 | ◐ |
| 交叉熵 = 正确 token 概率的负对数，按所有 token 取平均 | 对数、负对数似然；把 `(B, T, V)` 展平成 `(B·T, V)` | [P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) 概念入门 §2（指数与自然对数）、[P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §3（log-odds）、[P33](../chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md) | ◐ |
| 困惑度 (perplexity) $= e^{\text{loss}}$ | 指数与对数互逆；“等效候选数”的含义 | — | ✗ |
| 训练循环：前向、反向、更新 | 链式法则、反向传播、梯度下降 | [反向传播入门](../ai-primers/backpropagation.md)、[P40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md)、[P38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §2 | ✅ |
| AdamW 优化器 | 动量、自适应学习率、解耦的权重衰减 | [P5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §1（L2 权重衰减） | ◐ |
| 温度缩放 (temperature scaling) | logits 除以温度再 Softmax，分布变尖或变平 | [P20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3、[P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §5 | ✅ |
| Top-k 采样与按概率抽样 (`torch.multinomial`) | 类别分布、按概率抽样、截断后重新归一化 | [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)（只提到采样解码） | ✗ |
| 加载 OpenAI 的 GPT-2 权重 | 形状对齐、权重矩阵的转置 | [P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md)、[P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1 | ✅ |

---

## 第 6 章 分类微调 (Fine-tuning for Classification)

| 书中内容 | 用到的数学 | 本仓库 | 覆盖 |
| --- | --- | --- | --- |
| 把输出头换成 $d \to 2$ 的线性层 | 线性层就是一组神经元的点积 | [P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md)、[P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) 概念入门 §1 | ✅ |
| 取最后一个 token 的输出做分类 | 因果注意力下只有最后一个位置看到了全句 | [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2 | ✅ |
| 分类损失与准确率 | 两类 Softmax、交叉熵、argmax | [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) | ✅ |
| 只训练最后几层 | 冻结参数时梯度如何流动 | [反向传播入门](../ai-primers/backpropagation.md)、[P40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) | ◐ |

---

## 第 7 章 指令微调 (Fine-tuning to Follow Instructions)

本章主要是数据格式与工程流程。唯一的数学点是**损失掩码**：把填充位置的目标设为 `-100`（`ignore_index`），这些位置不参与交叉熵的平均。思路与注意力掩码相同，都是“让某些位置不起作用”，见 [P4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §2 与 [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2；损失本身见第 5 章一行。

---

## 附录 (Appendices)

| 书中内容 | 用到的数学 | 本仓库 | 覆盖 |
| --- | --- | --- | --- |
| 附录 A：张量与形状 | 标量、向量、矩阵、张量；`(1,1)`、`(1,)` 与 `()` | [P1](../chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md) AI 拓展 §2、[P33](../chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md) AI 拓展 §2 | ✅ |
| 附录 A：计算图与自动求导 | 链式法则、$\boldsymbol{\delta}\mathbf{x}^T$ 与 $\mathbf{W}^T\boldsymbol{\delta}$ | [反向传播入门](../ai-primers/backpropagation.md)、[P40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md)、[P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) 概念入门 §2 | ✅ |
| 附录 A：GPU 训练 | 为什么批量矩阵乘法在 GPU 上快 | [P38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1 | ✅ |
| 附录 D：学习率预热与余弦衰减 | 学习率随步数变化的函数 | — | ✗ |
| 附录 D：梯度裁剪 | 按范数缩放梯度 | [P5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md) AI 拓展 §2 | ✅ |
| 附录 E：LoRA | $\Delta\mathbf{W} = \mathbf{B}\mathbf{A}$ 低秩分解、可训练参数量、$\mathbf{B} = 0$ 初始化、合并回 $\mathbf{W}$ | [P45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1、[P37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) AI 拓展 §1、[P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) | ✅ |

---

## 缺口与补充计划 (Gaps)

按对读这本书的影响从大到小：

1. **概率与采样**：Softmax 输出作为类别分布、温度、top-k、按概率抽样（第 5 章生成文本）。
2. **语言模型的损失**：交叉熵 = 负对数似然、按 token 平均、困惑度（第 5–7 章）。
3. **优化器**：SGD、动量、Adam/AdamW，以及学习率预热与余弦衰减（第 5 章、附录 D）。
4. **GELU 的 tanh 近似式**（第 4 章）：影响很小，书中会直接给出公式。

前三项适合写成 [AI 背景知识](../ai-primers/README.md)，写好后把上表对应行改为 ✅。

---

## 建议阅读路径 (Suggested Path)

只想尽快读这本书时，按书的进度读下面这些文章即可：

1. **读第 3 章之前**：[P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)（点积）→ [P15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) AI 拓展 §2（Softmax 与 $1/\sqrt{d_k}$）→ [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)（注意力分数）→ [P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md)（多头）→ [P31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)（矩阵乘法）→ [P32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §3 与 [P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §3（三维张量与转置）。
2. **读第 4 章之前**：[P6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md) AI 拓展 §2（LayerNorm）→ [P14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1（残差与 Pre-LN）→ [P18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §2（GELU）→ [P42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md)（前馈层形状）→ [P39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 与 [P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4（参数量与权重绑定）。
3. **读第 5 章之前**：[反向传播入门](../ai-primers/backpropagation.md) → [P24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)（Softmax 与交叉熵）→ [P20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3（温度）→ [P5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)（权重衰减与梯度裁剪）。
4. **读附录 E 之前**：[P45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md)。

---

## 维护说明 (Maintenance)

- 新文章填补了上面的缺口时，把对应行的“覆盖”改为 ✅，并在“本仓库”一列加上链接。
- 本表引用的小节如果改了编号或内容，同步修改本表；`python3 scripts/check.py --refs reading-guides/` 会列出每处引用实际指向的标题。
