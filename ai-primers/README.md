# AI 背景知识 (AI Primers)

本目录存放 **AI 概念的背景介绍**，与各章的数学文章分开：

* **数学文章**（`chapter-NN-.../`）：每篇是一道编号的练习 (Problem N)，讲一个数学概念，并联系到 AI；
* **AI 背景知识**（本目录）：不编号，专门解释数学文章中提到、但没有展开的 AI 概念（网络结构、训练与推理机制等），方便读者在需要时查阅。

本目录的术语见 [AI 背景知识术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)。

---

## 文章索引 (Index)

| 文章 | 内容 | 建议先读 |
| --- | --- | --- |
| [神经元为什么这样计算](./neuron-forward-pass.md) | 零基础入门：用“判断学生能否通过”和“楼梯灯”两个例子，从零设计一个神经元，理解 $a = \sigma(\mathbf{w}\cdot\mathbf{x} + b)$ 中加权求和、偏置与激活函数为什么缺一不可 | 无需前置知识 |
| [反向传播入门](./backpropagation.md) | 零基础入门：用两层数字小网络手算“前向 → 算损失 → 链式法则倒推梯度 → 更新权重”，看懂 ReLU 阀门、$\mathbf{W}^T$、显存占用与残差通道 | [神经元为什么这样计算](./neuron-forward-pass.md)、[P35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) |
| [卷积神经网络入门](./convolutional-neural-networks.md) | 层、通道、全连接层与权重数、卷积核的滑动点积、步幅与填充、池化、感受野、完整 CNN 的形状变化与代表模型 | [P10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)、[P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)、[P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) |
| [大模型推理入门](./llm-inference.md) | 推理与训练的区别；自回归生成与解码策略（温度、Top-k/Top-p/Min-p、束搜索）；KV Cache 省掉什么、有多大、怎样压缩；用读多少字节估算生成速度（Prefill/Decode、TTFT/TPOT）；量化、批处理与显存管理、投机解码、MoE；2017–2026 年的发展简史与趋势 | [P29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)、[P30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md)、[P38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) |
