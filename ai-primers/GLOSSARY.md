# AI 背景知识术语表 (AI Primers Glossary)

收录只在 [AI 背景知识](./README.md) 中讲解、尚未出现在数学文章里的术语。每条只给出一两句定义，细节见“出处”中的文章；同时出现在数学文章里的术语（如偏置、卷积核、通道），收录在对应章节的术语表中。使用说明与翻译约定见 [术语表索引](../GLOSSARY.md)。

* [神经元 (Neurons)](#神经元-neurons)
* [反向传播与训练 (Backpropagation & Training)](#反向传播与训练-backpropagation--training)
* [卷积神经网络 (Convolutional Neural Networks)](#卷积神经网络-convolutional-neural-networks)
* [推理与生成 (Inference & Generation)](#推理与生成-inference--generation)
* [易混淆概念对照 (Commonly Confused Pairs)](#易混淆概念对照-commonly-confused-pairs)
* [保留英文的术语 (Terms Kept in English)](#保留英文的术语-terms-kept-in-english)

---

## 神经元 (Neurons)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 线性可分 (Linearly Separable) | 存在一条直线（高维中为一个超平面）把两类点分开；激活函数单调时，单个神经元只能处理线性可分的问题。 | [神经元][neuron] |
| XOR 问题 (XOR Problem) | 两个输入不同时输出 $1$、相同时输出 $0$；它不是线性可分的，加一个 ReLU 隐藏层即可解决。 | [神经元][neuron] |
| 折点 (Kink) | 分段线性函数改变斜率的位置；$\operatorname{ReLU}(\mathbf{w}\cdot\mathbf{x} + b)$ 的折点在 $\mathbf{w}\cdot\mathbf{x} = -b$ 处。 | [神经元][neuron] |
| 阶跃函数 (Step Function) | $z > 0$ 输出 $1$，否则输出 $0$。权重微调时输出通常不变，无法一点点地训练，因此被 Sigmoid 等平滑函数取代。 | [神经元][neuron] |
| 感知机 (Perceptron) | Rosenblatt 于 1958 年提出、用阶跃函数输出的单个神经元模型；单层感知机解决不了 XOR（Minsky & Papert, 1969）。 | [神经元][neuron] |
| 训练 (Training) | 从大量例子中反复微调权重与偏置，让模型的输出越来越接近正确答案。 | [神经元][neuron] |

## 反向传播与训练 (Backpropagation & Training)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 反向传播 (Backpropagation) | 从最终损失沿计算图倒推、利用链式法则复用下游误差以一遍算出全部参数梯度的算法。 | [反向传播][backprop] |
| 链式法则 (Chain Rule) | 复合函数求导规则，即相邻各步骤的局部变化率依次相乘。 | [反向传播][backprop] |
| 梯度下降 (Gradient Descent) | 沿梯度反方向小步更新参数 $\mathbf{W} \leftarrow \mathbf{W} - \eta\,\nabla_{\mathbf{W}}L$ 以降低损失的优化方法。 | [反向传播][backprop] |
| 梯度消失 (Vanishing Gradients) | 反向逐层连乘小于 $1$ 的局部导数使梯度指数衰减，导致浅层权重几乎无法更新的现象。 | [反向传播][backprop] |
| 激活检查点 (Activation Checkpointing) | 前向仅保存关键节点激活、反向时现场重算中间激活，以算力换显存的训练技巧。 | [反向传播][backprop] |

## 卷积神经网络 (Convolutional Neural Networks)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 层 (Layer) | 一组接收同一输入、并行计算的神经元（或卷积核），输出交给下一层；输入与输出之间的层叫隐藏层 (Hidden Layer)。 | [CNN][cnn] |
| 摊平 (Flatten) | 把多维张量按固定顺序排成一维向量，如 $224\times224\times3$ 的图片摊平为 $150{,}528$ 维。 | [CNN][cnn] |
| 步幅 (Stride) | 卷积核每次移动的格数 $s$；$s = 2$ 时输出边长约减半。 | [CNN][cnn] |
| 填充 (Padding) | 在输入四周补 $p$ 圈 $0$，输出边长为 $\lfloor(n + 2p - k)/s\rfloor + 1$；$s = 1$ 且 $p = (k-1)/2$ 时尺寸不变。 | [CNN][cnn] |
| 池化 (Pooling) | 无参数地缩小特征图，对每个通道分别进行；最大池化取块内最大值，平均池化取平均值。 | [CNN][cnn] |
| 全局平均池化 (Global Average Pooling, GAP) | 把每张特征图平均成一个数，$C$ 张特征图变为 $C$ 维向量，与图案的位置无关。 | [CNN][cnn] |
| 感受野 (Receptive Field) | 一个输出值所依赖的原始输入区域；叠 $L$ 层 $k\times k$、步幅为 $1$ 的卷积，感受野边长为 $1 + L(k-1)$。 | [CNN][cnn] |
| 平移等变 (Translation Equivariance) | 输入平移，输出跟着平移；卷积层具有这一性质（步幅大于 $1$ 或池化时只近似成立）。 | [CNN][cnn] |
| 归纳偏置 (Inductive Bias) | 模型结构中事先内置的假设，如 CNN 的“图案是局部的”；它使模型在数据较少时也能学得好。 | [CNN][cnn] |

## 推理与生成 (Inference & Generation)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 推理 (Inference) | 用训练好的固定权重对新输入做前向传播；大语言模型的推理是逐个生成 token 的循环。 | [推理][inference] |
| 自回归生成 (Autoregressive Generation) | 按 $P(x_1, \dots, x_T) = \prod_t P(x_t \mid x_{<t})$ 每步生成一个 token，并把它接到输入末尾作为下一步的条件。 | [推理][inference] |
| 解码策略 (Decoding Strategy) | 从模型给出的下一个 token 的分布中选出 token 的规则，如贪心解码、温度加截断采样、束搜索；不改变模型本身。 | [推理][inference] |
| 贪心解码 (Greedy Decoding) | 每步选概率最大的 token；结果确定，但容易生成平淡、重复的文本。 | [推理][inference] |
| 核采样 (Nucleus Sampling) | 又称 Top-p 采样：按概率从大到小累加，保留累计概率首次达到 $p$ 的那些 token，重新归一化后抽样。 | [推理][inference] |
| 束搜索 (Beam Search) | 每步保留总对数概率最高的 $b$ 条候选序列；适合翻译等答案由输入决定的任务，用于开放式续写时容易重复。 | [推理][inference] |
| 滑动窗口注意力 (Sliding Window Attention) | 每个位置只关注最近 $W$ 个 token，KV Cache 最多保存 $W$ 个位置。 | [推理][inference] |
| 前缀缓存 (Prefix Caching) | 一段前缀的 K、V 只取决于前缀本身，多个请求共用的前缀可直接复用其 KV Cache，跳过这部分 Prefill。 | [推理][inference] |
| 分离式部署 (Prefill/Decode Disaggregation) | 把计算受限的 Prefill 与内存受限的 Decode 放到不同的 GPU 上，中间传递 KV Cache。 | [推理][inference] |
| 投机解码 (Speculative Decoding) | 草稿模型先猜 $\gamma$ 个 token，目标模型一次前向传播验证；按接受规则，输出分布与目标模型逐个采样相同。 | [推理][inference] |
| 接受率 (Acceptance Rate) | 草稿 token 被接受的概率 $\alpha = \sum_x \min(p(x), q(x))$；每轮期望产出 $(1 - \alpha^{\gamma+1})/(1 - \alpha)$ 个 token。 | [推理][inference] |
| 测试时计算 (Test-Time Compute) | 推理时多花计算来提高准确率，如推理模型在回答前先生成大量思考 token。 | [推理][inference] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 示意图中的层 vs. 代码中的层 | 示意图把一层画成一列神经元节点，参数却在连进这一列的连线上；代码中的一层（如 `nn.Linear`）就是这些连线加偏置，所以输入层不算一层。 | [CNN][cnn] |
| 层 vs. 通道 vs. 图层 | 层是网络结构，通道是数据在每个位置上的分量（如 R、G、B）；图层是图像编辑软件的概念，深度学习中一般不用。 | [CNN][cnn] |
| 平移等变 vs. 平移不变 | 等变是输入平移、输出跟着平移（卷积层），不变是输入平移、输出不变（分类结果）。CNN 靠池化，尤其是全局平均池化，从等变得到近似的不变。 | [CNN][cnn] |
| 反向传播 vs. 优化器更新 | 反向传播（`loss.backward()`）只计算梯度；优化器（`optimizer.step()`）才用梯度修改权重。 | [反向传播][backprop] |
| 推理 (Inference) vs. 推理 (Reasoning) | 前者指运行训练好的模型；后者指模型分步思考的能力。推理模型在推理时先生成大量思考 token，所以更费推理算力。 | [推理][inference] |
| KV Cache vs. 前缀缓存 | KV Cache 在一个请求内部复用已生成 token 的 K、V；前缀缓存在不同请求之间复用相同前缀的 KV Cache。 | [推理][inference] |
| 只量化权重 vs. 权重与激活都量化 | 前者减少读取量，帮助内存受限的 Decode；后者让 Tensor Core 直接做低精度乘法，帮助计算受限的 Prefill。 | [推理][inference] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| zero_grad | 训练步前清空 `.grad` 缓存的调用；PyTorch 默认将多次 `.backward()` 的梯度累加。 | [反向传播][backprop] |
| Top-k / Min-p | 两种截断采样：Top-k 只保留概率最大的 $k$ 个 token，Min-p 只保留概率不低于 $p_{\min}\cdot\max_i p_i$ 的 token，截断后都要重新归一化。 | [推理][inference] |
| TTFT / TPOT | 首个 token 的等待时间 / 之后每个输出 token 的平均间隔；前者主要由 Prefill 决定，后者由 Decode 步决定。 | [推理][inference] |
| PagedAttention | vLLM 的 KV Cache 管理方式：切成固定大小的块按需分配，各块在显存中不必相连。 | [推理][inference] |
| MXFP4 / NVFP4 | 两种 4 位浮点格式：前者每 $32$ 个数共用一个 $2$ 的幂缩放系数，后者每 $16$ 个数共用一个 FP8 缩放系数。 | [推理][inference] |

---

[backprop]: ./backpropagation.md
[cnn]: ./convolutional-neural-networks.md
[inference]: ./llm-inference.md
[neuron]: ./neuron-forward-pass.md
