# AI 背景知识术语表 (AI Primers Glossary)

收录只在 [AI 背景知识](./README.md) 中讲解、尚未出现在数学文章里的术语。每条只给出一两句定义，细节见“出处”中的文章；同时出现在数学文章里的术语（如偏置、卷积核、通道），收录在对应章节的术语表中。使用说明与翻译约定见 [术语表索引](../GLOSSARY.md)。

* [神经元 (Neurons)](#神经元-neurons)
* [反向传播与训练 (Backpropagation & Training)](#反向传播与训练-backpropagation--training)
* [卷积神经网络 (Convolutional Neural Networks)](#卷积神经网络-convolutional-neural-networks)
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

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 示意图中的层 vs. 代码中的层 | 示意图把一层画成一列神经元节点，参数却在连进这一列的连线上；代码中的一层（如 `nn.Linear`）就是这些连线加偏置，所以输入层不算一层。 | [CNN][cnn] |
| 层 vs. 通道 vs. 图层 | 层是网络结构，通道是数据在每个位置上的分量（如 R、G、B）；图层是图像编辑软件的概念，深度学习中一般不用。 | [CNN][cnn] |
| 平移等变 vs. 平移不变 | 等变是输入平移、输出跟着平移（卷积层），不变是输入平移、输出不变（分类结果）。CNN 靠池化，尤其是全局平均池化，从等变得到近似的不变。 | [CNN][cnn] |
| 反向传播 vs. 优化器更新 | 反向传播（`loss.backward()`）只计算梯度；优化器（`optimizer.step()`）才用梯度修改权重。 | [反向传播][backprop] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| zero_grad | 训练步前清空 `.grad` 缓存的调用；PyTorch 默认将多次 `.backward()` 的梯度累加。 | [反向传播][backprop] |

---

[backprop]: ./backpropagation.md
[cnn]: ./convolutional-neural-networks.md
[neuron]: ./neuron-forward-pass.md
