# 原题勘误记录 (Source Problem Errata)

本仓库的每篇 Problem 文章，都是根据一道外部的英文练习题改写的。读者看不到原题，所以**文章只呈现正确的内容**：直接给出正确的计算与表述，不引用原题，也不指出原题的错误。

本文件供维护者使用，记录写作时在原题中发现的错误与不严谨之处，以及文章中给出正确内容的位置。

**维护约定**：

* 新增文章时，重新计算原题中的每一个数值，并核对其中的结论与 AI 例子；
* 发现问题时，在本文件对应的 Problem 下追加一条，**不要写进文章**；
* Problem 1–12 的正文中没有留下与原题的对照，因此这里没有收录。

---

## Problem 13：标准基向量与坐标表示

文章：[13-identify-basis-vectors-in-2d-space.md](./chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | 权重矩阵学习新的基向量 | 不严谨。$\mathbf{W}\hat{\mathbf{e}}_j = \mathbf{W}_{:,j}$，权重矩阵的各列是标准基向量的像；只有方阵且可逆时，各列才严格构成基底，而且学到的列通常不是标准正交的 | AI 拓展 §3，核心要点 |

## Problem 16：两个二维向量的点积

文章：[16-compute-dot-product-of-two-2d-vectors.md](./chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “determines the neuron’s activation strength” | 不严谨。点积加上偏置得到预激活值 $z$；$z$ 经过激活函数 $\sigma(z)$ 后才是激活强度 | AI 拓展 §1 |
| Key Takeaway | “inside every artificial neuron” | 范围过宽。指的是全连接层、卷积层中的标准神经元 | AI 拓展 §1 |

## Problem 17：把点积理解为相似度

文章：[17-interpret-dot-product-as-similarity.md](./chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 2 | Pair 2 $(-3, 1)$ & $(1, 3)$：“Vectors point in quite different directions. Large angle → low or negative dot product.” | **错误**。$(-3) \times 1 + 1 \times 3 = 0$，两者恰好正交：$(-3, 1)$ 是 $(1, 3)$ 逆时针旋转 $90^\circ$ 的结果 | Step 2 |
| Step 4 | “Ranking by similarity: Pair 1 > Pair 2 > Pair 3.” | **错误**。应为 Pair 1 ($\cos\theta \approx 0.923$) > Pair 2 = Pair 3 ($\cos\theta = 0$)。而且即使按原题的设想，Pair 2 的点积为负，它也应排在点积为 $0$ 的 Pair 3 之后，原题的排序与它自己的 Step 2 也矛盾 | Step 4；Step 5 补充了真正的钝角例子 $(-3, -1)$ & $(1, 3)$ |
| Key Takeaway | “zero means no relationship” | 不严谨。$\cos\theta = 0$ 只说明在该表示空间中没有线性对齐，不等于统计上独立或语义上无关 | AI 拓展 §3 |
| Key Takeaway | “negative means opposing” | 不严谨。几何上是方向大致相反；在词嵌入中，反义词（如 *hot* 与 *cold*）的余弦相似度通常为正 | AI 拓展 §4 |
| 核心概念 | “how dot product magnitude relates to vector alignment” | 不严谨。只有在长度相同或可比时，点积的大小才反映方向的一致程度；比较程度时应使用余弦相似度 | 概念入门 §1，AI 拓展 §1 |

## Problem 18：单个神经元中的点积

文章：[18-dot-product-in-a-single-neuron.md](./chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “σ(-0.2) = 1/(1 + e^(0.2)) = 1/1.2214 ≈ 0.4502” | **笔误**。分母漏掉了 $1 +$：应为 $1/(1 + 1.2214) = 1/2.2214 \approx 0.4502$。$1/1.2214 \approx 0.8187$ 是 $e^{-0.2}$，即几率 (odds)，不是 Sigmoid 的输出 | Step 4；AI 拓展 §3、§7 把“漏掉分母中的 $1$”作为一般的易错点讲解 |
| Step 5 | “slightly below 0.5, so weakly ‘off’” | 不严谨。Sigmoid 输出连续值，没有严格的“开/关”；$0.5$ 对应 $z = 0$（决策边界），$0.45$ 表示输入落在边界负侧且离边界很近 | Step 5，AI 拓展 §3 |
| Key Takeaway | “Every neuron computes a dot product of its inputs with its weights, adds bias, then applies an activation function.” | 范围过宽。对 MLP、CNN 中的标准神经元成立；但不少现代大模型的线性层没有偏置（如 PaLM、LLaMA），Q/K/V 投影与输出层的 logits 之后也不直接接激活函数 | AI 拓展 §5 |

## Problem 19：点积为零：正交的输入

文章：[19-zero-dot-product-orthogonal-inputs.md](./chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 2 | “They share no directional component.” | 不严谨。准确的说法是彼此方向上的投影为 $0$：$\operatorname{comp}_{\mathbf{b}}(\mathbf{a}) = \operatorname{comp}_{\mathbf{a}}(\mathbf{b}) = 0$。它不等于“没有共同的非零坐标”：$[2.4, 3.2]$ 与 $[-2.4, 1.8]$ 在 $x$、$y$ 上都不为 $0$，但二者正交 | 概念入门 §3，Step 2、Step 5 |
| Step 4 | “The Pythagorean theorem holds when vectors are orthogonal.” | 不完整。由 $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \lVert\mathbf{b}\rVert^2$，对两个向量，等式成立**当且仅当**二者正交；不正交时 $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = 25 + 24\cos\theta \ne 25$。另外，本题沿坐标轴，验证几乎就是 L2 范数的定义本身，不沿坐标轴的例子更能说明问题 | 概念入门 §2，Step 4–6 |
| Key Takeaway | “When the dot product is zero, inputs provide completely independent information.” | **错误**。点积为 $0$ 只表示没有线性重叠，不等于统计独立。对特征列而言，中心化之后正交才等价于不相关：One-Hot 的两列 $[1,0,1,0]$ 与 $[0,1,0,1]$ 正交，但相关系数为 $-1$，完全冗余；不相关也不等于独立：$\mathbf{x} = [-1, 0, 1]$ 与 $\mathbf{y} = \mathbf{x}^2$ 不相关，却完全依赖 | AI 拓展 §2，核心要点 |
| Key Takeaway | “Neural networks benefit from orthogonal features because each carries unique, non-redundant signal.” | 夸大。正交（去相关）特征的确切好处：线性模型的各个权重互不耦合（每个权重就是投影系数），优化条件更好。但神经网络并不要求输入特征正交：真实特征通常相关（如图像相邻像素，CNN 正是利用这种局部相关性），常规的 Z-score 标准化也不去相关；“不重复”只在线性意义下成立 | AI 拓展 §4，核心要点 |

## Problem 20：点积最大：平行的输入

文章：[20-maximum-dot-product-parallel-inputs.md](./chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “The dot product equals the product of magnitudes when vectors are perfectly aligned.” | 不完整。应为“当且仅当”：由柯西-施瓦茨不等式 $\lvert\mathbf{a}\cdot\mathbf{b}\rvert \le \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$，$\mathbf{a}\cdot\mathbf{b} = \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$ 当且仅当两者同向（或其中有零向量）。正是这个“仅当”说明了同向时点积最大；原题只验证了 $\theta = 0^\circ$ 时的一个值，没有说明它为什么是最大值 | 概念入门 §2，Step 4 |
| Key Takeaway | “Parallel vectors produce the maximum dot product for given magnitudes.” | 不严谨。平行（共线）也包括反向，反向时点积取**最小值** $-\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$（本题为 $-15$）。最大值对应的是同向；题目陈述注明了 “same direction”，核心要点中却省略了 | 概念入门 §1，Step 4–5，核心要点 |
| Key Takeaway | “the strongest activation occurs when the input perfectly matches the weight pattern” | 不严谨。只在比较长度相同的输入、且激活函数单调不减（如 ReLU、Sigmoid）时成立：长度为 $r$ 的输入中，$\mathbf{w}\cdot\mathbf{x}$ 在 $\mathbf{x} = r\hat{\mathbf{w}}$ 处最大，“匹配”指方向一致，不是 $\mathbf{x} = \mathbf{w}$。长度不固定时，更长但方向较差的输入得分更高：$\mathbf{w} = [3, 0]$ 时，$[6, 8]$ 的点积 $18$ 大于同向的 $[5, 0]$ 的 $15$ | AI 拓展 §1，核心要点 |
| Key Takeaway | “the neuron acts as a feature detector” | 夸大。这是有用的直觉，对第一层类似边缘检测器的单元大体成立；但深层神经元常常是多义的（同一个神经元对多种互不相关的输入都有强响应），特征方向也不一定与单个神经元对齐 | AI 拓展 §1，核心要点 |

## Problem 21：负权重下的点积

文章：[21-dot-product-with-negative-weights.md](./chapter-02-dot-product/21-dot-product-with-negative-weights.md)

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “θ = arccos(-0.992) ≈ 172.9°” | 数值前后不一致。按舍入后的 $-0.992$ 计算，$\arccos(-0.992) \approx 172.75^\circ$；$172.9^\circ$ 来自未舍入的 $\cos\theta = -8/\sqrt{65} \approx -0.99228$（准确值 $\theta \approx 172.87^\circ$）。夹角接近 $180^\circ$ 时，余弦的舍入误差被放大约 $1/\sin\theta \approx 8$ 倍，应保留更多位数，或用 $\operatorname{atan2}(\det, \text{点积}) = \operatorname{atan2}(1, -8)$ | Step 3，AI 拓展 §6 |
| 核心概念 | “How negative weights flip the sign of the dot product” | 不严谨。单个负权重只翻转它自己那一项；只有把整个权重向量取反（$\mathbf{w} \to -\mathbf{w}$），点积才恰好变号。本题点积为负，是因为输入全为正、权重全为负，每一项都为负。反例：同样的 $\mathbf{w}$ 遇上 $\mathbf{x} = [-3, -2]$，点积为 $+8$；$\mathbf{w} = [-2, 4]$ 含负权重，与 $[3, 2]$ 的点积为 $+2$ | 概念入门 §1–§2，Step 5 |
| Key Takeaway | “Negative weights create inhibitory connections.” | 有条件。负权重只在输入非负时（ReLU 之后的激活值、像素强度）才总是拉低 $z$；输入可为负时（Z-score 标准化后的特征、tanh 或 LayerNorm 的输出），负权重乘负输入反而推高 $z$。“抑制性连接”是借自生物学的类比：生物神经元大体遵循戴尔原则，人工神经元的输出权重可正可负，训练中也会变号 | AI 拓展 §1 |
| Key Takeaway | “When the dot product is negative, the neuron's response is suppressed.” | 不完整。输出取决于 $z = \mathbf{w}\cdot\mathbf{x} + b$ 与激活函数：$b > 8$ 时本题 $z > 0$；ReLU、GELU、Sigmoid 的输出接近 $0$，tanh 的输出却接近 $-1$，是强烈的负信号；作为输出层 logit，$z = -8$ 表示很有把握地判为负类，并非“没有响应” | AI 拓展 §2 |
| Key Takeaway | “This is how neural networks learn to ignore or penalize certain input patterns.” | “ignore” 有误。忽略一个输入对应的是零权重（或输入变化与 $\mathbf{w}$ 正交），此时输入不影响 $z$；负权重恰恰是在使用这个输入（$x_i$ 每增加 $1$，$z$ 变化 $w_i$），把它当作反向证据。另外，特征相关时，单个权重的符号不一定反映该特征单独的作用方向 | AI 拓展 §3 |

## Problem 22：对一批输入计算点积

文章：[22-batch-dot-product-across-four-inputs.md](./chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md)

四个点积 $3.1$、$2.4$、$-2.0$、$1.7$ 均正确，问题都在核心要点的表述上。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “Each input in the batch independently undergoes the same dot product with the shared weight vector” | 不完整。对线性层的前向计算成立：$z_i$ 只依赖 $\mathbf{x}_i$。但训练时共享的 $\mathbf{w}$ 只得到一个梯度 $\frac{1}{N}\mathbf{X}^T\mathbf{e}$，它是整批样本按误差加权的和；训练模式下的 Batch Normalization 用批统计量做标准化，同一个样本 $\mathbf{x}_1$ 在三种不同的批中分别得到 $0.914$、$1.225$、$1.0$；浮点实现中，结果的最后几位还可能随批大小变化（批量不变性） | 概念入门 §2，AI 拓展 §2、§3、§5，核心要点 |
| Key Takeaway | “this is the basis of efficient GPU-parallel computation” | 不严谨。样本互不依赖让计算可以并行，但一次点积内部本来就能并行（乘法同时做、求和按二叉树归约）。批量在 GPU 上快，主要是因为共享的 $\mathbf{w}$ 只读一次就能用 $N$ 次，算术强度随 $N$ 增长；只处理一个样本的矩阵乘向量通常受限于显存带宽（如 LLaMA-7B 逐 token 生成时，读权重约需 $6.5$ 毫秒，计算只需约 $0.04$ 毫秒）。另外批量提高的是吞吐量，不是单个样本的延迟 | AI 拓展 §1，核心要点 |

## Problem 23：用点积重构输入信号

文章：[23-reconstruct-input-signal-using-dot-product.md](./chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)

数值计算（标量投影 $4$、向量投影 $[4, 0]$、重构误差 $[0, 3]$、误差模长 $3$）均正确，问题在于省略前提条件和核心要点的表述过宽。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 1–2 | 直接用 $\mathbf{x}\cdot\hat{\mathbf{u}}$ 作标量投影、$(\mathbf{x}\cdot\hat{\mathbf{u}})\hat{\mathbf{u}}$ 作向量投影 | 仅在 $\hat{\mathbf{u}}$ 为**单位向量**时成立；若方向向量 $\mathbf{u}$ 不是单位长度，必须除以 $\lVert\mathbf{u}\rVert$ 与 $\lVert\mathbf{u}\rVert^2$（或先归一化），否则向量投影会缩放 $\lVert\mathbf{u}\rVert^2$ 倍 | 概念入门 §1，Step 1、Step 5 |
| Step 1–4 | 直接称投影与残差为重构与重构误差，未说明为什么取 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ | 缺少最佳逼近依据：展开 $\lVert\mathbf{x} - c\hat{\mathbf{u}}\rVert^2 = (\lVert\mathbf{x}\rVert^2 - (\mathbf{x}\cdot\hat{\mathbf{u}})^2) + (c - \mathbf{x}\cdot\hat{\mathbf{u}})^2$ 可知 $c = \mathbf{x}\cdot\hat{\mathbf{u}}$ 唯一最小化重构误差，且总平方长度满足勾股定理 $25 = 16 + 9$ | 概念入门 §3，Step 4、Step 6 |
| Key Takeaway | “The dot product measures how much of an input aligns with a reference direction.” | 不严谨。对单位参考方向 $\hat{\mathbf{u}}$，$\mathbf{x}\cdot\hat{\mathbf{u}} = \lVert\mathbf{x}\rVert\cos\theta$ 随 $\lVert\mathbf{x}\rVert$ 线性放大，度量的是沿该方向的**有符号投影长度**，而不是纯粹的方向一致程度（后者须归一化看 $\cos\theta$ 或 $\cos^2\theta$） | AI 拓展 §5 |
| Key Takeaway | “This principle is used in dimensionality reduction (PCA), where data is projected onto principal axes, retaining the most informative components.” | 不完整。① PCA 在投影前必须先做**中心化**（减均值 $\boldsymbol{\mu}$），否则第一方向会被均值偏移拉偏（如 $[-3, 10],\ [-1, 10],\ [1, 10],\ [3, 10]$ 未中心化会选 $[0, 1]$ 而丢失全部方差）；② PCA 保留的是无监督**方差（线性重构能量）**最大的成分，未必保留对下游监督任务最关键的判别信息 | AI 拓展 §1，核心要点 |

## Problem 24：比较两个点积，选出较大者

文章：[24-compare-two-dot-products-choose-larger.md](./chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)

数值计算（$z_A = 3.8$、$z_B = 3.9$、$z_B > z_A$）均正确，问题在于原题核心要点存在关键概念混淆与结论不严谨。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “The neuron whose weights best align with the input pattern produces the highest dot product” | **错误**。点积比较的是 $\lVert\mathbf{w}_j\rVert\cos\theta_j$（权重在输入方向上的投影长度），同时受方向与权重长度影响。本题中方向与输入更一致的是 A（$\cos\theta_A \approx 0.904$，夹角 $25.35^\circ$），而 B 夹角达 $43.49^\circ$（$\cos\theta_B \approx 0.725$）；B 点积反超完全靠权重更长（$\lVert\mathbf{w}_B\rVert^2 = 0.85$ 对 $0.52$）。权重归一化后 A 胜出（$5.27 > 4.23$）。只有在各个权重长度相同时，“点积最大”才等价于“方向最匹配” | 概念入门 §3，Step 5，核心要点 |
| Problem Statement | “Which neuron responds more strongly?” | 不严谨。未加偏置和激活函数的点积只是线性加权和（预激活值 $z$）；真实的神经元响应还取决于偏置（若 $b_A - b_B > 0.1$，A 即反超）与激活函数（Sigmoid 会把 $0.1$ 的差距压缩到 $0.002$ 且均进入饱和区） | Step 7 |
| Step 4 | “Neuron B’s strong positive second weight makes it respond more to the second feature” | 解释不完整。权重不是响应本身，而是灵敏度（$\partial z/\partial x_2 = w_2$）；B 胜出是因为正向优势（$+2.5$）刚巧略微盖过了负向劣势（$-2.4$），净胜仅 $0.1$，离分界线极近（距离 $0.106$），约 $14.5\%$ 的小噪声即可翻转胜负 | Step 4，AI 拓展 §4 |

## Problem 25：余弦相似度公式中的点积

文章：[25-dot-product-in-cosine-similarity-formula.md](./chapter-02-dot-product/25-dot-product-in-cosine-similarity-formula.md)

数值计算（点积 $4.5$、范数 $\sqrt{5} \approx 2.236$、$\sqrt{7.25} \approx 2.693$、余弦值 $\approx 0.7474$、夹角 $\approx 41.63^\circ$）四舍五入后一致，主要问题在于中间舍入、相似度评价语境以及对模长作用的绝对化表述。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “cos(θ) = 4.5 / (2.236 × 2.693) = 4.5 / 6.021 ≈ 0.7474” | 中间舍入略有瑕疵。$2.236 \times 2.693 = 6.021548$（原题截断为 $6.021$），精确分母为 $\sqrt{36.25} \approx 6.020797$。$4.5 / 6.021 \approx 0.747384$，$4.5 / \sqrt{36.25} \approx 0.747409$；四位有效数字结果均为 $0.7474$，但中间分母不宜随意截断 | Step 4 |
| Step 5 | “fairly similar (cosine near 1)” | 缺少语境限定。在二维几何中，$\theta \approx 41.63^\circ$ 虽为锐角，但 $\cos\theta \approx 0.75$ 离 $1.0$ 仍有较大差距（例如 $10^\circ$ 对应 $0.985$）；但在高维 NLP 嵌入空间中，由于测度集中现象使两随机向量几乎正交（$\cos \approx 0$），$0.75$ 已属于极高相似度 | Step 5，AI 拓展 §1 |
| Key Takeaway | “Cosine similarity normalizes the dot product by vector magnitudes... ideal for comparing embeddings in NLP” | 过于绝对。① 模长在 NLP 嵌入中并非纯粹的文档长度或噪声，往往编码了**词频、特异性与模型置信度**（常见高频词或特异性极高的概念模长往往不同），完全抹杀模长可能丢失判别信息；② 工业级向量检索库在查询时极少逐项除以模长算余弦，而是**离线将向量预先 L2 归一化为单位向量**，在线检索时直接用纯点积（MIPS）以最大化吞吐量 | AI 拓展 §2、§4，核心要点 |

## Problem 26：对图像像素行计算点积

文章：[26-apply-dot-product-to-image-pixel-row.md](./chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md)

数值计算（逐项乘积 $36, -20, 25, 36, -36$ 与总点积 $41$）完全正确，问题在于正响应解读、卷积与互相关区分以及对平均亮度偏置的忽略。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 7 & Key Takeaway | “Positive means the filter pattern partially matches this pixel region.” / “High responses indicate the presence of the feature...” | 不严谨。当滤波器权重和 $\sum w_i \ne 0$（本题为 $+0.5$）时，点积被拆分为平均亮度项 $\bar{x}\sum w_i$ 与局部对比度项 $\tilde{\mathbf{x}}\cdot\mathbf{w}$。同等平均亮度（$\bar{x}=128$）的**无纹理纯灰块** $[128,128,128,128,128]$ 会得到 $64 > 41$ 的更高响应，而原块去均值后与 $\mathbf{w}$ 的对齐度其实是 $-23$（整体夹角高达 $79.80^\circ$，余弦仅 $0.1771$）；$41$ 主要来自平均亮度的直流偏置 | 概念入门 §3，Step 8，核心要点 |
| Key Takeaway | “Convolution in CNNs is just a sliding dot product.” | 不严谨。直接将核覆盖在局部窗口上做滑动点积在数学上叫**互相关 (Cross-correlation)**，真正的数学卷积须先翻转核（在 $7$ 像素示例行上互相关得 $[56, 41, 147]$，翻转卷积得 $[133, 26, 23]$）；此外单窗口点积未包含卷积层的偏置、激活函数与多通道求和，工程上也通过 `im2col` 转为矩阵乘法而非逐窗循环 | 概念入门 §2，Step 8，AI 拓展 §1–§2、§4 |

## Problem 27：加权投票：三个输入与三个权重

文章：[27-weighted-voting-3-inputs-3-weights.md](./chapter-02-dot-product/27-weighted-voting-3-inputs-3-weights.md)

数值计算（逐项乘积 $1.2, -0.3, 0.4$ 与总分 $1.3$）完全正确，问题在于核心要点的泛化过于绝对，忽略了输入尺度、偏置阈值与普通神经元权重约束的区别。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “High-weight inputs dominate the outcome.” | 有条件（一般不成立）。决定话语权的是**乘积 $x_i w_i$** 而非权重 $w_i$ 本身：当 $\mathbf{x}' = [1, -10, 4]$ 时 $w_2=0.3$ 压倒 $w_1=0.6$ 得 $z=-2.0$；当 $\mathbf{x}'' = [-2, -1, 20]$ 时低权重 $w_3=0.1$ 反向拉正得 $z=+0.5$。只有输入处在同尺度、有界区间（或经置信度校准）时，大权重才稳定主导结局 | 概念入门 §3，Step 7，核心要点 |
| Step 5 | “suggesting a net ‘yes’ decision.” | 隐含零阈值前提。实际神经元与分类器有偏置 $b$：若阈值设为 $1.5$（即 $b = -1.5$），$z_{\text{full}} = 1.3 - 1.5 = -0.2 < 0$（Sigmoid 概率 $\approx 0.4502$），决策即翻转为“否” | Step 6 |
| Key Takeaway | “This is exactly what a neuron does: it weighs different features by their learned importance.” | 混淆了单纯形加权平均与一般神经元。本题权重满足 $w_i \ge 0$ 且 $\sum w_i = 1$（凸组合，类似静态模型集成、Attention 与 MoE 路由）；一般神经元权重可正可负、总和不受限、还有偏置和非线性激活，且 $\lvert w_i\rvert$ 仅在特征缩放到同尺度且无强共线性时才反映特征重要性 | 概念入门 §2，AI 拓展 §1–§3、§5 |

## Problem 28：点积 vs. 逐元素乘法

文章：[28-dot-product-vs-element-wise-multiplication.md](./chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)

数值计算（Hadamard 积 $[6, -4, -2]$ 与点积 $0$）完全正确，补充了两者在深度学习中的协作关系、几何不变性差异与代码广播陷阱。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “used in gating mechanisms like LSTMs... Both appear throughout neural networks, serving different purposes.” | 不完整。① 现代大模型（如 LLaMA、Qwen）的 SwiGLU 前馈层、Dropout、LayerNorm/RMSNorm 缩放与 RoPE 同样高频使用 Hadamard 积；② 在 LSTM 与 SwiGLU 中两者是**接力配合**而非各自孤立（先用点积/矩阵乘计算门控 logit，再用 Hadamard 积逐维调制）；③ Hadamard 积不具备正交坐标系不变性，且 `(N, 1) * (1, N)` 会静默广播为外积矩阵 | 概念入门 §3，Step 5，AI 拓展 §1–§3 |

## Problem 29：用点积计算注意力分数

文章：[29-compute-attention-score-using-dot-product.md](./chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)

数值计算（点积 $1, 5, -3$ 与最高分 $\mathbf{k}_2 = 5$）完全正确，问题在于把高度简化的单点积打分直接称为 Transformer 自注意力全貌，遗漏了四项核心机制。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “This is exactly how self-attention works in transformers... The dot product measures this relevance” | 不完整。① 真实 Transformer 必须除以 $\sqrt{d_k}$ 做**缩放点积**（$d_k = 3$ 时未缩放 Softmax 权重 $[0.0180, 0.9817, 0.0003]$ 过于极端，缩放后为 $[0.0895, 0.9016, 0.0089]$），否则高维下方差为 $d_k$ 会导致 Softmax 饱和；② 点积受 $\lVert\mathbf{k}_i\rVert$ 影响，现代大模型常通过 **`QK-Norm`** 抑制模长失控 | 概念入门 §2，Step 6，AI 拓展 §3 |
| Key Takeaway & Step 5 | “and the highest-scoring keys contribute most to the output.” | 易引发误解。Key 仅充当检索索引来算权重，实际按 Softmax 权重加权求和并构成输出的是各自投影出的 **Value 向量 $\mathbf{v}_i$**（$\mathbf{o} = \sum \alpha_i \mathbf{v}_i$），且自回归模型还须在 Softmax 前叠加**因果掩码**（$-\infty$ 屏蔽未来词，哪怕未来 Key 分数最高，权重也会被清零） | 概念入门 §1–§2，Step 6，AI 拓展 §1–§2 |

## Problem 30：多头点积（简化版）

文章：[30-multi-head-dot-product-simplified.md](./chapter-02-dot-product/30-multi-head-dot-product-simplified.md)

数值计算（头 1 点积 $5$、头 2 点积 $0$、拼接 $[5, 0]$ 与投影 $2.5$）完全正确，问题在于简化流程与真实多头注意力的关键差异未交代清楚。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Problem Statement & Key Takeaway | “concatenate the results, and apply a projection weight... Each head independently computes dot products in its own subspace, then results are concatenated and projected.” | 结构简化过度易引起误解。① 如果直接把各头原始点积分数 $[5, 0]$ 拼起来用 $\mathbf{w}_p = [0.5, 0.5]$ 线性投影，代数上会**退化回完整 $4$ 维单头点积的 $0.5$ 倍**（$0.5 \times (\mathbf{q}_{\text{full}}\cdot\mathbf{k}_{\text{full}}) = 2.5$），毫无新增表达力；② 真实 Transformer 的 MHA 必须在拼接之前在**每个头内部先做独立的缩放 Softmax 与 Value 加权求和**（$\text{head}_h = \operatorname{softmax}(\mathbf{q}_h\mathbf{K}_h^T/\sqrt{d_h})\mathbf{V}_h$），最后拼接并乘 $\mathbf{W}_O$ 的是各头的 **Value 输出向量**，而非原始点积分数 | 概念入门 §2，Step 6，AI 拓展 §1 |
| Step 5 | “Head 2 found no match (score 0).” | 不严谨。在注意力中，分数 $0$ 只表示 $\mathbf{q}_2 \perp \mathbf{k}_2$（无线性对齐）；只要同组内存在其他负分 Key，得 $0$ 分的 Key 在 Softmax 后依然可能获得极高权重 | Step 5 |

## Chapter 2 总结：工程边界补充

章节说明：[chapter-02-dot-product/README.md](./chapter-02-dot-product/README.md)

| 总结条目 | 原总结内容 | 补充与修正的精确边界 | 本章小结对应项 |
| --- | --- | --- | --- |
| 4. Cosine Similarity | “giving a scale-independent similarity measure” | 补充：在现代 NLP 嵌入中模长常编码词频与语义特异性；生产向量检索通常离线预归一化后走纯点积 MIPS | 第 2 章小结 #4 |
| 5. Batch Processing | “enabling GPU parallelism” | 补充：批处理在 GPU 上变快的根源是权重复用提高算术强度，提升的是吞吐量而非单样本延迟 | 第 2 章小结 #5 |
| 6. Feature Detection | “aligned to a pattern produce maximum dot products” | 补充：仅当输入（或权重）长度固定时成立，否则长向量可凭模长反超 | 第 2 章小结 #6 |
| 7. Convolution | “Sliding dot product between filter weights and local pixel patches” | 补充：框架实际算的是不翻转核的互相关（经 `im2col` 转为 GEMM），且非零和滤波器会混入平均亮度直流偏置 | 第 2 章小结 #7 |
| 9–10. Attention & Multi-Head | “Query-Key dot products... capture different relationship types” | 补充：须经 $1/\sqrt{d_k}$ 缩放、因果掩码与各自独立的 Softmax 对 **Value** 加权聚合，再拼接各头 Value 输出经 $\mathbf{W}_O$ 投影 | 第 2 章小结 #9–#10 |

## Problem 31：2×2 矩阵相乘

文章：[31-multiply-2x2-matrices.md](./chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md)

数值计算（$C_{11} = 19$、$C_{12} = 22$、$C_{21} = 43$、$C_{22} = 50$）完全正确，问题在于“整层同时计算”的表述，以及缺失的示意图。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “This is how an entire layer of neurons computes all its outputs simultaneously.” | 不严谨。一层神经元处理**一个**输入是矩阵乘向量 $\mathbf{W}\mathbf{x}$；矩阵乘矩阵对应一层神经元处理**一批**输入（$\mathbf{A}$ 的行是各神经元的权重，$\mathbf{B}$ 的列是各样本，$C_{ij}$ 是神经元 $i$ 对样本 $j$ 的预激活值）。“同时”应理解为这些点积互不依赖、可以并行，GPU 实际上分块计算 | AI 拓展 §1，核心要点 |
| 章节引言 | “When you multiply a weight matrix W by an input vector x, you compute every neuron’s dot product simultaneously.” | 不严谨，理由同上：“simultaneously” 指互不依赖、可以并行，而不是字面上在同一时刻完成 | AI 拓展 §1 |
| Diagram | 空白 | 缺少示意图。文章补充了把 $\mathbf{C}$ 画在 $\mathbf{A}$ 右侧、$\mathbf{B}$ 下方的行列交叉图，以及形状规则示意图 | 计算示意图，概念入门 §3 |
