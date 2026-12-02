# 原题勘误记录 (Source Problem Errata)

本仓库的每篇 Problem 文章，均基于 ***Mathematics Behind Neural Networks*** 一书对应章节的英文练习题进行扩展改写。读者看不到原题，所以**文章只呈现正确的内容**：直接给出正确的计算与表述，不引用原题，也不指出原题的错误。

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
| Key Takeaway | “this is the basis of efficient GPU-parallel computation” | 不严谨。样本互不依赖让计算可以并行，但一次点积内部本来就能并行（乘法同时做、求和按二叉树归约）。批量在 GPU 上快，主要是因为共享的 $\mathbf{w}$ 只读一次就能用 $N$ 次，算术强度随 $N$ 增长；只处理一个样本的矩阵乘向量通常受限于显存带宽（如 LLaMA-7B 逐 token 生成时，读权重约需 $6.6$ 毫秒，计算只需约 $0.04$ 毫秒）。另外批量提高的是吞吐量，不是单个样本的延迟 | AI 拓展 §1，核心要点 |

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
| Step 5 | “fairly similar (cosine near 1)” | 缺少语境限定。在二维几何中，$\theta \approx 41.63^\circ$ 虽为锐角，但 $\cos\theta \approx 0.75$ 离 $1.0$ 仍有较大差距（例如 $10^\circ$ 对应 $0.985$）；在高维嵌入中，若方向各向同性，随机向量的余弦集中在 $0$ 附近（$768$ 维约 $\pm 0.036$），$0.75$ 远高于随机水平，但实际嵌入常常各向异性，要与同一模型上的基线比较 | Step 5，AI 拓展 §3 |
| Key Takeaway | “Cosine similarity normalizes the dot product by vector magnitudes... ideal for comparing embeddings in NLP” | 过于绝对。① 模长在 NLP 嵌入中并非纯粹的文档长度或噪声，往往与词频、特异性有关（且并非单调关系），完全抹杀模长可能丢失判别信息；② 工业级向量检索库在查询时极少逐项除以模长算余弦，而是**离线将向量预先 L2 归一化为单位向量**，在线检索时直接用纯点积（MIPS）以最大化吞吐量 | AI 拓展 §2、§3，核心要点 |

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
| Key Takeaway | “High-weight inputs dominate the outcome.” | 有条件（一般不成立）。决定话语权的是**乘积 $x_i w_i$** 而非权重 $w_i$ 本身：当 $\mathbf{x}' = [1, -10, 4]$ 时 $w_2=0.3$ 压倒 $w_1=0.6$ 得 $z=-2.0$；当 $\mathbf{x}'' = [-2, -1, 20]$ 时低权重 $w_3=0.1$ 反向拉正得 $z=+0.5$。只有输入处在同尺度、有界区间（或经置信度校准）时，每位专家的影响才以其权重为上限（低权重输入仍可能在接近平局时翻盘） | 概念入门 §3，Step 7，核心要点 |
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

数值计算（$C_{11} = 19$、$C_{12} = 22$、$C_{21} = 43$、$C_{22} = 50$）完全正确，问题在于“整层同时计算”的表述。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “This is how an entire layer of neurons computes all its outputs simultaneously.” | 不严谨。一层神经元处理**一个**输入是矩阵乘向量 $\mathbf{W}\mathbf{x}$；矩阵乘矩阵对应一层神经元处理**一批**输入（$\mathbf{A}$ 的行是各神经元的权重，$\mathbf{B}$ 的列是各样本，$C_{ij}$ 是神经元 $i$ 对样本 $j$ 的预激活值）。“同时”应理解为这些点积互不依赖、可以并行，GPU 实际上分块计算 | AI 拓展 §1，核心要点 |
| 章节引言 | “When you multiply a weight matrix W by an input vector x, you compute every neuron’s dot product simultaneously.” | 不严谨，理由同上：“simultaneously” 指互不依赖、可以并行，而不是字面上在同一时刻完成 | AI 拓展 §1 |

## Problem 32：3×2 矩阵乘以 2×4 权重矩阵

文章：[32-multiply-3x2-by-2x4-weight-matrix.md](./chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md)

数值计算（输出形状 $3 \times 4$ 与全部 $12$ 个元素 $[[11,14,17,20],[23,30,37,44],[35,46,57,68]]$）完全正确，问题在于核心要点的表述不严谨以及工程约定的语境省略。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “the outer dimensions determine the output shape. This governs how many neurons each layer can have.” | 不严谨。① 按标题把 $2 \times 4$ 视作权重矩阵，对应行样本批处理 $\mathbf{X}\mathbf{W}_{\text{row}}$：左外侧维度 $m = 3$ 是**批大小（样本数）**而非神经元数，只有右外侧维度 $p = 4$ 是本层神经元数；② 维度规则**并不限制**单层能有多少个神经元（每层宽度 $d_l$ 可自由设计），它约束的是**相邻两层的接口必须对齐**（前一层输出宽度 $=$ 后一层输入宽度） | 概念入门 §2，AI 拓展 §1、§5，核心要点 |
| 标题与场景设定 | “Multiply 3×2 by 2×4 Weight Matrix” | 语境省略易生混淆。把权重矩阵放在右侧 $(2 \times 4)$ 属于 TensorFlow/Keras `Dense` 的 `X @ kernel` 约定；而主流 PyTorch `nn.Linear(2, 4)` 实际上按 `(4, 2)` 存储并在前向时执行 `X @ weight.T`，数学教材也常用权重在左的列样本约定 $\mathbf{W}\mathbf{X}_{\text{col}}$。此外内侧维度 $n = 2$ 还会把 $3 \times 4$ 输出的秩限制在 $\le 2$ | 概念入门 §2–§3，Step 7–8，AI 拓展 §2 |

## Problem 33：判断矩阵形状是否相容并预测输出形状

文章：[33-identify-valid-vs-invalid-matrix-shapes.md](./chapter-03-matrix-multiplication/33-identify-valid-vs-invalid-matrix-shapes.md)

五对矩阵的合法性判定（$2\times2$、$4\times5$、非法、非法、$1\times1$）完全正确，问题在于 Step 5 对 `1×1` 与标量的等同以及 Key Takeaway 对“形状错误必定报错崩溃”的绝对化表述。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 5 | “Output = 1×1 (a scalar! This is a dot product)” | 不严谨。数学上 $1 \times 1$ 矩阵与标量同构、唯一元素即点积；但在 NumPy / PyTorch 中，`(1, 6) @ (6, 1)` 返回形状为 `(1, 1)` 的**二维数组**，并非零维标量 `()`（一维 `(6,) @ (6,)` 才是标量），直接与 `(6,)` 相加会广播成 `(1, 6)` | 概念入门 §2，Step 5，AI 拓展 §2 |
| Key Takeaway | “Always verify that the output dimension of one layer matches the input dimension of the next. Shape mismatches cause runtime crashes.” | 不完整且过于绝对。① 常见形状问题还包括漏写转置（如 `nn.Linear` 或 `Q @ K.T`）、展平尺寸算错与轴顺序混淆；② **形状或运算写错并不总是触发运行期崩溃**：当两维碰巧相等（如批大小等于特征维、方阵漏写 `.T`）或误将 `@` 写成 `*` 触发广播（如 `(1, 6) * (6, 1) -> (6, 6)`）时，程序会静默跑通并算出错误结果 | AI 拓展 §1、§3、§5，核心要点 |

## Problem 34：权重矩阵对输入向量的逐层变换

文章：[34-layer-wise-matrix-transform-of-input.md](./chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md)

数值计算（$z_1 = 3.7$、$z_2 = -0.6$、$\mathbf{z} = [3.7, -0.6]^T$）完全正确，问题在于核心要点把所有网络层简化为纯 $\mathbf{W}\mathbf{x}$ 且把“线性升维”直接等同于“更丰富的表征”。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “Each layer in a neural network performs exactly this operation.” | 范围过宽。标准全连接层需在 $\mathbf{W}\mathbf{x}$ 后加偏置并施加非线性激活（否则多层会线性坍塌）；此外 LayerNorm、最大池化和注意力等并不是固定的 $\mathbf{W}\mathbf{x}$（卷积与平均池化仍是固定的稀疏 $\mathbf{W}\mathbf{x}$）；批处理时框架常执行行样本形式 `X @ W.T` | AI 拓展 §1、§4，核心要点 |
| Key Takeaway | “expanding dimensions creates richer representations.” | 缺少前提条件。仅靠纯线性升维（如 $2\text{D} \to 4\text{D}$ 无激活函数），输出仍被困在 $2$ 维平面内（$\operatorname{rank} \le 2$），不增加线性可分性；必须配合非线性激活函数折弯空间，升维才真正扩展表征能力 | 概念入门 §3，AI 拓展 §2、§4，核心要点 |

## Problem 35：权重矩阵的转置

文章：[35-transpose-a-weight-matrix.md](./chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md)

数值计算（$\mathbf{W}^T = [[1, 4], [2, 5], [3, 6]]$，形状 $2\times3 \to 3\times2$，$(\mathbf{W}^T)^T = \mathbf{W}$）完全正确，问题在于核心要点只从列向量数学约定谈反向传播中的 $\mathbf{W}^T$，忽略了框架约定与激活导数。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “During the backward pass, gradients flow through the transpose of the weight matrix.” | 不完整且未区分框架约定。① 在数学列约定 $\mathbf{z}=\mathbf{W}\mathbf{x}$ 中反向传给输入确为 $\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$（算权重梯度则用 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$）；但在 PyTorch `nn.Linear` 的行样本约定 $\mathbf{Z}=\mathbf{X}\mathbf{W}^T$ 中，前向已使用 $\mathbf{W}^T$，反向传给输入用的是 $(\mathbf{W}^T)^T=\mathbf{W}$（转置输出梯度以算 $\mathbf{G}_Z^T\mathbf{X}$）；② 真实反向传播还须在层间逐元素乘以激活导数 $\odot\sigma'(\mathbf{z})$，而非只有乘矩阵转置 | AI 拓展 §1、§6，核心要点 |

## Problem 36：单位矩阵与恒等变换

文章：[36-identity-matrix-no-transformation.md](./chapter-03-matrix-multiplication/36-identity-matrix-no-transformation.md)

数值计算（$\mathbf{I}_3\mathbf{x} = [3, -1, 7]^T = \mathbf{x}$）完全正确，问题在于 Step 5 对“每行只有一个 $1$”的充分性表述不完整，以及 Key Takeaway 对残差连接工程实现与深层可训性的简化。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 5 | “Each row of I has a single 1 that selects exactly one component of x, passing it through unchanged.” | 不完整。仅有“每行只有一个 $1$、其余为 $0$”并不足以保持向量不变（例如置换矩阵 $[[0,1,0],[0,0,1],[1,0,0]]$ 会把 $\mathbf{x}$ 重排为 $[-1,7,3]^T$）；这个 $1$ 必须严格位于**主对角线**（第 $i$ 行第 $i$ 列，即 $I_{ij} = \delta_{ij}$），才能将第 $i$ 个分量原位传出 | 概念入门 §1，Step 5，AI 拓展 §4 |
| Key Takeaway | “The identity matrix is the neural network equivalent of a skip connection with no transformation. Residual networks add the identity (input) to the layer output: y = f(x) + Ix.” | 不严谨且缺少边界条件。① 数学上同形跳连的雅可比矩阵为 $\mathbf{J}_F + \mathbf{I}$，但代码中从不存储和乘以显式 $d \times d$ 矩阵 $\mathbf{I}$，而是做零参数、$O(d)$ 的直接相加 `x + F(x)`；② 只有输入输出同形时跳连才是恒等映射，改变通道数或空间步幅时须改用投影捷径 $\mathbf{W}_s\mathbf{x}$（如 $1\times 1$ 卷积）；③ 原始 ResNet v1 在相加后仍接 ReLU，直到 Pre-activation ResNet (v2) 与 Transformer 才保持无截断的纯恒等主干 | 概念入门 §3，AI 拓展 §1、§4，核心要点 |
| Key Takeaway | “This seemingly simple idea enabled training of networks hundreds of layers deep.” | 不完整。残差连接提供 $\mathbf{I} + \mathbf{J}_F$ 梯度通道是关键因素之一，但仅靠跳连本身并不足以训数百层网络——仍需结合归一化层（BatchNorm / LayerNorm / RMSNorm）与恰当的初始化或残差分支缩放，否则残差流方差随深度累积仍会引发失稳 | AI 拓展 §1、§4，核心要点 |

## Problem 37：矩阵乘以零向量

文章：[37-matrix-times-a-zero-vector.md](./chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md)

数值计算（$\mathbf{W}\mathbf{0} = [0, 0]^T = \mathbf{0}$）完全正确，问题在于核心概念与 Key Takeaway 对“偏置与非零激活”“零初始化对象与对称性破缺”以及“穿透梯度流向”的混淆与过度简化。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “If all inputs to a layer are zero, every neuron outputs zero regardless of its weights.” | 不完整。$\mathbf{W}\mathbf{0} = \mathbf{0}$ 只清零权重线性项；完整神经层 $\sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$ 在 $\mathbf{b} \ne \mathbf{0}$ 或 $\sigma(0) \ne 0$（如 Sigmoid 输出 $0.5$、Softmax 输出均匀分布）时输出并不为零 | 概念入门 §2，AI 拓展 §4 |
| Concept & Key Takeaway | “Why zero initialization fails... zero initialization of activations can kill learning” | 概念混淆且不完整。① 前馈层初始化的是**权重 $\mathbf{W}$ 与偏置 $\mathbf{b}$**，并非“初始化激活值”（RNN 初始隐状态 $\mathbf{h}_0=\mathbf{0}$ 在非零输入下也不阻止学习）；② 隐藏层权重全零初始化（$\mathbf{W}=\mathbf{0}$）失效的首要原因是**对称性破缺失败**及 $\mathbf{W}^T\boldsymbol{\delta}=\mathbf{0}$；③ 偏置 $\mathbf{b}=\mathbf{0}$ 及 LoRA $\mathbf{B}=\mathbf{0}$（配合非零 $\mathbf{A}\mathbf{x}$）等局部零初始化可正常更新 | AI 拓展 §1、§4，核心要点 |
| Key Takeaway | “no gradient signal can flow through a layer that produces all zeros.” | 不严谨。输入 $\mathbf{x}=\mathbf{0}$ 必然清零**本层权重梯度** $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T = \mathbf{0}$（以及下一层接收全零激活时的权重梯度）；但若本层 $\mathbf{W} \ne \mathbf{0}$ 且 $\sigma'(0) \ne 0$（如线性层或 $\tanh$），反向梯度仍能通过 $\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$ **穿过本层**回传。只有当 $\sigma'(0)=0$（如 ReLU）或 $\mathbf{W}=\mathbf{0}$ 时穿透梯度才被切断 | 概念入门 §3，Step 6，AI 拓展 §3–§4 |

## Problem 38：4 个输入样本批量乘以权重矩阵

文章：[38-multiply-batch-of-4-inputs-by-weight-matrix.md](./chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md)

数值计算（4 个样本输出 `[3, 2]`、`[1, 2]`、`[2, 1]`、`[2, 2]` 以及 $\mathbf{Z} = [[3,2],[1,2],[2,1],[2,2]]$）完全正确，问题在于向量行记号不严谨、把纯线性 $\mathbf{X}\mathbf{W}$ 等同于完整神经层输出，以及 Key Takeaway 对 GPU 批处理提速原因的过度简化。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 1–4 | “Row 1: x₁W = (1)(1,0)+(0)(0,1)+(2)(1,1) = [1+0+2, 0+0+2] = [3, 2]” | 记号不严谨。按列向量默认约定 $\mathbf{x}_1 \in \mathbb{R}^{3\times 1}$ 时，直接写 $\mathbf{x}_1\mathbf{W}$ 形状 $(3\times 1)(3\times 2)$ 不相容；应写为转置行向量 $\mathbf{x}_1^T\mathbf{W}$ 或行切片 $\mathbf{X}_{1,:}\mathbf{W}$。同时混用了圆括号 `(1,0)` 与方括号 `[3, 2]` | 概念入门 §1，Step 2–5，AI 拓展 §5 |
| Problem Statement & Step 5 | “Multiply by weight matrix W (3×2) to get all outputs at once.” | 不完整。$\mathbf{X}\mathbf{W}$ 只是纯线性预激活部分；完整全连接层还须加广播偏置 $+\,\mathbf{1}_N\mathbf{b}^T$ 并经非线性激活 $\sigma(\cdot)$，且 PyTorch `nn.Linear(3, 2)` 将权重存成转置形状 `(2, 3)` 并执行 `X @ weight.T + bias` | 概念入门 §3，Step 8，AI 拓展 §2、§5 |
| Key Takeaway | “This single matrix multiplication replaces N separate vector operations, achieving massive parallelism.” | 归因不准确且缺少工程边界。① 合并成 $\mathbf{X}\mathbf{W}$ 并未减少乘加次数（仍为 $24$ 次 MAC），且单个样本的 GEMV 内部原本就能在 GPU 上并行；② 批处理真正提速的原因是通过分块 GEMM 让同一份权重只从 HBM 读取一次即被 $N$ 个样本复用，推高算术强度、喂饱 Tensor Core 并摊薄 Kernel 启动开销；③ 批处理提升吞吐量而非单样本延迟，且受激活显存 $O(N)$（可用微批次梯度累积缓解）、填充浪费与泛化性能制约，并非越大越好 | 文章引言，Step 1，AI 拓展 §1、§3、§5，核心要点 |

## Problem 39：线性层的矩阵方程表示

文章：[39-linear-layer-as-a-matrix-equation.md](./chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md)

维度与参数计数（$\mathbf{x}\in\mathbb{R}^{3\times 1}$、$\mathbf{W}\in\mathbb{R}^{2\times 3}$、$\mathbf{b},\mathbf{z}\in\mathbb{R}^{2\times 1}$、总计 $6+2=8$ 个参数，通式 $nm+m$，以及 $512\times 256+256=131{,}328$）均正确，问题在于 Key Takeaway 混淆了 PyTorch 与 Keras 的全连接层 API，且把真实全连接层过度简化为纯 $\mathbf{W}\mathbf{x}+\mathbf{b}$。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “When you see 'Dense(512, 256)' in code, that’s a 256×512 matrix W with 256 biases—131,328 learnable parameters.” | **API 与存储约定混淆**。① TensorFlow/Keras 的 `Dense(units, activation=None, ...)` 第 $1$ 个参数就已经是输出神经元数 `units=256`（输入维度自动推断），第 $2$ 个参数是激活函数而非输出维，不存在 `Dense(512, 256)` 的双维度写法，且 Keras 把权重内核存成转置后的 `(512, 256)`；② 接收 `(in_features, out_features)` 双参数并按 `(256, 512)` 存储权重的是 PyTorch 的 `nn.Linear(512, 256)` | 文章引言，AI 拓展 §1、§5，核心要点 |
| Key Takeaway | “Every fully connected (dense) layer in a neural network is exactly one matrix multiplication plus a bias addition.” | 不完整且概念不严谨。① 数学上带非零偏置的 $\mathbf{W}\mathbf{x}+\mathbf{b}$ 是**仿射变换**而非纯线性变换；② 隐藏层通常还须在之后接非线性激活函数 $\sigma(\cdot)$（否则多层会线性坍塌）；③ LLaMA 等现代大模型线性投影与 BN 前的层常设 `bias=False`，此时参数量为 $n\times m$ 而非 $n\times m + m$ | 文章引言，概念入门 §2，Step 5，AI 拓展 §2、§5，核心要点 |

## Problem 40：从单个输出神经元回溯输入

文章：[40-trace-single-output-neuron-back-to-inputs.md](./chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md)

$z_1 = 0.5x_1 - 0.3x_2 + 0.8x_3$ 以及“第 1 行权重有贡献、第 2 行权重无贡献”的核心结论完全正确，主要问题在于未交代全连接、跨神经元耦合层与权重共享结构的适用边界。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “Each output neuron ‘sees’ all inputs but through its own unique set of weights (its row of W).” | 缺少架构适用边界。仅对**无权重共享的全连接层**成立；在 CNN 中每个输出只看局部感受野且整张特征图共享卷积核权重，在因果自注意力中未来位置被掩码屏蔽 | 概念入门 §3，Step 4，AI 拓展 §2、§4 |
| Key Takeaway | “During the backward pass, the gradient of the loss with respect to each weight depends on which output and which input that weight connects.” | 表述偏定性且缺少耦合边界。① 精确公式为 $\partial L / \partial W_{ij} = \delta_i x_j$（外积 $\boldsymbol{\delta}\mathbf{x}^T$，批量时对样本求和 $\mathbf{G}_{\mathbf{Z}}^T\mathbf{X}$），当 $x_j=0$ 或神经元 $i$ 导数为零时梯度仍为 $0$；② 若层后接 Softmax、LayerNorm 等跨神经元耦合算子（或进入下一层），第 $2$ 行权重也会通过 $z_2$ 耦合进第 $1$ 路下游输出并获得非零梯度 | 概念入门 §2–§3，Step 6，AI 拓展 §1–§2、§4，核心要点 |

## Problem 41：把矩阵乘法理解为特征混合

文章：[41-matrix-multiplication-as-feature-mixing.md](./chapter-03-matrix-multiplication/41-matrix-multiplication-as-feature-mixing.md)

符号加权形式（`BMI-like` 与 `Risk` 各自为 $3$ 个输入特征的线性组合）正确，问题在于 Step 3–4 忽略了特征量纲与稀疏零权重，且 Key Takeaway 省略了深度网络“逐层抽象”所必需的非线性激活条件。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 3 | “Each output is a weighted combination of ALL inputs, not just one.” | 过于绝对。全连接层提供了连接所有输入的通路，但训练或 L1 正则化完全可以把与任务无关特征的权重（如 `BMI-like` 中的 `Age` 权重 $W_{13}$）学成接近 $0$ | Step 3，AI 拓展 §4 |
| Step 4 | “The weights determine how much each input contributes to each output.” | 缺少量纲前提。在未按列做 Z-score 标准化且存在共线性时，$\lvert W_{ij}\rvert$ 受单位缩放支配（如身高用米与厘米时权重差 $100$ 倍），并不能直接反映真实贡献大小 | 概念入门 §3，Step 4，AI 拓展 §3–§4 |
| Key Takeaway | “Each layer in a deep network creates increasingly abstract features by recombining the features from the previous layer.” | 缺少非线性前提。纯矩阵乘法连乘会线性坍塌成单层线性混合，既无法真正逐层抽象，也算不出 $\text{Weight}/\text{Height}^2$（只能局部近似 `BMI-like`）；必须与 ReLU/GELU 等非线性激活函数交替组合（并配合空间/词元混合算子）才能构造抽象特征 | 文章引言，概念入门 §2，Step 6，AI 拓展 §1–§4，核心要点 |

## Problem 42：两层矩阵乘法后的输出形状追踪

文章：[42-compute-output-shape-after-two-layer-multiplications.md](./chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md)

两层维度追踪（$3\times 1$、$2\times 1$、$4\text{D}\to 3\text{D}\to 2\text{D}$、$\mathbf{W}_2\mathbf{W}_1$ 为 $2\times 4$）与 Step 5 的线性坍塌提示均正确，主要问题在于 Key Takeaway 对编码器/解码器维度变化规律的过度概括，以及未区分结合律的计算代价与推理合并价值。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “Networks that compress dimensions act as encoders (extracting essential features); networks that expand dimensions act as decoders (reconstructing outputs).” | **以偏概全**。仅对瓶颈自编码器或分类头成立：稀疏自编码器（SAE）的编码器大幅扩维（如 $768\to 16{,}384$）、解码器缩回原维；CNN 编码时空间压缩但通道扩张（$3\to 512$）；Transformer 主干每层宽度恒定（FFN 内部先扩后压），语言模型词嵌入与 LM 输出头也均是扩维 | 文章引言，AI 拓展 §1、§4，核心要点 |
| Step 4–5 | “Equivalent single transform: z₂ = W₂(W₁x) = (W₂W₁)x where W₂W₁ is 2×4... without nonlinear activations between layers, stacking linear layers collapses to one.” | 补充工程差异。① 数学等价但单样本计算量相差近一倍（$\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ 只需 $18$ MACs，先算 $\mathbf{W}_2\mathbf{W}_1$ 需 $32$ MACs）；② 大批量无激活推理时，只有 $mn < k(n+m)$（本题 $8<18$）离线合成 $\mathbf{W}_2\mathbf{W}_1$ 才更省；LoRA 部署是把 $\mathbf{B}\mathbf{A}$ 并入 $\mathbf{W}_0$，推理不增加计算；③ 加上偏置的两层纯仿射层同样会线性坍塌 | 概念入门 §2，Step 5–6，AI 拓展 §2、§4 |

## Problem 43：分块矩阵乘法

文章：[43-block-matrix-multiplication.md](./chapter-03-matrix-multiplication/43-block-matrix-multiplication.md)

$2\times 2$ 块划分数值以及 $\mathbf{C}_{11} = \mathbf{A}_{11}\mathbf{B}_{11} + \mathbf{A}_{12}\mathbf{B}_{21}$ 规则本身正确，主要问题在于题面缺少右矩阵 $\mathbf{B}$ 与完整算例、符号笔误以及未说明相容分块与 FlashAttention 的关键机制。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 1–2 | “Partition M into blocks: A₁₁=..., A₁₂=..., A₂₁=[[9,10],[13,14]], A₂₂=...; C₁₁ = A₁₁B₁₁ + A₁₂B₂₁” | 记号混用且算例不完整。① 先称矩阵为 `M` 后用 `A` 分块；② 未给出矩阵 `B` 的具体数值及 $\mathbf{C}_{12}, \mathbf{C}_{21}, \mathbf{C}_{22}$ 的完整计算；③ 遗漏“$\mathbf{A}$ 的列划分须与 $\mathbf{B}$ 的行划分一致”的相容分块条件与子块不必为方阵的事实 | 概念入门 §1–§2，给定数值，Step 1–7 |
| 核心概念 | “Partitioning large matrices into blocks that multiply independently” | 不严谨。不同输出分块 $\mathbf{C}_{IJ}$ 之间可独立并行，但计算同一输出块时沿内侧块索引 $K$ 算出的各子块积（如 $\mathbf{A}_{11}\mathbf{B}_{11}$ 与 $\mathbf{A}_{12}\mathbf{B}_{21}$）必须相加汇总，不能各自独立作为最终结果 | 概念入门 §3，AI 拓展 §5 |
| Key Takeaway | “The matrix is tiled into blocks that fit in fast local memory (SRAM), then each block is processed in parallel. This is the key optimization behind efficient transformer training” | 缺少带宽原理与注意力核心拼图。① 分块并未减少总浮点乘法次数，提速源自把片上 SRAM 数据复用提高约 $b$ 倍、将慢速 HBM 流量降为 $2N^3/b$；② Transformer 线性层早已有 cuBLAS 分块 GEMM，注意力层高效训练的真正关键是把分块乘法与 **Online Softmax** 融合（即 **FlashAttention**），免去在 HBM 中读写 $O(T^2)$ 注意力矩阵；③ 浮点分块加法顺序改变会导致末位差异，检验应使用 `allclose` | AI 拓展 §1–§5，核心要点 |

## Problem 44：稀疏矩阵与零权重

文章：[44-sparse-matrix-zero-weights.md](./chapter-03-matrix-multiplication/44-sparse-matrix-zero-weights.md)

$9$ 次乘法、$6$ 次加法以及 $4$ 个非零元对应 $5/9 \approx 55.6\%$ 稀疏度的基础计数正确，问题在于 Step 4 把“理论乘法减少比”直接等同于实际加速，以及 Key Takeaway 对“$90\%+$ 无损剪枝”缺少模型类型与稀疏格式边界。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “Speedup: 9/4 = 2.25× fewer operations.” | 表述不严谨且混淆理论与硬件现实。① $9/4=2.25$ 是“稠密乘法数是稀疏的 $2.25$ 倍”（对应乘法少 $55.6\%$），未给出精确加法数 $\operatorname{nnz}-r_{\text{nz}}$（$1$ 或 $2$ 次）；② 若仍用稠密矩阵存放或在低稀疏度下改用 CSR（$3\times 3$ 下 CSR 需 $48$ 字节反超稠密 $36$ 字节），GPU 上无法获得 $2.25\times$ 实际加速 | 概念入门 §1–§3，Step 3–4、Step 6，AI 拓展 §2、§4 |
| Key Takeaway | “Modern research shows 90%+ of weights can often be pruned with minimal accuracy loss, dramatically reducing computation and model size for deployment.” | 缺少模型边界与存储条件。① $90\%+$ 无损非结构化剪枝主要见于早期过参数化 CNN（配合微调）；现代充分训练的大语言模型在一次性剪枝下通常止步于约 $50\%$ 非结构化稀疏，同为 $50\%$ 的 **2:4 半结构化稀疏**精度损失更大；② 置零本身不缩减模型大小与计算时间，必须配合 2:4 硬件稀疏或删整行整列的**结构化剪枝**才能兑现部署收益 | 文章引言，概念入门 §2–§3，AI 拓展 §1–§2、§4，核心要点 |

## Problem 45：从外积重构矩阵

文章：[45-reconstruct-matrix-from-outer-product.md](./chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md)

外积结果 $\mathbf{M} = [[8,-2,10],[12,-3,15],[4,-1,5]]$ 与行比例验证（$1.5\times$、$0.5\times$）完全正确，主要问题在于题面记号混用以及 Key Takeaway 对注意力输出的外积表述不严谨。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Problem Statement | “Given column vector a = [2, 3, 1] and row vector bᵀ = [4, -1, 5], compute the outer product M = a ⊗ bᵀ.” | 记号混用。外积的标准矩阵写法是 $\mathbf{a}\mathbf{b}^T$，张量写法是 $\mathbf{a}\otimes\mathbf{b}$；$\mathbf{a}\otimes\mathbf{b}^T$ 混用了 $\otimes$ 与转置。此外含零向量时外积秩为 $0$ 而非 $1$，且因子分解只在非零缩放因子下唯一 | 概念入门 §1–§2，Step 7，AI 拓展 §4 |
| Key Takeaway | “In deep learning, attention output is computed as a weighted sum of outer products (values times attention weights).” | 表述不准确。① 对单个 Query $i$，注意力输出 $\mathbf{o}_i^T = \sum_j \alpha_{ij}\mathbf{v}_j^T$ 是 Value **向量**的加权和，不是外积；② 对整段输出矩阵 $\mathbf{O} = \mathbf{P}\mathbf{V} = \sum_j \mathbf{P}_{:,j}\mathbf{v}_j^T$，它是各列注意力权重外积对应 Value 行的**外积之和**（并非再套一层标量权重的“加权外积和”）；③ 真正按奇异值加权的外积之和是 SVD 低秩近似 $\sum_k \sigma_k\mathbf{u}_k\mathbf{v}_k^T$ | 文章引言，AI 拓展 §1–§2、§4，核心要点 |

## Chapter 3 总结：工程边界补充

章节说明：[chapter-03-matrix-multiplication/README.md](./chapter-03-matrix-multiplication/README.md)

| 总结条目 | 原总结内容 | 补充与修正的精确边界 | 本章小结对应项 |
| --- | --- | --- | --- |
| 3. Layer Transform | “z = Wx + b maps input dimensions to output dimensions.” | 补充：含非零偏置时为仿射变换，隐藏层须接非线性激活防线性坍塌，现代大模型常设 `bias=False`；同时须区分 `nn.Linear(in, out)` 与 Keras `Dense(units)` 的签名及存储转置 | 第 3 章小结 #3 |
| 4. Transpose | “Wᵀ swaps rows and columns. Essential for backpropagation gradient flow.” | 补充：在行样本约定 `X @ W.T`（PyTorch）中前向已转置、反传输入梯度用回 `W`，层间还须乘激活导数；高维张量转置最后两维须用 `.transpose(-2, -1)` | 第 3 章小结 #4 |
| 5. Identity | “Ix = x. The basis of skip/residual connections.” | 补充：工程代码执行零参数 `x + F(x)` 而非矩阵乘 $\mathbf{I}\mathbf{x}$；异形分支须改用投影捷径 $\mathbf{W}_s\mathbf{x}$，且深层稳定仍依赖归一化与初始化 | 第 3 章小结 #5 |
| 6. Zero | “W·0 = 0. Zero inputs destroy all information regardless of weights.” | 补充：仅清零线性项，偏置与 Sigmoid/Softmax 下输出非零；$\mathbf{x}=\mathbf{0}$ 清零权重梯度但线性/$\tanh$ 层仍可穿透输入梯度 | 第 3 章小结 #6 |
| 7. Batch Processing | “Stack inputs as rows; one matrix multiply processes the entire batch.” | 补充：总 MACs 不减少，真正提速源自 SRAM 分块 GEMM 提升算术强度与 Tensor Core 利用率；须与激活显存及优化泛化权衡 | 第 3 章小结 #7 |
| 8. Feature Mixing | “Each output feature is a weighted combination of ALL input features.” | 补充：可学出稀疏零权重；须按列做 Z-score 标准化才能比较权重大小；多层抽象须配合非线性激活与空间/词元混合算子 | 第 3 章小结 #8 |
| 10. Sparsity | “Setting weights to zero (pruning) reduces computation with minimal accuracy loss.” | 补充：置零本身不省显存和计算；CSR 索引有盈亏线（低稀疏度或小矩阵反超稠密），且现代 LLM 一次性剪枝常止步于 $\sim 50\%$ 非结构化稀疏，同为 $50\%$ 的 2:4 掉点更多 | 第 3 章小结 #10 |
| 11. Outer Product | “a ⊗ b creates a rank-1 matrix. Foundation of attention and low-rank methods.” | 补充：规范记号为 $\mathbf{a}\mathbf{b}^T$ 或 $\mathbf{a}\otimes\mathbf{b}$（含零向量秩为 $0$）；整段注意力 $\mathbf{P}\mathbf{V}=\sum_j \mathbf{P}_{:,j}\mathbf{v}_j^T$ 是外积之和而非单 Query 形式；一维数组勿误写 `a @ b.T` | 第 3 章小结 #11 |

## Chapter 4 章节引言

章节说明：[chapter-04-linear-layers/README.md](./chapter-04-linear-layers/README.md)

章节标题、引言与核心公式单独到来，还没有对应的 Problem，所以单独成节。

| 原题位置 | 原题内容 | 问题与正确内容 | 章节说明中的对应位置 |
| --- | --- | --- | --- |
| 章节引言 | “A linear layer is the fundamental building block of neural networks. It takes an input vector, multiplies it by a weight matrix, adds a bias, and produces an output.” | 不严谨。含偏置的 $\mathbf{W}\mathbf{x}+\mathbf{b}$ 满足 $f(\mathbf{0})=\mathbf{b}$，数学上是仿射变换而不是线性变换，只是工程上习惯叫线性层；许多大模型的线性层不设偏置。“the fundamental building block” 也偏绝对：线性层是最基本的组成部分之一，网络还离不开激活函数、归一化等部件 | 引言，核心公式下方说明 |
| 章节引言 | “Every fully connected layer, every embedding projection, and every attention output projection is a linear layer.” | “embedding projection” 含义不清。输入端的词嵌入查表等价于 One-Hot 向量乘嵌入矩阵（无偏置），实现上按行取值而不做矩阵乘法；把隐藏向量映射成词表 logit 的输出头 (LM Head) 才是执行矩阵乘法的线性层。注意力输出投影 $\mathbf{W}_O$ 是线性层，但部分模型（如 LLaMA 系列）不设偏置 | 引言 |
| 章节引言 | “understand why stacking linear layers without activation functions is mathematically pointless” | 说法过强。层间无激活时，$\mathbf{W}_2(\mathbf{W}_1\mathbf{x}+\mathbf{b}_1)+\mathbf{b}_2 = \mathbf{W}_2\mathbf{W}_1\mathbf{x}+(\mathbf{W}_2\mathbf{b}_1+\mathbf{b}_2)$ 坍塌为一个仿射变换，表达能力不超过单层；但中间维度较窄时它是秩受限的低秩分解，能减少参数与计算（如 LoRA、瓶颈结构），所以应说“不增加表达能力”而不是“毫无意义” | 引言；线性坍塌见 Problem 42 概念入门 §2、Problem 42 AI 拓展 §2，瓶颈的限制见 Problem 49 Step 7–8、Problem 49 AI 拓展 §1 |
| 核心公式 | “Parameters = n_in × n_out + n_out” 与 “Output shape = (n_out × 1)” | 有前提。参数量公式只在设偏置时成立，不设偏置为 $n_{\text{in}}n_{\text{out}}$；输出形状 $n_{\text{out}}\times 1$ 只对单个列向量输入成立：$N$ 个样本按行堆叠时为 $N\times n_{\text{out}}$，PyTorch `nn.Linear` 对一维输入 `(n_in,)` 返回 `(n_out,)` | 核心公式下方说明 |

## Problem 46：设计一个 3 输入、2 输出的线性层

文章：[46-design-a-linear-layer-3-inputs-2-outputs.md](./chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md)

计算（$6$ 个权重、$2$ 个偏置、共 $8$ 个参数，$\mathbf{W}$ 为 $2\times 3$、$\mathbf{b}$ 为 $2\times 1$）完全正确，问题在 Key Takeaway 的两处概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “A layer with n inputs and m outputs always has n×m + m learnable parameters.” | “always” 不成立：公式只在设偏置时成立，`bias=False`（许多大模型的线性层）时为 $nm$ | Step 5，Step 6 |
| Key Takeaway | “Counting parameters is essential for understanding model capacity and memory requirements.” | 不严谨。① 参数量只直接决定权重显存；训练显存还包括梯度、优化器状态（混合精度 Adam 约 $16$ 字节/参数），以及随批大小与序列长度增长的激活；② 参数量不等于表达能力：两个 logit 的二分类输出层 $8$ 个参数中只有 $4$ 个有效自由度，层间没有激活函数的多层也只相当于一层 | AI 拓展 §2、AI 拓展 §4，核心要点 |

## Problem 47：计算线性层的预激活输出 z = Wx + b

文章：[47-compute-pre-activation-output-z-wx-plus-b.md](./chapter-04-linear-layers/47-compute-pre-activation-output-z-wx-plus-b.md)

数值计算（$z_1 = 3.4$、$z_2 = -0.9$）完全正确，问题在 Key Takeaway 对框架行为的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “Every Dense/Linear layer in any framework (PyTorch, TensorFlow) performs exactly this: matrix multiply inputs by weights, then add bias.” | 不严谨。① 框架按行存放样本：PyTorch `nn.Linear` 存 $\mathbf{W}$（`(out, in)`）并算 `X @ weight.T + bias`，Keras `Dense` 存 `kernel` $= \mathbf{W}^T$ 并算 `X @ kernel + bias`，与列向量写法 $\mathbf{W}\mathbf{x} + \mathbf{b}$ 数学上等价；② Keras `Dense` 的 `activation` 参数不为空时，层输出的是激活值而不是 $\mathbf{z}$；③ `bias=False` / `use_bias=False` 时没有加偏置这一步，PyTorch 对二维输入用 `addmm` 在同一次 GEMM 中加偏置，并非单独的第二步；④ “exactly” 只在数学上成立，浮点下结果随数据类型（如 BF16 得到 $[3.40625, -0.8984375]$）与求和顺序在末几位不同 | AI 拓展 §2、AI 拓展 §3 |

## Problem 48：给线性层加上偏置

文章：[48-add-bias-term-to-a-linear-layer.md](./chapter-04-linear-layers/48-add-bias-term-to-a-linear-layer.md)

两条边界（$x_2 = x_1$ 与 $x_1 = x_2 - 1$）都正确，问题在平移量的说法与 Key Takeaway 的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 2 | “The boundary z = 0 is x₁ = x₂ - 1, shifted by 1 unit.” | 不严谨。$1$ 个单位是沿坐标轴（沿 $x_1$ 为 $-1$，沿 $x_2$ 为 $+1$）的移动量；两条平行边界之间的真实距离是 $\lvert b\rvert/\lVert\mathbf{w}\rVert = 1/\sqrt{2} \approx 0.7071$，方向为 $-\mathbf{w}$（左上方） | 概念入门 §1，Step 3 |
| Step 4 | “With bias, the boundary can be placed anywhere” | 不严谨。$\mathbf{w}$ 固定时，偏置只能让边界沿法向平行移动；边界的方向由 $\mathbf{w}$ 决定，$\mathbf{w}$ 与 $b$ 一起才能放出任意位置、任意方向的直线（超平面） | 概念入门 §1 |
| Key Takeaway | “Without it, every decision boundary must pass through the origin—a severe limitation that prevents learning many real-world patterns.” | 只对直接处理原始特征的单层成立。① 深层网络中，常数项也可以来自常数特征（Bias Trick）、归一化层的平移 $\beta$ 或可学习的嵌入，LLaMA 系列的线性层就都不设偏置；② 反过来，若所有层都无偏置且激活满足 $f(0) = 0$（ReLU、tanh、GELU），层数再多，输出边界仍过原点，ReLU 网络还整体正齐次，同一射线上的点同号 | AI 拓展 §1、AI 拓展 §2 |

## Problem 49：叠加两个线性层

文章：[49-stack-two-linear-layers.md](./chapter-04-linear-layers/49-stack-two-linear-layers.md)

推导（$\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1$ 为 $3 \times 3$，$\mathbf{b}' = \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2$ 为 $3 \times 1$）正确；原题没有给出数值，文章自选数值验证。问题在题面措辞与 Key Takeaway 的结论。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Problem Statement | “Show that without nonlinear activation, the composition equals a single matrix.” | 不严谨。含偏置时复合是仿射变换 $\mathbf{W}'\mathbf{x} + \mathbf{b}'$，等于单个线性层（一个矩阵加一个偏置）；只有在增广写法中才是单个矩阵 | 问题描述，Step 5 |
| Key Takeaway | “Stacking linear layers without activation is mathematically pointless—they collapse into one layer.” | 说法过强。① 坍塌后的 $\mathbf{W}'$ 秩不超过中间维度：$3 \to 2 \to 3$ 只能表达秩 $\le 2$ 的 $3 \times 3$ 矩阵，是受限的单层（有效自由度 $11$，普通 $3 \times 3$ 层为 $12$），不是任意单层；② 这种受限正是低秩分解的用途（LoRA、注意力的 $\mathbf{W}_Q^T\mathbf{W}_K$）；③ 能表达的函数相同，但训练动力学不同（参数空间中原点是鞍点） | Step 7，Step 8，AI 拓展 §1、AI 拓展 §2 |
| Key Takeaway | “Nonlinear activations (ReLU, sigmoid) between layers are what give deep networks their power to learn complex functions.” | 不完整。打断坍塌的是层间任何非线性：除激活函数外，LayerNorm、门控的逐元素乘积、注意力的 Softmax 也都是非线性的；而 Dropout、推理模式的 BatchNorm 与残差连接本身是线性（仿射）的，夹在中间挡不住坍塌 | AI 拓展 §3 |

## Problem 50：统计线性层的全部参数

文章：[50-count-total-parameters-in-a-linear-layer.md](./chapter-04-linear-layers/50-count-total-parameters-in-a-linear-layer.md)

计算（$12 + 4 = 16$，以及 $1024 \to 1024$ 的层超过一百万个参数）正确，问题在 Key Takeaway 的两处概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Key Takeaway | “Modern LLMs have billions, mostly in linear layers.” | 有条件。LLaMA-7B 的线性层（含输出头）约占 $98.05\%$，但 GPT-2 small 的词嵌入与位置嵌入约占 $31.6\%$、线性层只占约 $68.3\%$：块中线性层约为 $12d^2L$，词嵌入为 $Vd$，词表大而模型小时嵌入不可忽略 | AI 拓展 §2，核心要点 |
| Key Takeaway | “Understanding this helps you estimate memory, compute cost, and model capacity.” | 不严谨。参数量直接给出权重显存与每个 token 的大致计算量，但训练显存还包括梯度、优化器状态与激活；参数量也不等于表达能力（冗余参数、秩受限的结构） | 常见误区 |

## Problem 51：把权重矩阵画成热图

文章：[51-visualize-weight-matrix-as-a-heatmap.md](./chapter-04-linear-layers/51-visualize-weight-matrix-as-a-heatmap.md)

三个极值（$0.9$、$-0.7$、$0.1$）选对了，但其中两处下标或解释与 Step 1 的（行，列）记法不一致，颜色约定与 Key Takeaway 也不严谨。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 2 | “Strongest inhibitory: W(2,3) = -0.7 (Input 2 strongly suppresses Output 3)” | 下标写反。按 Step 1 的记法（行 = 输出，列 = 输入），$-0.7$ 位于第 $3$ 行第 $2$ 列，应为 $W_{32}$；$W_{23}$ 是 $-0.2$ | Step 3 |
| Step 3 | “Weakest connection: W(1,4) = 0.1 (Input 1 barely affects Output 4)” | 解释写反。$W_{14}$ 位于第 $1$ 行第 $4$ 列，是输入 $4$ 对输出 $1$ 的权重；$3 \times 4$ 的 $\mathbf{W}$ 只有 $3$ 个输出，不存在输出 $4$ | Step 4 |
| Step 4 | “Red/warm = positive (excitatory), Blue/cool = negative (inhibitory), White = near zero” | 有前提：色标须以 $0$ 为中心、上下限对称。若按数据取 $v_{\min} = -0.7$、$v_{\max} = 0.9$，白色落在 $0.1$，真正的 $0$ 显示为浅蓝 | Step 5，Step 8 |
| Problem Statement | “Identify which input-output connections are strongest (largest magnitude)” | 有前提：幅值只在各输入尺度相同时可比；输入 $4$ 的标准差若为 $10$，按 $W_{ij}\sigma_j$ 最强的连接变成 $W_{34}$。此外负权重只在输入非负时才总是“抑制” | AI 拓展 §1、AI 拓展 §2 |
| Key Takeaway | “structured weights suggest the network has learned meaningful features; random-looking weights may indicate underfitting or poor initialization.” | 不可靠。只有第一层（如图像输入）的权重常能直接看出结构；隐藏层神经元的顺序是任意的（$h!$ 种排列表示同一个函数），特征也常由多个神经元共同表示，训练良好的网络的权重热图也常显得杂乱。热图能可靠发现的是相同的行（对称性未打破）、全零的行列与数值爆炸 | AI 拓展 §3 |

## Problem 52：追踪单层的完整前向传播

文章：[52-forward-pass-through-a-single-linear-layer.md](./chapter-04-linear-layers/52-forward-pass-through-a-single-linear-layer.md)

数值计算（$\mathbf{W}\mathbf{x} = [0.7, 0.9]$、$\mathbf{z} = [0.8, 0.7]$、$\mathbf{a} \approx [0.69, 0.67]$）全部正确，问题在标题命名、Step 2 的残余批注、Step 5 的激活程度说法与 Key Takeaway 的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| 标题与题面 | 标题“Forward Pass Through a Single Linear Layer”，题面却包含“and sigmoid activation” | 术语边界不清。线性层到 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 为止，激活函数 $\sigma$ 属于紧随其后的非线性层（PyTorch `nn.Linear` 只算到 $\mathbf{z}$，Keras `Dense(activation=...)` 则把两步合并） | 引言，常见误区 |
| Step 2 | “z = [0.7+0.1, 0.9+(-0.2)] = [0.8, 0.7] (this is z, pre-activation, not [1.3,0.7])” | 括号内“not [1.3,0.7]”与 $0.7 + 0.1 = 0.8$ 无关，属于编辑遗留的多余批注，文章略去 | Step 2 |
| Step 5 | “a = [0.69, 0.67]. Both neurons are moderately activated.” | 有前提。“中等激活”只在值域为 $(0, 1)$ 的 Sigmoid 上相对中点 $0.5$ 与饱和区 $1$ 成立；若换成无界的 ReLU（$[0.8, 0.7]$）则没有固定强弱刻度。此外隐藏层输出或两个独立 Sigmoid 输出（和为 $1.3582 \ne 1$）都不是互斥分类概率 | Step 5，AI 拓展 §2 |
| Key Takeaway | “The signal flows left-to-right: input → multiply → add bias → activate. During training, gradients flow in reverse.” | 概括有两处不精确：① “从左到右”只是水平连线图的画法惯例，并非所有层都有加偏置（如部分大模型 `bias=False`）或激活函数（如输出层 logit 与纯线性层）；② 前向并非所有中间量都要留给反向，训练只需缓存输入 $\mathbf{x}$ 与 $\mathbf{a}$（或 $\mathbf{z}$），加偏置前的 $\mathbf{u} = \mathbf{W}\mathbf{x}$ 在加完偏置后即可释放 | 概念入门 §2，Step 6，AI 拓展 §1 |

## Problem 53：把 4 维输入降到 2 维输出

文章：[53-transform-4d-input-to-2d-output.md](./chapter-04-linear-layers/53-transform-4d-input-to-2d-output.md)

数值计算（$10$ 个参数，$z_1 = 1.0$、$z_2 = -0.2$、$\mathbf{z} = [1.0, -0.2]$）全部正确，问题在 Step 1 的前提条件、Step 5 的可恢复条件与 Key Takeaway 的两处概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 1 | “Parameters: 2×4 weights + 2 biases = 10” | 有前提：仅当设偏置时成立；`bias=False` 时只有 $8$ 个权重参数 | Step 1 |
| Step 5 | “Information is lost: you cannot recover the original 4D input from the 2D output.” | 对全空间 $\mathbb{R}^4$ 成立（存在 $2$ 维零空间，不同输入映射到同一 $\mathbf{z}$）；但若先验已知输入受限于与 $\ker(\mathbf{W})$ 互补的 $2$ 维子空间（如 $\operatorname{row}(\mathbf{W})$）或满足强稀疏先验，则仍可无损恢复 | Step 5，Step 6 |
| Key Takeaway | “they compress information by keeping only the most useful combinations of input features.” | 不严谨：一个 $2 \times 4$ 线性层只取 $2$ 个线性组合，是否“最有用”完全取决于训练目标（MSE 对应 PCA 主子空间，分类损失对应判别方向，未训练的随机权重则都不是） | AI 拓展 §1 |
| Key Takeaway | “and the compression that happens in early transformer layers.” | 与事实不符：标准 Transformer 块从输入层到输出层保持残差流宽度 $d_{\text{model}}$ 不变，FFN 甚至先升维 $d_{\text{model}} \to 4d_{\text{model}}$ 再降回 $d_{\text{model}}$；压缩发生在词/视觉分块嵌入与注意力的低秩投影（$\mathbf{W}_Q,\mathbf{W}_K,\mathbf{W}_V$ 或 KV 潜向量压缩），而不是早期层逐层缩小特征维数 | AI 拓展 §2 |

## Problem 54：无偏置线性层的原点约束

文章：[54-linear-layer-without-bias-center-constraint.md](./chapter-04-linear-layers/54-linear-layer-without-bias-center-constraint.md)

两条边界（$x_2 = x_1$ 与 $x_1 = x_2 - 1$）正确，且参数与数值沿用了 [Problem 48](./chapter-04-linear-layers/48-add-bias-term-to-a-linear-layer.md)；问题在 Step 2 的平移方向、Step 4 对无偏置可分条件的表述以及 Step 5 对工程惯例的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 2 | “Boundary: x₁ = x₂ - 1 (shifted up by 1).” | 不完整：$+1$ 只是沿 $+x_2$ 轴方向的移动量（沿 $+x_1$ 轴为 $-1$）；两条平行线之间的真实垂直（法向）距离是 $\lvert b\rvert/\lVert\mathbf{w}\rVert = 1/\sqrt{2} \approx 0.7071$ | Step 2 |
| Step 4 | “If data classes aren’t symmetric around the origin, no-bias layer cannot separate them.” | 不成立。只要两类能被某条过原点的直线放进相反开半空间，即使完全不关于原点对称（如全在第一象限的 $\{(1,0),(10,1)\}$ 与 $\{(0,1),(1,10)\}$），无偏置层也能分开；无偏置严格的充要条件是 $\mathbf{0} \notin \operatorname{conv}(\mathcal{C}_+ \cup (-\mathcal{C}_-))$ | 概念入门 §2，Step 4，常见误区 |
| Step 5 | “In practice, almost all layers include bias. Exceptions: layers right before batch normalization.” | 不完整：除 BatchNorm 之前外，现代大语言模型（如 LLaMA 系列）的注意力与前馈线性层也普遍设 `bias=False`；同时要注意 LayerNorm 沿特征轴减均值，一般不会像 BatchNorm 那样完全抵消前一层偏置 | Step 5，AI 拓展 §2 |

## Problem 55：权重共享线性层

文章：[55-shared-weight-layer.md](./chapter-04-linear-layers/55-shared-weight-layer.md)

参数量计算（不共享 $16$ 个、共享 $8$ 个、节省 $50\%$）正确，问题在概念标签混淆、题面未写偏置、Step 5 条件不完整以及 Key Takeaway 对平移不变性与参数/算力的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| 概念标签 | “Concept: How weight tying reduces parameters by reusing the same weights” | 术语混淆：同一层同向复用到多组输入、图块或时间步称为**权重共享 (Weight Sharing)**；**权重绑定 (Weight Tying)** 指嵌入与输出头这类方向相反的两层共用转置矩阵 | 概念入门 §2 |
| Given Values 与 Step 1 | Given Values 只写出 `shared W (2×3)` 未提偏置，Step 1 与 Step 2 却按 `+ 2` 计入偏置；且未提计算量 | 条件不完整：应在题面明确设偏置（不设偏置为 $12$ vs. $6$，全耦合 $6 \to 4$ 为 $28$）；同时权重共享省去的是参数与权重显存，两组依然各乘一遍 $\mathbf{W}$，分组乘加次数（$12$ 次）并未减半 | 问题描述，Step 1–3，常见误区 |
| Step 5 | “appropriate when both groups represent the same type of data (e.g., same feature space).” | 必要不充分：除特征空间一致外，还要求任务对两组扮演**对称**角色（如孪生网络、同质图块）；若两组扮演不对称角色且未加位置/角色编码，共享会抹掉角色差异 | Step 5，常见误区 |
| Key Takeaway | “It reduces parameters and enforces translation invariance.” | 概念错误：CNN 的权重共享给出的是**平移等变性**（输入平移、输出跟着平移），配合池化才得到近似的**平移不变性**；RNN 沿时间步共享权重给出的是转移规律平稳性（不随时间步改变），并非隐藏状态的平移不变 | AI 拓展 §1，常见误区 |

## Problem 56：把线性层看作几何旋转

文章：[56-linear-layer-as-geometric-rotation.md](./chapter-04-linear-layers/56-linear-layer-as-geometric-rotation.md)

矩阵与三个向量的旋转计算（$[1.414, 1.414]$、$[-1.414, 1.414]$、$[0.354, 1.768]$）在三位小数下正确，问题在旋转方向未写明、Step 5 正交与保长的条件以及 Key Takeaway 对一般线性层几何动作的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 2–3 | “horizontal vector rotates to 45°” / “vertical vector also rotates 45°” | 未说明顺/逆时针方向：$\mathbf{R}(45^\circ)$ 是**逆时针**旋转 $+45^\circ$，所以 $[0, 2]^T$ 从 $90^\circ$ 转到 $135^\circ$（$[-1.414, 1.414]^T$），而不是 $45^\circ$；象限角验算须用 `atan2(y, x)` | Step 2，Step 3 |
| Step 5 | “preserves vector lengths ($\lVert Wx\rVert = \lVert x\rVert$) since the matrix is orthogonal.” | 条件需补充：① 正交矩阵（$\mathbf{Q}^T\mathbf{Q}=\mathbf{I}$）保长保角，但除 $\det=+1$ 的旋转外还包含 $\det=-1$ 的反射；② $\lVert\mathbf{W}\mathbf{x}\rVert=\lVert\mathbf{x}\rVert$ 仅在无偏置（$\mathbf{b}=\mathbf{0}$）时成立，加偏置后只保两点间距离 | 概念入门 §2 |
| Key Takeaway | “Linear layers perform geometric transformations: rotations, reflections, scaling, and shearing. A neural network learns the specific transformation that best separates or represents the data.” | 适用范围过宽：这四种动作只完整描述无偏置的方阵线性变换；一般 $m \ne n$ 且带偏置的线性层还包含降维/升维投影与平移（由 SVD 加偏置给出）。此外纯旋转本身不改变数据的线性可分性，真正拉开与折叠表征空间还要靠缩放、投影、偏置与非线性激活 | AI 拓展 §1、AI 拓展 §2 |

## Problem 57：升维层与降维层的信息流比较

文章：[57-underdetermined-vs-overdetermined-layers.md](./chapter-04-linear-layers/57-underdetermined-vs-overdetermined-layers.md)

子空间维数（$2 \to 5$ 最多张成 $2$ 维子空间）与有损压缩（$5 \to 2$ 无法唯一还原输入）两个几何事实正确，但 Step 1–5 把“超定 / 欠定”整对概念写反，Step 2 的论证不成立，Key Takeaway 的架构结论也需要限定条件。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 1、Step 3、Step 5 | “Step 1: Underdetermined (2→5): More outputs than inputs.” / “Step 3: Overdetermined (5→2): More inputs than outputs.” / “Encoders compress (overdetermined), decoders expand (underdetermined).” | 术语写反。在线性方程组 $\mathbf{W}\mathbf{x} = \mathbf{z}$ 中，输出维数 $m$ 是方程个数、输入维数 $n$ 是未知数个数：$2 \to 5$（$5$ 个方程解 $2$ 个未知数）是**超定 (Overdetermined)**（表征学习中称**过完备 Overcomplete**）；$5 \to 2$（$2$ 个方程解 $5$ 个未知数）才是**欠定 (Underdetermined)**（表征学习中称**欠完备 Undercomplete**） | 引言，概念入门 §1，常见误区 |
| Step 2 | “Many different W matrices could produce the same output—the system is underdetermined.” | 论证不成立。① 对单个非零样本 $(\mathbf{x}, \mathbf{z})$，无论是 $5 \times 2$（$10$ 个权重、$5$ 个方程）还是 $2 \times 5$（$10$ 个权重、$2$ 个方程），都有无穷多个 $\mathbf{W}$ 给出同一输出（后者解空间维数 $8$ 还大于前者的 $5$）；② 若要求对整个输入空间所有 $\mathbf{x}$ 都产生相同映射，则两种形状下 $\mathbf{W}$ 都是唯一的 | 常见误区 |
| Key Takeaway | “Encoders should compress gradually (not too aggressively), and decoders should expand symmetrically. The bottleneck layer determines how much information the network retains.” | 不严谨。① 编码器与解码器不必对称（如 MAE 用深而宽的编码器配浅而窄的解码器，Transformer FFN 与 SAE 则采用 $d \to kd \to d$ 倒置瓶颈）；② 瓶颈维度只给出无跳连时保留有效维数的**上界**，秩亏、死亡神经元或后验坍缩都会使保留维数更少，而 U-Net 等跳连结构则可绕过瓶颈 | AI 拓展 §1、AI 拓展 §2 |

## Problem 58：计算 3 个输入样本的批量输出

文章：[58-compute-output-for-batch-of-3-inputs.md](./chapter-04-linear-layers/58-compute-output-for-batch-of-3-inputs.md)

三个输出向量（$[0.6, 0.1]$、$[0.7, -1.1]$、$[1.3, 1.0]$）的计算全部正确，问题在 Step 4 的条件、Step 5 的矩阵记号与 Key Takeaway 对 GPU 加速及训练批规模的概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Step 4 | “All three use the same W and b—the layer’s parameters don’t change between inputs.” | 有前提：仅在同一次前向（推理或同一个 mini-batch 调用 `optimizer.step()` 之前）中成立；若以批大小 $1$ 做逐样本在线梯度下降，每处理完一个样本都会更新 $\mathbf{W}$ 和 $\mathbf{b}$ | Step 4 |
| Step 5 | “In matrix form: Z = X·Wᵀ + b, where X stacks the inputs as rows.” | 记号简写。$\mathbf{X}\mathbf{W}^T$ 为 $3 \times 2$ 矩阵，$\mathbf{b}$ 为二维向量，严格的矩阵代数应写为 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_3\mathbf{b}^T$；`X @ W.T + b` 依赖一维形状 `(2,)` 的广播（若误把 `b` 存成列向量 `(2, 1)`，在 $N=m=2$ 时会静默加错轴） | 概念入门 §1，Step 5，常见误区 |
| Key Takeaway | “Instead of three separate computations, we stack inputs into a matrix and perform one large matrix multiplication. This parallelism is why modern training processes thousands of samples simultaneously.” | 需补充两处工程事实：① 合批并不减少总乘加次数（同为 $12$ 次乘加），加速源于在片上缓存复用权重以提高算术强度；② 训练中“每步处理成千上万样本”通常由单卡微批次、梯度累积与多卡数据并行共同完成，而非把数千条长序列同时塞进单张显卡显存 | AI 拓展 §1，常见误区 |

## Problem 59：两层复合 L₂ ∘ L₁ 与维度追踪

文章：[59-layer-composition-l2-after-l1.md](./chapter-04-linear-layers/59-layer-composition-l2-after-l1.md)

复合展开式（$\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1$ 为 $4 \times 3$，$\mathbf{b}' = \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2$ 为 $4 \times 1$）与参数计数（$20$ vs. $16$）均正确，问题在题面与 Key Takeaway 的三处概括。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Problem Statement 与 Key Takeaway | “compute the composed function L₂(L₁(x)) and the equivalent single-layer matrix” / “Layer composition without nonlinearity is just matrix multiplication.” | 含偏置时，普通坐标下 $L_2 \circ L_1$ 等价于一个仿射层（矩阵 $\mathbf{W}'$ 加偏置 $\mathbf{b}'$），只有在齐次增广矩阵写法 $\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1$ 中才严格是一次矩阵乘法；而且合并后的 $\mathbf{W}'$ 并非任意 $4 \times 3$ 矩阵，其秩不超过中间维度 $2$（有效自由度只有 $14 < 16$） | 概念入门 §1，Step 4，Step 5 |
| Key Takeaway | “The composed network has MORE parameters (20) than the equivalent single layer (16), wasting capacity.” | 以偏概全。① 两层参数多于单层只发生在 $k > \frac{mn}{m + n + 1}$ 时（本题 $2 > 1.5$）；在大尺寸窄瓶颈下（如 $3000 \to 20 \to 4000$），无激活两层比单层省去 $98.8\%$ 的参数，是 LoRA 等低秩分解的基础；② 训练期有时也刻意采用过参数化无激活多分支（如 RepVGG），在部署前合并回单层 | 概念入门 §2，AI 拓展 §2，常见误区 |
| Key Takeaway | “nonlinear activations aren’t just helpful—they’re mathematically necessary for depth to matter.” | 需补充两点边界：① 打断线性坍塌的不只是逐元素激活函数，LayerNorm/RMSNorm、门控乘积和 Softmax 同样提供非线性；② 若只在 $L_1, L_2$ 之间加一次激活而 $L_2$ 末尾无非线性，输出 $\mathbf{z} - \mathbf{b}_2$ 仍局限在 $\operatorname{col}(\mathbf{W}_2)$ 的 $2$ 维平面上，输出端再接非线性才能在 $\mathbb{R}^4$ 中张开满 $4$ 维 | AI 拓展 §1 |

## Problem 60：手算核对线性层的输出

文章：[60-verify-linear-layer-output-by-hand.md](./chapter-04-linear-layers/60-verify-linear-layer-output-by-hand.md)

数值计算（$\mathbf{W}\mathbf{x} = [-0.7, 1.1]$、$\mathbf{z} = [-0.6, 0.8]$）完全正确，问题在解答未做题面要求的独立验算，以及 Key Takeaway 对实际排障手段的说明不完整。

| 原题位置 | 原题内容 | 问题与正确内容 | 文章中的对应位置 |
| --- | --- | --- | --- |
| Problem Statement 与 Step 1–6 | 题面要求“verify each intermediate result”，Step 1–6 却只按行点积和加偏置算了一遍并在末尾标上“✓” | 没有执行任何独立核对：真正的验算应换用独立路径，如列视角、两阶段列和校验（中间量 $0.4$、终值 $0.2$）或逆矩阵回代 $\mathbf{W}^{-1}(\mathbf{z}-\mathbf{b}) = \mathbf{x}$ | 概念入门 §1，Step 7 |
| Key Takeaway | “being able to trace through one layer by hand helps you find bugs in shapes, transpose errors, or incorrect weight loading.” | 工程落地需补充两点：① 在 $2 \times 2$ 或 $4096 \times 4096$ 方阵层上，转置反写、`reshape` 顺序错位与漏载偏置都不会触发形状报错；② 大矩阵无法靠纸笔逐元素手乘，实际排障依靠不等维度的微缩单元测试、全零与标准基探针（零算术抽出偏置与指定列）、`strict=True` 权重加载及逐层前向钩子（并须留意 TF32 等硬件浮点容差） | 概念入门 §2，AI 拓展 §1、AI 拓展 §2，常见误区 |

## Chapter 4 总结：工程边界补充

章节说明：[chapter-04-linear-layers/README.md](./chapter-04-linear-layers/README.md)

| 总结条目 | 原总结内容 | 补充与修正的精确边界 | 本章小结对应项 |
| --- | --- | --- | --- |
| 1. Linear Layer | “Linear Layer = z = Wx + b. Matrix multiply inputs by weights, then add bias.” | 补充：$\mathbf{b}\ne\mathbf{0}$ 时是仿射变换，许多大模型设 `bias=False`；框架按行样本写 `X @ weight.T + bias`（PyTorch）或 `X @ kernel + bias`（Keras），偏置融合进 `addmm` | 第 4 章小结 #1 |
| 2. Parameters | “Parameters = n_in × n_out + n_out. A 1024→1024 layer has over 1M parameters.” | 补充：公式假定 `bias=True`（$1{,}049{,}600$，无偏置为 $1{,}048{,}576$）；参数量给出权重显存与每词元约 $2P$ FLOPs（训练约 $6P$），不等于训练显存（混合精度 Adam 约 $16$ 字节/参数加激活）或有效自由度 | 第 4 章小结 #2 |
| 3. Bias | “Bias shifts the decision boundary away from the origin, enabling flexible classification.” | 补充：沿法向平移 $\lvert b\rvert/\lVert\mathbf{w}\rVert$、斜率不变，仍是平坦超平面，解不了 XOR；无偏置可分的条件是 $\mathbf{0}\notin\operatorname{conv}(\mathcal{C}_+\cup(-\mathcal{C}_-))$；深层无偏置网络仍把边界钉在原点，大模型的偏移由嵌入与归一化提供 | 第 4 章小结 #3 |
| 4. Stacking | “Stacking linear layers without activation collapses to one layer. Nonlinearity is essential.” | 补充：坍塌为一个仿射层（仅在齐次增广形式下是单个矩阵），秩 $\le k$，当 $k<mn/(m+n+1)$ 时省参数（LoRA、$\mathbf{W}_Q^T\mathbf{W}_K$）且改变训练动力学；LayerNorm、门控与 Softmax 也能打断坍塌，Dropout、推理态 BatchNorm 与残差 `+ x` 不能 | 第 4 章小结 #4 |
| 5. Forward pass | “Forward pass: input → multiply W → add b → apply activation → output.” | 补充：线性层止于 $\mathbf{z}$；输出头可省略激活，`bias=False` 的层没有 $+\mathbf{b}$；反向传播缓存 $\mathbf{x}$ 与 $\mathbf{a}$（或 $\mathbf{z}$），不保留 $\mathbf{W}\mathbf{x}$ | 第 4 章小结 #5 |
| 6. Encoder/Decoder | “Dimension reduction (encoder) compresses information; expansion (decoder) reconstructs it.” | 补充：降维（如 $5\to2$）有非零零空间，原输入不能唯一还原，伪逆只恢复行空间分量；升维（如 $2\to5$）无激活时输出至多张成 $2$ 维子空间，并不创造信息；倒置瓶颈（$d\to4d\to d$、稀疏自编码器）先升后降 | 第 4 章小结 #6 |
| 7. Weight sharing | “Weight sharing (CNNs, RNNs) reduces parameters and enforces invariance.” | 补充：共享带来等变性，不变性还需池化；RNN 的共享给出时间平稳性而非隐藏状态的平移不变；只省参数与显存，不减每组 FLOPs，也不同于转置式权重绑定 | 第 4 章小结 #7 |
| 8. Geometry | “Linear layers perform geometric transformations: rotations, reflections, scaling.” | 补充：方阵无偏置映射还含剪切；一般 $m\times n$ 带偏置的层是 SVD（正交、缩放/投影、正交）加平移 $\mathbf{b}$；纯旋转（$\det=+1$）不改变线性可分性 | 第 4 章小结 #8 |
| 9. Batch processing | “Batch processing stacks inputs into a matrix for GPU-parallel computation.” | 补充：精确形式为 $\mathbf{Z}=\mathbf{X}\mathbf{W}^T+\mathbf{1}_N\mathbf{b}^T$（$N=m$ 时 `(m, 1)` 偏置会静默广播出错）；总 FLOPs 不变，提速来自 SRAM 权重复用（GEMV 变 GEMM），序列模型按 `B * T` 个词元批处理 | 第 4 章小结 #9 |
| 10. Verification | “Manual verification of layer outputs is essential for debugging neural networks.” | 补充：须有独立路径（列视角、两阶段校验和、$\mathbf{W}^{-1}(\mathbf{z}-\mathbf{b})$）；方阵层的转置、`reshape` 与漏载偏置错误不报形状异常，实际排障用非方阵微缩测试、全零/标准基探针、`strict=True` 与带 TF32 容差的钩子 | 第 4 章小结 #10 |
