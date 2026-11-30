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
