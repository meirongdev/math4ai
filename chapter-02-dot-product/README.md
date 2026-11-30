# 第 2 章：点积 (Chapter 2: Dot Product)

点积 (Dot Product) 是神经网络中最基本、执行次数最多的运算：每个神经元的加权求和、注意力机制的相关性打分、卷积核每一次滑动得到的响应，归根结底都是同一个计算，即**把对应分量相乘，再把乘积加起来**。本章从手算点积与几何意义出发，经正交、平行、负权重、批量计算、投影重构、滤波器与加权投票，最终抵达 Transformer 的单头与多头注意力机制，共 15 道 Problem。

**核心公式 (Key Formula)**：

$$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = a_1b_1 + a_2b_2 + \cdots + a_nb_n = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$$

本章的术语、符号与易混淆概念见 [第 2 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；全部章节的索引见 [仓库首页](../README.md)。下一章将继续深入 [第 3 章：矩阵乘法 (Matrix Multiplication)](../chapter-03-matrix-multiplication/README.md)。

---

## 与第 1 章的衔接 (Where Chapter 1 Already Used It)

[第 1 章](../chapter-01-vector-foundations/README.md)已经在多处用到点积，本章会在这些基础上系统地展开：

* [Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)：用点积定义夹角与余弦相似度（几何形式的推导见 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)，用点积的符号给向量对按相似度排序见 [Problem 17](./17-interpret-dot-product-as-similarity.md)，保证余弦落在 $[-1, 1]$ 的柯西-施瓦茨不等式的证明与等号条件见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md)；用范数归一化点积得到尺度不变的余弦相似度、向量数据库预归一化（MIPS）与模长承载的信息见 [Problem 25](./25-dot-product-in-cosine-similarity-formula.md)；Query/Key 点积打分、$1/\sqrt{d_k}$ 缩放、因果掩码、Value 聚合与 `QK-Norm` 见 [Problem 29](./29-compute-attention-score-using-dot-product.md)；多头注意力的子空间拆分、为什么必须先按头 Softmax 再拼接投影以及 MQA/GQA/KV Cache 见 [Problem 30](./30-multi-head-dot-product-simplified.md)）；
* [Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)：逐元素乘法（Hadamard 积）与标量乘法的区别（把 Hadamard 积与点积并排对比、理解对角矩阵表示、正交坐标系不变性与 SwiGLU/LSTM 中的先投影再门控见 [Problem 28](./28-dot-product-vs-element-wise-multiplication.md)）；
* [Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)：CNN 的卷积是点积在图像网格上的滑动计算（对局部像素行算滤波响应、`im2col` 与直流亮度偏置拆解见 [Problem 26](./26-apply-dot-product-to-image-pixel-row.md)）；
* [Problem 11](../chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)：用点积定义标量投影与向量投影（反过来把两个正交的部分拼起来、验证勾股定理，见 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md)；用投影去掉两个任务梯度之间相互冲突的分量，见 [Problem 21](./21-dot-product-with-negative-weights.md)；用单位方向上的点积重构输入信号、定义投影矩阵并理解它与 PCA 和线性自编码器的关系，见 [Problem 23](./23-reconstruct-input-signal-using-dot-product.md)）；
* [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)：把神经元的加权求和写成 $z = \mathbf{w}\cdot\mathbf{x} + b$（加上激活函数的完整前向计算见 [Problem 18](./18-dot-product-in-a-single-neuron.md)；同一个权重向量作用于一批输入、矩阵乘向量的行视角与列视角见 [Problem 22](./22-batch-dot-product-across-four-inputs.md)；同一个输入送进多个神经元 $\mathbf{W}\mathbf{x}$、比较谁的响应更强见 [Problem 24](./24-compare-two-dot-products-choose-larger.md)；概率单纯形上的加权投票与凸组合、模型集成软投票见 [Problem 27](./27-weighted-voting-3-inputs-3-weights.md)）；
* [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)：在标准正交基下，用点积直接读出坐标（截断到前 $k$ 个标准正交方向做投影重构，见 [Problem 23](./23-reconstruct-input-signal-using-dot-product.md)）；
* [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)、[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)：相加后平方范数中的交叉项、方差的逐项相加（为什么正交或不相关时可以直接相加，见 [Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）。

---

## 本章小结 (Chapter Summary)

| # | 要点 | 核心结论（含工程边界） | 对应 Problem |
| --- | --- | --- | --- |
| 1 | **点积定义 (Dot Product)** | 对应分量相乘再求和，把两个同维向量压缩为一个标量；等价于 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$，同时受方向与长度影响，区别于保留维度的 Hadamard 积 $\mathbf{a}\odot\mathbf{b}$。 | [P16](./16-compute-dot-product-of-two-2d-vectors.md)、[P28](./28-dot-product-vs-element-wise-multiplication.md) |
| 2 | **相似度与正交 (Similarity & Orthogonality)** | 点积符号区分锐角（正）、正交（零）与钝角（负）；$\mathbf{a}\cdot\mathbf{b}=0$ 当且仅当勾股定理成立、平方长度与方差可按正交轴拆分，但不等于统计独立。 | [P17](./17-interpret-dot-product-as-similarity.md)、[P19](./19-zero-dot-product-orthogonal-inputs.md)、[P21](./21-dot-product-with-negative-weights.md) |
| 3 | **神经元核心 (Neuron Core)** | $z = \mathbf{w}\cdot\mathbf{x} + b$ 配合激活函数构成神经元（`bias trick` 可把 $b$ 并入点积）；负权重只在输入非负时才一定拉低 $z$，并非“忽略”（零权重才是）。 | [P18](./18-dot-product-in-a-single-neuron.md)、[P21](./21-dot-product-with-negative-weights.md) |
| 4 | **余弦相似度 (Cosine Similarity)** | 用 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$ 归一化点积，把向量投影到单位超球面实现尺度不变；向量库常离线 L2 归一化后在线走纯点积 (MIPS)，但应留意模长有时编码语义特异性。 | [P25](./25-dot-product-in-cosine-similarity-formula.md) |
| 5 | **批量处理与多单元竞争 (Batch Processing)** | 共享权重扫过一批样本写作 $\mathbf{z}=\mathbf{X}\mathbf{w}$，单输入送入多个神经元写作 $\mathbf{z}=\mathbf{W}\mathbf{x}$；批处理通过权重复用提升 GPU 算术强度与吞吐量。 | [P22](./22-batch-dot-product-across-four-inputs.md)、[P24](./24-compare-two-dot-products-choose-larger.md) |
| 6 | **特征检测与投影重构 (Feature Detection & Projection)** | 柯西-施瓦茨保证固定长度下同向点积最大；沿单位方向或标准正交子空间 $\mathbf{U}_k\mathbf{U}_k^T$ 做点积投影可最小化重构误差，是 PCA、线性自编码器与低秩近似的核心。 | [P20](./20-maximum-dot-product-parallel-inputs.md)、[P23](./23-reconstruct-input-signal-using-dot-product.md)、[P24](./24-compare-two-dot-products-choose-larger.md) |
| 7 | **卷积滤波 (Convolution)** | 滤波器对局部像素块滑动做点积（框架实现为互相关，工程上经 `im2col` 转化为 GEMM）；当 $\sum w_i \ne 0$ 时，响应会混入平均亮度直流项 $\bar{x}\sum w_i$。 | [P26](./26-apply-dot-product-to-image-pixel-row.md) |
| 8 | **加权投票与门控 (Weighted Voting & Gating)** | $w_i \ge 0,\ \sum w_i = 1$ 时点积为概率单纯形上的凸组合（需校准输入防极端值劫持）；Hadamard 积负责保留维度的按通道调制，与点积在 LSTM / SwiGLU 中接力配合。 | [P27](./27-weighted-voting-3-inputs-3-weights.md)、[P28](./28-dot-product-vs-element-wise-multiplication.md) |
| 9 | **注意力机制 (Attention Mechanism)** | Query 与 Key 的缩放点积 $\mathbf{q}\cdot\mathbf{k}_i/\sqrt{d_k}$ 衡量相关性，配合因果掩码 $-\infty$ 与 Safe Softmax，最终对各自投影的 Value 向量做凸组合聚合。 | [P29](./29-compute-attention-score-using-dot-product.md) |
| 10 | **多头并行 (Multi-Head Attention)** | 将 Q/K/V 拆入多个低维子空间各自计算独立 Softmax 与 Value 加权，再拼接各头 Value 输出并经 $\mathbf{W}_O$ 投影融合；现代大模型通过 MQA/GQA 共享 KV 压缩推理显存。 | [P30](./30-multi-head-dot-product-simplified.md) |

---

## 知识图谱与学习路径 (Knowledge Graph & Learning Path)

本章 15 篇文章沿“**几何与不等式直觉 → 线性投影与信号拆解 → 神经元与 CNN 积木 → Transformer 注意力**”四条主线展开，为下一章**矩阵乘法**铺平道路：

```mermaid
flowchart LR
    subgraph G1["1. 代数、几何与不等式基础"]
        P16["P16 2D点积代数与几何"] --> P17["P17 符号、夹角与排序"]
        P17 --> P19["P19 正交与勾股定理"]
        P17 --> P20["P20 平行与柯西-施瓦茨"]
        P17 --> P25["P25 余弦相似度与单位球面"]
    end

    subgraph G2["2. 投影与信号重构"]
        P19 --> P23["P23 投影矩阵、PCA与低秩近似"]
    end

    subgraph G3["3. 神经元、CNN与门控积木"]
        P16 --> P18["P18 单神经元前向与Sigmoid"]
        P18 --> P21["P21 负权重、抑制与零和核"]
        P18 --> P22["P22 批量点积 Xw 与GPU算术强度"]
        P20 --> P24["P24 多神经元竞争 Wx 与余弦分类器"]
        P21 --> P26["P26 像素行滤波、直流项与im2col"]
        P18 --> P27["P27 凸组合加权投票与置信度校准"]
        P16 --> P28["P28 点积 vs Hadamard门控(SwiGLU)"]
    end

    subgraph G4["4. Transformer 注意力机制"]
        P25 --> P29["P29 注意力打分、缩放、掩码与Value"]
        P22 --> P29
        P27 --> P29
        P29 --> P30["P30 多头并行子空间(MHA/GQA)"]
        P23 --> P30
    end

    P22 --> CH3["第3章: 矩阵乘法 (P31-P45)"]
    P24 --> CH3
    P30 --> CH3
```

### 建议学习路径 (Learning Path)

1. **筑基（P16–P21）**：掌握点积的两种等价写法（P16）与符号几何（P17），走进单神经元前向计算（P18），再系统吃透正交（P19）、平行极值（P20）与负权重/零和核（P21）。
2. **矩阵化与重构（P22–P25）**：把单次点积升级为批量 $\mathbf{X}\mathbf{w}$（P22）与多输出 $\mathbf{W}\mathbf{x}$（P24），打通正交投影重构与 PCA（P23），并用单位超球面上的余弦相似度与 MIPS 收拢几何直觉（P25）。
3. **视觉滤波与门控对比（P26–P28）**：看清局部点积在 CNN 滤波中的直流亮度陷阱与 `im2col`（P26）、单纯形加权投票的校准边界（P27），以及保留维度的 Hadamard 积如何与点积协同工作（P28）。
4. **登顶 Transformer（P29–P30）**：将点积、批量计算、凸组合和子空间拆分全部汇聚到单头注意力（P29）与多头并行注意力（P30），自然过渡到第 3 章完整的矩阵乘法计算世界。

## Problem 索引 (Problem Index)

| Problem | 主题 | 难度 |
| --- | --- | --- |
| [16](./16-compute-dot-product-of-two-2d-vectors.md) | 两个二维向量的点积：对应相乘，再求和 | Beginner |
| [17](./17-interpret-dot-product-as-similarity.md) | 把点积理解为相似度：由符号判断锐角、正交、钝角，并按余弦给向量对排序 | Beginner |
| [18](./18-dot-product-in-a-single-neuron.md) | 单个神经元中的点积：点积 → 加偏置 → Sigmoid 激活的完整前向计算 | Beginner |
| [19](./19-zero-dot-product-orthogonal-inputs.md) | 点积为零：正交、交叉项消失与勾股定理，以及正交、不相关、独立的区别 | Beginner |
| [20](./20-maximum-dot-product-parallel-inputs.md) | 点积最大：同向平行、柯西-施瓦茨不等式及其等号条件，以及“最大”为什么必须固定长度 | Beginner |
| [21](./21-dot-product-with-negative-weights.md) | 负权重下的点积：负权重只翻转它自己那一项，钝角、补角与接近反向，以及负权重何时才是“抑制” | Intermediate |
| [22](./22-batch-dot-product-across-four-inputs.md) | 批量点积：同一个权重向量与一批输入分别做点积，即 $\mathbf{z} = \mathbf{X}\mathbf{w}$；行视角与列视角、前向独立与梯度汇总，以及批量为什么快 | Intermediate |
| [23](./23-reconstruct-input-signal-using-dot-product.md) | 用点积重构输入信号：标量投影、向量投影、重构误差与最佳逼近定理，以及投影矩阵 $\mathbf{U}_k\mathbf{U}_k^T$、PCA 中心化、线性自编码器与低秩近似 | Intermediate |
| [24](./24-compare-two-dot-products-choose-larger.md) | 比较两个点积：同一个输入送进两个神经元，差向量与分界线，点积更大不等于方向更一致（权重长度的影响），以及偏置、Softmax 竞争与间隔 | Beginner |
| [25](./25-dot-product-in-cosine-similarity-formula.md) | 余弦相似度公式中的点积：剥离长度度量纯粹方向，尺度不变性与单位超球面，向量库预归一化（MIPS）以及模长编码的信息 | Intermediate |
| [26](./26-apply-dot-product-to-image-pixel-row.md) | 对图像像素行计算点积：卷积滤波器响应、平均亮度直流项与对比度拆解、`im2col` 矩阵乘法与互相关差异 | Intermediate |
| [27](./27-weighted-voting-3-inputs-3-weights.md) | 加权投票：概率单纯形上的凸组合与加权平均、Logit 投票 vs. 概率投票、未校准极端输入反超及与一般神经元的区别 | Beginner |
| [28](./28-dot-product-vs-element-wise-multiplication.md) | 点积 vs. 逐元素乘法：标量坍缩与维度保留、对角矩阵表示、坐标系不变性、SwiGLU/LSTM 门控与广播变成外积的陷阱 | Intermediate |
| [29](./29-compute-attention-score-using-dot-product.md) | 用点积计算注意力分数：Query 与 Key 打分、未缩放 vs. $1/\sqrt{d_k}$ 缩放 Softmax、因果掩码、Value 加权聚合与 `QK-Norm` | Intermediate |
| [30](./30-multi-head-dot-product-simplified.md) | 多头点积（简化版）：并行子空间点积、为什么线性拼接分数会退化成单头点积、按头独立 Softmax 后拼接 Value 的威力及 GQA/KV Cache | Expert |
