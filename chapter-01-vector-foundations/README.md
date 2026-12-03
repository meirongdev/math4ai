# 第 1 章：向量基石 (Chapter 1: Vector Foundations)

本章从最基础的**标量与向量**出发，依次建立向量运算、长度与距离、归一化、夹角与相似度、投影、线性组合、基底等概念，并把每一个概念和深度学习中的具体机制（权重衰减、注意力、初始化……）连接起来。共 15 道 Problem。

本章的术语、符号与易混淆概念见 [第 1 章术语表](./GLOSSARY.md)（全部术语表见 [术语表索引](../GLOSSARY.md)）；按主题分组的索引见 [仓库首页](../README.md)。

---

## 本章小结 (Chapter Summary)

| # | 要点 | 核心结论 | 对应 Problem |
| --- | --- | --- | --- |
| 1 | **标量与向量 (Scalars vs. Vectors)** | 标量是单个数值（学习率、偏置）；向量是有序的一组数（输入、权重）。 | [P1](./01-introduction-to-scalars-and-vectors.md) |
| 2 | **向量运算 (Vector Operations)** | 加法汇聚信号，减法度量位移，标量乘法放大或抑制特征；三者组合起来就是线性组合（神经元的加权求和）。 | [P2](./02-vector-addition-combining-signals.md)、[P3](./03-vector-subtraction-measuring-displacement.md)、[P4](./04-scalar-vector-multiplication-scaling-signals.md)、[P14](./14-add-three-input-feature-vectors.md)、[P12](./12-linear-combination-neuron-input.md) |
| 3 | **L2 范数 (L2 Norm)** | 欧几里得长度。L2 权重衰减惩罚平方范数 $\lVert\mathbf{w}\rVert_2^2$，梯度裁剪限制梯度的范数。 | [P5](./05-vector-magnitude-l2-norm-weight-decay.md) |
| 4 | **L1 范数 (L1 Norm)** | 绝对值之和。通过把权重压成 $0$ 来促进稀疏性。 | [P9](./09-comparing-l1-and-l2-norms.md) |
| 5 | **归一化 (Normalization)** | 除以范数得到单位向量（零向量除外），是 Layer / Batch Normalization 思想的基础（二者实际做的是减均值、除以标准差的标准化，并非严格的单位长度归一化）；RMSNorm 不减均值，恰为单位向量的 $\sqrt{d}$ 倍。 | [P6](./06-vector-normalization-unit-length-stabilizing-training.md)、[P8](./08-feature-space-data-points-as-vectors.md) |
| 6 | **夹角与相似度 (Angle & Similarity)** | $\cos\theta$ 衡量两个向量方向的一致程度。注意力分数基于 Query 与 Key 的（缩放）点积，与余弦相似度密切相关。 | [P7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) |
| 7 | **投影 (Projection)** | 把信号分解为沿目标方向的相关分量与正交残差；点积 $\mathbf{a}\cdot\mathbf{b}$ 本质上是 $\mathbf{a}$ 在 $\mathbf{b}$ 方向上的投影长度乘以 $\lVert\mathbf{b}\rVert$。 | [P11](./11-vector-projection-decomposing-signals.md) |
| 8 | **基向量 (Basis Vectors)** | 任何向量都是基向量的线性组合，系数就是它的坐标。权重矩阵 $\mathbf{W}$ 的各列是标准基向量的像，训练是在为任务寻找更有用的坐标框架（学到的列通常并不正交，且仅在方阵可逆时才构成基底）。 | [P13](./13-identify-basis-vectors-in-2d-space.md) |
| 9 | **距离比较 (Distance Comparison)** | 到原点的距离就是范数。权重向量的范数决定信号被放大的倍数（输入各分量互不相关、零均值、单位方差时 $\operatorname{Var}(\mathbf{w}\cdot\mathbf{x}) = \lVert\mathbf{w}\rVert_2^2$），Xavier / He 初始化正是据此控制信号量级。 | [P15](./15-which-vector-is-closer-to-the-origin.md) |

**支撑性内容**：特征空间与坐标（[P8](./08-feature-space-data-points-as-vectors.md)）、三维 RGB 向量与 CNN 的滑动点积（[P10](./10-plotting-3d-input-vectors.md)）、线性组合与神经元输入（[P12](./12-linear-combination-neuron-input.md)）。

---

## 知识图谱与学习路径 (Knowledge Graph & Learning Path)

本章 15 篇文章沿“**基本运算 → 长度与归一化 → 方向与相似度 → 分解与重组 → 综合应用**”五个阶段展开，为[第 2 章](../chapter-02-dot-product/README.md)的**点积**打下基础：

```mermaid
flowchart LR
    subgraph G1["1. 认识对象与基本运算"]
        P1["P1 标量与向量"] --> P2["P2 向量加法：汇聚信号"]
        P2 --> P3["P3 向量减法：位移"]
        P2 --> P4["P4 数乘：缩放与翻转"]
        P3 --> P4
    end

    subgraph G2["2. 长度、距离与归一化"]
        P5["P5 L2范数与权重衰减"] --> P6["P6 归一化与归一化层"]
        P5 --> P9["P9 L1与L2：稀疏性"]
    end

    subgraph G3["3. 方向与相似度"]
        P7["P7 夹角、余弦与注意力打分"] --> P8["P8 特征空间与极坐标"]
        P8 --> P10["P10 三维RGB向量"]
    end

    subgraph G4["4. 分解与重组"]
        P11["P11 投影与正交分解"]
        P12["P12 线性组合与神经元"] --> P13["P13 基向量与坐标"]
    end

    subgraph G5["5. 综合应用"]
        P14["P14 多向量相加与残差连接"]
        P15["P15 到原点的距离与初始化"]
    end

    P4 --> P5
    P4 --> P6
    P5 --> P7
    P6 --> P7
    P3 --> P11
    P7 --> P11
    P4 --> P12
    P2 --> P14
    P12 --> P14
    P5 --> P15
    P9 --> P15
    P7 --> CH2["第2章: 点积"]
    P11 --> CH2
    P12 --> CH2
```

### 建议学习路径 (Learning Path)

1. **认识对象与基本运算**：标量与向量（P1）→ 加法、减法、标量乘法（P2–P4）。
2. **长度、距离与归一化**：L2 范数（P5）→ 归一化（P6）→ L1 与 L2 的比较（P9）。
3. **方向与相似度**：夹角与余弦相似度（P7）→ 特征空间中的极坐标与尺度控制（P8）→ 三维输入向量（P10）。
4. **分解与重组**：投影与正交分解（P11）→ 线性组合与神经元（P12）→ 基底与坐标（P13）。
5. **综合应用**：多个向量相加与残差连接（P14）→ 到原点的距离与初始化（P15）。

> P14、P15 的练习本身只需要 P2、P5 的计算，可以提前做；但它们的 AI 拓展部分用到了 P7（点积与夹角）、P12（神经元与矩阵乘向量）和 P13（标准正交基与近似正交），建议放在最后读。

## Problem 索引 (Problem Index)

| Problem | 主题 | 难度 |
| --- | --- | --- |
| [01](./01-introduction-to-scalars-and-vectors.md) | 标量与向量 | Beginner |
| [02](./02-vector-addition-combining-signals.md) | 向量加法：信号的汇聚 | Beginner |
| [03](./03-vector-subtraction-measuring-displacement.md) | 向量减法：测量位移 | Beginner |
| [04](./04-scalar-vector-multiplication-scaling-signals.md) | 标量与向量的乘法：缩放与翻转 | Beginner |
| [05](./05-vector-magnitude-l2-norm-weight-decay.md) | 向量模长与 L2 范数 | Beginner |
| [06](./06-vector-normalization-unit-length-stabilizing-training.md) | 向量归一化 | Beginner |
| [07](./07-vector-angle-cosine-similarity-attention-mechanisms.md) | 向量夹角与余弦相似度 | Intermediate |
| [08](./08-feature-space-data-points-as-vectors.md) | 特征空间中的向量表示 | Beginner |
| [09](./09-comparing-l1-and-l2-norms.md) | 比较 L1 与 L2 范数 | Intermediate |
| [10](./10-plotting-3d-input-vectors.md) | 绘制三维输入向量 | Beginner |
| [11](./11-vector-projection-decomposing-signals.md) | 向量投影与正交分解 | Intermediate |
| [12](./12-linear-combination-neuron-input.md) | 线性组合与神经元输入 | Intermediate |
| [13](./13-identify-basis-vectors-in-2d-space.md) | 识别二维空间中的基向量 | Intermediate |
| [14](./14-add-three-input-feature-vectors.md) | 多个特征向量相加 | Beginner |
| [15](./15-which-vector-is-closer-to-the-origin.md) | 哪个向量离原点更近 | Beginner |
