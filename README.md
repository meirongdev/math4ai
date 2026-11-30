# 向量基石：从标量到向量运算的进阶之路 (Vector Foundations: From Scalars to Vector Operations)

本仓库旨在为 AI 研究者和工程师提供一份精炼的数学知识库，专注于支撑现代深度学习理论的基础数学概念。

## 第 1 章：向量基石 (Chapter 1: Vector Foundations)

本章的 15 篇文章位于 [`chapter-01-vector-foundations/`](./chapter-01-vector-foundations/)，章节小结与学习路径见 [第 1 章小结](./chapter-01-vector-foundations/README.md)。本章包含以下知识模块：

### 1. 基础概念 (Foundational Concepts)
*   **[标量与向量](./chapter-01-vector-foundations/01-introduction-to-scalars-and-vectors.md)**: 区分标量与向量，建立神经网络信号的直觉。

### 2. 基础运算 (Basic Operations)
*   **[向量加法](./chapter-01-vector-foundations/02-vector-addition-combining-signals.md)**: 理解信号如何通过逐元素求和进行汇聚。
*   **[向量减法](./chapter-01-vector-foundations/03-vector-subtraction-measuring-displacement.md)**: 学习如何通过减法测量特征空间中的位移与差异。
*   **[标量与向量的乘法](./chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)**: 理解权重如何通过缩放来强调或抑制特征。
*   **[多个特征向量相加](./chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)**: 把加法推广到多路特征融合，理解交换律与结合律、叠加与抵消，以及残差连接和 residual stream 背后的向量相加。

### 3. 向量的度量与相似度 (Vector Metrics & Similarity)
*   **[向量模长与 L2 范数](./chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)**: 掌握衡量向量强度的工具，以及它如何通过 L2 权重衰减约束权重大小。
*   **[向量归一化](./chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)**: 理解单位向量与向量归一化的含义（及零向量的边界情况），以及它与 Batch Norm、Layer Norm、RMSNorm 的联系与区别。
*   **[向量夹角与余弦相似度](./chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)**: 从点积的定义出发探索特征空间中的相似度测量，理解距离与余弦的关系（归一化后二者排序一致），以及注意力打分中点积与余弦相似度的关系。
*   **[比较 L1 与 L2 范数](./chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)**: 对比曼哈顿距离与欧几里得距离，理解 L1 稀疏性与 L2 权重衰减对模型解释性与泛化能力的影响。
*   **[哪个向量离原点更近](./chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)**: 用 L1/L2 距离比较向量到原点的远近，理解数值分布的“均匀度”，并由 $\operatorname{Var}(\mathbf{w}\cdot\mathbf{x})=\|\mathbf{w}\|_2^2$ 洞察 Xavier / He 权重初始化的原理。

### 4. 特征空间与多维数据表示 (Feature Spaces & Data Representation)
*   **[特征空间中的向量表示](./chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)**: 从 2D 表格数据出发，理解极坐标/直角坐标视角与三类核心尺度控制方法。
*   **[绘制三维输入向量](./chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)**: 将向量扩展到 3D RGB 色彩空间，理解亮度与色调分离，以及 CNN 卷积如何对海量像素向量做滑动点积。

### 5. 向量投影与正交分解 (Projection & Orthogonal Decomposition)
*   **[向量投影与正交分解](./chapter-01-vector-foundations/11-vector-projection-decomposing-signals.md)**: 掌握标量投影、向量投影与残差计算，理解如何将信号拆解为相关成分与正交残差，以及其在注意力机制与表征解耦中的应用。

### 6. 线性组合与神经元计算 (Linear Combinations & Neuron Computation)
*   **[线性组合与神经元输入](./chapter-01-vector-foundations/12-linear-combination-neuron-input.md)**: 理解加权求和与偏置的仿射变换结构，洞察单神经元如何通过结合非线性激活函数构建深度网络的表达能力。

### 7. 基底与坐标系 (Basis & Coordinate Systems)
*   **[识别二维空间中的基向量](./chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)**: 理解标准基向量作为 building blocks 如何唯一表示任意向量，验证标准正交性，并洞察 One-Hot 编码、嵌入查表与权重矩阵列向量背后的基底视角。

## 第 2 章：点积 (Chapter 2: Dot Product)

本章位于 [`chapter-02-dot-product/`](./chapter-02-dot-product/)，正在编写中，文章将陆续加入。章节说明与 Problem 索引见 [第 2 章说明](./chapter-02-dot-product/README.md)。本章目前包含以下知识模块：

### 1. 点积的定义与计算 (Definition & Computation)
*   **[两个二维向量的点积](./chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)**: 手算“对应相乘再求和”，推导代数定义与几何形式 $\lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert\cos\theta$ 为何相等，并理解点积在神经元、注意力、卷积与矩阵乘法中的角色，以及它同时受方向与长度影响的特点。

### 2. 点积与相似度 (Dot Product as Similarity)
*   **[把点积理解为相似度](./chapter-02-dot-product/17-interpret-dot-product-as-similarity.md)**: 由点积的符号判断锐角、正交与钝角，用象限法则和“旋转 90° 必正交”目测符号，按余弦相似度给向量对排序，并理解长度对排序的干扰、注意力中 Softmax 的相对性、高维中的近似正交与各向异性，以及“负相似 ≠ 反义”。

### 3. 神经元中的点积 (Dot Product in Neurons)
*   **[单个神经元中的点积](./chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)**: 完整走一遍“点积 → 加偏置 → Sigmoid 激活”的前向计算，从模板匹配与投影门槛理解点积的作用，并理解 Sigmoid 的饱和与斜率、log-odds 与逻辑回归、bias trick，以及从单个神经元到一批输入、一层神经元的矩阵化计算与数值稳定性。

### 4. 正交与勾股定理 (Orthogonality & the Pythagorean Theorem)
*   **[点积为零：正交的输入](./chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)**: 由 $\lVert\mathbf{a}+\mathbf{b}\rVert^2 = \lVert\mathbf{a}\rVert^2 + 2\,\mathbf{a}\cdot\mathbf{b} + \lVert\mathbf{b}\rVert^2$ 理解“点积为 0 ⟺ 勾股定理成立”，用投影、行列式和旋转后的例子解释正交的几何意义，并理解平方长度与方差按正交方向拆分（PCA 解释方差、初始化中的方差相加）、正交 vs. 不相关 vs. 独立，以及去相关特征让权重互不耦合的确切含义。

### 5. 平行与柯西-施瓦茨不等式 (Parallel Vectors & the Cauchy–Schwarz Inequality)
*   **[点积最大：平行的输入](./chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md)**: 只用点积展开式证明柯西-施瓦茨不等式 $\lvert\mathbf{a}\cdot\mathbf{b}\rvert \le \lVert\mathbf{a}\rVert\lVert\mathbf{b}\rVert$，理解“长度固定时同向点积最大、反向最小”及三角不等式的等号条件，并由“单位球面上 $\mathbf{w}\cdot\mathbf{u}$ 在 $\hat{\mathbf{w}}$ 处最大”理解模板匹配与激活最大化、最速下降与对抗样本、归一化 logit 为何需要温度，以及共线特征带来的冗余与最小范数解。

### 6. 负点积与负权重 (Negative Dot Products & Negative Weights)
*   **[负权重下的点积](./chapter-02-dot-product/21-dot-product-with-negative-weights.md)**: 逐项分析负权重对点积符号的影响（正部与负部、整体取反与补角），用柯西-施瓦茨下限与投影衡量“离反向有多近”，并理解负权重何时才是“抑制”、点积为负之后偏置与激活函数如何决定输出、负权重与“忽略”（零权重）的区别、零和卷积核为何能检测边缘，以及多任务学习中的梯度冲突与 PCGrad。

## AI 背景知识 (AI Primers)

位于 [`ai-primers/`](./ai-primers/)，与数学文章分开存放：不编号，专门解释数学文章中提到、但没有展开的 AI 概念。索引见 [AI 背景知识说明](./ai-primers/README.md)。

*   **[神经元为什么这样计算](./ai-primers/neuron-forward-pass.md)**: 零基础可读。用“判断学生能否通过”和“楼梯灯”两个例子从零设计一个神经元：加权求和选方向，偏置定位置，激活函数在那里折弯；并说明为什么用 Sigmoid 而不用阶跃函数、为什么一个神经元解决不了 XOR。
*   **[卷积神经网络入门](./ai-primers/convolutional-neural-networks.md)**: 从“层”“通道”“权重怎么数”讲起，手算卷积核的滑动点积，理解局部连接、权重共享与平移等变，以及步幅、填充、池化、感受野和一个完整 CNN 的形状变化。

## 参考资料 (Reference)
*   **[术语表 (Glossary)](./GLOSSARY.md)**: 按章拆分的术语表入口（第 1 章、第 2 章与 AI 背景知识各一份），收录核心术语、符号与易混淆概念，每条一两句定义，中英对照并标注出处；没有合适中文译法的术语（如 building blocks、logit）保留英文。

---
*注：本仓库内容持续更新中。*
