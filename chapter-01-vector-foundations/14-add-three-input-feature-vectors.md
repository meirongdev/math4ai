# 多个特征向量相加：特征融合与残差连接 (Adding Multiple Feature Vectors: Feature Fusion and Residual Connections)

在 [Problem 2](./02-vector-addition-combining-signals.md) 中，我们把两个传感器通道的向量逐元素相加，完成了最简单的“信号汇聚”。现实中的网络很少只有两路信号：多个分支（模块）各自输出一个特征向量，最后要**合并成一个向量**交给下游。本章把加法从两个向量推广到任意多个向量，并看清这个朴素操作为什么会出现在**残差连接 (Residual Connection)**、Transformer 的 residual stream 以及 BERT 的输入表示里。

从 [Problem 12](./12-linear-combination-neuron-input.md) 的视角看，向量相加就是**权重全为 $1$ 的线性组合**：$\mathbf{m} = 1\cdot\mathbf{f}_1 + 1\cdot\mathbf{f}_2 + 1\cdot\mathbf{f}_3$。这个联系在后文会再次用到。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 从两个向量到多个向量：交换律与结合律
* **生活例子**：三位评委各自给同一批选手打出三项指标的分数，汇总总分时，无论先加哪两位评委、按什么顺序，总分都不变。
* **数学表述**：向量加法满足
  * **交换律 (Commutativity)**：$\mathbf{a} + \mathbf{b} = \mathbf{b} + \mathbf{a}$；
  * **结合律 (Associativity)**：$(\mathbf{a} + \mathbf{b}) + \mathbf{c} = \mathbf{a} + (\mathbf{b} + \mathbf{c})$。

  因此 $\mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3$ 不需要括号，也可以写成求和号 $\sum_{i=1}^{3}\mathbf{f}_i$：每个分量独立地把各向量对应位置的数相加即可。
* **一个工程细节**：数学上结合律严格成立，但计算机的浮点数加法会有微小的舍入误差，不同的求和顺序可能得到末位略有差异的结果。

### 2. 相加的前提：维度对齐，且“同一位置含义相同”
* **维度必须一致**：只有同维度向量才能逐元素相加（见 [Problem 2](./02-vector-addition-combining-signals.md)）。
* **语义也要对齐**：各模块输出的第 $j$ 个分量必须代表“同一个特征维度”。因此相加发生在**同一个特征空间**里（[Problem 8](./08-feature-space-data-points-as-vectors.md)）。
* 如果各模块输出的维度不同，要么先用线性层把它们映射到同一维度，要么改用**拼接 (Concatenation)**，二者的区别见 AI 拓展 §3。

---

## 数学符号说明 (Notation)

- **特征向量 (Feature Vector)**: $\mathbf{f}_i \in \mathbb{R}^d$，第 $i$ 个模块输出的向量；本题 $d = 3$
- **分量 (Component)**: $f_{i,j}$，$\mathbf{f}_i$ 的第 $j$ 个分量
- **合并向量 (Merged Vector)**: $\mathbf{m} = \mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3 = \sum_{i=1}^{3}\mathbf{f}_i$，即 $m_j = f_{1,j} + f_{2,j} + f_{3,j}$
- **L2 范数 (L2 Norm)**: $\|\mathbf{v}\|$，向量的欧几里得长度（见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）
- **残差函数 (Residual Function)**: $F(\mathbf{x})$，某一层（或子网络）对输入 $\mathbf{x}$ 的变换；**残差连接**的输出为 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$
- **雅可比矩阵 (Jacobian)**: $\mathbf{J}_F = \partial F/\partial \mathbf{x}$，记录 $F$ 的每个输出分量对每个输入分量的变化率

---

## 实践练习 (Problem 14)

### 相加三个输入特征向量 (Add Three Input Feature Vectors)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过加法合并多个特征向量 (Combining multiple feature vectors through addition)

#### 问题描述 (Problem Statement)

三个模块分别输出特征向量：$\mathbf{f}_1 = [1, 4, -2]$，$\mathbf{f}_2 = [3, -1, 5]$，$\mathbf{f}_3 = [-2, 2, 1]$。

请计算合并向量 $\mathbf{m} = \mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3$。

#### 给定数值 (Given Values)

$$\mathbf{f}_1 = \begin{bmatrix} 1 \\ 4 \\ -2 \end{bmatrix}, \quad \mathbf{f}_2 = \begin{bmatrix} 3 \\ -1 \\ 5 \end{bmatrix}, \quad \mathbf{f}_3 = \begin{bmatrix} -2 \\ 2 \\ 1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “三个模块 (modules) 分别输出” | 三个分支各给出一个同为 $3$ 维的特征向量 | 确认维度一致、位置对齐 |
| “merged vector” | 用**逐元素相加**把三路特征融合成一路 | $m_j = f_{1,j} + f_{2,j} + f_{3,j}$，逐位计算 |
| Beginner（初学者） | 与 Problem 2 是同一机制，只是多加了一项 | 注意负号：$-2$、$-1$ 要带符号参与运算 |
| Key Takeaway 中的“残差连接” | 残差连接 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 也是一次向量相加 | 见 AI 拓展 §1：把 $\mathbf{x}$ 本身也看成一路“模块”的输出 |

原解答的四步是逐个分量求和再写出结果，没有展开两件事：**为什么三个向量相加不用考虑顺序**（Step 5 补充），以及**合并之后向量的“大小”发生了什么**（Step 6 补充）。这两点正是后文工程应用的基础。

#### 向量相加示意图 (Addition Diagram)

按列对齐，每一列是同一个特征维度：

```text
            dim 1    dim 2    dim 3
   f₁   = [    1  ,     4  ,    -2  ]
   f₂   = [    3  ,    -1  ,     5  ]
 + f₃   = [   -2  ,     2  ,     1  ]
          --------------------------------
   m    = [    2  ,     5  ,     4  ]
```

三路特征汇聚成一路：

```text
  input ──► [ Module 1 ] ──► f₁ ──┐
  input ──► [ Module 2 ] ──► f₂ ──┼──► ( + ) ──► m = f₁ + f₂ + f₃
  input ──► [ Module 3 ] ──► f₃ ──┘
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第一个分量**

$$m_1 = f_{1,1} + f_{2,1} + f_{3,1} = 1 + 3 + (-2) = 2$$

**Step 2: 计算第二个分量**

$$m_2 = f_{1,2} + f_{2,2} + f_{3,2} = 4 + (-1) + 2 = 5$$

**Step 3: 计算第三个分量**

$$m_3 = f_{1,3} + f_{2,3} + f_{3,3} = (-2) + 5 + 1 = 4$$

**Step 4: 写出结果**

$$\mathbf{m} = \begin{bmatrix} 2 \\ 5 \\ 4 \end{bmatrix} \checkmark$$

**Step 5（补充）: 换一种分组与顺序验证（结合律与交换律）**

| 计算方式 | 过程 | 结果 |
| --- | --- | --- |
| $(\mathbf{f}_1 + \mathbf{f}_2) + \mathbf{f}_3$ | $[4, 3, 3] + [-2, 2, 1]$ | $[2, 5, 4]$ |
| $\mathbf{f}_1 + (\mathbf{f}_2 + \mathbf{f}_3)$ | $[1, 4, -2] + [1, 1, 6]$ | $[2, 5, 4]$ |
| $\mathbf{f}_3 + \mathbf{f}_1 + \mathbf{f}_2$ | 换顺序逐位相加 | $[2, 5, 4]$ |

三种算法结果完全一致，符合交换律与结合律。

**Step 6（补充）: 合并之后的“大小”——范数检查**

先分别计算各向量的 L2 范数（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）：

$$\|\mathbf{f}_1\|^2 = 1 + 16 + 4 = 21,\quad \|\mathbf{f}_2\|^2 = 9 + 1 + 25 = 35,\quad \|\mathbf{f}_3\|^2 = 4 + 4 + 1 = 9,\quad \|\mathbf{m}\|^2 = 4 + 25 + 16 = 45$$

于是 $\|\mathbf{m}\| = \sqrt{45} \approx 6.708$，而三者长度之和为 $\sqrt{21} + \sqrt{35} + 3 \approx 4.583 + 5.916 + 3 = 13.499$。合并后的向量**比各部分长度之和短得多**，这是因为不同模块的信号在某些分量上相互抵消（见 AI 拓展 §4）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 残差连接 (Residual Connection)：把输入 $\mathbf{x}$ 也当作一路“模块”

残差连接（又称 skip connection）让一层的输出与它自己的输入相加：

$$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$$

```text
  x ─┬────────────────────────────┐   (skip connection: identity)
     │                            ▼
     └──► [ layer F ] ──► F(x) ──► ( + ) ──► y = x + F(x)
```

这就是本题的结构：取 $\mathbf{f}_1 = \mathbf{x}$（恒等“模块”），$\mathbf{f}_2 = F(\mathbf{x})$，做一次逐元素相加。因此**要求 $F(\mathbf{x})$ 与 $\mathbf{x}$ 形状相同**；若某层改变了维度，跳连支路上需要加一个线性投影来对齐（ResNet 在维度变化处可以用线性投影，如 $1\times 1$ 卷积，来对齐跳连支路）。

**为什么这样能帮助训练很深的网络？** 看反向传播。对 $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$ 求导，得到 $\partial\mathbf{y}/\partial\mathbf{x} = \mathbf{I} + \mathbf{J}_F$，所以损失 $\mathcal{L}$ 对输入的梯度为

$$\frac{\partial \mathcal{L}}{\partial \mathbf{x}} = \frac{\partial \mathcal{L}}{\partial \mathbf{y}}\,(\mathbf{I} + \mathbf{J}_F) = \underbrace{\frac{\partial \mathcal{L}}{\partial \mathbf{y}}}_{\text{不经过 } F \text{ 的直通路径}} + \frac{\partial \mathcal{L}}{\partial \mathbf{y}}\,\mathbf{J}_F$$

第一项**完全不穿过 $F$**，梯度可以沿着跳连直接传回浅层。用一个标量玩具模型感受差别：假设 $20$ 层、每层的局部导数大小为 $0.1$：

* 无残差：梯度是连乘 $0.1^{20} = 10^{-20}$，几乎消失；
* 有残差：每层因子变为 $(1 + 0.1)$，连乘 $1.1^{20} \approx 6.73$，没有消失。

> **限定说明**：这只是示意直通路径的玩具模型。实际深层网络还需要合适的初始化与归一化；残差连接是**缓解**而非彻底消除深层网络的训练困难。ResNet（He et al., 2015）正是借助它，把可训练的网络深度推进到了上百层。

### 2. 真实模型中的“多路相加”

* **Transformer 的 residual stream**：每个子层（注意力、前馈网络）的输出都被**加回**主干向量，经过 $K$ 个子层后
  $$\mathbf{x}_{\text{final}} = \mathbf{x}_0 + \mathbf{f}_1 + \mathbf{f}_2 + \cdots + \mathbf{f}_K$$
  也就是说，最终的表示是初始嵌入与许多模块输出的**总和**，正是本题“三个模块相加”的放大版。
* **BERT 的输入表示**：每个 token 的输入向量是 **token 嵌入 + segment 嵌入 + position 嵌入**，恰好是三个同维度向量的逐元素相加。
* **与 RoPE 的对比**：[Problem 8](./08-feature-space-data-points-as-vectors.md) 提到 RoPE 并不是把位置向量加到词向量上，而是对 query/key 向量做**旋转**，同样能注入位置信息，但不改变模长。
* **特征金字塔 (FPN)**：自顶向下的路径与横向连接的特征图通过逐元素相加融合。

### 3. 相加 (Add) 与 拼接 (Concatenate)

| | 相加 (Add) | 拼接 (Concatenate) |
| --- | --- | --- |
| 输出维度 | 不变，仍为 $d$ | 变为 $3d$ |
| 前提 | 同维度，且位置语义对齐 | 维度可以不同 |
| 来源信息 | 混合在一起，不再区分 | 分开保留 |
| 典型使用 | 残差连接、FPN | U-Net 的跳跃连接、多路特征拼接后接线性层 |

两者有一个直接的联系。把本题三个向量拼接得到 $[1, 4, -2, 3, -1, 5, -2, 2, 1]$（$9$ 维），再用 $\mathbf{W} = [\mathbf{W}_1\ \mathbf{W}_2\ \mathbf{W}_3]$ 做线性变换：

$$\mathbf{W}\begin{bmatrix}\mathbf{f}_1 \\ \mathbf{f}_2 \\ \mathbf{f}_3\end{bmatrix} = \mathbf{W}_1\mathbf{f}_1 + \mathbf{W}_2\mathbf{f}_2 + \mathbf{W}_3\mathbf{f}_3$$

取 $\mathbf{W}_i = \mathbf{I}$ 时，结果就是 $\mathbf{f}_1 + \mathbf{f}_2 + \mathbf{f}_3 = [2, 5, 4]$。所以**相加是“拼接 + 线性层”在权重固定为单位矩阵时的特例**；让权重可学习，就得到更灵活的融合。类似地，注意力的输出是 Value 向量的**加权和**，权重由 Softmax 给出、总和为 $1$，同样是线性组合（[Problem 12](./12-linear-combination-neuron-input.md)）。

### 4. 叠加、抵消与量级

* **分量层面：叠加与抵消**。第 $1$ 维是 $1 + 3 + (-2) = 2$：三个数的绝对值之和是 $6$，结果只有 $2$，因为 $-2$ 抵消了一部分。三个维度的绝对值之和分别为 $(6, 7, 8)$，而结果为 $(2, 5, 4)$。符号相反的信号会相互抵消，这与 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) 中“正权重强化、负权重抑制”是同一个道理。
* **向量层面：三角不等式 (Triangle Inequality)**。$\|\mathbf{m}\| \le \sum_i\|\mathbf{f}_i\|$，本题为 $6.708 \le 13.499$。等号仅在所有向量方向相同时成立。
* **为什么 $\|\mathbf{m}\|^2 = 45$ 而不是 $21 + 35 + 9 = 65$？** 展开平方：
  $$\|\mathbf{m}\|^2 = \sum_i \|\mathbf{f}_i\|^2 + 2\sum_{i<j}\mathbf{f}_i\cdot\mathbf{f}_j$$
  这里 $\mathbf{f}_1\cdot\mathbf{f}_2 = -11$，$\mathbf{f}_1\cdot\mathbf{f}_3 = 4$，$\mathbf{f}_2\cdot\mathbf{f}_3 = -3$，交叉项为 $2\times(-11 + 4 - 3) = -20$，所以 $65 - 20 = 45$ ✓。**只有各向量两两正交（交叉项全为 $0$）时，平方范数才等于各自平方范数之和**，这与 [Problem 13](./13-identify-basis-vectors-in-2d-space.md) 里“交叉项被正交性消掉”是同一件事。
* **残差流的幅度会增长**：若各模块的输出近似独立且零均值，累加后每个分量的方差是各项方差之和，范数倾向于随累加项数增长。这正是深层残差网络通常搭配 LayerNorm 等归一化来控制向量幅度的原因之一（[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md)）。

### 5. 相加会混合信息：什么时候还能分得开？

加法本身不记录“谁贡献了什么”。但如果各模块写入的方向**互相正交**，下游就可以用点积把它们分别读出来（[Problem 13](./13-identify-basis-vectors-in-2d-space.md) 的标准正交基读数）。例如 $\mathbf{a} = 3\hat{\mathbf{e}}_1$，$\mathbf{b} = 2\hat{\mathbf{e}}_2$，相加得 $\mathbf{m} = [3, 2, 0]$，则 $\mathbf{m}\cdot\hat{\mathbf{e}}_1 = 3$、$\mathbf{m}\cdot\hat{\mathbf{e}}_2 = 2$，各自原样恢复。方向有重叠时，读出的结果会相互干扰。高维空间中随机方向几乎正交，这是理解 residual stream 如何同时承载大量信息时常用的几何直觉。

### 6. 常见误区 (Common Pitfalls)

* **维度不一致不能直接相加**：需要先用线性层对齐，或改用拼接。
* **求和不等于平均**：求和的幅度随项数增加，平均需要再除以 $n$。本题 $\mathbf{m}/3 \approx [0.667, 1.667, 1.333]$。
* **残差连接要求同形状**：$F(\mathbf{x})$ 必须与 $\mathbf{x}$ 维度一致。
* **“数学上无关顺序”不等于“浮点上逐位相同”**：大规模并行求和时，顺序不同可能导致末位差异。

### 7. 术语加油站 (Terminology Glossary)

* **特征融合 (Feature Fusion)**：把多个来源的特征合并成一个表示，常见方式有相加、拼接和加权求和。
* **残差连接 / 跳跃连接 (Residual / Skip Connection)**：把某层的输入直接加到该层的输出上：$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$。
* **恒等映射 (Identity Mapping)**：输出等于输入的映射，即跳连支路所做的事。
* **雅可比矩阵 (Jacobian)**：向量值函数的所有偏导数组成的矩阵，描述输出对输入的局部线性变化。
* **三角不等式 (Triangle Inequality)**：$\|\mathbf{a} + \mathbf{b}\| \le \|\mathbf{a}\| + \|\mathbf{b}\|$。

---

> **核心要点 (Key Takeaway)**:  
> **多个同维度的特征向量通过逐元素相加合并：$\mathbf{m} = \sum_i \mathbf{f}_i$，本题结果为 $[2, 5, 4]$。**
>
> 这个看似简单的操作满足交换律与结合律，是权重全为 $1$ 的线性组合，也是**残差连接** $\mathbf{y} = \mathbf{x} + F(\mathbf{x})$、Transformer 的 residual stream 和 BERT 输入表示的共同基础。残差连接为梯度提供了不经过 $F$ 的直通路径（$\partial\mathbf{y}/\partial\mathbf{x} = \mathbf{I} + \mathbf{J}_F$），这是 ResNet 等很深的网络能够训练的关键原因之一。使用时要注意：相加要求维度与语义对齐，会混合各路信息，也会使幅度随项数累积，因此深层网络常配合归一化使用。
