# 权重共享线性层：参数复用、对称性与计算量 (Shared Weight Layer: Parameter Reuse, Symmetry, and Compute)

[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 算过一个 $3 \to 2$ 线性层共有 $3 \times 2 + 2 = 8$ 个参数；[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) 则把多个样本按行叠在一起复用同一份权重。如果单个样本内部就有两组各 $3$ 维的特征（Group A 与 Group B），分别要变成 $2$ 维输出，一种做法是给两组各配一套独立权重（$16$ 个参数），另一种做法是让两组**共享同一套 $(\mathbf{W}, \mathbf{b})$**（$8$ 个参数）。

这就是深度学习里无处不在的**权重共享 (Weight Sharing)**：CNN 的卷积核扫过整张图的每个图块、Transformer 的前馈网络与 $\mathbf{W}_Q/\mathbf{W}_K/\mathbf{W}_V$ 作用在序列中的每个 token、孪生网络 (Siamese Network) 编码两张待比对的图片，背后都是同一件事。本题先算清参数节省，再补上工程中常被说混的三件事：权重共享省的是参数与权重显存，**不会**把分组计算量减半；它给出的是**等变性 (Equivariance)** 而不是不变性；它与跨层转置复用的**权重绑定 (Weight Tying)** 也不同。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 权重共享的两种等价写法：块对角矩阵与批处理

把 Group A（$\mathbf{x}_A \in \mathbb{R}^3$）与 Group B（$\mathbf{x}_B \in \mathbb{R}^3$）拼成整个样本 $\mathbf{x} = [\mathbf{x}_A;\, \mathbf{x}_B] \in \mathbb{R}^6$，共有三种参数化方式来输出 $\mathbf{z} = [\mathbf{z}_A;\, \mathbf{z}_B] \in \mathbb{R}^4$：

1. **全连接 $6 \to 4$（无分组隔离）**：一个完整的 $4 \times 6$ 矩阵与 $4$ 维偏置，允许 A 的输入直接影响 B 的输出，共 $4 \times 6 + 4 = 28$ 个参数；
2. **分组不共享**：两组互不串线，各自用独立参数 $(\mathbf{W}_A, \mathbf{b}_A)$ 与 $(\mathbf{W}_B, \mathbf{b}_B)$，等价于一个块对角矩阵 $\begin{bmatrix} \mathbf{W}_A & \mathbf{0} \\ \mathbf{0} & \mathbf{W}_B \end{bmatrix}$，共 $2 \times 8 = 16$ 个参数；
3. **分组权重共享**：两组复用同一套 $(\mathbf{W}, \mathbf{b})$，把整个 $6 \to 4$ 变换锁成
   $$\begin{bmatrix} \mathbf{z}_A \\ \mathbf{z}_B \end{bmatrix} = \begin{bmatrix} \mathbf{W} & \mathbf{0} \\ \mathbf{0} & \mathbf{W} \end{bmatrix}\begin{bmatrix} \mathbf{x}_A \\ \mathbf{x}_B \end{bmatrix} + \begin{bmatrix} \mathbf{b} \\ \mathbf{b} \end{bmatrix}$$
   共 $8$ 个参数。

在代码实现里，既然两组用同一套 $(\mathbf{W}, \mathbf{b})$，不必真的构造带着两块全零矩阵的 $4 \times 6$ 块对角矩阵，只需把 $(\mathbf{x}_A^T;\, \mathbf{x}_B^T)$ 当成形状 $(2, 3)$ 的一小批输入矩阵 $\mathbf{X}$，做一次 `X @ W.T + b` 就同时算出 $\mathbf{z}_A$ 与 $\mathbf{z}_B$（[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md)）。

### 2. 权重共享 (Weight Sharing) vs. 权重绑定 (Weight Tying)

两个词英文经常混用，但在网络结构上对应两种不同的复用方式：

* **权重共享 (Weight Sharing)**：把**同一方向**的同一套参数 $(\mathbf{W}, \mathbf{b})$ 重复作用在多个并列位置、时间步或分支上（如本题两组输入、CNN 滑动卷积核、Transformer 对每个 token 执行相同的 FFN）。
* **权重绑定 (Weight Tying)**：让两个**不同角色且方向相反**的层共用同一张权重矩阵及其转置，典型例子是语言模型把词嵌入矩阵 $\mathbf{E} \in \mathbb{R}^{V \times d}$ 转置为 $\mathbf{E}^T$ 直接充当输出头权重（[Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4，[Problem 50](./50-count-total-parameters-in-a-linear-layer.md) AI 拓展 §2）。

---

## 数学符号说明 (Notation)

- **两组输入与输出 (Grouped Inputs & Outputs)**: $\mathbf{x}_A, \mathbf{x}_B \in \mathbb{R}^3$，$\mathbf{z}_A, \mathbf{z}_B \in \mathbb{R}^2$；组数记作 $G$（本题 $G = 2$）
- **共享权重与偏置 (Shared Weight & Bias)**: $\mathbf{W} \in \mathbb{R}^{2 \times 3}$，$\mathbf{b} \in \mathbb{R}^2$
- **批矩阵写法 (Batched Form)**: $\mathbf{X} = \begin{bmatrix} \mathbf{x}_A^T \\ \mathbf{x}_B^T \end{bmatrix} \in \mathbb{R}^{2 \times 3}$，$\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_2\mathbf{b}^T \in \mathbb{R}^{2 \times 2}$
- **误差信号 (Error Signals)**: $\boldsymbol{\delta}_A = \partial L/\partial\mathbf{z}_A$，$\boldsymbol{\delta}_B = \partial L/\partial\mathbf{z}_B$（AI 拓展 §2）

---

## 实践练习 (Problem 55)

### 权重共享线性层 (Shared Weight Layer)

**难度等级**: Intermediate (中等)  
**核心概念**: 通过权重共享减少参数并强制两组执行相同变换 (Reducing Parameters via Weight Sharing and Enforcing Identical Transforms)

#### 问题描述 (Problem Statement)

有两组各 $3$ 维的输入（Group A 与 Group B），分别经过一个带偏置的 $3 \to 2$ 线性层（权重 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$、偏置 $\mathbf{b} \in \mathbb{R}^2$）。比较**不共享权重**与**共享同一套 $(\mathbf{W}, \mathbf{b})$** 时的参数数量与节省比例，并说明权重共享对模型行为与数据前提的要求。

#### 给定数值 (Given Values)

$$\text{Group A: } \mathbf{x}_A \in \mathbb{R}^3, \qquad \text{Group B: } \mathbf{x}_B \in \mathbb{R}^3, \qquad \text{共享层: } \mathbf{W}\ (2 \times 3),\ \mathbf{b}\ (2 \times 1)$$

#### 题意解读 (Reading the Problem)

| 题目中的问题 | 数学上在问什么 | 对应步骤 |
| --- | --- | --- |
| “不共享 vs. 共享的参数量” | 比较 $2 \times (n_{\text{out}}n_{\text{in}} + n_{\text{out}})$ 与 $n_{\text{out}}n_{\text{in}} + n_{\text{out}}$ | Step 1–3 |
| “强制施加怎样的变换” | 验证 $\mathbf{z}_A = \mathbf{W}\mathbf{x}_A + \mathbf{b}$ 与 $\mathbf{z}_B = \mathbf{W}\mathbf{x}_B + \mathbf{b}$ | Step 4 |
| “什么时候适合使用权重共享” | 特征空间一致且任务对两组对称时的适用边界 | Step 5 |

#### 权重共享示意图 (Weight Sharing Diagram)

```text
Without sharing (16 params):             With weight sharing (8 params):
+---------+   W_A, b_A (8)   +------+    +---------+   shared W, b (8)  +------+
| Group A |----------------->| z_A  |    | Group A |----+-------------->| z_A  |
| (3 in)  |                  | (2)  |    | (3 in)  |    |   W (2x3)     | (2)  |
+---------+                  +------+    +---------+    |   b (2)       +------+
                                                        | (reused)
+---------+   W_B, b_B (8)   +------+    +---------+    |               +------+
| Group B |----------------->| z_B  |    | Group B |----+-------------->| z_B  |
| (3 in)  |                  | (2)  |    | (3 in)  |                    | (2)  |
+---------+                  +------+    +---------+                    +------+
```

* 左侧两路各有独立的 $(\mathbf{W}_A, \mathbf{b}_A)$ 与 $(\mathbf{W}_B, \mathbf{b}_B)$，共 $16$ 个参数；
* 右侧两路复用同一套 $(\mathbf{W}, \mathbf{b})$，参数降为 $8$ 个，但两路仍各自执行一遍乘法与加偏置。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 不共享权重时的参数量**

每组各自需要一个 $3 \to 2$ 带偏置线性层，由 [Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) Step 5，单组参数量为 $3 \times 2 + 2 = 8$。两组分开计：

$$P_{\text{unshared}} = 2 \times (3 \times 2 + 2) = 2 \times 8 = 16$$

（若两层都不设偏置 `bias=False`，则是 $2 \times 6 = 12$；如果还允许 Group A 与 Group B 跨组全连接，则需要 $4 \times 6 + 4 = 28$ 个参数。）

**Step 2: 共享权重时的参数量**

两组使用同一套 $\mathbf{W}$ 和 $\mathbf{b}$，参数只在模型中存一份：

$$P_{\text{shared}} = 3 \times 2 + 2 = 8$$

（无偏置时为 $6$ 个参数。）

**Step 3: 参数节省比例与一般规律**

$$\text{节省比例} = \frac{16 - 8}{16} = \frac{8}{16} = 50\%$$

更一般地，如果同一套参数被 $G$ 组输入共享（例如图像切成 $G = 100$ 个小图块、序列有 $G = 512$ 个 token），总参数量始终只有 $1$ 份，相比每组独立设参节省 $(G - 1)/G$（$G = 100$ 时省去 $99\%$）。注意参数量减半**不代表计算量减半**：相比不共享的分组计算，Group A 和 Group B 仍然各要做 $2 \times 3 = 6$ 次乘加，总乘加次数依然是 $12$ 次。

**Step 4: 数值验证“强制执行相同的变换”**

取 $\mathbf{W} = \begin{bmatrix} 1.0 & -0.5 & 0.2 \\ 0.0 & 0.4 & 0.5 \end{bmatrix}$、$\mathbf{b} = \begin{bmatrix} 0.1 \\ -0.2 \end{bmatrix}$，输入 $\mathbf{x}_A = \begin{bmatrix} 2 \\ 1 \\ 0 \end{bmatrix}$、$\mathbf{x}_B = \begin{bmatrix} 0 \\ 2 \\ -1 \end{bmatrix}$：

$$\begin{aligned}
\mathbf{z}_A &= \mathbf{W}\mathbf{x}_A + \mathbf{b} = \begin{bmatrix} 2.0 - 0.5 + 0 + 0.1 \\ 0 + 0.4 + 0 - 0.2 \end{bmatrix} = \begin{bmatrix} 1.6 \\ 0.2 \end{bmatrix} \\
\mathbf{z}_B &= \mathbf{W}\mathbf{x}_B + \mathbf{b} = \begin{bmatrix} 0 - 1.0 - 0.2 + 0.1 \\ 0 + 0.8 - 0.5 - 0.2 \end{bmatrix} = \begin{bmatrix} -1.1 \\ 0.1 \end{bmatrix}
\end{aligned}$$

两组使用完全相同的提取规则：第 $1$ 个输出神经元看“第 $1$ 维减半倍第 $2$ 维加 $0.2$ 倍第 $3$ 维”，第 $2$ 个神经元看“$0.4$ 倍第 $2$ 维加 $0.5$ 倍第 $3$ 维”，输入相同就必然产出完全相同的特征表示。

**Step 5: 什么时候适合使用权重共享**

权重共享成立需要同时满足两个条件：

1. **同一特征空间**：Group A 与 Group B 的每个坐标维度含义、单位和排列顺序必须一致（比如都是同一传感器 3 通道的采样、同一张图上的局部图块、或者同一词表的嵌入向量）。如果一组是 `[面积, 房龄, 距离]`、另一组是 `[收入, 负债, 信用分]`，共用同一个 $\mathbf{W}$ 毫无意义。
2. **任务上角色对称**：两组应当接受同等规则的处理（例如对比两张人脸是否属于同一人的孪生编码器、同时扫描多个图像块）。如果两组虽然处于同一特征空间，但在任务上扮演**不对称**的角色（例如交叉注意力里的 Query 与 Key，或者两位数里的十位数字与个位数字），强行共享会抹掉角色差异，通常要拆开参数或额外加上位置/角色编码来打破对称。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 等变性 vs. 不变性：为什么权重共享给出的是平移等变

常有人把 CNN 的权重共享概括为“强迫网络满足平移不变性 (Translation Invariance)”，这是把**等变性 (Equivariance)** 与**不变性 (Invariance)** 混淆了（[卷积神经网络入门](../ai-primers/convolutional-neural-networks.md) §4.1）：

* **权重共享层本身是等变的**：在 Step 4 中，如果把 Group A 与 Group B 的位置对调，输入从 $(\mathbf{x}_A, \mathbf{x}_B)$ 变成 $(\mathbf{x}_B, \mathbf{x}_A)$，输出会变成 $(\mathbf{z}_B, \mathbf{z}_A) = ([-1.1, 0.1]^T,\ [1.6, 0.2]^T)$——输出跟着输入一起换位置（**置换等变 / 平移等变**），并**没有**保持不变。在 CNN 中，把物体从图像左边移到右边，卷积特征图上的激活峰也从左边移到右边。
* **不变性来自共享之后的对称归约（池化）**：只有把共享层输出的 $(\mathbf{z}_A, \mathbf{z}_B)$ 再做一次对称聚合（如平均池化 $\frac{1}{2}(\mathbf{z}_A + \mathbf{z}_B) = [0.25, 0.15]^T$ 或最大池化），交换 A、B 的顺序后结果才完全不变。CNN 靠“卷积（等变）+ 全局平均池化（不变）”才把平移等变变成近似的平移不变。
* **RNN 中的权重共享也不是平移不变**：RNN 在每个时间步复用同一组输入权重、隐状态权重与偏置，保证的是转移规律不随时刻变化（参数平稳性），从而能处理任意长度的序列；同一个信号出现在第 $1$ 步与第 $10$ 步时，到达第 $10$ 步的隐藏状态并不相同。

### 2. 反向传播时，多组输入怎样把梯度汇回共享权重

前向复用同一套参数 $\mathbf{W}$，意味着 $\mathbf{W}$ 同时通向 $\mathbf{z}_A$ 和 $\mathbf{z}_B$ 两路输出（[Problem 40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) AI 拓展 §2）。由多元链式法则，总损失 $L$ 对共享参数的梯度是各组梯度的**直接相加**：

$$\frac{\partial L}{\partial\mathbf{W}} = \boldsymbol{\delta}_A\mathbf{x}_A^T + \boldsymbol{\delta}_B\mathbf{x}_B^T = \boldsymbol{\Delta}^T\mathbf{X}, \qquad \frac{\partial L}{\partial\mathbf{b}} = \boldsymbol{\delta}_A + \boldsymbol{\delta}_B$$

接续 Step 4 的数值，设下游传回两组的误差分别为 $\boldsymbol{\delta}_A = [0.5, -1.0]^T$ 与 $\boldsymbol{\delta}_B = [-0.2, 0.4]^T$：

$$\begin{aligned}
\boldsymbol{\delta}_A\mathbf{x}_A^T &= \begin{bmatrix} 0.5 \\ -1.0 \end{bmatrix}\begin{bmatrix} 2 & 1 & 0 \end{bmatrix} = \begin{bmatrix} 1.0 & 0.5 & 0 \\ -2.0 & -1.0 & 0 \end{bmatrix}, \\
\boldsymbol{\delta}_B\mathbf{x}_B^T &= \begin{bmatrix} -0.2 \\ 0.4 \end{bmatrix}\begin{bmatrix} 0 & 2 & -1 \end{bmatrix} = \begin{bmatrix} 0 & -0.4 & 0.2 \\ 0 & 0.8 & -0.4 \end{bmatrix}
\end{aligned}$$

相加得

$$\frac{\partial L}{\partial\mathbf{W}} = \begin{bmatrix} 1.0 & 0.1 & 0.2 \\ -2.0 & -0.2 & -0.4 \end{bmatrix}, \qquad \frac{\partial L}{\partial\mathbf{b}} = \begin{bmatrix} 0.3 \\ -0.6 \end{bmatrix}$$

观察每一列：$x_{B,1} = 0$ 使第 $1$ 列只收到 Group A 的梯度，$x_{A,3} = 0$ 使第 $3$ 列只收到 Group B 的梯度，而第 $2$ 列在两组都有信号时把两份梯度叠加起来。工程上这带来两个直接效果：

* **统计学上**：共享一份 $\mathbf{W}$ 等于每次前向用 $G$ 倍的样本数量来共同监督同一组权重，参数估计的方差更小、不容易过拟合；
* **显存与算力上**：对比“分组不共享”，权重显存以及梯度、Adam 优化器状态显存（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2）全部减半，但前向与反向的矩阵乘加次数（FLOPs）保持不变。

### 3. 代码实现与数值细节

```python
import numpy as np

W = np.array([[1.0, -0.5, 0.2],
              [0.0,  0.4, 0.5]])
b = np.array([0.1, -0.2])
xA = np.array([2.0, 1.0, 0.0])
xB = np.array([0.0, 2.0, -1.0])

# Step 4：批矩阵写法与块对角矩阵写法等价
X_batch = np.vstack([xA, xB])                 # (2, 3)
Z_batch = X_batch @ W.T + b
W_blk = np.block([[W, np.zeros_like(W)], [np.zeros_like(W), W]])
z_blk = W_blk @ np.concatenate([xA, xB]) + np.concatenate([b, b])
print(Z_batch.tolist(), np.allclose(Z_batch.ravel(), z_blk))   # [[1.6, 0.2], [-1.1, 0.1]] True

# AI 拓展 §1：置换输入后输出对调（等变），平均池化后不变
Z_swapped = np.vstack([xB, xA]) @ W.T + b
print(Z_swapped.tolist(), np.round(Z_batch.mean(axis=0), 4))   # [[-1.1, 0.1], [1.6, 0.2]] [0.25 0.15]

# AI 拓展 §2：共享权重的反向梯度等于各组外积之和
Delta = np.array([[0.5, -1.0], [-0.2, 0.4]])
print((Delta.T @ X_batch).round(4).tolist(), Delta.sum(axis=0).round(4).tolist())
# [[1.0, 0.1, 0.2], [-2.0, -0.2, -0.4]] [0.3, -0.6]
```

在 PyTorch 中，把同一组 `nn.Linear(3, 2)` 分别调用两次与把两组合并成第 $0$ 维一次调用，反向传播累加出的 `weight.grad` 完全相同：

```python
import torch
import torch.nn as nn

shared = nn.Linear(3, 2)
with torch.no_grad():
    shared.weight.copy_(torch.tensor([[1.0, -0.5, 0.2], [0.0, 0.4, 0.5]]))
    shared.bias.copy_(torch.tensor([0.1, -0.2]))

xA_t = torch.tensor([2.0, 1.0, 0.0])
xB_t = torch.tensor([0.0, 2.0, -1.0])
zA_t = shared(xA_t)                                     # 第一次调用
zB_t = shared(xB_t)                                     # 第二次复用同一套参数
(zA_t @ torch.tensor([0.5, -1.0]) + zB_t @ torch.tensor([-0.2, 0.4])).backward()
print(shared.weight.grad, shared.bias.grad)             # 等于两组梯度之和
```

### 4. 常见误区 (Common Pitfalls)

* **以为权重共享能把计算量（FLOPs）也减半**：相比每组各自独立的 $2 \times 3$ 层，共享只让参数量与权重显存减半（$16 \to 8$），但 Group A 和 Group B 仍各需算一次 $2 \times 3$ 矩阵乘，总乘加次数依然是 $12$ 次（AI 拓展 §2）。
* **把“平移等变”说成“平移不变”**：共享权重层本身只保证输入平移或换位时输出跟着换位（等变性）；要得到输出不动的不变性，必须后续配合池化等对称归约（AI 拓展 §1）。
* **只看“同一特征空间”就强行共享权重**：如果两组输入的特征空间相同、但在任务中扮演不对称角色（如“查询 vs. 候选”或带有先后次序差异的位置）而又不补充角色/位置编码，共用同一套 $(\mathbf{W}, \mathbf{b})$ 会限制表达力（Step 5）。

---

> **核心要点 (Key Takeaway)**:  
> **对两组 $3$ 维输入各输出 $2$ 维：分组不共享需 $2 \times (3 \times 2 + 2) = 16$ 个参数（若全耦合 $6 \to 4$ 则需 $28$ 个），共享同一套 $(\mathbf{W}, \mathbf{b})$ 只需 $8$ 个参数，省参 $50\%$（有 $G$ 组时省去 $(G-1)/G$），但总乘加次数仍为 $12$ 次。**
>
> 权重共享把多层块对角变换等价写成按批矩阵计算 `X @ W.T + b`，要求各组不仅共享同一特征空间，还要在任务上具有对称性（或用位置/角色编码打破对称）。它在前向给出等变性（配合池化才得到不变性），在反向把各组梯度相加汇回同一份权重，与跨层转置复用的权重绑定属于不同机制。
