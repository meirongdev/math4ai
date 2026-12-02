# 计算 3 个样本的批量线性层输出：外积广播与仿射叠加 (Compute Output for a Batch of 3 Inputs: Bias Broadcasting and Affine Superposition)

[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) 讲过把一批输入按行叠成矩阵 $\mathbf{X}$ 一次乘完权重的并行原理与 GPU 算术强度，但那里的式子没有偏置；[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) 带上了偏置，却只算了一个样本。本题把 $3$ 个二维样本同时送进同一个带偏置的 $2 \to 2$ 线性层，既逐个算出 $\mathbf{z}_1, \mathbf{z}_2, \mathbf{z}_3$，又把它们收拢成一个矩阵方程。

合写成矩阵形式时有两个细节最值得留心：第一，代码里的 `+ b` 依赖广播，严格的矩阵代数写法是加上秩 $1$ 外积 $\mathbf{1}_3\mathbf{b}^T$——若在代码里把偏置误存成列向量 `(2, 1)`，遇到批大小恰好等于输出维数（$2 \times 2$）时甚至不会报错，而是静默加错方向；第二，本题的第 $3$ 个样本恰好满足 $\mathbf{x}_3 = 3\mathbf{x}_1 - 0.5\mathbf{x}_2$，但由于偏置的存在，$\mathbf{z}_3$ 并**不等于** $3\mathbf{z}_1 - 0.5\mathbf{z}_2$。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 从逐样本列向量到按行堆叠的矩阵方程

对单个列向量样本 $\mathbf{x}_i \in \mathbb{R}^{n_{\text{in}} \times 1}$，线性层计算 $\mathbf{z}_i = \mathbf{W}\mathbf{x}_i + \mathbf{b}$（其中 $\mathbf{W} \in \mathbb{R}^{n_{\text{out}} \times n_{\text{in}}}$，$\mathbf{b} \in \mathbb{R}^{n_{\text{out}} \times 1}$）。

当 $N$ 个样本按**行**叠成输入矩阵 $\mathbf{X} = [\mathbf{x}_1,\ \dots,\ \mathbf{x}_N]^T \in \mathbb{R}^{N \times n_{\text{in}}}$ 时，两边取转置（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §3）：

$$\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T \in \mathbb{R}^{N \times n_{\text{out}}}$$

这里 $\mathbf{1}_N = [1, \dots, 1]^T \in \mathbb{R}^{N \times 1}$，外积 $\mathbf{1}_N\mathbf{b}^T$ 是一个把行向量 $\mathbf{b}^T$ 重复复制 $N$ 行的 $N \times n_{\text{out}}$ 矩阵（外积见 [Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md)）。在 NumPy 与 PyTorch 中，不用真的分配这份重复矩阵：把 `b` 存成一维形状 `(n_out,)`，写 `X @ W.T + b` 就会自动沿行方向**广播 (Broadcasting)**（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。

### 2. 带偏置时，样本间的线性组合怎样传到输出

当 $\mathbf{b} \ne \mathbf{0}$ 时，$f(\mathbf{x}) = \mathbf{W}\mathbf{x} + \mathbf{b}$ 是仿射映射而非线性映射。如果批内某个样本是前几个样本的线性组合 $\mathbf{x} = \sum_{k=1}^K \lambda_k\mathbf{x}_k$，那么

$$f\!\left(\sum_{k=1}^K \lambda_k\mathbf{x}_k\right) = \sum_{k=1}^K \lambda_k\mathbf{W}\mathbf{x}_k + \mathbf{b} = \sum_{k=1}^K \lambda_k f(\mathbf{x}_k) + \Bigl(1 - \sum_{k=1}^K \lambda_k\Bigr)\mathbf{b}$$

只有当系数之和 $\sum_{k=1}^K \lambda_k = 1$（称为**仿射组合 Affine Combination**，两点中点或凸组合都属于它）时，多出来的偏置修正项才为 $\mathbf{0}$，输出才直接等于输出的同系数加权和。

---

## 数学符号说明 (Notation)

- **单样本输入与输出**: $\mathbf{x}_1, \mathbf{x}_2, \mathbf{x}_3 \in \mathbb{R}^{2 \times 1}$，$\mathbf{z}_i = \mathbf{W}\mathbf{x}_i + \mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **权重矩阵与偏置**: $\mathbf{W} \in \mathbb{R}^{2 \times 2}$，$\mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **批输入与批输出矩阵**: $\mathbf{X} \in \mathbb{R}^{3 \times 2}$（每行一个样本），$\mathbf{Z} \in \mathbb{R}^{3 \times 2}$
- **全 1 列向量**: $\mathbf{1}_3 = [1, 1, 1]^T \in \mathbb{R}^{3 \times 1}$；$\mathbf{1}_3\mathbf{b}^T \in \mathbb{R}^{3 \times 2}$ 把偏置复制到每一行，$\mathbf{1}_3^T\mathbf{Z} \in \mathbb{R}^{1 \times 2}$ 对各样本行求和

---

## 实践练习 (Problem 58)

### 计算 3 个输入样本的批量输出 (Compute Output for Batch of 3 Inputs)

**难度等级**: Intermediate (中等)  
**核心概念**: 同时让多个输入样本穿过同一个线性层 (Processing Multiple Inputs Through the Same Layer Simultaneously)

#### 问题描述 (Problem Statement)

三个二维输入向量 $\mathbf{x}_1 = [1, 0]^T$、$\mathbf{x}_2 = [0, 2]^T$、$\mathbf{x}_3 = [3, -1]^T$ 穿过同一个线性层，权重矩阵为 $\mathbf{W} = \begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix}$，偏置为 $\mathbf{b} = [0.1, -0.1]^T$。计算全部三个输出向量，并写出按行堆叠的批量矩阵形式。

#### 给定数值 (Given Values)

$$\mathbf{x}_1 = \begin{bmatrix} 1 \\ 0 \end{bmatrix}, \quad \mathbf{x}_2 = \begin{bmatrix} 0 \\ 2 \end{bmatrix}, \quad \mathbf{x}_3 = \begin{bmatrix} 3 \\ -1 \end{bmatrix}, \qquad \mathbf{W} = \begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的步骤 | 数学上在做什么 | 对应步骤 |
| --- | --- | --- |
| “分别算出三个样本的输出” | 逐个计算 $\mathbf{z}_i = \mathbf{W}\mathbf{x}_i + \mathbf{b}$ | Step 1–3 |
| “同一套参数处理三个输入” | 区分单次批量前向中的参数固定与在线单样本更新 | Step 4 |
| “写成批量矩阵方程并验算” | 构造 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_3\mathbf{b}^T$ 并做跨样本求和验算 | Step 5–7 |

#### 批量计算与校验示意图 (Batch Computation & Checksum Diagram)

```text
     X (3 x 2)            W^T (2 x 2)         1_3 b^T (3 x 2)         Z (3 x 2)
  +-------------+      +---------------+     +---------------+     +---------------+
1 |  1.0    0.0 |      |  0.5     0.2  |     |  0.1    -0.1  |     |  0.6     0.1  |
2 |  0.0    2.0 |  @   |  0.3    -0.5  |  +  |  0.1    -0.1  |  =  |  0.7    -1.1  |
3 |  3.0   -1.0 |      +---------------+     |  0.1    -0.1  |     |  1.3     1.0  |
  +-------------+                            +---------------+     +---------------+
S |  4.0    1.0 |  --( @ W^T + 3 b^T )---------------------------> |  2.6     0.0  |
  +-------------+                                                  +---------------+
```

* 第 `1, 2, 3` 行分别是三个样本的输入与对应输出，注意中间乘的是转置后的 $\mathbf{W}^T$；
* 最下方 `S` 行把输入按列加总成 $[4.0, 1.0]$，经一次变换再加 $3\mathbf{b}^T$ 得到 $[2.6, 0.0]$，恰好等于输出三行之和（Step 6）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第一个样本的输出 $\mathbf{z}_1$**

$\mathbf{x}_1 = [1, 0]^T$ 是第 $1$ 个标准基向量，直接取出 $\mathbf{W}$ 的第 $1$ 列再加上 $\mathbf{b}$：

$$\mathbf{z}_1 = \mathbf{W}\begin{bmatrix} 1 \\ 0 \end{bmatrix} + \mathbf{b} = \begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 0.6 \\ 0.1 \end{bmatrix}$$

**Step 2: 计算第二个样本的输出 $\mathbf{z}_2$**

$\mathbf{x}_2 = [0, 2]^T$ 是第 $2$ 个标准基向量的 $2$ 倍，取出 $\mathbf{W}$ 第 $2$ 列的 $2$ 倍再加上 $\mathbf{b}$：

$$\mathbf{z}_2 = \mathbf{W}\begin{bmatrix} 0 \\ 2 \end{bmatrix} + \mathbf{b} = \begin{bmatrix} 0.6 \\ -1.0 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 0.7 \\ -1.1 \end{bmatrix}$$

**Step 3: 计算第三个样本的输出 $\mathbf{z}_3$**

$$\mathbf{z}_3 = \mathbf{W}\begin{bmatrix} 3 \\ -1 \end{bmatrix} + \mathbf{b} = \begin{bmatrix} 0.5 \times 3 + 0.3 \times (-1) \\ 0.2 \times 3 + (-0.5) \times (-1) \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 1.2 \\ 1.1 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 1.3 \\ 1.0 \end{bmatrix}$$

**Step 4: 参数在批内的不变性**

在同一轮前向传播（无论是推理，还是训练中同一个 mini-batch 尚未调用 `optimizer.step()` 之前）里，三个样本共用完全相同的快照 $(\mathbf{W}, \mathbf{b})$，处理顺序互不影响。只有把批大小设为 $1$ 做逐样本在线梯度下降（每算完一个样本立刻更新一次参数）时，$\mathbf{x}_2, \mathbf{x}_3$ 看到的 $\mathbf{W}$ 和 $\mathbf{b}$ 才会改变。

**Step 5: 写成按行堆叠的矩阵形式**

把三个输入作为行向量叠成 $\mathbf{X} \in \mathbb{R}^{3 \times 2}$，注意 $\mathbf{W}^T = \begin{bmatrix} 0.5 & 0.2 \\ 0.3 & -0.5 \end{bmatrix}$：

$$\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_3\mathbf{b}^T = \begin{bmatrix} 1 & 0 \\ 0 & 2 \\ 3 & -1 \end{bmatrix}\begin{bmatrix} 0.5 & 0.2 \\ 0.3 & -0.5 \end{bmatrix} + \begin{bmatrix} 0.1 & -0.1 \\ 0.1 & -0.1 \\ 0.1 & -0.1 \end{bmatrix} = \begin{bmatrix} 0.5 & 0.2 \\ 0.6 & -1.0 \\ 1.2 & 1.1 \end{bmatrix} + \begin{bmatrix} 0.1 & -0.1 \\ 0.1 & -0.1 \\ 0.1 & -0.1 \end{bmatrix} = \begin{bmatrix} 0.6 & 0.1 \\ 0.7 & -1.1 \\ 1.3 & 1.0 \end{bmatrix}$$

$\mathbf{Z}$ 的第 $1, 2, 3$ 行正是 $\mathbf{z}_1^T, \mathbf{z}_2^T, \mathbf{z}_3^T$。

**Step 6（补充）: 跨样本行和校验（一次乘法检查整批输出）**

手算整批输出时，可以把 [Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) Step 8 的校验和用左乘 $\mathbf{1}_3^T = [1, 1, 1]$ 施加到样本维上：

$$\mathbf{1}_3^T\mathbf{Z} = (\mathbf{1}_3^T\mathbf{X})\mathbf{W}^T + (\mathbf{1}_3^T\mathbf{1}_3)\mathbf{b}^T = (\mathbf{1}_3^T\mathbf{X})\mathbf{W}^T + 3\mathbf{b}^T$$

* 三行输入相加：$\mathbf{1}_3^T\mathbf{X} = [1 + 0 + 3,\ 0 + 2 - 1] = [4,\ 1]$；
* 乘 $\mathbf{W}^T$ 加 $3\mathbf{b}^T$：$[4 \times 0.5 + 1 \times 0.3,\ 4 \times 0.2 + 1 \times (-0.5)] + [0.3, -0.3] = [2.3, 0.3] + [0.3, -0.3] = [2.6,\ 0.0]$；
* 直接加 $\mathbf{Z}$ 的三行：$[0.6 + 0.7 + 1.3,\ 0.1 - 1.1 + 1.0] = [2.6,\ 0.0]$，整批无误。

**Step 7（补充）: 验证仿射组合与线性组合的差别**

留意到输入之间满足 $\mathbf{x}_3 = 3\mathbf{x}_1 - 0.5\mathbf{x}_2$（$[3, -1]^T = 3[1, 0]^T - 0.5[0, 2]^T$）。若直接拿输出做同样的组合：

$$3\mathbf{z}_1 - 0.5\mathbf{z}_2 = \begin{bmatrix} 1.8 \\ 0.3 \end{bmatrix} - \begin{bmatrix} 0.35 \\ -0.55 \end{bmatrix} = \begin{bmatrix} 1.45 \\ 0.85 \end{bmatrix} \ne \begin{bmatrix} 1.3 \\ 1.0 \end{bmatrix}$$

差额恰好来自概念入门 §2 的偏置项 $(1 - 3 + 0.5)\mathbf{b} = -1.5\mathbf{b} = [-0.15, 0.15]^T$，加上它就回到 $[1.3, 1.0]^T$。相反，若取系数和为 $1$ 的仿射组合（如中点 $0.5\mathbf{x}_1 + 0.5\mathbf{x}_2 = [0.5, 1]^T$），输出直接就是 $0.5\mathbf{z}_1 + 0.5\mathbf{z}_2 = [0.65, -0.5]^T$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. GPU 加速的真实来源，以及大模型里的 `(B, T, d)` 批维度

把 $3$ 次独立的矩阵乘向量合并成一次矩阵乘矩阵，总乘加次数并没有减少（两边都是 $3 \times 2 \times 2 = 12$ 次乘加）；GPU 之所以快得多，是因为权重矩阵从主显存 HBM 读进片上缓存后，能被批内所有行同时复用，从受限于显存带宽的 GEMV 变成高算术强度的 GEMM（完整 Roofline 分析见 [Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。

在现代训练与大模型推理中，关于“同时处理成千上万个样本”有两条关键的工程现实：

1. **序列模型把 token 数 $T$ 也并入批维度**：Transformer 中线性层的输入形状是三维张量 `(B, T, d_in)`（$B$ 条序列、每条 $T$ 个 token），`nn.Linear` 对最后一维做变换，底层等价于展平成 `(B * T, d_in)` 再乘 $\mathbf{W}^T$。因此在大模型**预填充 (Prefill)** 阶段，哪怕只有 $B = 1$ 条长 $T = 2048$ 的提示词，线性层看到的也是 $2048$ 行的矩阵乘法；而在逐词生成的**解码 (Decode)** 阶段每次只有 $T = 1$，必须靠 Continuous Batching 把多条并发请求拼到一起才能撑起批大小。
2. **超大训练批不是单卡硬塞出来的**：单张 GPU 显存往往装不下几千条长序列的中间激活；训练时的“全局数千样本 / 数百万 token 大批”通常由**单卡微批次 (Micro-batch)** + **梯度累积 (Gradient Accumulation)**（[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §2）+ **多卡数据并行**三者合力实现。

### 2. 用一批查询反解线性层：$n_{\text{in}} + 1$ 个仿射无关样本唯一确定 $(\mathbf{W}, \mathbf{b})$

批内各行在线性层与 LayerNorm 中数学独立，只在训练态 BatchNorm 中跨行耦合，浮点末位则可能受批量大小影响（详见 [Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §2、[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。除并行加速外，把 $N$ 个输入拼成批矩阵还能直接回答**模型探测（黑盒参数提取）**问题：如果只能向一个 $n_{\text{in}} \to n_{\text{out}}$ 线性层发送输入并观察输出，最少要测几个样本才能把全部 $n_{\text{out}}(n_{\text{in}} + 1)$ 个参数精确反解出来？

利用增广写法（Bias Trick，[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5），把批量方程改写为

$$\mathbf{Z} = \underbrace{\begin{bmatrix} \mathbf{X} & \mathbf{1}_N \end{bmatrix}}_{\tilde{\mathbf{X}} \in \mathbb{R}^{N \times (n_{\text{in}} + 1)}} \begin{bmatrix} \mathbf{W}^T \\ \mathbf{b}^T \end{bmatrix}$$

要唯一解出下方的 $(n_{\text{in}} + 1) \times n_{\text{out}}$ 参数矩阵，增广输入矩阵 $\tilde{\mathbf{X}}$ 必须列满秩，最少需要 $N = n_{\text{in}} + 1$ 个**仿射无关**（二维中即三点不共线）的样本。本题恰好满足：$n_{\text{in}} = 2$，虽然 $\mathbf{x}_3 = 3\mathbf{x}_1 - 0.5\mathbf{x}_2$ 与前两个样本线性相关，但系数和为 $2.5 \ne 1$（三点不共线），因此

$$\tilde{\mathbf{X}} = \begin{bmatrix} 1 & 0 & 1 \\ 0 & 2 & 1 \\ 3 & -1 & 1 \end{bmatrix}, \qquad \det(\tilde{\mathbf{X}}) = -3 \ne 0$$

直接计算 $\tilde{\mathbf{X}}^{-1}\mathbf{Z}$，一次就把 $\mathbf{W}^T$ 和 $\mathbf{b}^T$ 全部精确还原出来（若把第 $3$ 个样本换成共线中点 $[0.5, 1]^T$，则 $\det(\tilde{\mathbf{X}}) = 0$，偏置与权重无法拆开）。开放无噪声的线性输出头（logits API）之所以容易被少量查询克隆出顶层权重，数学根源就在这里。

### 3. 代码实现与数值细节

```python
import numpy as np

W = np.array([[0.5,  0.3],
              [0.2, -0.5]])
b = np.array([0.1, -0.1])                      # 一维形状 (2,)，按行自动广播
X = np.array([[1.0,  0.0],
              [0.0,  2.0],
              [3.0, -1.0]])                    # (3, 2)：每行一个样本

# Step 1-5：批量计算与外积写法核对
Z = X @ W.T + b
Z_outer = X @ W.T + np.ones((3, 1)) @ b[None, :]
print(Z.tolist(), np.allclose(Z, Z_outer))     # [[0.6, 0.1], [0.7, -1.1], [1.3, 1.0]] True

# Step 6：跨样本行和校验
print((X.sum(axis=0) @ W.T + 3 * b).round(4).tolist(), Z.sum(axis=0).round(4).tolist())
# [2.6, 0.0] [2.6, 0.0]

# Step 7：x3 = 3*x1 - 0.5*x2 的仿射修正
print((3 * Z[0] - 0.5 * Z[1]).round(4).tolist(), (3 * Z[0] - 0.5 * Z[1] - 1.5 * b).round(4).tolist())
# [1.45, 0.85] [1.3, 1.0]

# AI 拓展 §2：用 3 个不共线样本的输入输出唯一反解出 W 和 b
X_aug = np.column_stack([X, np.ones(3)])
Wb_rec = np.linalg.solve(X_aug, Z)
print(np.allclose(Wb_rec[:2].T, W), np.allclose(Wb_rec[2], b))   # True True

# 常见误区演示：当批大小 N 恰好等于输出维数 m=2 时，列向量偏置 (2, 1) 静默广播错轴
b_col = b.reshape(2, 1)
print((X[:2] @ W.T + b_col).round(4).tolist()) # [[0.6, 0.3], [0.5, -1.1]]
```

在 PyTorch 中同时验证二维批 `(3, 2)` 与三维序列批 `(2, 3, 2)`：

```python
import torch
import torch.nn as nn

layer = nn.Linear(2, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0.5, 0.3], [0.2, -0.5]]))
    layer.bias.copy_(torch.tensor([0.1, -0.1]))

X_t = torch.tensor([[1.0, 0.0], [0.0, 2.0], [3.0, -1.0]])
print(layer(X_t))                               # (3, 2)

X_seq = torch.stack([X_t, -X_t], dim=0)         # (B=2, T=3, d=2)
print(layer(X_seq).shape)                       # torch.Size([2, 3, 2])
```

### 4. 常见误区 (Common Pitfalls)

* **把偏置存成列向量 `(m, 1)` 去加 `(N, m)` 批输出**：手算列向量习惯把 $\mathbf{b}$ 写成 `(2, 1)`，但在行堆叠批矩阵 `X @ W.T`（形状 `(N, 2)`）上，$N = 3$ 时 `(3, 2) + (2, 1)` 会直接触发 `ValueError`；更隐蔽的是当批大小恰好为 $N = 2$ 时，`(2, 2) + (2, 1)` **完全不报错**，而是把 $b_1 = 0.1$ 加给了样本 $1$ 的所有输出、把 $b_2 = -0.1$ 加给了样本 $2$ 的所有输出，算出错误的 `[[0.6, 0.3], [0.5, -1.1]]`。行样本布局下偏置应存为 `(m,)` 或 `(1, m)`。
* **方阵权重下漏写转置 `X @ W + b`**：本题 $\mathbf{W}$ 是 $2 \times 2$ 方阵，`X @ W` 形状依然是 `(3, 2)`，程序不会报维度错误，但把神经元行权重当成了列权重，除对称矩阵外结果全错（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）。
* **以为批处理减少了矩阵乘法的总运算量**：$N$ 个样本合批与逐个算同为 $N n_{\text{in}} n_{\text{out}}$ 次乘加，提速来自硬件并行与片上复用权重矩阵减少显存带宽等待（AI 拓展 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **三个输入 $[1, 0]^T$、$[0, 2]^T$、$[3, -1]^T$ 穿过同一层 $\mathbf{W} = \begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix}$、$\mathbf{b} = [0.1, -0.1]^T$，分别得到 $[0.6, 0.1]^T$、$[0.7, -1.1]^T$、$[1.3, 1.0]^T$；按行堆叠后合写为 $\mathbf{Z} = \mathbf{X}\mathbf{W}^T + \mathbf{1}_3\mathbf{b}^T$，跨样本行和 $[2.6, 0.0]$ 可一次验算整批输出。**
>
> 代码中的 `+ b` 依靠形状 `(m,)` 沿样本维广播（误用 `(m, 1)` 在 $N = m$ 时会静默加错轴），且含偏置时只有系数和为 $1$ 的仿射组合才可直接传到输出。批量矩阵乘法的总 FLOPs 不变，GPU 提速源于在片上缓存复用权重；序列模型把 `B * T` 个 token 一并作为批行处理，而超大规模训练批则需结合微批次梯度累积与多卡数据并行。
