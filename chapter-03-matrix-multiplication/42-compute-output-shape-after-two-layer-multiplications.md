# 两层矩阵乘法后的输出形状追踪：顺序、结合律与架构维度模式 (Compute Output Shape After Two Layer Multiplications: Ordering, Associativity, and Architectural Dimension Patterns)

[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md) 演练了单步矩阵乘法的形状检查，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 计算了单层 $\mathbf{W}\mathbf{x}$。真实的深度网络由多级层首尾相接串联而成：前一层输出的维度，直接变成下一层输入的维度。本篇用列向量记号追踪一个经典的两层压缩网络——$4 \times 1$ 输入 $\mathbf{x}$ 先经 $3 \times 4$ 权重矩阵 $\mathbf{W}_1$，再经 $2 \times 3$ 权重矩阵 $\mathbf{W}_2$，走完 $4\text{D} \to 3\text{D} \to 2\text{D}$ 的完整链路。

沿着这两步乘法往下深挖，会引出工程中三条极重要的规律：第一，列向量写法是**从右往左**串联成 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$，把顺序写反成 $\mathbf{W}_1\mathbf{W}_2$ 会直接触发维度不匹配；第二，虽然数学上 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$ 满足结合律（没有非线性激活时两层会坍塌成一层），但两种加括号方式在单样本与大批量推理下的计算量截然不同；第三，“压缩维度是编码器、扩张维度是解码器”只是部分架构（如瓶颈自编码器）的直觉，在稀疏自编码器 (SAE)、CNN 通道与 Transformer 中常常恰恰相反。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 多层串联的“接口接力”与反序书写

把两层全连接变换先后作用在列向量 $\mathbf{x} \in \mathbb{R}^{4 \times 1}$ 上：

* 第 $1$ 层要求 $\mathbf{W}_1$ 的**列数**等于输入维 $4$，它的**行数** $3$ 决定了隐藏向量 $\mathbf{z}_1$ 的维度；
* 第 $2$ 层吃进 $\mathbf{z}_1$（$3 \times 1$），因此 $\mathbf{W}_2$ 的**列数**必须等于上一层的输出维 $3$，它的**行数** $2$ 决定最终输出 $\mathbf{z}_2$ 的维度。

写成一条算式时，最先作用的 $\mathbf{W}_1$ 靠着 $\mathbf{x}$ 在右侧，后作用的 $\mathbf{W}_2$ 左乘在更外面（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3）：

$$\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}) \quad:\quad \underbrace{(2 \times \mathbf{3})}_{\mathbf{W}_2}\underbrace{(\mathbf{3} \times \mathbf{4})}_{\mathbf{W}_1}\underbrace{(\mathbf{4} \times 1)}_{\mathbf{x}} = (2 \times 1)$$

这里必须留意两种框架习惯的阅读方向差异（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §1）：

| 写法约定 | 两层串联公式 | 阅读/执行方向 | 本题 $\mathbf{W}_1,\ \mathbf{W}_2$ 形状 |
| --- | --- | --- | --- |
| **数学列向量约定**（本篇） | $\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ | **从右往左**：先算 $\mathbf{W}_1\mathbf{x}$，再左乘 $\mathbf{W}_2$ | $\mathbf{W}_1$: `(3, 4)`，$\mathbf{W}_2$: `(2, 3)` |
| **工程行样本约定**（PyTorch / Keras） | `X @ W1.T @ W2.T` | **从左往右**：先乘第 $1$ 层，再右乘第 $2$ 层 | `nn.Linear(4, 3)` 存 `(3, 4)`，`nn.Linear(3, 2)` 存 `(2, 3)` |

### 2. 结合律、线性坍塌与两种括号的计算量差

矩阵乘法满足**结合律 (Associativity)**（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3）：

$$\mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} = \mathbf{W}_{\text{eq}}\mathbf{x}$$

这意味着只要两层之间**没有非线性激活函数**，任意 $L$ 层纯线性变换叠在一起都会发生**线性坍塌 (Linear Collapse)**，等价于乘以单个 $2 \times 4$ 矩阵 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$（若包含偏置 $\mathbf{b}_1, \mathbf{b}_2$，两层仿射变换也同样坍塌为 $\mathbf{W}_{\text{eq}}\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$）。

但“数学上相等”不代表“算起来一样快”！对比两种计算顺序的乘加次数 (MACs)：

| 计算顺序 | 先算什么、再算什么 | 单样本（$N = 1$）MACs | 批大小 $N = 1000$（合并 $\mathbf{W}_{\text{eq}}$ 一次复用） |
| --- | --- | --- | --- |
| **逐层算** $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ | 先 $(3\times 4)(4\times 1) \to 12$，再 $(2\times 3)(3\times 1) \to 6$ | **$18$**（更省！） | $18N = 18{,}000$ |
| **先合矩阵** $(\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$ | 先 $(2\times 3)(3\times 4) \to 24$，再 $(2\times 4)(4\times 1) \to 8$ | $32$（多出近 $1$ 倍） | **$24 + 8N = 8{,}024$**（合并一次后少一半多！） |

结论非常反直觉：**算单条向量时，“先乘向量、永远让矩阵乘向量”最省（$18$ vs. $32$）；但若两层之间真的没有非线性且要推理成千上万个样本，离线先花 $24$ 次乘加把两块矩阵合二为一，就能让后续每个样本都省下一半以上算力和 $10$ 个参数存储（$18 \to 8$）**。

### 3. 逐层压缩背后的零空间累积

从空间维数看，每经过一次降维，丢掉的维数就累积一分：

* 第 $1$ 层 $4\text{D} \to 3\text{D}$：由秩-零度定理（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §2），$\dim\ker(\mathbf{W}_1) \ge 4 - 3 = 1$，至少压扁 $1$ 个方向；
* 第 $2$ 层 $3\text{D} \to 2\text{D}$：$\dim\ker(\mathbf{W}_2) \ge 3 - 2 = 1$，再至少压扁 $1$ 个方向；
* 合并矩阵 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1 \in \mathbb{R}^{2 \times 4}$ 的秩至多为 $2$，因此 $\dim\ker(\mathbf{W}_{\text{eq}}) \ge 4 - 2 = 2$：整个两层网络把 $4$ 维空间投影进一个至多 $2$ 维平面，至少有 $2$ 个维度的线性自由度被不可逆地压缩丢弃。

---

## 数学符号说明 (Notation)

- **输入列向量 (Input Vector)**: $\mathbf{x} \in \mathbb{R}^{4 \times 1}$
- **第 1 层与第 2 层权重矩阵**: $\mathbf{W}_1 \in \mathbb{R}^{3 \times 4}$、$\mathbf{W}_2 \in \mathbb{R}^{2 \times 3}$（列向量约定：行数 $=$ 输出维，列数 $=$ 输入维，见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md)）
- **第 1 层与第 2 层输出**: $\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} \in \mathbb{R}^{3 \times 1}$、$\mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1 \in \mathbb{R}^{2 \times 1}$
- **等效合并权重矩阵 (Equivalent Collapsed Matrix)**: $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1 \in \mathbb{R}^{2 \times 4}$

---

## 实践练习 (Problem 42)

### 计算两层矩阵乘法后的输出形状 (Compute Output Shape After Two Layer Multiplications)

**难度等级**: Intermediate (中级)  
**核心概念**: 在多层网络中追踪张量维度 (Tracking dimensions through a multi-layer network)

#### 问题描述 (Problem Statement)

给定输入向量 $\mathbf{x}$（形状 $4 \times 1$），第 $1$ 层权重矩阵 $\mathbf{W}_1$（形状 $3 \times 4$），第 $2$ 层权重矩阵 $\mathbf{W}_2$（形状 $2 \times 3$）。请分别计算每一层变换后的输出形状，验证最终输出维度，并写出合并两层后的等效单层矩阵形状。

#### 给定数值 (Given Values)

$$\mathbf{x} \in \mathbb{R}^{4 \times 1}, \qquad \mathbf{W}_1 \in \mathbb{R}^{3 \times 4}, \qquad \mathbf{W}_2 \in \mathbb{R}^{2 \times 3}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “$\mathbf{x}$ ($4\times 1$)，第 1 层 $\mathbf{W}_1$ ($3\times 4$)” | 计算 $\mathbf{z}_1 = \mathbf{W}_1\mathbf{x}$ 的维度 | 检查内侧 $4 = 4$，得出 $\mathbf{z}_1$ 为 $3 \times 1$（Step 1） |
| “第 2 层 $\mathbf{W}_2$ ($2\times 3$)” | 计算 $\mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1$ 的维度 | 检查内侧 $3 = 3$，得出 $\mathbf{z}_2$ 为 $2 \times 1$，总体 $4\text{D} \to 3\text{D} \to 2\text{D}$（Step 2–3） |
| “等效单层变换与非线性条件” | 检验 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$ | 确定 $\mathbf{W}_2\mathbf{W}_1$ 为 $2 \times 4$，并代入数值与 ReLU 对照（Step 4–6） |

#### 两层维度流向示意图 (Two-Layer Dimension Flow Diagram)

```text
   Input x          Layer 1 (W1)          Hidden z1         Layer 2 (W2)         Output z2
   (4 x 1)            (3 x 4)              (3 x 1)            (2 x 3)             (2 x 1)

   [ x1 ]                                  [ z11 ]                                [ z21 ]
   [ x2 ]   --->   [  3 x 4  ]   --->      [ z12 ]   --->   [  2 x 3  ]   --->    [ z22 ]
   [ x3 ]            (inner: 4)            [ z13 ]            (inner: 3)
   [ x4 ]

   Sequential:  z1 = W1 x  (3x4)(4x1) -> (3x1)    then    z2 = W2 z1  (2x3)(3x1) -> (2x1)
   Collapsed :  z2 = (W2 W1) x   where   W_eq = W2 W1  has shape (2x3)(3x4) -> (2x4)
```

* **内侧维度逐层消去**：第 $1$ 层消去 $4$、留下 $3$；第 $2$ 层消去 $3$、留下 $2$。
* **乘序不能颠倒**：因为先算 $\mathbf{W}_1\mathbf{x}$，再算 $\mathbf{W}_2\mathbf{z}_1$，合并矩阵只能写成 $\mathbf{W}_2\mathbf{W}_1$（$2 \times 4$）；若误写为 $\mathbf{W}_1\mathbf{W}_2$，形状是 $(3 \times \mathbf{4})(\mathbf{2} \times 3)$，内侧 $4 \ne 2$ 无法相乘。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第 $1$ 层之后的输出形状**

$$\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} \quad:\quad (3 \times \mathbf{4})\,(\mathbf{4} \times 1) = (3 \times 1)$$

$\mathbf{W}_1$ 的列数 $4$ 与 $\mathbf{x}$ 的行数 $4$ 相等，消去内侧维度 $4$，得到 $3 \times 1$ 的隐藏向量 $\mathbf{z}_1$（本层含 $3 \times 4 = 12$ 个权重参数）。

**Step 2: 计算第 $2$ 层之后的输出形状**

$$\mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1 \quad:\quad (2 \times \mathbf{3})\,(\mathbf{3} \times 1) = (2 \times 1)$$

$\mathbf{W}_2$ 的列数 $3$ 与 $\mathbf{z}_1$ 的行数 $3$ 相等，消去内侧维度 $3$，最终得到 $2 \times 1$ 的输出向量 $\mathbf{z}_2$（本层含 $2 \times 3 = 6$ 个权重参数）。

**Step 3: 追踪整体维度变化轨迹**

该两层网络执行了逐步降维压缩：

$$4\text{D} \;\xrightarrow{\;\mathbf{W}_1\ (3\times 4)\;}\; 3\text{D} \;\xrightarrow{\;\mathbf{W}_2\ (2\times 3)\;}\; 2\text{D}$$

每穿过一层，向量的维数减少 $1$，累计至少把 $2$ 维方向压入零空间（概念入门 §3）。

**Step 4: 推导合并后的等效单层变换**

利用矩阵乘法结合律把括号重新组合：

$$\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} = \mathbf{W}_{\text{eq}}\mathbf{x}$$

其中合并矩阵 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$ 的形状为：

$$(2 \times \mathbf{3})\,(\mathbf{3} \times 4) = (2 \times 4)$$

这恰好把 $4 \times 1$ 直接映射到 $2 \times 1$：$(2 \times \mathbf{4})(\mathbf{4} \times 1) = (2 \times 1)$ $\checkmark$。

**Step 5: 线性坍塌结论**

如果在第 $1$ 层与第 $2$ 层之间**没有非线性激活函数**（如 ReLU、GELU、SiLU），那么无论叠多少层线性变换（甚至带上偏置变成仿射变换，见概念入门 §2），在数学表达能力上都等价于乘以单个 $2 \times 4$ 矩阵，无法表达任何非线性边界。

**Step 6（补充）: 代入具体数值对比“线性坍塌”与“加入 ReLU”**

取 $\mathbf{x} = [1, -1, 2, 0]^T$，以及：

$$\mathbf{W}_1 = \begin{bmatrix} 1 & 0 & -1 & 2 \\ 0 & 1 & 1 & -1 \\ 2 & -1 & 0 & 1 \end{bmatrix} \in \mathbb{R}^{3\times 4}, \qquad \mathbf{W}_2 = \begin{bmatrix} 1 & 2 & 0 \\ -1 & 1 & 1 \end{bmatrix} \in \mathbb{R}^{2\times 3}$$

* **纯线性两层计算**：
  $$\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} = \begin{bmatrix} 1 - 2 \\ -1 + 2 \\ 2 + 1 \end{bmatrix} = \begin{bmatrix} -1 \\ 1 \\ 3 \end{bmatrix}, \qquad \mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1 = \begin{bmatrix} -1 + 2 + 0 \\ 1 + 1 + 3 \end{bmatrix} = \begin{bmatrix} 1 \\ 5 \end{bmatrix}$$
* **合并为单个矩阵 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$**：
  $$\mathbf{W}_{\text{eq}} = \begin{bmatrix} 1 & 2 & 0 \\ -1 & 1 & 1 \end{bmatrix}\begin{bmatrix} 1 & 0 & -1 & 2 \\ 0 & 1 & 1 & -1 \\ 2 & -1 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & 2 & 1 & 0 \\ 1 & 0 & 2 & -2 \end{bmatrix} \in \mathbb{R}^{2\times 4}$$
  直接乘输入：$\mathbf{W}_{\text{eq}}[1, -1, 2, 0]^T = [1 - 2 + 2 + 0,\; 1 + 0 + 4 + 0]^T = [1, 5]^T = \mathbf{z}_2$ $\checkmark$。
* **在中间加入 $\operatorname{ReLU}$ 打破坍塌**：
  $$\mathbf{h}_1 = \operatorname{ReLU}(\mathbf{z}_1) = [0, 1, 3]^T \quad\Longrightarrow\quad \mathbf{W}_2\mathbf{h}_1 = \begin{bmatrix} 0 + 2 + 0 \\ 0 + 1 + 3 \end{bmatrix} = \begin{bmatrix} 2 \\ 4 \end{bmatrix} \ne \begin{bmatrix} 1 \\ 5 \end{bmatrix}$$
  因为 $\operatorname{ReLU}$ 截断了第 $1$ 个隐藏分量的负值 $-1$，两层再也无法坍塌成单个矩阵 $\mathbf{W}_{\text{eq}}$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. “压缩 = 编码器，扩张 = 解码器”准确吗？常见架构的真实维度流向

在传统的**瓶颈自编码器 (Bottleneck Autoencoder)** 或 **U-Net** 里，“编码器把高维输入压缩到低维隐空间、解码器再把隐表示扩张回原尺寸”确实是核心模式；但把这当作通用定义去套用现代网络往往会判断失误：

| 架构 / 模块 | 维度变化轨迹 | 工程角色 | 是否符合“压缩=编码、扩张=解码”？ |
| --- | --- | --- | --- |
| **瓶颈自编码器 / 分类头** | $784 \to 128 \to 32$（压缩）<br>$32 \to 128 \to 784$（扩张） | 压缩段提取紧致隐码，扩张段重构图像 | **符合**（分类头 $512 \to 10$ 也是纯压缩） |
| **稀疏自编码器 (SAE)**（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)） | 编码器：$768 \to 16{,}384$（**扩张**）<br>解码器：$16{,}384 \to 768$（**压缩**） | 扩到高维稀疏基拆解叠加特征，再压回重构 | **刚好相反** |
| **CNN 骨干网 (ResNet / VGG)** | 空间 $H\times W$ 压缩（$224 \to 7$）<br>通道 $C$ 扩张（$3 \to 64 \to 512$） | 空间减半、通道翻倍，用更抽象语义换空间位置 | **空间压缩 + 通道扩张同时发生** |
| **Transformer 编码器 / 解码器** | 主干宽度恒定 $d \to d$；<br>FFN 内部 $d \to 4d \to d$（先扩后压） | 注意力与 FFN 在固定残差流宽度上反复读写 | **既不纯压缩也不纯扩张** |
| **语言模型嵌入与输出头** | 词嵌入：离散 ID $\to d_{\text{model}}$（扩张）<br>LM Head：$d_{\text{model}} \to \lvert V\rvert$（扩张） | 查表映射语义向量，最终投影到词表打分 | 编码词元阶段就是扩张 |

可见，判断一个模块是编码还是解码，看的是它在任务中的语义角色（把原始观测转成中间表示 vs. 从中间表示生成目标输出），而不是死板地看向量维度变大还是变小。

### 2. 线性坍塌的两面性：训练时要避免，推理时用来做“权重合并”加速

1. **训练时必须有非线性激活**：否则 $100$ 层纯线性网络仍然只有 $1$ 层的表达力，且参数量（例如 $12 + 6 = 18$）还平白比等效单层（$8$）多出冗余与更差的条件数。
2. **推理时主动利用合并做零开销重参数化 (Reparameterization / Weight Merging)**：只要两步相邻矩阵乘法之间确定没有非线性（或处于推理态），就可以按概念入门 §2 在部署前离线算出 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$，把多次乘加与显存读写合并成一次！典型工程实例包括：
   * **LoRA 权重合并**：训练时微调旁路 $\mathbf{W}_0\mathbf{x} + \mathbf{B}(\mathbf{A}\mathbf{x})$（先用 $r \times d$ 降维、再用 $d \times r$ 升维），上线推理前直接合并成 $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$，推理延迟做到**零额外开销**（[Problem 37](./37-matrix-times-a-zero-vector.md)）；
   * **Conv + BatchNorm 融合 / 结构重参数化 (RepVGG)**：推理时将相邻的线性缩放和平移吸收进前一层卷积/全连接矩阵中，既消除了中间张量的显存搬运，又减少了 Kernel 启动次数。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch
import torch.nn as nn

# 1. NumPy：追踪两层形状并验证线性坍塌 vs ReLU
x = np.array([1, -1, 2, 0], dtype=float)       # (4,)
W1 = np.array([[1,  0, -1,  2],
               [0,  1,  1, -1],
               [2, -1,  0,  1]], dtype=float)  # (3, 4)
W2 = np.array([[ 1, 2, 0],
               [-1, 1, 1]], dtype=float)       # (2, 3)

z1 = W1 @ x                                    # 形状 (3,) -> [-1, 1, 3]
z2 = W2 @ z1                                   # 形状 (2,) -> [ 1, 5]
W_eq = W2 @ W1                                 # 形状 (2, 4)
assert np.allclose(z2, W_eq @ x)               # 完全相等：线性坍塌

# 加入 ReLU 后，再也不能合并成 W_eq @ x
z2_relu = W2 @ np.maximum(0.0, z1)             # [2, 4] != [1, 5]
print("纯线性 z2:", z2, "| 加 ReLU 后:", z2_relu)

# 错把乘序写反成 W1 @ W2 会触发维度不匹配 (4 != 2)
try:
    _ = W1 @ W2
except ValueError as err:
    print("W1 @ W2 报错:", err)

# 2. PyTorch：含偏置两层仿射网络合并为单层 (推理融合演示)
net = nn.Sequential(nn.Linear(4, 3, bias=True), nn.Linear(3, 2, bias=True))
with torch.no_grad():
    net[0].weight.copy_(torch.tensor(W1, dtype=torch.float32))
    net[0].bias.copy_(torch.tensor([0.5, -1.0, 0.2]))
    net[1].weight.copy_(torch.tensor(W2, dtype=torch.float32))
    net[1].bias.copy_(torch.tensor([1.0, -0.5]))

    # 离线合并：W_merged = W2 @ W1, b_merged = W2 @ b1 + b2
    W_merged = net[1].weight @ net[0].weight
    b_merged = net[1].weight @ net[0].bias + net[1].bias

X_batch = torch.randn(5, 4)                    # (5, 4)
out_two = net(X_batch)                         # (5, 2)
out_merged = X_batch @ W_merged.T + b_merged   # (5, 2)
assert torch.allclose(out_two, out_merged, atol=1e-6)
print("两层仿射合并误差最大差值:", (out_two - out_merged).abs().max().item())
```

### 4. 常见误区 (Common Pitfalls)

* **合并两层矩阵时把顺序写成 $\mathbf{W}_1\mathbf{W}_2$**：在列向量公式 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ 中，后执行的矩阵必须左乘在前面；写成 $\mathbf{W}_1\mathbf{W}_2$ 不仅顺序不对，本题还会因 $(3\times \mathbf{4})(\mathbf{2}\times 3)$ 直接报 `ValueError`。
* **以为“矩阵乘法结合律保证两种写法耗时一样”**：单样本时 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ 只需 $18$ 次乘加，先乘出 $\mathbf{W}_2\mathbf{W}_1$ 再乘 $\mathbf{x}$ 要 $32$ 次；而大批量无激活推理时，先离线合并成 $\mathbf{W}_{\text{eq}}$ 反而能大幅提速。
* **以为“压缩维度的就是编码器，扩张维度的就是解码器”**：稀疏自编码器 (SAE) 编码时大幅扩张维度、解码时压缩；CNN 编码时空间压缩而通道扩张；Transformer 主干全程保持宽度 $d_{\text{model}}$ 不变。
* **以为加上偏置就能阻止纯线性层坍塌**：两层带偏置的仿射层同样会合并成单层仿射变换 $\mathbf{W}_{\text{eq}}\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$，只有非线性激活函数才能阻止坍塌。

### 5. 术语加油站 (Terminology Glossary)

* **矩阵乘法结合律 (Associativity of Matrix Multiplication)**：$(\mathbf{A}\mathbf{B})\mathbf{C} = \mathbf{A}(\mathbf{B}\mathbf{C})$，运算结果不变，但计算顺序不同会导致乘加次数与显存读写量显著差异。
* **编码器 / 解码器 (Encoder / Decoder)**：架构中负责将原始输入映射为中间语义表示的模块（编码器）与从中间表示生成目标输出的模块（解码器）；维度可压缩、扩张或恒定，不可单凭维度增减机械划分。
* **权重合并 / 结构重参数化 (Weight Merging / Reparameterization)**：推理部署前利用结合律把相邻无非线性阻隔的矩阵运算（如 LoRA 的 $\mathbf{W}_0 + \mathbf{B}\mathbf{A}$ 或两层线性层 $\mathbf{W}_2\mathbf{W}_1$）离线合成为单矩阵以消除额外延迟的优化技术。

---

> **核心要点 (Key Takeaway)**:  
> **将 $4 \times 1$ 输入 $\mathbf{x}$ 依次送入 $\mathbf{W}_1$（$3 \times 4$）和 $\mathbf{W}_2$（$2 \times 3$），维度沿 $4\text{D} \to 3\text{D} \to 2\text{D}$ 逐层压缩；列向量串联写成反序左乘 $\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$，其中等效矩阵 $\mathbf{W}_2\mathbf{W}_1$ 形状为 $2 \times 4$（无非线性激活时两层会彻底坍塌为这一层）。**
>
> 工程实践中需把握三点：第一，结合律虽保证结果相同，但单样本时逐层计算（$18$ 次 MAC）比先合并矩阵（$32$ 次 MAC）更省，而大批量无激活推理时离线合并 $\mathbf{W}_2\mathbf{W}_1$（以及 LoRA 合并）又能消去中间开销；第二，只有加入非线性激活函数（如 ReLU）才能打破线性坍塌；第三，“压缩 = 编码器、扩张 = 解码器”仅适用于瓶颈结构，SAE、CNN 通道扩张与等宽 Transformer 均不按此规则变化维度。
