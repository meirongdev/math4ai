# 两层矩阵乘法后的输出形状追踪：顺序、结合律与架构维度模式 (Compute Output Shape After Two Layer Multiplications: Ordering, Associativity, and Architectural Dimension Patterns)

[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md) 演练了单步矩阵乘法的形状检查，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 计算了单层 $\mathbf{W}\mathbf{x}$。真实的深度网络由多层首尾串联而成：前一层的输出维度就是下一层的输入维度。本篇用列向量记号追踪一个两层压缩网络：$4 \times 1$ 输入 $\mathbf{x}$ 先经 $3 \times 4$ 的 $\mathbf{W}_1$，再经 $2 \times 3$ 的 $\mathbf{W}_2$，走完 $4\text{D} \to 3\text{D} \to 2\text{D}$。

这两步乘法引出三条规律：列向量写法**从右往左**串联成 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$（概念入门 §1）；结合律让无激活的两层坍塌成一层，但两种加括号方式的计算量不同（概念入门 §2）；“压缩维度是编码器、扩张维度是解码器”只适用于瓶颈自编码器等部分架构，稀疏自编码器 (SAE)、CNN 与 Transformer 常常相反（AI 拓展 §1）。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 多层串联的“接口接力”与反序书写

把两层全连接变换先后作用在列向量 $\mathbf{x} \in \mathbb{R}^{4 \times 1}$ 上：

* 第 $1$ 层要求 $\mathbf{W}_1$ 的**列数**等于输入维 $4$，它的**行数** $3$ 决定了隐藏向量 $\mathbf{z}_1$ 的维度；
* 第 $2$ 层吃进 $\mathbf{z}_1$（$3 \times 1$），因此 $\mathbf{W}_2$ 的**列数**必须等于上一层的输出维 $3$，它的**行数** $2$ 决定最终输出 $\mathbf{z}_2$ 的维度。

写成一条算式时，先作用的 $\mathbf{W}_1$ 紧靠 $\mathbf{x}$，后作用的 $\mathbf{W}_2$ 左乘在外面（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3）；写反成 $\mathbf{W}_1\mathbf{W}_2$ 时内侧维度 $4 \ne 2$，无法相乘：

$$\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}) \quad:\quad \underbrace{(2 \times \mathbf{3})}_{\mathbf{W}_2}\underbrace{(\mathbf{3} \times \mathbf{4})}_{\mathbf{W}_1}\underbrace{(\mathbf{4} \times 1)}_{\mathbf{x}} = (2 \times 1)$$

数学与工程代码的阅读方向相反（权重存储布局见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）：

| 写法约定 | 两层串联公式 | 阅读/执行方向 | 本题 $\mathbf{W}_1,\ \mathbf{W}_2$ 形状 |
| --- | --- | --- | --- |
| **数学列向量约定**（本篇） | $\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ | **从右往左**：先算 $\mathbf{W}_1\mathbf{x}$，再左乘 $\mathbf{W}_2$ | $\mathbf{W}_1$: `(3, 4)`，$\mathbf{W}_2$: `(2, 3)` |
| **工程行样本约定**（PyTorch / Keras） | `X @ W1.T @ W2.T` | **从左往右**：先乘第 $1$ 层，再右乘第 $2$ 层 | `nn.Linear(4, 3)` 存 `(3, 4)`，`nn.Linear(3, 2)` 存 `(2, 3)` |

### 2. 结合律、线性坍塌与两种括号的计算量差

矩阵乘法满足**结合律 (Associativity)**（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3）：

$$\mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} = \mathbf{W}_{\text{eq}}\mathbf{x}$$

只要层间**没有非线性激活函数**，任意多层纯线性变换都会发生**线性坍塌 (Linear Collapse)**，本题等价于乘以单个 $2 \times 4$ 矩阵 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$。加偏置也挡不住：两层仿射变换坍塌为 $\mathbf{W}_{\text{eq}}\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$。

但数学上相等不代表算起来一样快。两种计算顺序的乘加次数 (MACs)：

| 计算顺序 | 先算什么、再算什么 | 单样本（$N = 1$）MACs | 批大小 $N = 1000$（合并 $\mathbf{W}_{\text{eq}}$ 一次复用） |
| --- | --- | --- | --- |
| **逐层算** $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ | 先 $(3\times 4)(4\times 1) \to 12$，再 $(2\times 3)(3\times 1) \to 6$ | **$18$**（更省） | $18N = 18{,}000$ |
| **先合矩阵** $(\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$ | 先 $(2\times 3)(3\times 4) \to 24$，再 $(2\times 4)(4\times 1) \to 8$ | $32$（多出近 $1$ 倍） | **$24 + 8N = 8{,}024$**（合并一次后少一半多） |

单条向量时让矩阵乘向量最省（$18$ vs. $32$）；层间无非线性、又要推理大量样本时，离线花 $24$ 次乘加合并一次，之后每个样本只需 $8$ 次（原来 $18$ 次），参数也从 $18$ 个降到 $8$ 个。

合并并不总是更省。一般地，设 $\mathbf{W}_1 \in \mathbb{R}^{k \times n}$、$\mathbf{W}_2 \in \mathbb{R}^{m \times k}$（维度 $n \to k \to m$）：逐层计算每个样本要 $k(n + m)$ 次乘加，合并后要 $mn$ 次（外加一次性的 $mkn$ 次），所以**只有 $mn < k(n + m)$ 时合并才划算**。本题 $8 < 18$；中间很窄的瓶颈正好相反：$4096 \to 64 \to 4096$ 逐层只需 $64 \times 8192 = 524{,}288$ 次乘加，合并成 $4096 \times 4096$ 却要 $16{,}777{,}216$ 次，贵 $32$ 倍，这正是低秩分解能省算力的原因（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。

### 3. 逐层压缩背后的零空间累积

从空间维数看，每经过一次降维，丢掉的维数就累积一分：

* 第 $1$ 层 $4\text{D} \to 3\text{D}$：由秩-零度定理（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §2），$\dim\ker(\mathbf{W}_1) \ge 4 - 3 = 1$，至少压扁 $1$ 个方向；
* 第 $2$ 层 $3\text{D} \to 2\text{D}$：$\dim\ker(\mathbf{W}_2) \ge 3 - 2 = 1$，再至少压扁 $1$ 个方向；
* 合并矩阵 $\mathbf{W}_{\text{eq}} \in \mathbb{R}^{2 \times 4}$ 的秩至多为 $2$，$\dim\ker(\mathbf{W}_{\text{eq}}) \ge 4 - 2 = 2$：两层网络把 $4$ 维空间压进至多 $2$ 维的平面，至少 $2$ 个方向被不可逆地丢弃。
* **加宽中间层也救不回来**：$\operatorname{rank}(\mathbf{W}_2\mathbf{W}_1) \le \min(\operatorname{rank}\mathbf{W}_1,\ \operatorname{rank}\mathbf{W}_2)$，纯线性链条的秩不超过最窄的一层；即使中间层更宽（如 $2 \to 4 \to 3$），合并矩阵的秩仍不超过 $2$（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3）；纯线性升维也分不开 XOR 这类线性不可分的数据（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §3）。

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

内侧维度逐层消去（先消去 $4$，再消去 $3$）；合并矩阵只能写成 $\mathbf{W}_2\mathbf{W}_1$，$\mathbf{W}_1\mathbf{W}_2$ 的形状 $(3 \times \mathbf{4})(\mathbf{2} \times 3)$ 无法相乘。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第 $1$ 层之后的输出形状**

$$\mathbf{z}_1 = \mathbf{W}_1\mathbf{x} \quad:\quad (3 \times \mathbf{4})\,(\mathbf{4} \times 1) = (3 \times 1)$$

内侧维度 $4 = 4$ 消去，得到 $3 \times 1$ 的隐藏向量 $\mathbf{z}_1$（本层含 $3 \times 4 = 12$ 个权重参数）。

**Step 2: 计算第 $2$ 层之后的输出形状**

$$\mathbf{z}_2 = \mathbf{W}_2\mathbf{z}_1 \quad:\quad (2 \times \mathbf{3})\,(\mathbf{3} \times 1) = (2 \times 1)$$

内侧维度 $3 = 3$ 消去，得到 $2 \times 1$ 的输出向量 $\mathbf{z}_2$（本层含 $2 \times 3 = 6$ 个权重参数）。

**Step 3: 追踪整体维度变化轨迹**

$$4\text{D} \;\xrightarrow{\;\mathbf{W}_1\ (3\times 4)\;}\; 3\text{D} \;\xrightarrow{\;\mathbf{W}_2\ (2\times 3)\;}\; 2\text{D}$$

每穿过一层维数减少 $1$，累计至少把 $2$ 个方向压入零空间（概念入门 §3）。

**Step 4: 推导合并后的等效单层变换**

由结合律重新加括号：

$$\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} = \mathbf{W}_{\text{eq}}\mathbf{x}$$

其中合并矩阵 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$ 的形状为：

$$(2 \times \mathbf{3})\,(\mathbf{3} \times 4) = (2 \times 4)$$

这恰好把 $4 \times 1$ 直接映射到 $2 \times 1$：$(2 \times \mathbf{4})(\mathbf{4} \times 1) = (2 \times 1)$ $\checkmark$。

**Step 5: 线性坍塌结论**

两层之间**没有非线性激活函数**（如 ReLU、GELU、SiLU）时，这个网络的表达能力等价于单个 $2 \times 4$ 矩阵（带偏置时为单个仿射变换，概念入门 §2），无法表达任何非线性边界。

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
  因为 $\operatorname{ReLU}$ 截断了第 $1$ 个隐藏分量的负值 $-1$，结果不再等于 $\mathbf{W}_{\text{eq}}\mathbf{x}$。
* **验证它不等于任何矩阵乘 $\mathbf{x}$**：只和 $\mathbf{W}_{\text{eq}}$ 比较还不够；要排除所有矩阵，可检验每个线性映射都满足的 $f(-\mathbf{x}) = -f(\mathbf{x})$。记 $f(\mathbf{x}) = \mathbf{W}_2\operatorname{ReLU}(\mathbf{W}_1\mathbf{x})$，上面已得 $f(\mathbf{x}) = [2, 4]^T$；而 $\mathbf{W}_1(-\mathbf{x}) = [1, -1, -3]^T$，$f(-\mathbf{x}) = \mathbf{W}_2[1, 0, 0]^T = [1, -1]^T \ne [-2, -4]^T$。因此不存在矩阵 $\mathbf{M}$ 使 $f(\mathbf{x}) = \mathbf{M}\mathbf{x}$ 对所有输入成立，两层真正无法坍塌（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3 用的是同一种检验）。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. “压缩 = 编码器，扩张 = 解码器”准确吗？常见架构的真实维度流向

在**瓶颈自编码器 (Bottleneck Autoencoder)** 或 **U-Net** 里，“编码器压缩到低维隐空间、解码器扩张回原尺寸”确实是核心模式，但它不是通用定义：

| 架构 / 模块 | 维度变化轨迹 | 工程角色 | 是否符合“压缩=编码、扩张=解码”？ |
| --- | --- | --- | --- |
| **瓶颈自编码器 / 分类头** | $784 \to 128 \to 32$（压缩）<br>$32 \to 128 \to 784$（扩张） | 压缩段提取紧致隐码，扩张段重构图像 | **符合**（分类头 $512 \to 10$ 也是纯压缩） |
| **稀疏自编码器 (SAE)**（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)） | 编码器：$768 \to 16{,}384$（**扩张**）<br>解码器：$16{,}384 \to 768$（**压缩**） | 扩到高维稀疏基拆解叠加特征，再压回重构 | **刚好相反** |
| **CNN 骨干网 (ResNet / VGG)** | 空间 $H\times W$ 压缩（$224 \to 7$）<br>通道 $C$ 扩张（$3 \to 64 \to 512$） | 空间减半、通道翻倍，用更抽象语义换空间位置 | **空间压缩 + 通道扩张同时发生** |
| **Transformer 编码器 / 解码器** | 主干宽度恒定 $d \to d$；<br>FFN 内部 $d \to 4d \to d$（先扩后压） | 注意力与 FFN 在固定残差流宽度上反复读写 | **既不纯压缩也不纯扩张** |
| **语言模型嵌入与输出头** | 词嵌入：离散 ID $\to d_{\text{model}}$（扩张）<br>LM Head：$d_{\text{model}} \to \lvert V\rvert$（扩张） | 查表映射语义向量，最终投影到词表打分 | 编码词元阶段就是扩张 |

判断编码还是解码，看的是模块在任务中的语义角色（把原始观测转成中间表示 vs. 从中间表示生成目标输出），而不是维度变大还是变小。

### 2. 线性坍塌的两面性：训练时要避免，推理时用来做“权重合并”加速

1. **训练时必须有非线性激活**：否则 $100$ 层纯线性网络也只有 $1$ 层的表达力，参数多也换不来表达力（本题 $18$ 个参数的两层与 $8$ 个参数的单层表达同样的映射）。反过来，窄瓶颈 $d \to r \to d$ 的参数（$2dr$）比单层（$d^2$）少，代价是只能表达秩不超过 $r$ 的矩阵（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）。
2. **推理时可以利用合并做重参数化 (Reparameterization / Weight Merging)**：相邻两步线性运算之间确定没有非线性、且满足 $mn < k(n + m)$ 时，可在部署前离线算出 $\mathbf{W}_{\text{eq}} = \mathbf{W}_2\mathbf{W}_1$，把两次矩阵乘法和中间张量的显存读写合并成一次。工程实例：
   * **LoRA 权重合并**：旁路 $\mathbf{B}(\mathbf{A}\mathbf{x})$ 本身是窄瓶颈，单独合并成 $\mathbf{B}\mathbf{A}$ 反而更贵；划算的是并入本来就要乘的原权重 $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$，推理时省掉旁路而不增加计算（[Problem 45](./45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）；
   * **Conv + BatchNorm 融合与结构重参数化**：推理态的 BatchNorm 是固定的逐通道缩放和平移，可以吸收进前一层卷积或全连接的权重与偏置，省掉中间张量的搬运和一次 Kernel 启动；RepVGG 在推理时把训练用的并联 $3\times 3$、$1\times 1$ 与恒等分支相加成单个 $3\times 3$ 卷积。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch
import torch.nn as nn

# 1. NumPy：合并矩阵的形状，以及写反乘序的报错
W1 = np.array([[1,  0, -1,  2],
               [0,  1,  1, -1],
               [2, -1,  0,  1]], dtype=float)  # (3, 4)
W2 = np.array([[ 1, 2, 0],
               [-1, 1, 1]], dtype=float)       # (2, 3)
print("W2 @ W1 形状:", (W2 @ W1).shape)          # (2, 4)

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

* **以为结合律保证两种写法耗时一样**：结果相同，乘加次数却可能差近一倍，窄瓶颈合并后反而更贵（概念入门 §2）。
* **按维度增减判断编码器与解码器**：SAE 编码时扩维，CNN 编码时空间压缩、通道扩张，Transformer 主干宽度不变（AI 拓展 §1）。
* **以为加上偏置就能阻止坍塌**：两层仿射层同样合并成一层，只有非线性激活函数能阻止（概念入门 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **将 $4 \times 1$ 输入 $\mathbf{x}$ 依次送入 $\mathbf{W}_1$（$3 \times 4$）和 $\mathbf{W}_2$（$2 \times 3$），维度沿 $4\text{D} \to 3\text{D} \to 2\text{D}$ 逐层压缩；列向量串联写成反序左乘 $\mathbf{z}_2 = \mathbf{W}_2(\mathbf{W}_1\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x}$，其中等效矩阵 $\mathbf{W}_2\mathbf{W}_1$ 形状为 $2 \times 4$（无非线性激活时两层会彻底坍塌为这一层）。**
>
> 结合律保证结果相同，不保证计算量相同：单样本逐层计算（$18$ 次乘加）比先合并矩阵（$32$ 次）省，大批量无激活推理时也只有 $mn < k(n + m)$（本题 $8 < 18$）合并才划算。只有非线性激活函数能打破线性坍塌，加偏置不行。“压缩 = 编码器、扩张 = 解码器”只适用于瓶颈结构，SAE、CNN 和等宽 Transformer 都不遵循。
