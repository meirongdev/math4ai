# 升维与降维线性层：超定与欠定的信息流对偶 (Expansion vs. Compression Layers: Overdetermined and Underdetermined Information Flow)

[Problem 53](./53-transform-4d-input-to-2d-output.md) 分析了 $4 \to 2$ 的降维压缩层：输入多、输出少，零空间吃掉了两个自由度。如果把方向反过来，用一个 $5 \times 2$ 矩阵把 $2$ 维输入升到 $5$ 维，再和 $2 \times 5$ 的 $5 \to 2$ 降维层放在一起对照，就能看清矩形权重矩阵在两个方向上的完整对偶。

从已知输出 $\mathbf{z}$ 反推未知输入 $\mathbf{x}$ 的线性方程组 $\mathbf{W}\mathbf{x} = \mathbf{z} - \mathbf{b}$ 来看：升维层 $2 \to 5$ 用 $5$ 个方程约束 $2$ 个未知数，属于**超定方程组 (Overdetermined System)**（表征学习中称**过完备表示 Overcomplete Representation**），满秩时不丢信息，但输出只铺满 $\mathbb{R}^5$ 里的 $2$ 维平面；降维层 $5 \to 2$ 只用 $2$ 个方程约束 $5$ 个未知数，属于**欠定方程组 (Underdetermined System)**（表征学习中称**欠完备表示 Undercomplete Representation**），满秩时能铺满整个 $\mathbb{R}^2$，但必然丢掉 $3$ 维零空间里的信息。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 超定 vs. 欠定，以及过完备 vs. 欠完备

考察线性映射 $\mathbf{z} = \mathbf{W}\mathbf{x}$（含偏置时令 $\tilde{\mathbf{z}} = \mathbf{z} - \mathbf{b}$），设 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 达到最大可能秩 $\operatorname{rank}(\mathbf{W}) = \min(m, n)$：

| 对比维度 | 升维层 $2 \to 5$（瘦高 $\mathbf{W}_{\text{exp}} \in \mathbb{R}^{5 \times 2}$） | 降维层 $5 \to 2$（矮宽 $\mathbf{W}_{\text{comp}} \in \mathbb{R}^{2 \times 5}$） |
| --- | --- | --- |
| 反解 $\mathbf{W}\mathbf{x} = \tilde{\mathbf{z}}$ 的方程类型 | $5$ 个方程、$2$ 个未知数：**超定 (Overdetermined)** | $2$ 个方程、$5$ 个未知数：**欠定 (Underdetermined)** |
| 表征学习名称 | **过完备 (Overcomplete)** | **欠完备 (Undercomplete)** |
| 满秩时的秩 | 列满秩 $\operatorname{rank} = 2$ | 行满秩 $\operatorname{rank} = 2$ |
| 零空间维数 $\dim\ker(\mathbf{W})$ | $2 - 2 = 0$（单射，**输入信息无损**） | $5 - 2 = 3$（多对一，**丢失 $3$ 维自由度**） |
| 列空间维数 $\dim\operatorname{col}(\mathbf{W})$ | $2$（只占 $\mathbb{R}^5$ 中的 $2$ 维子空间，不满射） | $2$（铺满整个输出空间 $\mathbb{R}^2$，满射） |
| 带偏置 / 无偏置参数量 | $5 \times 2 + 5 = 15$ / $10$ | $2 \times 5 + 2 = 12$ / $10$ |

### 2. 左伪逆与右伪逆：一个无损还原，一个最小范数投影

两类满秩矩形矩阵各有单侧伪逆：

* **升维层（列满秩 $m > n$）配左伪逆**：因为 $\mathbf{W}_{\text{exp}}^T\mathbf{W}_{\text{exp}} \in \mathbb{R}^{2 \times 2}$ 可逆，定义**左伪逆 (Left Pseudoinverse)**
  $$\mathbf{W}_{\text{exp}}^+ = (\mathbf{W}_{\text{exp}}^T\mathbf{W}_{\text{exp}})^{-1}\mathbf{W}_{\text{exp}}^T \in \mathbb{R}^{2 \times 5}, \qquad \mathbf{W}_{\text{exp}}^+\mathbf{W}_{\text{exp}} = \mathbf{I}_2$$
  只要 $\tilde{\mathbf{z}} = \mathbf{W}_{\text{exp}}\mathbf{x}$ 是真实前向产生的输出，$\mathbf{W}_{\text{exp}}^+\tilde{\mathbf{z}} = \mathbf{x}$ 就能**精确无损**地把原输入还原出来；若任意给定一个不在列空间里的目标 $\mathbf{y} \in \mathbb{R}^5$，超定方程 $\mathbf{W}_{\text{exp}}\mathbf{x} = \mathbf{y}$ 无精确解，$\hat{\mathbf{x}} = \mathbf{W}_{\text{exp}}^+\mathbf{y}$ 给出最小二乘解（使残差 $\mathbf{y} - \mathbf{W}_{\text{exp}}\hat{\mathbf{x}}$ 正交于列空间）。
* **降维层（行满秩 $m < n$）配右伪逆**：如 [Problem 53](./53-transform-4d-input-to-2d-output.md) 概念入门 §2 所推，右伪逆 $\mathbf{W}_{\text{comp}}^+ = \mathbf{W}_{\text{comp}}^T(\mathbf{W}_{\text{comp}}\mathbf{W}_{\text{comp}}^T)^{-1}$ 满足 $\mathbf{W}_{\text{comp}}\mathbf{W}_{\text{comp}}^+ = \mathbf{I}_2$，但 $\mathbf{W}_{\text{comp}}^+\mathbf{W}_{\text{comp}} \ne \mathbf{I}_5$——它只能挑出无穷多个解里模长最小的行空间分量，丢进 $3$ 维零空间的信息无法找回。

---

## 数学符号说明 (Notation)

- **升维权重矩阵 (Expansion Matrix)**: $\mathbf{W}_{\text{exp}} \in \mathbb{R}^{5 \times 2}$，列满秩时 $\operatorname{rank}(\mathbf{W}_{\text{exp}}) = 2$
- **降维权重矩阵 (Compression Matrix)**: $\mathbf{W}_{\text{comp}} \in \mathbb{R}^{2 \times 5}$，行满秩时 $\operatorname{rank}(\mathbf{W}_{\text{comp}}) = 2$
- **左伪逆 (Left Pseudoinverse)**: 列满秩时 $\mathbf{W}_{\text{exp}}^+ = (\mathbf{W}_{\text{exp}}^T\mathbf{W}_{\text{exp}})^{-1}\mathbf{W}_{\text{exp}}^T$，满足 $\mathbf{W}_{\text{exp}}^+\mathbf{W}_{\text{exp}} = \mathbf{I}_2$
- **右伪逆 (Right Pseudoinverse)**: 行满秩时 $\mathbf{W}_{\text{comp}}^+ = \mathbf{W}_{\text{comp}}^T(\mathbf{W}_{\text{comp}}\mathbf{W}_{\text{comp}}^T)^{-1}$，满足 $\mathbf{W}_{\text{comp}}\mathbf{W}_{\text{comp}}^+ = \mathbf{I}_2$（[Problem 53](./53-transform-4d-input-to-2d-output.md)）

---

## 实践练习 (Problem 57)

### 升维层与降维层的信息流比较 (Underdetermined vs. Overdetermined Layers)

**难度等级**: Intermediate (中等)  
**核心概念**: 输入与输出维度之比如何决定子空间与信息保留 (How Input-to-Output Dimension Ratio Governs Subspaces and Information Flow)

#### 问题描述 (Problem Statement)

比较一个 $2 \to 5$ 的升维线性层（$\mathbf{W}_{\text{exp}} \in \mathbb{R}^{5 \times 2}$）与一个 $5 \to 2$ 的降维线性层（$\mathbf{W}_{\text{comp}} \in \mathbb{R}^{2 \times 5}$）。分析两者对应的线性方程组类型（超定 vs. 欠定）、输出张成的子空间、输入信息是否丢失，以及在编码器–解码器与现代网络块中的分工。

#### 给定数值 (Given Values)

$$\text{升维层: } \mathbf{W}_{\text{exp}}\ (5 \times 2), \qquad \text{降维层: } \mathbf{W}_{\text{comp}}\ (2 \times 5)$$

为方便手算验算，无偏置下取具体满秩矩阵：

$$\mathbf{W}_{\text{exp}} = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & 1 \\ 1 & -1 \\ 0 & 1 \end{bmatrix}, \qquad \mathbf{W}_{\text{comp}} = \begin{bmatrix} 1 & 0 & 1 & -1 & 0 \\ 0 & 1 & 0 & 1 & -1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的分析项 | 数学上在检查什么 | 对应步骤 |
| --- | --- | --- |
| “$2 \to 5$ 升维层的信息流” | 列空间维数 $\le 2$、零空间为 $\{\mathbf{0}\}$、超定反解与左伪逆 | Step 1–2 |
| “$5 \to 2$ 降维层的信息流” | 零空间维数 $\ge 3$、欠定多解与有损压缩 | Step 3–4 |
| “编码器与解码器的角色” | 沙漏瓶颈 $5 \to 2 \to 5$ 与倒置瓶颈 $2 \to 5 \to 2$ | Step 5，AI 拓展 §1 |

#### 信息流对偶示意图 (Information Flow Duality Diagram)

```text
Expansion 2 -> 5  (W_exp: 5 x 2)            Compression 5 -> 2  (W_comp: 2 x 5)
+------+              +---------------+     +------+              +---------------+
|      |   injective  | z1            |     | x1   |              |               |
| x1   |------------->| z2  (spans a  |     | x2   |  surjective  | z1            |
|      |  (ker = {0}) | z3   2D plane |     | x3   |------------->|    (fills     |
| x2   |------------->| z4   in R^5)  |     | x4   |  (3D null    | z2  all R^2)  |
|      |              | z5            |     | x5   |   collapsed) |               |
+------+              +---------------+     +------+              +---------------+
2 unknowns, 5 eqs  =>  Overdetermined       5 unknowns, 2 eqs  =>  Underdetermined
```

* 左侧 $2 \to 5$：输入没有零空间损耗（单射），但 $5$ 维输出被困在一张 $2$ 维平面里；
* 右侧 $5 \to 2$：输出能取遍整个 $\mathbb{R}^2$（满射），但整整 $3$ 维零空间被压扁为 $\mathbf{0}$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 升维层（$2 \to 5$）：输出虽是 $5$ 维，只张成 $2$ 维子空间**

对任意输入 $\mathbf{x}_2 = [x_1, x_2]^T$，$\mathbf{z}_5 = \mathbf{W}_{\text{exp}}\mathbf{x}_2 = x_1\mathbf{W}_{\text{exp},:,1} + x_2\mathbf{W}_{\text{exp},:,2}$ 只是两个 $5$ 维列向量的线性组合，因此输出只能落在 $\mathbb{R}^5$ 中至多 $2$ 维的列空间平面上（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §3）。

代入具体矩阵与 $\mathbf{x}_2 = [2, -1]^T$：

$$\mathbf{z}_5 = \mathbf{W}_{\text{exp}}\begin{bmatrix} 2 \\ -1 \end{bmatrix} = \begin{bmatrix} 2 \\ -1 \\ 1 \\ 3 \\ -1 \end{bmatrix}$$

这 $5$ 个分量并非彼此独立，恒满足 $3$ 条线性约束（对应 $5 - 2 = 3$ 维左零空间，[Problem 49](./49-stack-two-linear-layers.md) 概念入门 §2）：$z_3 = z_1 + z_2$、$z_4 = z_1 - z_2$、$z_5 = z_2$。

**Step 2: 升维层的超定反解：合法输出可唯一还原，任意 $5$ 维目标通常无精确解**

因为 $\operatorname{rank}(\mathbf{W}_{\text{exp}}) = 2$，零空间维数为 $2 - 2 = 0$（只有 $\mathbf{x}_2 = \mathbf{0}$ 才给出 $\mathbf{z}_5 = \mathbf{0}$），不同输入绝不会撞车，**输入信息零丢失**。计算左伪逆：

$$\mathbf{W}_{\text{exp}}^T\mathbf{W}_{\text{exp}} = \begin{bmatrix} 3 & 0 \\ 0 & 4 \end{bmatrix}, \qquad \mathbf{W}_{\text{exp}}^+ = \begin{bmatrix} 1/3 & 0 & 1/3 & 1/3 & 0 \\ 0 & 1/4 & 1/4 & -1/4 & 1/4 \end{bmatrix}$$

代回 $\mathbf{z}_5 = [2, -1, 1, 3, -1]^T$，立得 $\mathbf{W}_{\text{exp}}^+\mathbf{z}_5 = [(2+1+3)/3,\ (-1+1-3-1)/4]^T = [2, -1]^T = \mathbf{x}_2$。

但如果给一个脱离该 $2$ 维平面的 $5$ 维向量 $\mathbf{y}_5 = [2, -1, 1, 3, 3]^T$（违反 $y_5 = y_2$），$5$ 个方程约束 $2$ 个未知数的**超定方程组** $\mathbf{W}_{\text{exp}}\mathbf{x} = \mathbf{y}_5$ 没有精确解；此时左伪逆给出最小二乘解 $\hat{\mathbf{x}}_2 = \mathbf{W}_{\text{exp}}^+\mathbf{y}_5 = [2, 0]^T$，对应平面上离 $\mathbf{y}_5$ 最近的投影点 $[2, 0, 2, 2, 0]^T$（残差平方和为 $12$）。

**Step 3: 降维层（$5 \to 2$）：欠定方程组与 $3$ 维零空间**

$\mathbf{W}_{\text{comp}} \in \mathbb{R}^{2 \times 5}$ 行满秩（$\operatorname{rank} = 2$），由秩-零度定理（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §2），零空间维数为

$$\dim\ker(\mathbf{W}_{\text{comp}}) = 5 - 2 = 3$$

取 $\mathbf{x}_5 = [2, -1, 1, 3, 0]^T$，前向算出

$$\mathbf{z}_2 = \mathbf{W}_{\text{comp}}\mathbf{x}_5 = \begin{bmatrix} 2 + 0 + 1 - 3 + 0 \\ 0 - 1 + 0 + 3 - 0 \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}$$

**Step 4: 降维层的信息丢失：无穷多 $5$ 维输入落到同一个 $2$ 维输出**

已知 $\mathbf{z}_2 = [0, 2]^T$ 反求 $\mathbf{x}_5$，只有 $2$ 个方程却有 $5$ 个未知数（**欠定方程组**）。下面三个线性无关向量构成 $\ker(\mathbf{W}_{\text{comp}})$ 的一组基：

$$\mathbf{n}_1 = [-1, 0, 1, 0, 0]^T, \qquad \mathbf{n}_2 = [1, -1, 0, 1, 0]^T, \qquad \mathbf{n}_3 = [0, 1, 0, 0, 1]^T$$

把 $\mathbf{x}_5$ 加上它们的任意组合 $c_1\mathbf{n}_1 + c_2\mathbf{n}_2 + c_3\mathbf{n}_3$，输出恒为 $[0, 2]^T$，这 $3$ 个自由度上的信息一旦压掉就无法单凭 $\mathbf{z}_2$ 找回。

**Step 5: 编码器压缩与解码器展开**

在经典的自编码器中，编码器用 $5 \to 2$（欠定反解 / 欠完备瓶颈）把输入压缩成低维潜表示，强迫网络丢弃冗余与噪声；解码器再用 $2 \to 5$（超定反解 / 升维重构）把潜表示映射回原空间维度，并配合层间非线性激活把平直的 $2$ 维平面弯曲成贴合数据分布的 $2$ 维流形。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 两种相反的拼接顺序：沙漏瓶颈 ($5 \to 2 \to 5$) vs. 倒置瓶颈 ($2 \to 5 \to 2$)

把这两个层按相反顺序拼起来，恰好对应现代深度学习里最重要的两类模块：

| 结构 | 形状变化 | 不加激活函数时 | 中间加上 ReLU / GELU / SwiGLU 时 | 典型架构 |
| --- | --- | --- | --- | --- |
| **沙漏瓶颈 (Hourglass / Bottleneck)** | $5 \to 2 \to 5$ | $\mathbf{W}_{\text{exp}}\mathbf{W}_{\text{comp}} \in \mathbb{R}^{5 \times 5}$，秩至多为 $2$（[Problem 49](./49-stack-two-linear-layers.md)） | 输出位于弯曲的至多 $2$ 维流形上，$3$ 维信息仍不可逆丢失 | 自编码器、VAE、LoRA（无激活低秩增量）、ResNet 通道瓶颈 |
| **倒置瓶颈 (Inverted Bottleneck)** | $2 \to 5 \to 2$ | $\mathbf{W}_{\text{comp}}\mathbf{W}_{\text{exp}} = \begin{bmatrix} 1 & 2 \\ 1 & -1 \end{bmatrix}$，退化为普通 $2 \times 2$ 矩阵 | 先在 $5$ 维空间用 $5$ 个超平面截断折弯，再投影回 $2$ 维，表达复杂非线性函数 | Transformer FFN（$d \to 4d \to d$）、MobileNetV2、稀疏自编码器 SAE（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §3） |

用本题的矩阵验证“倒置瓶颈加 ReLU 打破线性”：定义 $f(\mathbf{v}) = \mathbf{W}_{\text{comp}}\operatorname{ReLU}(\mathbf{W}_{\text{exp}}\mathbf{v})$，取 $\mathbf{u} = [1, -2]^T$ 与 $\mathbf{v} = [-1, 2]^T$，则 $f(\mathbf{u}) + f(\mathbf{v}) = [-1, 3]^T \ne [0, 0]^T = f(\mathbf{u} + \mathbf{v})$——先升维提供充裕的中间神经元做非线性切分，再降维汇总回主干维度，这正是 Transformer 前馈层采用“先宽后窄”而非“先窄后宽”的原因。

### 2. 架构设计边界：编码器–解码器必须对称吗？瓶颈宽度决定一切吗？

经验法则常说“编码器逐层缓步压缩、解码器对称展开，瓶颈宽度决定保留多少信息”，但实际工程中有三条明确边界：

1. **编码器与解码器不必对称**：在掩码自编码器（MAE, He et al., 2022）中，编码器是深而宽的 ViT 主干，解码器却特意设计得既浅又窄，只负责训练期重建像素，以此把表征能力迫使进编码器；图像分类与对比学习更是只有编码器、完全没有解码器。
2. **瓶颈维度 $k$ 只是保留信息量的上界，不是实际值**：即使中间层宽度设为 $k = 2$，如果权重矩阵秩亏（$\operatorname{rank} < 2$）、ReLU 神经元死亡，或者变分自编码器发生后验坍缩（Posterior Collapse），实际保留的有效维数会小于 $2$。
3. **若有跳连（Skip Connections），信息可绕过瓶颈**：在 U-Net 等分割架构中，浅层高维特征直接跨接拼入解码器，输出能保留精细空间细节，不再受最窄瓶颈层的维度上限封死。

### 3. 代码实现与数值细节

```python
import numpy as np

W_exp = np.array([[1.0,  0.0],
                  [0.0,  1.0],
                  [1.0,  1.0],
                  [1.0, -1.0],
                  [0.0,  1.0]])
W_comp = np.array([[1.0, 0.0, 1.0, -1.0,  0.0],
                   [0.0, 1.0, 0.0,  1.0, -1.0]])

# Step 1-2：2 -> 5 升维与左伪逆无损还原、最小二乘投影
x2 = np.array([2.0, -1.0])
z5 = W_exp @ x2
W_exp_pinv = np.linalg.pinv(W_exp)
y5_off = np.array([2.0, -1.0, 1.0, 3.0, 3.0])
print(z5.tolist(), np.round(W_exp_pinv @ z5, 4).tolist())     # [2.0, -1.0, 1.0, 3.0, -1.0] [2.0, -1.0]
print(np.round(W_exp_pinv @ y5_off, 4).tolist())              # [2.0, 0.0]

# Step 3-4：5 -> 2 降维与 3 维零空间
x5 = np.array([2.0, -1.0, 1.0, 3.0, 0.0])
n1 = np.array([-1.0, 0.0, 1.0, 0.0, 0.0])
print((W_comp @ x5).tolist(), (W_comp @ (x5 + 5 * n1)).tolist())   # [0.0, 2.0] [0.0, 2.0]

# AI 拓展 §1：5->2->5 的秩上界 vs. 2->5->2 加 ReLU 打破线性坍塌
f_relu = lambda v: W_comp @ np.maximum(W_exp @ v, 0.0)
u, v = np.array([1.0, -2.0]), np.array([-1.0, 2.0])
print(int(np.linalg.matrix_rank(W_exp @ W_comp)), (f_relu(u) + f_relu(v)).tolist())  # 2 [-1.0, 3.0]
```

在 PyTorch 中对照两个方向的层参数量与最小二乘求解 `torch.linalg.lstsq`：

```python
import torch
import torch.nn as nn

expand = nn.Linear(2, 5)                              # 5*2 + 5 = 15 个参数
compress = nn.Linear(5, 2)                            # 2*5 + 2 = 12 个参数
print(sum(p.numel() for p in expand.parameters()),
      sum(p.numel() for p in compress.parameters()))  # 15 12
```

### 4. 常见误区 (Common Pitfalls)

* **按“输入比输出少”把 $2 \to 5$ 误叫成欠定、把 $5 \to 2$ 误叫成超定**：“超定 / 欠定”指的是由输出反解输入的方程组 $\mathbf{W}\mathbf{x} = \mathbf{z}$ 中**方程个数 $m$（输出维数）相对未知数个数 $n$（输入维数）**的多寡——$2 \to 5$ 是 $5$ 个方程解 $2$ 个未知数，属于**超定**；$5 \to 2$ 是 $2$ 个方程解 $5$ 个未知数，属于**欠定**。若想按隐藏表示的宽窄命名，应使用**过完备 ($2 \to 5$)** 与**欠完备 ($5 \to 2$)**（概念入门 §1）。
* **以为“对于单个输入输出对 $(\mathbf{x}, \mathbf{z})$，能找到很多矩阵 $\mathbf{W}$ 满足 $\mathbf{W}\mathbf{x} = \mathbf{z}$”是 $2 \to 5$ 独有的性质**：固定单个非零样本时，$\mathbf{W}_{\text{exp}}$ 有 $10$ 个未知权重而只有 $5$ 个方程，$\mathbf{W}_{\text{comp}}$ 同样有 $10$ 个未知权重却只有 $2$ 个方程（解空间反而更大）；反过来，若要求对整个输入空间所有 $\mathbf{x}$ 都产生相同映射，则两种形状下的矩阵 $\mathbf{W}$ 都是唯一确定的。
* **以为纯线性升维层 $2 \to 5$ 增加了信息量**：线性升维零空间为 $\{\mathbf{0}\}$ 但秩仍不超过 $2$，输出只是原 $2$ 维平面在 $\mathbb{R}^5$ 里的刚性/线性嵌入，必须接非线性激活才能拓展表达能力（AI 拓展 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **满秩时，$2 \to 5$ 升维层（$\mathbf{W}_{\text{exp}} \in \mathbb{R}^{5 \times 2}$，反解输入为超定方程组 / 过完备表示）零空间为 $\{\mathbf{0}\}$、左伪逆可无损还原输入，但输出只铺满 $\mathbb{R}^5$ 中的 $2$ 维平面；$5 \to 2$ 降维层（$\mathbf{W}_{\text{comp}} \in \mathbb{R}^{2 \times 5}$，反解输入为欠定方程组 / 欠完备表示）铺满 $\mathbb{R}^2$，但必然丢失 $3$ 维零空间信息。**
>
> 将两者拼成 $5 \to 2 \to 5$ 得到自编码器与低秩适配器的压缩瓶颈（瓶颈维度给出无跳连时保留维数的上界，编码器与解码器也不必对称）；反过来拼成 $2 \to 5 \to 2$ 并在中间插入非线性激活，则构成 Transformer FFN 与稀疏自编码器的“先升维切分、再降维汇总”模块。
