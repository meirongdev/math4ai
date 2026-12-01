# 权重矩阵如何对输入向量做逐层变换 (Layer-wise Matrix Transform of Input)

前几篇演练了矩阵乘矩阵的计算与形状检查（[Problem 31](./31-multiply-2x2-matrices.md)–[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）。本篇回到单个样本进入一层网络时最经典的公式：

$$\mathbf{z} = \mathbf{W}\mathbf{x}$$

这里输入 $\mathbf{x}$ 是 $3 \times 1$ 的三维列向量，权重矩阵 $\mathbf{W}$ 是 $2 \times 3$ 的矩形矩阵，结果 $\mathbf{z}$ 是 $2 \times 1$ 的二维输出。用最直观的业务视角看：**$\mathbf{x}$ 是某条业务数据的原始特征，$\mathbf{W}$ 是模型学到的多视角打分规则，$\mathbf{z}$ 是换算后的高层结论**；两者的前后位置由形状规则锁死，不能直接对调。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 行视角、列视角与一般业务含义

对 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$ 与 $\mathbf{x} \in \mathbb{R}^{3 \times 1}$，规则 $(2 \times 3)(3 \times 1) = (2 \times 1)$ 有两种互补读法（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3，[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3）：

* **行视角（多个神经元分别打分）**：$\mathbf{W}$ 的第 $i$ 行是第 $i$ 个神经元的权重，输出分量 $z_i = \mathbf{W}_{i,:}\cdot\mathbf{x}$。$\mathbf{W}$ 有几**行**，就产出几个结果。
* **列视角（各特征对输出的贡献相加）**：$\mathbf{W}\mathbf{x} = x_1\mathbf{W}_{:,1} + x_2\mathbf{W}_{:,2} + x_3\mathbf{W}_{:,3}$。把输入的每个分量当系数，叠加 $\mathbf{W}$ 的三列。

**一般业务含义**：把 $\mathbf{x}$ 想成一条具体的业务记录，例如一套房子的 $3$ 项指标`[面积, 地段, 采光]`（或是风控里一个用户的年龄、近 $7$ 天下单次数、客单价）；这一层有 $2$ 个神经元，分别给出 $z_1$（“居住舒适度”）与 $z_2$（“投资性价比”）：

* **$\mathbf{x}$ 是“每条数据有什么”**：每次请求都不同，是动态变化的原始观测；
* **$\mathbf{W}$ 是“系统怎么看”**：训练好后固定不变的规则表——行 1 给“舒适度”加权，行 2 给“性价比”加权，同一套 $\mathbf{W}$ 会被所有请求反复复用；
* **$\mathbf{z}$ 是“提炼出的结论”**：把原始字段重组、浓缩成下游决策需要的新指标。

### 2. $\mathbf{W}$ 和 $\mathbf{x}$ 的位置能交换吗？怎么看 $3\text{D} \to 2\text{D}$ 压缩

**不能直接交换**。把 $(2 \times 3)(3 \times 1)$ 写成 $\mathbf{x}\mathbf{W}$ 会变成 $(3 \times \mathbf{1})(\mathbf{2} \times 3)$，内侧 $1 \ne 2$ 直接报错；即使维度碰巧相等，矩阵乘法也不满足交换律（$\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$）。真要把输入放到左边，必须遵循转置法则 $(\mathbf{W}\mathbf{x})^T = \mathbf{x}^T\mathbf{W}^T$，**把两边一起转置**（详见 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2）：

| 写法约定 | 公式 / 代码 | 输入形状 | 权重形状 | 为什么这样放 |
| --- | --- | --- | --- | --- |
| **数学 / 列向量约定** | $\mathbf{z} = \mathbf{W}\mathbf{x}$ | `(d_in, 1)` | `(d_out, d_in)` | 符合函数写法，多层写成 $\mathbf{W}_2(\mathbf{W}_1\mathbf{x})$ |
| **框架 / 行样本约定** | `X @ W.T`（PyTorch）<br>`X @ W`（Keras） | `(N, d_in)` | PyTorch 存 `(d_out, d_in)`<br>Keras 存 `(d_in, d_out)` | 业务表“一行一条记录”，批维度 $N$ 放最前内存连续 |

再看维度变化：$3$ 维输入变成 $2$ 维输出，本质是一次**有损的多对一压缩**：

* **生活例子**：把三维茶杯拍成二维照片（$3\text{D} \to 2\text{D}$）。对平行光投影而言，沿光线前后移动物体，它在照片上的位置**完全不变**——整条射线上的无穷多个三维点，都会压成照片里的同一个二维点。
* **最简数字例子**：$\mathbf{W}_0 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}$ 直接丢掉第 $3$ 维，因此 $[0, 0, t]^T$ 整条 $z$ 轴都被压成 $[0, 0]^T$。本题的 $\mathbf{W}$ 只是把这个“被压扁的方向”换成了斜方向 $\mathbf{n}$。

所有满足 $\mathbf{W}\mathbf{n} = \mathbf{0}$ 的方向构成**零空间 (Nullspace / Kernel)** $\ker(\mathbf{W})$。由**秩-零度定理 (Rank-Nullity Theorem)**：

$$\operatorname{rank}(\mathbf{W}) + \dim\ker(\mathbf{W}) = n_{\text{in}}$$

本题 $n_{\text{in}} = 3$、$\operatorname{rank}(\mathbf{W}) = 2$，所以零空间是 $1$ 维直线。对任意标量 $t$，都有 $\mathbf{W}(\mathbf{x} + t\mathbf{n}) = \mathbf{W}\mathbf{x}$——只看 $\mathbf{z}$ 永远无法反推出原来的 $\mathbf{x}$。

### 3. 升维就一定“创造更丰富的表征”吗？XOR 小例子

反过来用 $4 \times 2$ 矩阵把 $2\text{D}$ 升到 $4\text{D}$，并不自动提高表达力——关键看**有没有非线性激活函数**：

* **纯线性升维不增加自由度**：以平面上经典的异或（XOR）四点为例——$(0,0)$、$(1,1)$ 为 $0$ 类，$(1,0)$、$(0,1)$ 为 $1$ 类。对任意只做线性变换的 $f(\mathbf{x}) = \mathbf{W}_{\text{expand}}\mathbf{x} + \mathbf{b}$，总有：
  $$f(0,0) + f(1,1) = f(1,0) + f(0,1)$$
  无论升到 $4\text{D}$ 还是 $10000\text{D}$，两类点的中点依然重合（输出仍困在 $2$ 维平面内，$\operatorname{rank} \le 2$，见 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3），**依然线性不可分**。
* **升维 + 非线性激活才真正分开**：在 $2 \to 3$ 升维后加上一次 $\operatorname{ReLU}(u) = \max(0, u)$：
  $$\mathbf{h} = \operatorname{ReLU}\!\left(\begin{bmatrix} 1 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} x_1 \\ x_2 \end{bmatrix} + \begin{bmatrix} -1 \\ 0 \\ 0 \end{bmatrix}\right)$$
  四点分别变成 $(0,0) \mapsto [0,0,0]^T$、$(1,1) \mapsto [1,1,1]^T$（$0$ 类）与 $(1,0) \mapsto [0,1,0]^T$、$(0,1) \mapsto [0,0,1]^T$（$1$ 类）。$\operatorname{ReLU}$ 截断负数打破了中点重合，再用 $[-2, 1, 1]\cdot\mathbf{h}$ 就能精准输出 $0, 0, 1, 1$。

---

## 数学符号说明 (Notation)

- **输入与输出向量**: $\mathbf{x} \in \mathbb{R}^3$（$3 \times 1$），$\mathbf{z} = \mathbf{W}\mathbf{x} \in \mathbb{R}^2$（$2 \times 1$）
- **权重矩阵**: $\mathbf{W} \in \mathbb{R}^{2 \times 3}$；$\mathbf{W}_{i,:}$ 为第 $i$ 行， $\mathbf{W}_{:,j}$ 为第 $j$ 列（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md)）
- **零空间**: $\ker(\mathbf{W}) = \{\mathbf{n} \in \mathbb{R}^3 : \mathbf{W}\mathbf{n} = \mathbf{0}\}$；满足 $\operatorname{rank}(\mathbf{W}) + \dim\ker(\mathbf{W}) = 3$
- **全 1 向量**: $\mathbf{1}_2 = [1, 1]^T$；$\mathbf{1}_2^T\mathbf{z} = (\mathbf{1}_2^T\mathbf{W})\mathbf{x}$ 用于快速验算（[Problem 31](./31-multiply-2x2-matrices.md) Step 8）

---

## 实践练习 (Problem 34)

### 权重矩阵对输入向量的逐层变换 (Layer-wise Matrix Transform of Input)

**难度等级**: Intermediate (中级)  
**核心概念**: 权重矩阵如何把输入向量变换到不同维度的输出空间 (How a weight matrix transforms an input vector into a different-dimensional output)

#### 问题描述 (Problem Statement)

给定三维输入列向量 $\mathbf{x} = [2, -1, 3]^T$（$3 \times 1$）与权重矩阵 $\mathbf{W}$（$2 \times 3$）。计算 $\mathbf{z} = \mathbf{W}\mathbf{x}$，并说明输出维度与信息压缩的含义。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 2 \\ -1 \\ 3 \end{bmatrix} \in \mathbb{R}^{3 \times 1}, \qquad \mathbf{W} = \begin{bmatrix} 0.5 & -0.3 & 0.8 \\ 0.2 & 0.7 & -0.1 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “$\mathbf{W}$ ($2 \times 3$) 乘以 $\mathbf{x}$ ($3 \times 1$)” | $(2 \times 3)(3 \times 1) = (2 \times 1)$，内侧 $3=3$ 匹配 | 用 $\mathbf{W}$ 的两行分别与 $\mathbf{x}$ 做点积（Step 1–3） |
| “变换到不同维度的输出” | $\mathbb{R}^3 \to \mathbb{R}^2$ 降维，零空间 $1$ 维 | 解读压缩含义，并用列视角与零空间验证（Step 4–6） |

#### 矩阵变换示意图 (Matrix Transform Diagram)

```text
        x (3 x 1)
         [  2 ]
         [ -1 ]
         [  3 ]
            |
   W (2 x 3) v                  z = W x (2 x 1)
[  0.5  -0.3   0.8 ]   --->   [  3.7 ]   z1 = 1.0 + 0.3 + 2.4
[  0.2   0.7  -0.1 ]   --->   [ -0.6 ]   z2 = 0.4 - 0.7 - 0.3
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第 1 个输出分量 $z_1$**

$$z_1 = \mathbf{W}_{1,:}\cdot\mathbf{x} = (0.5)(2) + (-0.3)(-1) + (0.8)(3) = 1.0 + 0.3 + 2.4 = 3.7$$

（负权重乘负输入 $-0.3 \times (-1)$ 贡献正值 $+0.3$，见 [Problem 21](../chapter-02-dot-product/21-dot-product-with-negative-weights.md)。）

**Step 2: 计算第 2 个输出分量 $z_2$**

$$z_2 = \mathbf{W}_{2,:}\cdot\mathbf{x} = (0.2)(2) + (0.7)(-1) + (-0.1)(3) = 0.4 - 0.7 - 0.3 = -0.6$$

**Step 3: 组合成输出向量 $\mathbf{z}$ 并做校验和验算**

$$\mathbf{z} = \mathbf{W}\mathbf{x} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$

校验和验算（[Problem 31](./31-multiply-2x2-matrices.md) Step 8）：$\mathbf{1}_2^T\mathbf{W} = [0.7, 0.4, 0.7]$，$[0.7, 0.4, 0.7]\cdot[2, -1, 3] = 1.4 - 0.4 + 2.1 = 3.1$，与 $3.7 + (-0.6) = 3.1$ 一致 $\checkmark$。

**Step 4: 解读维度压缩结果**

输入从 $3$ 维变成 $2$ 维，完成了信息的线性压缩。注意 $\mathbf{W}$ 的两行既非单位向量（模长约 $0.990$ 与 $0.735$）也不正交（点积 $-0.19$，夹角约 $105.14^\circ$）——实际学到的神经网络权重并不像 PCA 主轴那样必须彼此垂直（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)）。

**Step 5（补充）: 列视角交叉验证**

$$\mathbf{W}\mathbf{x} = 2\begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix} + (-1)\begin{bmatrix} -0.3 \\ 0.7 \end{bmatrix} + 3\begin{bmatrix} 0.8 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 1.0 \\ 0.4 \end{bmatrix} + \begin{bmatrix} 0.3 \\ -0.7 \end{bmatrix} + \begin{bmatrix} 2.4 \\ -0.3 \end{bmatrix} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix} \;\checkmark$$

**Step 6（补充）: 找出被压缩掉的那 $1$ 维（零空间验证）**

用叉积求同时垂直于 $\mathbf{W}_{1,:}$ 和 $\mathbf{W}_{2,:}$ 的方向：

$$\mathbf{n} = \mathbf{W}_{1,:} \times \mathbf{W}_{2,:} = [-0.53,\ 0.21,\ 0.41]^T \quad\Longrightarrow\quad \mathbf{W}\mathbf{n} = \begin{bmatrix} 0 \\ 0 \end{bmatrix}$$

把输入沿 $\mathbf{n}$ 移动 $10$ 倍，得到 $\mathbf{x}' = \mathbf{x} + 10\,\mathbf{n} = [-3.3,\ 1.1,\ 7.1]^T$，代入仍得：

$$\mathbf{W}\mathbf{x}' = \begin{bmatrix} (0.5)(-3.3) + (-0.3)(1.1) + (0.8)(7.1) \\ (0.2)(-3.3) + (0.7)(1.1) + (-0.1)(7.1) \end{bmatrix} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix}$$

截然不同的两个 $3\text{D}$ 输入落到同一个 $2\text{D}$ 输出上，这正是不可逆压缩的本质。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 真实网络层与纯 $\mathbf{W}\mathbf{x}$ 的差距

$\mathbf{W}\mathbf{x}$ 是核心骨架，但不能把“每一层神经网络”简单等同于只有 $\mathbf{W}\mathbf{x}$：

1. **通常要加偏置与非线性激活**：标准全连接层是 $\mathbf{a} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）。即使省去偏置，层间也必须有 ReLU / GELU / SwiGLU，否则连续多层会线性坍塌成一层（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §2，[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3）。
2. **还有其他算子**：残差连接 $\mathbf{x} + F(\mathbf{x})$、LayerNorm / RMSNorm、池化、卷积（[Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md)）和自注意力（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)）都不等同于单一静态 $\mathbf{W}\mathbf{x}$。
3. **批处理时转置成 `X @ W.T`**：PyTorch `nn.Linear(3, 2)` 接一批输入 $\mathbf{X} \in \mathbb{R}^{N \times 3}$ 时，执行的是 `X @ W.T + b`（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) AI 拓展 §2）。

### 2. 业务与架构中的降维 vs. 升维

| 方向 | 尺寸变化 | 数学性质 | 业务与模型中的常见用途 |
| --- | --- | --- | --- |
| **降维压缩** | $d_{\text{in}} > d_{\text{out}}$ | 有非零零空间，多对一 | 提炼少数隐含因子、自编码器瓶颈、LoRA 下投影、输出层类别打分（如 $512 \to C$） |
| **升维展开** | $d_{\text{in}} < d_{\text{out}}$ | 纯线性不增秩；**配激活后**才增表达力 | Transformer FFN 上投影（$d_{\text{model}} \to 4\,d_{\text{model}}$ 配 GELU/SwiGLU），组合复合特征 |

### 3. 代码实现与数值细节

```python
import numpy as np
import torch
import torch.nn as nn

W = np.array([[0.5, -0.3,  0.8],
              [0.2,  0.7, -0.1]])          # (2, 3)
x = np.array([2.0, -1.0, 3.0])             # (3,)
n = np.array([-0.53, 0.21, 0.41])          # 零空间方向
x_alt = x + 10.0 * n                       # [-3.3, 1.1, 7.1]

z = W @ x                                  # [ 3.7, -0.6]
z_alt = W @ x_alt                          # [ 3.7, -0.6]
print("直接 == 比较:", z_alt == z)          # [False  True]（IEEE-754 浮点误差）
print("allclose :", np.allclose(z_alt, z)) # True

# PyTorch 批处理行样本约定：X @ W.T
layer = nn.Linear(3, 2, bias=False)
with torch.no_grad():
    layer.weight.copy_(torch.tensor(W, dtype=torch.float32))
x_batch = torch.tensor([x, x_alt], dtype=torch.float32)  # (2, 3)
print("PyTorch 批输出:\n", layer(x_batch).detach().numpy())
```

受 IEEE-754 浮点二进制精度影响，`W @ x_alt == W @ x` 第一项为 `False`，测试时务必使用 `np.allclose` / `torch.allclose`。

### 4. 常见误区 (Common Pitfalls)

* **直接把 `W @ x` 交换成 `x @ W`**：形状从 `(2, 3) @ (3, 1)` 变成 `(3, 1) @ (2, 3)` 直接报错；想把输入放左边必须双方同时转置为 `X @ W.T`。
* **以为“每层网络都是纯粹的 $\mathbf{W}\mathbf{x}$”**：真实网络依赖偏置、非线性激活、残差、归一化等结构。
* **以为“线性升维就能创造更丰富表征”**：不加非线性激活时，$2\text{D} \to 4\text{D}$ 仍被锁在二维平面内，连 XOR 都分不开。
* **以为 $3\text{D} \to 2\text{D}$ 能无损还原**：存在零空间（本题 $[-0.53, 0.21, 0.41]^T$），无穷多输入对应同一个输出。
* **用 `==` 比较浮点矩阵乘法结果**：应使用 `np.allclose`。

### 5. 术语加油站 (Terminology Glossary)

* **矩阵乘向量 (Matrix-Vector Product)**：$\mathbf{z} = \mathbf{W}\mathbf{x}$，行视角为多神经元各自打分，列视角为特征按列向量叠加。
* **零空间 (Nullspace / Kernel)**：$\ker(\mathbf{W}) = \{\mathbf{n} : \mathbf{W}\mathbf{n} = \mathbf{0}\}$；被变换彻底压扁丢失的方向。
* **秩-零度定理 (Rank-Nullity Theorem)**：$\operatorname{rank}(\mathbf{W}) + \dim\ker(\mathbf{W}) = n_{\text{in}}$。
* **有损压缩 / 多对一 (Lossy Compression / Many-to-One)**：当 $\dim\ker(\mathbf{W}) > 0$ 时无法从输出唯一还原输入。

---

> **核心要点 (Key Takeaway)**:  
> **用 $2 \times 3$ 矩阵 $\mathbf{W}$ 变换 $3 \times 1$ 输入 $\mathbf{x} = [2, -1, 3]^T$ 得 $\mathbf{z} = \mathbf{W}\mathbf{x} = [3.7, -0.6]^T$：业务上 $\mathbf{x}$ 是变化的数据特征、$\mathbf{W}$ 是固定的多视角评分规则、$\mathbf{z}$ 是提炼后的新指标；两者顺序不能直接交换，批处理时须双方同时转置写成 `X @ W.T`。**
>
> 从空间看，$3\text{D} \to 2\text{D}$ 带有 $1$ 维零空间（$[-0.53, 0.21, 0.41]^T$），是不可逆的多对一压缩；反过来，纯线性升维不增加自由度，只有配合偏置与**非线性激活函数**才能折弯空间、扩展表征能力，且浮点比较须用 `allclose`。
