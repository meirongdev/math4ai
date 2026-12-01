# 权重矩阵如何对输入向量做逐层变换 (Layer-wise Matrix Transform of Input)

前几篇演练了矩阵乘矩阵的计算与形状检查（[Problem 31](./31-multiply-2x2-matrices.md)–[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)）。本篇回到单个样本进入一层网络时最经典的公式：

$$\mathbf{z} = \mathbf{W}\mathbf{x}$$

这里输入 $\mathbf{x}$ 是 $3 \times 1$ 的列向量，权重矩阵 $\mathbf{W}$ 是 $2 \times 3$，结果 $\mathbf{z}$ 是 $2 \times 1$。本篇看 $\mathbf{W}$ 如何把 $3$ 维输入变成 $2$ 维输出，以及这次压缩丢掉了什么。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 行视角、列视角与一般业务含义

对 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$ 与 $\mathbf{x} \in \mathbb{R}^{3 \times 1}$，规则 $(2 \times 3)(3 \times 1) = (2 \times 1)$ 有两种互补读法（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) AI 拓展 §3，[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3）：

* **行视角（多个神经元分别打分）**：$\mathbf{W}$ 的第 $i$ 行是第 $i$ 个神经元的权重，输出分量 $z_i = \mathbf{W}_{i,:}\cdot\mathbf{x}$。$\mathbf{W}$ 有几**行**，就产出几个结果。
* **列视角（各特征对输出的贡献相加）**：$\mathbf{W}\mathbf{x} = x_1\mathbf{W}_{:,1} + x_2\mathbf{W}_{:,2} + x_3\mathbf{W}_{:,3}$。把输入的每个分量当系数，叠加 $\mathbf{W}$ 的三列。

**一般业务含义**：把 $\mathbf{x}$ 想成一套房子的 $3$ 项指标 `[面积, 地段, 采光]`，这一层的 $2$ 个神经元分别给出 $z_1$（“居住舒适度”）与 $z_2$（“投资性价比”）：

* **$\mathbf{x}$ 是“每条数据有什么”**：每次请求都不同；
* **$\mathbf{W}$ 是“系统怎么看”**：训练后固定的规则表，行 1 给“舒适度”加权，行 2 给“性价比”加权，被所有请求复用；
* **$\mathbf{z}$ 是“提炼出的结论”**：把原始字段重组成下游决策需要的新指标。

### 2. $\mathbf{W}$ 和 $\mathbf{x}$ 的位置能交换吗？怎么看 $3\text{D} \to 2\text{D}$ 压缩

**不能直接交换**。把 $(2 \times 3)(3 \times 1)$ 写成 $\mathbf{x}\mathbf{W}$ 会变成 $(3 \times \mathbf{1})(\mathbf{2} \times 3)$，内侧 $1 \ne 2$ 直接报错；即使维度碰巧相等，矩阵乘法也不满足交换律（$\mathbf{A}\mathbf{B} \ne \mathbf{B}\mathbf{A}$）。真要把输入放到左边，必须由转置法则 $(\mathbf{W}\mathbf{x})^T = \mathbf{x}^T\mathbf{W}^T$ **把两边一起转置**（[Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2）。所以 PyTorch 对一行一个样本的批输入 $\mathbf{X} \in \mathbb{R}^{N \times d_{\text{in}}}$ 计算 `X @ W.T`，权重存成 `(d_out, d_in)`，与本题的 $\mathbf{W}$ 相同（与 Keras 布局的对照见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）。

再看维度变化：$3$ 维输入变成 $2$ 维输出，是一次**有损的多对一压缩 (Lossy, Many-to-One Compression)**：

* **生活例子**：把三维茶杯拍成二维照片。在平行光投影下，沿光线前后移动物体，它在照片上的位置**不变**：整条射线上的三维点都压成同一个二维点。
* **最简数字例子**：$\mathbf{W}_0 = \begin{bmatrix} 1 & 0 & 0 \\ 0 & 1 & 0 \end{bmatrix}$ 直接丢掉第 $3$ 维，因此 $[0, 0, t]^T$ 整条 $z$ 轴都被压成 $[0, 0]^T$。本题的 $\mathbf{W}$ 只是把这个“被压扁的方向”换成了斜方向 $\mathbf{n}$。

所有满足 $\mathbf{W}\mathbf{n} = \mathbf{0}$ 的方向构成**零空间 (Nullspace / Kernel)** $\ker(\mathbf{W})$。由**秩-零度定理 (Rank-Nullity Theorem)**：

$$\operatorname{rank}(\mathbf{W}) + \dim\ker(\mathbf{W}) = n_{\text{in}}$$

本题 $n_{\text{in}} = 3$、$\operatorname{rank}(\mathbf{W}) = 2$，所以零空间是 $1$ 维直线。对任意标量 $t$，$\mathbf{W}(\mathbf{x} + t\mathbf{n}) = \mathbf{W}\mathbf{x}$，只看 $\mathbf{z}$ 无法反推出 $\mathbf{x}$（Step 6）。

### 3. 升维就一定“创造更丰富的表征”吗？XOR 小例子

反过来用 $4 \times 2$ 矩阵把 $2\text{D}$ 升到 $4\text{D}$，并不自动提高表达力——关键看**有没有非线性激活函数**：

* **纯线性升维不增加自由度**：以异或（XOR）四点为例，$(0,0)$、$(1,1)$ 为 $0$ 类，$(1,0)$、$(0,1)$ 为 $1$ 类。对任意只做线性变换的 $f(\mathbf{x}) = \mathbf{W}_{\text{expand}}\mathbf{x} + \mathbf{b}$，总有：
  $$f(0,0) + f(1,1) = f(1,0) + f(0,1)$$
  无论升到 $4\text{D}$ 还是 $10000\text{D}$，两类点的中点依然重合（输出仍困在 $2$ 维平面内，$\operatorname{rank} \le 2$，见 [Problem 32](./32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §3），**依然线性不可分**。
* **升维 + 非线性激活才真正分开**：在 $2 \to 3$ 升维后加上一次 $\operatorname{ReLU}(u) = \max(0, u)$：
  $$\mathbf{h} = \operatorname{ReLU}\!\left(\begin{bmatrix} 1 & 1 \\ 1 & 0 \\ 0 & 1 \end{bmatrix}\begin{bmatrix} x_1 \\ x_2 \end{bmatrix} + \begin{bmatrix} -1 \\ 0 \\ 0 \end{bmatrix}\right)$$
  四点分别变成 $(0,0) \mapsto [0,0,0]^T$、$(1,1) \mapsto [1,1,1]^T$（$0$ 类）与 $(1,0) \mapsto [0,1,0]^T$、$(0,1) \mapsto [0,0,1]^T$（$1$ 类）。$\operatorname{ReLU}$ 截断负数打破了中点重合，再用 $[-2, 1, 1]\cdot\mathbf{h}$ 就能输出 $0, 0, 1, 1$。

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
  W (2 x 3) v                   z = W x (2 x 1)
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

输入从 $3$ 维变成 $2$ 维，完成了一次线性压缩。$\mathbf{W}$ 的两行既非单位向量（模长约 $0.990$ 与 $0.735$）也不正交（点积 $-0.19$，夹角约 $105.14^\circ$）：学到的权重不像 PCA 主轴那样必须彼此垂直（[Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md)）。

**Step 5（补充）: 列视角交叉验证**

$$\mathbf{W}\mathbf{x} = 2\begin{bmatrix} 0.5 \\ 0.2 \end{bmatrix} + (-1)\begin{bmatrix} -0.3 \\ 0.7 \end{bmatrix} + 3\begin{bmatrix} 0.8 \\ -0.1 \end{bmatrix} = \begin{bmatrix} 1.0 \\ 0.4 \end{bmatrix} + \begin{bmatrix} 0.3 \\ -0.7 \end{bmatrix} + \begin{bmatrix} 2.4 \\ -0.3 \end{bmatrix} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix} \;\checkmark$$

**Step 6（补充）: 找出被压缩掉的那 $1$ 维（零空间验证）**

$\mathbf{W}\mathbf{n} = \mathbf{0}$ 要求 $\mathbf{n}$ 与 $\mathbf{W}$ 的两行都做点积为 $0$，即同时垂直于 $\mathbf{W}_{1,:}$ 和 $\mathbf{W}_{2,:}$。三维空间里，这样的方向可以用**叉积 (Cross Product)** 直接写出：对 $\mathbf{a} = [a_1, a_2, a_3]$、$\mathbf{b} = [b_1, b_2, b_3]$，

$$\mathbf{a} \times \mathbf{b} = [\,a_2b_3 - a_3b_2,\ \ a_3b_1 - a_1b_3,\ \ a_1b_2 - a_2b_1\,]^T$$

它与 $\mathbf{a}$、$\mathbf{b}$ 都垂直（代入可验证 $(\mathbf{a} \times \mathbf{b})\cdot\mathbf{a} = 0$），且只在 $\mathbf{a}$、$\mathbf{b}$ 共线时为零向量。叉积只对三维向量定义，更高维的零空间要靠解线性方程组求。取 $\mathbf{a} = \mathbf{W}_{1,:} = [0.5, -0.3, 0.8]$、$\mathbf{b} = \mathbf{W}_{2,:} = [0.2, 0.7, -0.1]$：

$$\mathbf{n} = \begin{bmatrix} (-0.3)(-0.1) - (0.8)(0.7) \\ (0.8)(0.2) - (0.5)(-0.1) \\ (0.5)(0.7) - (-0.3)(0.2) \end{bmatrix} = \begin{bmatrix} 0.03 - 0.56 \\ 0.16 + 0.05 \\ 0.35 + 0.06 \end{bmatrix} = \begin{bmatrix} -0.53 \\ 0.21 \\ 0.41 \end{bmatrix}$$

验算：$\mathbf{W}_{1,:}\cdot\mathbf{n} = -0.265 - 0.063 + 0.328 = 0$，$\mathbf{W}_{2,:}\cdot\mathbf{n} = -0.106 + 0.147 - 0.041 = 0$，所以 $\mathbf{W}\mathbf{n} = [0, 0]^T$。

把输入沿 $\mathbf{n}$ 移动 $10$ 倍，得到 $\mathbf{x}' = \mathbf{x} + 10\,\mathbf{n} = [-3.3,\ 1.1,\ 7.1]^T$，代入仍得：

$$\mathbf{W}\mathbf{x}' = \begin{bmatrix} (0.5)(-3.3) + (-0.3)(1.1) + (0.8)(7.1) \\ (0.2)(-3.3) + (0.7)(1.1) + (-0.1)(7.1) \end{bmatrix} = \begin{bmatrix} 3.7 \\ -0.6 \end{bmatrix}$$

两个不同的 $3\text{D}$ 输入落到同一个 $2\text{D}$ 输出上，压缩不可逆。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 真实网络层与纯 $\mathbf{W}\mathbf{x}$ 的差距

$\mathbf{W}\mathbf{x}$ 是核心骨架，但网络层并不都只是 $\mathbf{W}\mathbf{x}$：

1. **通常要加偏置与非线性激活**：标准全连接层是 $\mathbf{a} = \sigma(\mathbf{W}\mathbf{x} + \mathbf{b})$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）。层间必须有 ReLU / GELU / SwiGLU 等非线性，否则连续多层会线性坍塌成一层（[Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2）。
2. **哪些算子仍是 $\mathbf{W}\mathbf{x}$，哪些不是**：卷积（[Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md)）和平均池化本身就是固定的线性映射 $\mathbf{W}\mathbf{x}$，只是 $\mathbf{W}$ 是稀疏、按位置共享权重的特殊矩阵，代码里不会把它显式存成一个大矩阵；最大池化、LayerNorm / RMSNorm（要除以随输入变化的标准差）和自注意力（权重 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T)$ 随输入变化，见 [Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)）则不是任何固定矩阵乘 $\mathbf{x}$。残差连接 $\mathbf{x} + F(\mathbf{x})$ 是否线性取决于分支 $F$。
3. **批处理时转置成 `X @ W.T`**：PyTorch `nn.Linear(3, 2)` 接一批输入 $\mathbf{X} \in \mathbb{R}^{N \times 3}$ 时，执行的是 `X @ W.T + b`（[Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1）。

### 2. 业务与架构中的降维 vs. 升维

| 方向 | 尺寸变化 | 数学性质 | 业务与模型中的常见用途 |
| --- | --- | --- | --- |
| **降维压缩** | $d_{\text{in}} > d_{\text{out}}$ | 有非零零空间，多对一 | 提炼少数隐含因子、自编码器瓶颈、LoRA 下投影、输出层类别打分（如 $512 \to C$） |
| **升维展开** | $d_{\text{in}} < d_{\text{out}}$ | 纯线性不增秩；**配激活后**才增表达力 | Transformer FFN 上投影（$d_{\text{model}} \to 4\,d_{\text{model}}$ 配 GELU/SwiGLU），组合复合特征 |

### 3. 代码实现与数值细节

```python
import numpy as np

W = np.array([[0.5, -0.3,  0.8],
              [0.2,  0.7, -0.1]])          # (2, 3)
x = np.array([2.0, -1.0, 3.0])             # (3,)
n = np.array([-0.53, 0.21, 0.41])          # 零空间方向
x_alt = x + 10.0 * n                       # [-3.3, 1.1, 7.1]

z = W @ x                                  # [ 3.7, -0.6]
z_alt = W @ x_alt                          # [ 3.7, -0.6]
print("直接 == 比较:", z_alt == z)          # [False False]（IEEE-754 浮点误差）
print("allclose :", np.allclose(z_alt, z)) # True
```

$-0.53$、$0.21$ 等十进制小数无法用二进制浮点数精确表示，舍入误差在乘加中累积，`W @ x_alt` 与 `W @ x` 差在最后一位（约 $10^{-16}$），所以 `==` 得到 `[False False]`，比较时应使用 `np.allclose` / `torch.allclose`。

### 4. 常见误区 (Common Pitfalls)

* **以为每层网络都是纯粹的 $\mathbf{W}\mathbf{x}$**：真实网络还有偏置、非线性激活、归一化与注意力等结构（AI 拓展 §1）。
* **以为线性升维就能创造更丰富的表征**：不加非线性激活时，$2\text{D} \to 4\text{D}$ 仍被锁在二维平面内，连 XOR 都分不开（概念入门 §3）。

---

> **核心要点 (Key Takeaway)**:  
> **用 $2 \times 3$ 的 $\mathbf{W}$ 变换 $3 \times 1$ 的 $\mathbf{x} = [2, -1, 3]^T$，得到 $\mathbf{z} = \mathbf{W}\mathbf{x} = [3.7, -0.6]^T$：$\mathbf{W}$ 的两行各给出一个输出分量（$1.0 + 0.3 + 2.4$ 与 $0.4 - 0.7 - 0.3$），$3$ 维输入被压到 $2$ 维，沿零空间方向 $\mathbf{n} = [-0.53, 0.21, 0.41]^T$ 的变化在输出中完全看不见。**
>
> 在网络中，$\mathbf{x}$ 是每次请求都不同的特征，$\mathbf{W}$ 是训练后固定、被所有请求复用的规则；二者顺序不能直接交换，批处理时写成 `X @ W.T`。降维是不可逆的多对一压缩，而纯线性升维不增加自由度，必须配合非线性激活才能扩展表征能力。
