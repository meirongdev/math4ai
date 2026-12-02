# 计算线性层的预激活输出 z = Wx + b (Compute the Pre-activation Output z = Wx + b)

[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 设计了一个 $3$ 输入、$2$ 输出的线性层，只确定了形状和参数个数。本题给这 $8$ 个参数填上具体数值，手算一遍前向传播：输入 $\mathbf{x}$ 进来，得到预激活输出 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。

计算方法与 [Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 的 $\mathbf{W}\mathbf{x}$ 相同（逐行点积，再用列视角与校验和验算），[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) Step 6 也用另一组数加过偏置，所以本题的逐步解析只给出数值。新的内容在算完之后：输入的变化怎样精确地传到 $\mathbf{z}$（雅可比矩阵），框架执行这一步时有哪些容易忽略的细节，以及换成 BF16 后结果差多少。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 预激活值：激活函数之前的那一步

一个神经元的前向计算分三步：点积、加偏置、过激活函数（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) 概念入门 §1）。前两步得到的 $z_i = \mathbf{W}_{i,:}\cdot\mathbf{x} + b_i$ 称为**预激活值 (Pre-activation)**，第三步得到激活值 $a_i = f(z_i)$。线性层只负责前两步，所以它的输出是预激活向量 $\mathbf{z}$；输出层的 $\mathbf{z}$ 就是 logit，通常直接交给损失函数（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。

---

## 数学符号说明 (Notation)

- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{2 \times 3}$；$\mathbf{W}_{i,:}$ 为第 $i$ 行（第 $i$ 个输出神经元的权重），$\mathbf{W}_{:,j}$ 为第 $j$ 列（第 $j$ 个输入连出的权重）
- **输入向量 (Input Vector)**: $\mathbf{x} \in \mathbb{R}^{3 \times 1}$
- **偏置向量 (Bias Vector)**: $\mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **预激活输出 (Pre-activation Output)**: $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **激活函数与激活值 (Activation Function & Activation)**: $f$，$\mathbf{a} = f(\mathbf{z})$ 逐元素作用；$\operatorname{ReLU}(z) = \max(0, z)$，$\sigma(z) = 1/(1 + e^{-z})$
- **全 1 向量 (All-Ones Vector)**: $\mathbf{1}$，$\mathbf{1}^T\mathbf{z}$ 是 $\mathbf{z}$ 各分量之和
- **雅可比矩阵 (Jacobian)**: $\partial\mathbf{z}/\partial\mathbf{x}$，第 $i$ 行第 $j$ 列为 $\partial z_i/\partial x_j$（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)）

---

## 实践练习 (Problem 47)

### 计算预激活输出 z = Wx + b (Compute Pre-activation Output z = Wx + b)

**难度等级**: Beginner (初学者)  
**核心概念**: 线性层的完整计算：矩阵乘法加偏置 (The Complete Linear Layer Computation: Matrix Multiplication plus Bias)

#### 问题描述 (Problem Statement)

已知

$$\mathbf{W} = \begin{bmatrix} 0.5 & -0.2 & 0.8 \\ 0.3 & 0.7 & -0.4 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 3 \\ -1 \\ 2 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 0.1 \\ -0.3 \end{bmatrix}$$

逐步计算 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。

#### 给定数值 (Given Values)

$$\mathbf{W}\ (2 \times 3) = \begin{bmatrix} 0.5 & -0.2 & 0.8 \\ 0.3 & 0.7 & -0.4 \end{bmatrix}, \qquad \mathbf{x} = [3, -1, 2]^T, \qquad \mathbf{b} = [0.1, -0.3]^T$$

#### 计算示意图 (Computation Diagram)

```text
                  x1 = 3     x2 = -1      x3 = 2       bias         z
              +-----------+-----------+-----------+-----------+-----------+
  row 1       |  0.5 * 3  | -0.2 * -1 |  0.8 * 2  |    0.1    |           |
              |    1.5    |    0.2    |    1.6    |    0.1    |    3.4    |
              +-----------+-----------+-----------+-----------+-----------+
  row 2       |  0.3 * 3  |  0.7 * -1 |  -0.4 * 2 |    -0.3   |           |
              |    0.9    |    -0.7   |    -0.8   |    -0.3   |    -0.9   |
              +-----------+-----------+-----------+-----------+-----------+
  col sum     |    2.4    |    -0.5   |    0.8    |    -0.2   |    2.5    |
              +-----------+-----------+-----------+-----------+-----------+
```

* `row 1`、`row 2` 两行是乘积表：每格为 $W_{ij}x_j$，按行求和再加偏置得到 $z_i$，这是行视角（Step 1–4）；
* 同一列的两格就是 $x_j\mathbf{W}_{:,j}$，各列相加是列视角（Step 6；两种视角见 [Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §1）；
* `col sum` 一行把每列加起来，用于校验和（Step 7）：$2.4 - 0.5 + 0.8 - 0.2 = 2.5 = 3.4 + (-0.9)$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出第一个输出 $z_1$**

$z_1$ 是 $\mathbf{W}$ 的第 $1$ 行与 $\mathbf{x}$ 的点积，再加 $b_1$：

$$z_1 = \mathbf{W}_{1,:}\cdot\mathbf{x} + b_1 = (0.5)(3) + (-0.2)(-1) + (0.8)(2) + 0.1$$

**Step 2: 计算 $z_1$**

$$z_1 = 1.5 + 0.2 + 1.6 + 0.1 = 3.4$$

注意 $(-0.2)(-1) = +0.2$：负权重遇到负输入，贡献为正。

**Step 3: 写出第二个输出 $z_2$**

$$z_2 = \mathbf{W}_{2,:}\cdot\mathbf{x} + b_2 = (0.3)(3) + (0.7)(-1) + (-0.4)(2) + (-0.3)$$

**Step 4: 计算 $z_2$**

$$z_2 = 0.9 - 0.7 - 0.8 - 0.3 = -0.9$$

**Step 5: 写出结果并检查形状**

$$\mathbf{z} = \begin{bmatrix} 3.4 \\ -0.9 \end{bmatrix}, \qquad (2 \times 3)(3 \times 1) + (2 \times 1) = (2 \times 1)$$

**Step 6（补充）: 用列视角验算**

做法同 [Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) Step 5：

$$\mathbf{z} = 3\begin{bmatrix} 0.5 \\ 0.3 \end{bmatrix} + (-1)\begin{bmatrix} -0.2 \\ 0.7 \end{bmatrix} + 2\begin{bmatrix} 0.8 \\ -0.4 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.3 \end{bmatrix} = \begin{bmatrix} 1.5 + 0.2 + 1.6 + 0.1 \\ 0.9 - 0.7 - 0.8 - 0.3 \end{bmatrix} = \begin{bmatrix} 3.4 \\ -0.9 \end{bmatrix} \;\checkmark$$

**Step 7（补充）: 用校验和验算**

做法同 [Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) Step 8 的列和校验，加上偏置之和：

$$\mathbf{1}^T\mathbf{z} = (\mathbf{1}^T\mathbf{W})\,\mathbf{x} + \mathbf{1}^T\mathbf{b}$$

* $\mathbf{W}$ 的列和：$\mathbf{1}^T\mathbf{W} = [0.5 + 0.3,\ -0.2 + 0.7,\ 0.8 - 0.4] = [0.8,\ 0.5,\ 0.4]$；
* 与 $\mathbf{x}$ 的点积：$0.8 \times 3 + 0.5 \times (-1) + 0.4 \times 2 = 2.4 - 0.5 + 0.8 = 2.7$；
* 偏置之和：$0.1 - 0.3 = -0.2$，合计 $2.7 - 0.2 = 2.5$；
* 直接相加：$z_1 + z_2 = 3.4 + (-0.9) = 2.5$ ✓。

若把 $(-0.2)(-1)$ 误算成 $-0.2$，$z_1$ 会变成 $3.0$，两者之和变成 $2.1 \ne 2.5$，校验和就能发现。

**Step 8（补充）: 接上激活函数**

线性层到 $\mathbf{z}$ 为止。若后面接 ReLU 或 Sigmoid：

$$\operatorname{ReLU}(\mathbf{z}) = \begin{bmatrix} \max(0, 3.4) \\ \max(0, -0.9) \end{bmatrix} = \begin{bmatrix} 3.4 \\ 0 \end{bmatrix}, \qquad \sigma(\mathbf{z}) = \begin{bmatrix} 1/(1 + e^{-3.4}) \\ 1/(1 + e^{0.9}) \end{bmatrix} \approx \begin{bmatrix} 0.9677 \\ 0.2891 \end{bmatrix}$$

$z_2 < 0$，经过 ReLU 后第二个输出为 $0$；AI 拓展 §1 说明这对反向传播意味着什么。（完整走完线性层接 Sigmoid 的信号流与反向缓存见 [Problem 52](./52-forward-pass-through-a-single-linear-layer.md)）

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 线性层的雅可比矩阵就是 W：输入的变化怎样传到输出

$\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 对 $\mathbf{x}$ 求偏导，$\partial z_i/\partial x_j = W_{ij}$，所以雅可比矩阵 $\partial\mathbf{z}/\partial\mathbf{x} = \mathbf{W}$。而且对任意大小的改变量 $\Delta\mathbf{x}$，都有

$$\mathbf{z}(\mathbf{x} + \Delta\mathbf{x}) = \mathbf{z}(\mathbf{x}) + \mathbf{W}\Delta\mathbf{x}$$

这是精确等式，不是近似：线性层没有曲率，一阶展开就是它本身。例如把 $x_2$ 从 $-1$ 改成 $0$（$\Delta\mathbf{x} = [0, 1, 0]^T$），$\mathbf{z}$ 恰好移动 $\mathbf{W}$ 的第 $2$ 列：

$$\mathbf{z}' = \begin{bmatrix} 3.4 \\ -0.9 \end{bmatrix} + \begin{bmatrix} -0.2 \\ 0.7 \end{bmatrix} = \begin{bmatrix} 3.2 \\ -0.2 \end{bmatrix}$$

直接重算 $z_1' = 1.5 + 0 + 1.6 + 0.1 = 3.2$、$z_2' = 0.9 + 0 - 0.8 - 0.3 = -0.2$，一致。

对参数，$\partial z_i/\partial W_{ij} = x_j$，所以本题第 $i$ 行权重的梯度与 $\mathbf{x} = [3, -1, 2]$ 成正比（权重梯度 $\boldsymbol{\delta}\mathbf{x}^T$ 见 [Problem 40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) 概念入门 §2）。

**接上 ReLU 之后就只是局部线性**。$\mathbf{a} = \operatorname{ReLU}(\mathbf{z})$ 的雅可比是 $\operatorname{diag}(\mathbf{1}[\mathbf{z} > 0])\,\mathbf{W}$：本题 $z_2 < 0$，第二行被清零，

$$\frac{\partial\mathbf{a}}{\partial\mathbf{x}} = \begin{bmatrix} 1 & 0 \\ 0 & 0 \end{bmatrix}\mathbf{W} = \begin{bmatrix} 0.5 & -0.2 & 0.8 \\ 0 & 0 & 0 \end{bmatrix}$$

这只在各 $z_i$ 不变号的区域内成立，ReLU 层是**分段线性 (Piecewise Linear)** 的：

* $x_2$ 改成 $0$ 时 $z_2' = -0.2$ 仍为负，$a_2$ 仍是 $0$，局部雅可比给出的预测正确；
* $x_2$ 改成 $1$ 时 $\mathbf{z} = [3.0, 0.5]^T$，$z_2$ 变号，$\mathbf{a} = [3.0, 0.5]^T$，而局部雅可比预测的 $a_2$ 仍是 $0$。

同样因为 $\operatorname{ReLU}'(z_2) = 0$，这个样本不会给 $\mathbf{W}$ 的第二行和 $b_2$ 带来任何梯度。这只是对这一个样本而言：只有当所有输入都让 $z_2 < 0$ 时，这个神经元才是“死亡 ReLU”（[Problem 37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) AI 拓展 §2）。

### 2. 框架里实际执行的计算

框架按行存放样本：PyTorch 的 `nn.Linear(3, 2)` 算 `X @ weight.T + bias`（`weight` 就是 $\mathbf{W}$），Keras 的 `Dense(2)` 算 `X @ kernel + bias`（`kernel` 是 $\mathbf{W}^T$），存储布局的对照见 [Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1。除布局外，还有两点容易忽略：

* **Keras 的 `Dense` 可以自带激活函数**：`activation` 参数不为空时，层的输出是激活值而不是 $\mathbf{z}$，如 `Dense(2, activation="relu")` 对本题输出 $[3.4, 0]$。PyTorch 的 `nn.Linear` 只输出 $\mathbf{z}$，激活函数是另一层。
* **偏置不是单独的一步**：二维输入时，PyTorch 调用 `addmm(bias, X, weight.T)`，在同一次 GEMM 中加上偏置，而不是先算完 `X @ weight.T` 再遍历一遍输出去加 $\mathbf{b}$。

### 3. 同一个前向，在 FP32 与 BF16 下的结果

数学上 $\mathbf{z} = [3.4, -0.9]^T$，但 $0.2$、$0.3$、$0.1$ 这些数在二进制中都无法精确表示，结果取决于数据类型：

| 数据类型 | 参数被存成 | $z_1$ | $z_2$ |
| --- | --- | --- | --- |
| FP64 | 与写出的数相差约 $10^{-17}$ | $3.4$ | $-0.9000000000000001$ |
| FP32 | 与写出的数相差约 $10^{-8}$ | $3.4000000953674316$ | $-0.8999999761581421$ |
| BF16 | $-0.2 \to -0.2001953125$，$0.8 \to 0.80078125$，$0.3 \to 0.30078125$，$0.7 \to 0.69921875$，$-0.4 \to -0.400390625$，$0.1 \to 0.10009765625$，$-0.3 \to -0.30078125$ | $3.40625$ | $-0.8984375$ |

BF16 只有 $8$ 位有效二进制位（约 $2$ 到 $3$ 位十进制有效数字），误差分两步产生：

1. **参数先被舍入**：用 BF16 的参数精确计算，$z_1 = 3.40185546875$，$z_2 = -0.8984375$；
2. **结果再被舍入**：$[2, 4)$ 区间内相邻 BF16 数相隔 $2^{-6} = 0.015625$，$3.40185546875$ 舍入到最近的 $3.40625$；$z_2$ 所在的 $[0.5, 1)$ 区间间隔为 $2^{-8} = 0.00390625$，$-0.8984375$ 恰好可表示。

最终相对误差约 $0.18\%$ 与 $0.17\%$。混合精度训练用 BF16 存权重和激活（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2），这种量级的误差在训练中通常可以接受；GEMM 内部一般用 FP32 累加，避免很长的求和把误差越积越大。此外，即使数据类型相同，不同库与批大小选用的求和顺序不同，结果也可能在最后几位不同（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。

### 4. 代码实现与数值细节

```python
import numpy as np

W = np.array([[0.5, -0.2, 0.8],
              [0.3, 0.7, -0.4]])
x = np.array([3.0, -1.0, 2.0])
b = np.array([0.1, -0.3])

# Step 1-5：乘积表按行求和，再加偏置
prod = W * x                                  # (2, 3) 乘积表：W_ij * x_j
print(prod)                                   # [[ 1.5  0.2  1.6] [ 0.9 -0.7 -0.8]]
z = prod.sum(axis=1) + b
print(z, np.allclose(z, W @ x + b))           # [ 3.4 -0.9] True

# Step 6：列视角
print(3 * W[:, 0] - 1 * W[:, 1] + 2 * W[:, 2] + b)   # [ 3.4 -0.9]

# Step 7：校验和
print(W.sum(axis=0), W.sum(axis=0) @ x + b.sum(), z.sum())   # [0.8 0.5 0.4] 2.5 2.5

# Step 8：激活函数
print(np.maximum(z, 0), (1 / (1 + np.exp(-z))).round(4))     # [3.4 0. ] [0.9677 0.2891]

# AI 拓展 §1：x2 从 -1 改成 0，z 恰好移动 W 的第 2 列
dx = np.array([0.0, 1.0, 0.0])
print(W @ (x + dx) + b, z + W @ dx)           # [ 3.2 -0.2] [ 3.2 -0.2]

# AI 拓展 §3：FP32 的结果
z32 = W.astype(np.float32) @ x.astype(np.float32) + b.astype(np.float32)
print(z32, float(z32[0]))                     # [ 3.4 -0.9] 3.4000000953674316（数组按 FP32 的最短表示打印）
print(z32[0] == np.float32(3.4), float(z32[0]) == 3.4)   # True False
```

在 PyTorch 中把同一组参数装进 `nn.Linear`，输入按行存放：

```python
import torch
import torch.nn as nn

layer = nn.Linear(3, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0.5, -0.2, 0.8], [0.3, 0.7, -0.4]]))   # (out, in) = W
    layer.bias.copy_(torch.tensor([0.1, -0.3]))
x_row = torch.tensor([[3.0, -1.0, 2.0]])      # 一个样本，形状 (1, 3)
print(layer(x_row))                           # tensor([[ 3.4000, -0.9000]], grad_fn=<AddmmBackward0>)
print(torch.relu(layer(x_row)))               # tensor([[3.4000, 0.0000]], grad_fn=<ReluBackward0>)
```

### 5. 常见误区 (Common Pitfalls)

* **把偏置加到每一项上**：写成 $(0.5 \times 3 + 0.1) + (0.2 + 0.1) + (1.6 + 0.1)$ 会得到 $3.6$。每个输出神经元只有一个偏置，只加一次；在连线图中，它是偏置节点连向 $z_i$ 的唯一一条边（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §3）。
* **用 `==` 比较浮点结果与手算值**：FP64 下 `z[1] == -0.9` 为 `False`（AI 拓展 §3 的表），应写 `np.isclose(z, [3.4, -0.9])`，容差与数据类型相称。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{W} = \begin{bmatrix} 0.5 & -0.2 & 0.8 \\ 0.3 & 0.7 & -0.4 \end{bmatrix}$、$\mathbf{x} = [3, -1, 2]^T$、$\mathbf{b} = [0.1, -0.3]^T$ 时，$z_1 = 1.5 + 0.2 + 1.6 + 0.1 = 3.4$，$z_2 = 0.9 - 0.7 - 0.8 - 0.3 = -0.9$，即 $\mathbf{z} = [3.4, -0.9]^T$；列视角与校验和 $2.5$ 都可以验算。**
>
> 这就是线性层前向的全部数学：每个输出是 $\mathbf{W}$ 的一行与 $\mathbf{x}$ 的点积再加自己的偏置。框架按行样本计算 `X @ weight.T + bias`，Keras 的 `Dense` 还可能已经接上激活函数，低精度下结果只在末几位上不同。$\mathbf{z}$ 对 $\mathbf{x}$ 的变化精确线性、雅可比就是 $\mathbf{W}$；接上 ReLU 后只在 $z_i$ 不变号的区域内线性，本题 $z_2 < 0$ 使这个样本不给第二行权重带来梯度。
