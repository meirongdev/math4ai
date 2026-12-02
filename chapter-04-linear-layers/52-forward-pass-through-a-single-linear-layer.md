# 追踪单层的完整前向传播：线性变换到激活输出 (Forward Pass Through a Single Linear Layer with Activation)

[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) 算完线性层的预激活输出 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 就停了下来，只在末尾附带演示了激活值；[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) 走完了单个神经元的 Sigmoid 前向，但输出只有一个标量。本题把两头接成一条完整的 $2$ 输入、$2$ 输出信号流：从输入 $\mathbf{x}$ 出发，先算线性变换 $\mathbf{u} = \mathbf{W}\mathbf{x}$，再加偏置得到 $\mathbf{z}$，最后施加 Sigmoid 得到激活输出 $\mathbf{a} = \sigma(\mathbf{z})$，写出每一个中间值。

严格来说，线性层到 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$ 为止，激活函数 $\sigma$ 属于紧随其后的非线性层（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §2；在 Keras 中 `Dense(2, activation="sigmoid")` 把两步写进同一个层调用，而在 PyTorch 中 `nn.Linear` 与 `torch.sigmoid` 分开）。之所以把每一步的中间向量 $\mathbf{u}$、$\mathbf{z}$、$\mathbf{a}$ 都显式标出，是因为反向传播时梯度会沿着这同一张计算图逆序退回——但前向算出的中间量并非都要留到反向，看清每一步的依赖关系，才能分清训练时究竟在缓存什么。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 计算图视角：四步信号流

把这一层拆成**计算图 (Computational Graph)** 上的四个节点（[Problem 40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) 概念入门 §1）：

$$\mathbf{x} \;\xrightarrow{\mathbf{W}\cdot}\; \mathbf{u} = \mathbf{W}\mathbf{x} \;\xrightarrow{+\,\mathbf{b}}\; \mathbf{z} = \mathbf{u} + \mathbf{b} \;\xrightarrow{\sigma}\; \mathbf{a} = \sigma(\mathbf{z})$$

1. **线性映射 $\mathbf{u} = \mathbf{W}\mathbf{x}$**：$\mathbf{W}$ 的第 $i$ 行与 $\mathbf{x}$ 做点积，算出第 $i$ 个神经元未加门槛的响应 $u_i$。
2. **加偏置 $\mathbf{z} = \mathbf{u} + \mathbf{b}$**：把每个神经元的响应平移 $b_i$，得到**预激活值 (Pre-activation)** $\mathbf{z}$（[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) 概念入门 §1）。
3. **逐元素激活 $\mathbf{a} = \sigma(\mathbf{z})$**：对每个 $z_i$ 独立施加 Sigmoid 函数 $\sigma(z) = \dfrac{1}{1 + e^{-z}}$，把实数映射到 $(0, 1)$，得到**激活值 (Activation)** $\mathbf{a}$（Sigmoid 的单调性、对称性与饱和区见 [Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) 概念入门 §2）。

Sigmoid 有一条在反向传播时很好用的导数恒等式：

$$\sigma'(z) = \sigma(z)\bigl(1 - \sigma(z)\bigr) = a(1 - a)$$

只要在前向保留了激活输出 $a_i$，反向时就能直接用 $a_i(1 - a_i)$ 算出这一步的局部斜率，不必重新算一遍 $e^{-z_i}$。

### 2. 前向缓存决定反向传播怎样倒推

训练时，前向从输入流向输出，反向传播则从损失 $L$ 出发沿同一条路径倒推（[反向传播入门](../ai-primers/backpropagation.md) §1–§3）。把四步信号流拆开后，每一节点在反向时的职责一目了然：

* **穿过 $\sigma$**：给定下游传回给 $\mathbf{a}$ 的梯度 $\boldsymbol{\delta}_{\mathbf{a}} = \partial L/\partial\mathbf{a}$，由链式法则逐元素乘上局部斜率，得到预激活层的误差信号 $\boldsymbol{\delta}_{\mathbf{z}} = \boldsymbol{\delta}_{\mathbf{a}} \odot \bigl(\mathbf{a} \odot (\mathbf{1} - \mathbf{a})\bigr)$。这步需要前向保存的 $\mathbf{a}$（或 $\mathbf{z}$）。
* **穿过 $+\,\mathbf{b}$**：$\mathbf{z} = \mathbf{u} + \mathbf{b}$ 对 $\mathbf{u}$ 和 $\mathbf{b}$ 的偏导都是 $1$，因此直接得 $\partial L/\partial\mathbf{b} = \boldsymbol{\delta}_{\mathbf{z}}$ 且 $\partial L/\partial\mathbf{u} = \boldsymbol{\delta}_{\mathbf{z}}$。这一步不依赖 $\mathbf{u}$ 或 $\mathbf{b}$ 的具体数值，所以 $\mathbf{u} = \mathbf{W}\mathbf{x}$ 在加完偏置后就可以丢掉。
* **穿过 $\mathbf{W}\mathbf{x}$**：权重的梯度是外积 $\partial L/\partial\mathbf{W} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$，传给上一层的输入梯度是 $\partial L/\partial\mathbf{x} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$（[Problem 40](../chapter-03-matrix-multiplication/40-trace-single-output-neuron-back-to-inputs.md) 概念入门 §2）。这一步必须用到前向保存的输入 $\mathbf{x}$。

---

## 数学符号说明 (Notation)

- **输入向量 (Input Vector)**: $\mathbf{x} \in \mathbb{R}^{2 \times 1}$
- **权重矩阵与偏置向量 (Weight Matrix & Bias Vector)**: $\mathbf{W} \in \mathbb{R}^{2 \times 2}$，$\mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **线性乘法中间量 (Weighted Sum)**: $\mathbf{u} = \mathbf{W}\mathbf{x} \in \mathbb{R}^{2 \times 1}$
- **预激活输出 (Pre-activation Output)**: $\mathbf{z} = \mathbf{u} + \mathbf{b} \in \mathbb{R}^{2 \times 1}$（[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md)）
- **Sigmoid 激活与输出 (Sigmoid Activation & Output)**: $\sigma(z) = \dfrac{1}{1 + e^{-z}}$，$\mathbf{a} = \sigma(\mathbf{z}) \in (0, 1)^2$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md)）
- **逐元素乘法 (Hadamard Product)**: $\odot$，两个同形向量对应位置相乘（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）
- **误差信号 (Error Signal)**: $\boldsymbol{\delta}_{\mathbf{a}} = \partial L/\partial\mathbf{a}$，$\boldsymbol{\delta}_{\mathbf{z}} = \partial L/\partial\mathbf{z}$（Step 6；[反向传播入门](../ai-primers/backpropagation.md)）

---

## 实践练习 (Problem 52)

### 追踪单层的完整前向传播 (Forward Pass Through a Single Linear Layer)

**难度等级**: Intermediate (中等)  
**核心概念**: 追踪从输入到激活输出的完整信号流 (Tracing the Complete Signal Flow from Input to Activated Output)

#### 问题描述 (Problem Statement)

给定输入 $\mathbf{x} = [2, -1]^T$、权重矩阵 $\mathbf{W} = \begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix}$、偏置向量 $\mathbf{b} = [0.1, -0.2]^T$，以及 Sigmoid 激活函数 $\sigma(z) = 1/(1 + e^{-z})$。追踪完整的前向传播过程，写出每一步的中间值。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} 2 \\ -1 \end{bmatrix}, \qquad \mathbf{W} = \begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 0.1 \\ -0.2 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的步骤 | 数学操作 | 产出向量与对应步骤 |
| --- | --- | --- |
| “乘以权重矩阵 $\mathbf{W}$” | 两行分别与 $\mathbf{x}$ 做点积 | $\mathbf{u} = \mathbf{W}\mathbf{x}$（Step 1） |
| “加上偏置 $\mathbf{b}$” | $\mathbf{u}$ 逐分量加 $\mathbf{b}$ | $\mathbf{z} = \mathbf{u} + \mathbf{b}$（Step 2） |
| “施加 Sigmoid 激活” | 逐分量套用 $1/(1 + e^{-z_i})$ | $\mathbf{a} = \sigma(\mathbf{z})$（Step 3–5） |

#### 信号流示意图 (Signal Flow Diagram)

```text
   Input            Multiply W x                 Add bias b              Sigmoid
+---------+       +-----------------------+     +---------------+     +----------------------+
| x1 =  2 |------>| (0.5)(2) + (0.3)(-1)  |---->| 0.7 + 0.1     |---->| 1 / (1 + e^-0.8)     |
+---------+  \ /  | u1 = 0.7              |     | z1 = 0.8      |     | a1 ~= 0.6900 (0.69)  |
              X   +-----------------------+     +---------------+     +----------------------+
+---------+  / \  +-----------------------+     +---------------+     +----------------------+
| x2 = -1 |------>| (0.2)(2) + (-0.5)(-1) |---->| 0.9 + (-0.2)  |---->| 1 / (1 + e^-0.7)     |
+---------+       | u2 = 0.9              |     | z2 = 0.7      |     | a2 ~= 0.6682 (0.67)  |
                  +-----------------------+     +---------------+     +----------------------+
```

* 两路输入交叉连入两个神经元后，每个神经元内部的信号沿水平方向依次经过乘法、加偏置与 Sigmoid；
* 括号中的 $0.69$ 与 $0.67$ 是保留两位小数的结果，后文反向传播计算保留四位小数（$0.6900$、$0.6682$）以减少截断误差。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算矩阵乘向量 $\mathbf{u} = \mathbf{W}\mathbf{x}$**

用 $\mathbf{W}$ 的每一行与输入 $\mathbf{x} = [2, -1]^T$ 做点积：

$$\begin{aligned}
u_1 &= (0.5)(2) + (0.3)(-1) = 1.0 - 0.3 = 0.7 \\
u_2 &= (0.2)(2) + (-0.5)(-1) = 0.4 + 0.5 = 0.9
\end{aligned}$$

所以 $\mathbf{u} = \begin{bmatrix} 0.7 \\ 0.9 \end{bmatrix}$。注意第二项 $(-0.5)(-1) = +0.5$，负权重遇到负输入对 $u_2$ 产生正贡献。

**Step 2: 加上偏置得到预激活向量 $\mathbf{z} = \mathbf{u} + \mathbf{b}$**

把偏置逐分量加到 $\mathbf{u}$ 上：

$$\mathbf{z} = \begin{bmatrix} 0.7 \\ 0.9 \end{bmatrix} + \begin{bmatrix} 0.1 \\ -0.2 \end{bmatrix} = \begin{bmatrix} 0.7 + 0.1 \\ 0.9 - 0.2 \end{bmatrix} = \begin{bmatrix} 0.8 \\ 0.7 \end{bmatrix}$$

用 [Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 7 的校验和快速验算：$\mathbf{W}$ 的列和为 $[0.7, -0.2]$，与 $\mathbf{x}$ 点积得 $1.4 + 0.2 = 1.6$，加上 $\mathbf{1}^T\mathbf{b} = 0.1 - 0.2 = -0.1$ 得 $1.5$，恰好等于 $z_1 + z_2 = 0.8 + 0.7 = 1.5$。

**Step 3: 对第一个神经元施加 Sigmoid 激活**

把 $z_1 = 0.8$ 代入 $\sigma(z) = 1/(1 + e^{-z})$：

$$e^{-0.8} \approx 0.4493, \qquad a_1 = \sigma(0.8) = \frac{1}{1 + e^{-0.8}} \approx \frac{1}{1.4493} \approx 0.6900$$

保留两位小数为 $a_1 \approx 0.69$。

**Step 4: 对第二个神经元施加 Sigmoid 激活**

把 $z_2 = 0.7$ 代入 $\sigma(z) = 1/(1 + e^{-z})$：

$$e^{-0.7} \approx 0.4966, \qquad a_2 = \sigma(0.7) = \frac{1}{1 + e^{-0.7}} \approx \frac{1}{1.4966} \approx 0.6682$$

保留两位小数为 $a_2 \approx 0.67$。

**Step 5: 汇总激活输出**

$$\mathbf{a} = \begin{bmatrix} \sigma(0.8) \\ \sigma(0.7) \end{bmatrix} \approx \begin{bmatrix} 0.6900 \\ 0.6682 \end{bmatrix} \approx \begin{bmatrix} 0.69 \\ 0.67 \end{bmatrix}$$

因为 $z_1 = 0.8 > 0$ 且 $z_2 = 0.7 > 0$，两个输出都落在 Sigmoid 的中点 $0.5$ 上方，又远没有接近 $1$ 的饱和区，所以两个神经元都处于中等激活状态（条件见 AI 拓展 §2）。

**Step 6（补充）: 沿同一张计算图逆向走一遍反向传播**

为了看到前向中间值在训练中如何被使用，设目标为 $\mathbf{y} = [1, 0]^T$，均方误差损失为 $L = \frac{1}{2}\lVert\mathbf{a} - \mathbf{y}\rVert^2 \approx \frac{1}{2}\bigl((-0.3100)^2 + 0.6682^2\bigr) \approx 0.2713$：

1. **损失对 $\mathbf{a}$ 的梯度**：
   $$\boldsymbol{\delta}_{\mathbf{a}} = \mathbf{a} - \mathbf{y} \approx \begin{bmatrix} 0.6900 - 1 \\ 0.6682 - 0 \end{bmatrix} = \begin{bmatrix} -0.3100 \\ 0.6682 \end{bmatrix}$$
2. **逆穿 Sigmoid（用到前向缓存的 $\mathbf{a}$）**：
   $$\sigma'(\mathbf{z}) = \mathbf{a} \odot (\mathbf{1} - \mathbf{a}) \approx \begin{bmatrix} 0.6900 \times 0.3100 \\ 0.6682 \times 0.3318 \end{bmatrix} \approx \begin{bmatrix} 0.2139 \\ 0.2217 \end{bmatrix}$$
   $$\boldsymbol{\delta}_{\mathbf{z}} = \boldsymbol{\delta}_{\mathbf{a}} \odot \sigma'(\mathbf{z}) \approx \begin{bmatrix} -0.3100 \times 0.2139 \\ 0.6682 \times 0.2217 \end{bmatrix} \approx \begin{bmatrix} -0.0663 \\ 0.1481 \end{bmatrix}$$
3. **逆穿加偏置与线性乘法（用到前向缓存的 $\mathbf{x}$）**：
   $$\frac{\partial L}{\partial\mathbf{b}} = \boldsymbol{\delta}_{\mathbf{z}} \approx \begin{bmatrix} -0.0663 \\ 0.1481 \end{bmatrix}, \qquad \frac{\partial L}{\partial\mathbf{W}} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T \approx \begin{bmatrix} -0.0663 \\ 0.1481 \end{bmatrix}\begin{bmatrix} 2 & -1 \end{bmatrix} \approx \begin{bmatrix} -0.1326 & 0.0663 \\ 0.2963 & -0.1481 \end{bmatrix}$$
   $$\boldsymbol{\delta}_{\mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} \approx \begin{bmatrix} 0.5 & 0.2 \\ 0.3 & -0.5 \end{bmatrix}\begin{bmatrix} -0.0663 \\ 0.1481 \end{bmatrix} \approx \begin{bmatrix} -0.0035 \\ -0.0940 \end{bmatrix}$$

核对方向：神经元 $1$ 输出偏低（$0.6900 < 1$），$\delta_{z_1} < 0$，梯度下降（减去 $\eta\,\nabla_{\mathbf{W}}L$）会增大 $b_1$、增大 $W_{11}$（因为 $x_1 = 2 > 0$）、减小 $W_{12}$（因为 $x_2 = -1 < 0$），每条改变都会推高 $z_1$ 和 $a_1$；神经元 $2$ 输出偏高（$0.6682 > 0$），调整方向正好相反。整个反向过程中没有一处用到 Step 1 的 $\mathbf{u} = [0.7, 0.9]^T$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 前向缓存与算子融合：推理与训练的显存账单不同

在推理模式（`torch.no_grad()`）下，算完 $\mathbf{z} = \mathbf{u} + \mathbf{b}$ 就可以释放 $\mathbf{u}$ 和 $\mathbf{x}$，算完 $\mathbf{a} = \sigma(\mathbf{z})$ 就可以释放 $\mathbf{z}$，峰值只需容纳相邻两步的张量。训练时则必须把反向所需的张量留在显存里，直到梯度退回本层（[反向传播入门](../ai-primers/backpropagation.md) §4.2）：

| 本层的步骤 | 反向时需要的张量 | 前向缓存策略 |
| --- | --- | --- |
| $\mathbf{u} = \mathbf{W}\mathbf{x}$ | $\mathbf{x}$（算 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$）与 $\mathbf{W}$（算 $\mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$） | $\mathbf{W}$ 是常驻参数；**必须保存 $\mathbf{x}$** |
| $\mathbf{z} = \mathbf{u} + \mathbf{b}$ | 无（加法偏导为 $1$） | **$\mathbf{u}$ 用完立即释放** |
| $\mathbf{a} = \sigma(\mathbf{z})$ | $\mathbf{a}$（算 $\mathbf{a} \odot (\mathbf{1}-\mathbf{a})$） | **保存 $\mathbf{a}$**（或保存 $\mathbf{z}$）；下游层还需它作输入 |

不同的激活函数会改变需要缓存的字节数：Sigmoid 和 tanh 既可以靠保存输出 $\mathbf{a}$ 算出导数，但若把激活换成 ReLU，导数只取决于 $\mathbf{1}[\mathbf{z} > 0]$，保存一个 $1$ 比特/元素的布尔掩码就够了，不必在显存里同时留下一份浮点 $\mathbf{z}$。

在 GPU 上把“矩阵乘 $\to$ 加偏置 $\to$ 激活”写成一个**融合算子 (Fused Kernel)**，可以把 $\mathbf{u}$ 和 $\mathbf{z}$ 留在片上 SRAM 里算完再把最终的 $\mathbf{a}$ 写回 HBM，省去把 $\mathbf{u}$、$\mathbf{z}$ 反复读写 HBM 的显存带宽开销（片上缓存与 HBM 带宽见 [Problem 43](../chapter-03-matrix-multiplication/43-block-matrix-multiplication.md) AI 拓展 §1）。注意算子融合节省的是运行时的显存带宽和中间缓冲区，如果这一步处于训练图上，反向所需的 $\mathbf{x}$ 与 $\mathbf{a}$ 仍须保留（除非启用激活检查点）。

### 2. “中等激活”的前提：有界输出与多标签 vs. 互斥多分类

Step 5 说 $[0.69, 0.67]$ 属于“中等激活”，这只在输出有固定范围时才有明确尺度：

* **换用无界激活就没有固定“中等”刻度**：同一组输入和参数下，预激活仍是 $\mathbf{z} = [0.8, 0.7]^T$，若换成 ReLU，输出就是 $[0.8, 0.7]^T$。因为 ReLU 在正半轴没有上界，$0.8$ 算强还是弱，只能放到下一层权重和特征的尺度里看。
* **隐藏层的 Sigmoid 输出不是概率**：如果本层后面还有线性层，那么 $[0.6900, 0.6682]^T$ 只是传给下一层的两个特征激活值，不能解释成概率。
* **输出层用两个独立 Sigmoid vs. 用 Softmax**：即便作为输出层，两个独立的 Sigmoid 输出之和是 $0.6900 + 0.6682 = 1.3582 \ne 1$。它对应的是**多标签分类 (Multi-label Classification)**——两个判断互不排斥，例如同一张图同时包含“室外”和“白天”。如果两个类别**互斥**（必须二选一），则应把预激活 $\mathbf{z} = [0.8, 0.7]^T$ 直接交给 Softmax（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §2）：

$$\operatorname{Softmax}\!\left(\begin{bmatrix} 0.8 \\ 0.7 \end{bmatrix}\right) = \frac{1}{e^{0.8} + e^{0.7}}\begin{bmatrix} e^{0.8} \\ e^{0.7} \end{bmatrix} \approx \begin{bmatrix} 0.5250 \\ 0.4750 \end{bmatrix}$$

Softmax 的两项之和恒为 $1$，并且只取决于 $z_1 - z_2 = 0.1$，所以两个很接近的 logit 会得到接近 $0.5$ 的概率分布，而不是两个都接近 $0.68$。

### 3. 批量前向与非线性层对输入的局部雅可比

**批量写法**：当有 $N$ 个输入样本按行堆叠成 $\mathbf{X} \in \mathbb{R}^{N \times 2}$ 时，前向传播写成矩阵形式：

$$\mathbf{A} = \sigma(\mathbf{X}\mathbf{W}^T + \mathbf{1}_N\mathbf{b}^T)$$

例如把本题样本和全零输入组成两行 $\mathbf{X} = \begin{bmatrix} 2 & -1 \\ 0 & 0 \end{bmatrix}$，第二行在零输入处得到 $\sigma(\mathbf{b}) \approx [0.5250, 0.4502]$（仅由偏置决定，[Problem 37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) 概念入门 §2）。

**整层的局部雅可比**：纯线性层对输入的雅可比是常数 $\mathbf{W}$，对任意大小的输入改动 $\Delta\mathbf{x}$ 都有 $\mathbf{z}(\mathbf{x} + \Delta\mathbf{x}) = \mathbf{z}(\mathbf{x}) + \mathbf{W}\Delta\mathbf{x}$（[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) AI 拓展 §1）。接上 Sigmoid 之后，在 $\mathbf{x} = [2, -1]^T$ 处的复合雅可比由链式法则给出：

$$\mathbf{J} = \frac{\partial\mathbf{a}}{\partial\mathbf{x}} = \operatorname{diag}\bigl(\sigma'(\mathbf{z})\bigr)\,\mathbf{W} \approx \begin{bmatrix} 0.2139 & 0 \\ 0 & 0.2217 \end{bmatrix}\begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix} \approx \begin{bmatrix} 0.1070 & 0.0642 \\ 0.0443 & -0.1109 \end{bmatrix}$$

因为多了一道弯曲的 Sigmoid，这个雅可比**只在 $\mathbf{x}$ 附近小范围内近似成立**：

* **小扰动 $\Delta\mathbf{x} = [0.1, 0]^T$**：一阶近似 $\mathbf{a} + \mathbf{J}\Delta\mathbf{x} \approx [0.7007, 0.6726]^T$，精确前向结果 $\sigma(\mathbf{W}(\mathbf{x} + \Delta\mathbf{x}) + \mathbf{b}) \approx [0.7006, 0.6726]^T$，误差在万分之一量级；
* **大扰动 $\Delta\mathbf{x} = [5, 0]^T$**：一阶近似预测 $\mathbf{a} + \mathbf{J}\Delta\mathbf{x} \approx [1.2247, 0.8899]^T$，第一个分量甚至冲出了 Sigmoid 的值域 $(0, 1)$；而精确前向因为进入饱和区而停在 $[0.9644, 0.8455]^T$。

所以加了非线性激活之后，没有一张固定的“敏感度表”对所有输入都适用：每个样本的雅可比都随着 $\mathbf{z}$ 改变，这也是线性层的输入越推入 Sigmoid 饱和区、局部导数越小的原因。

### 4. 代码实现与数值细节

```python
import numpy as np

x = np.array([2.0, -1.0])
W = np.array([[0.5, 0.3],
              [0.2, -0.5]])
b = np.array([0.1, -0.2])

# Step 1-5：分步追踪前向传播
u = W @ x                                     # [0.7, 0.9]
z = u + b                                     # [0.8, 0.7]
a = 1.0 / (1.0 + np.exp(-z))
print(u, z, np.round(a, 4))                   # [0.7 0.9] [0.8 0.7] [0.69   0.6682]

# Step 6：均方误差下的反向传播
y = np.array([1.0, 0.0])
delta_a = a - y
delta_z = delta_a * (a * (1.0 - a))
grad_W = np.outer(delta_z, x)
delta_x = W.T @ delta_z
print(np.round(delta_z, 4), np.round(delta_x, 4))          # [-0.0663  0.1481] [-0.0035 -0.094 ]
print(np.round(grad_W, 4).tolist())                        # [[-0.1326, 0.0663], [0.2963, -0.1481]]

# AI 拓展 §2：对比独立 Sigmoid 之和与 Softmax
e_z = np.exp(z - z.max())
sm = e_z / e_z.sum()
print(round(float(a.sum()), 4), np.round(sm, 4))           # 1.3582 [0.525 0.475]

# AI 拓展 §3：局部雅可比 J 与大小扰动对比
J = np.diag(a * (1.0 - a)) @ W
for dx_0 in (0.1, 5.0):
    dx = np.array([dx_0, 0.0])
    a_exact = 1.0 / (1.0 + np.exp(-(W @ (x + dx) + b)))
    a_lin = a + J @ dx
    print(dx_0, np.round(a_exact, 4), np.round(a_lin, 4))  # 0.1 [0.7006 0.6726] [0.7007 0.6726]
                                                           # 5.0 [0.9644 0.8455] [1.2247 0.8899]
```

在 PyTorch 中把线性层和 Sigmoid 分两步写，并用 `autograd` 核对 Step 6 的梯度：

```python
import torch
import torch.nn as nn

layer = nn.Linear(2, 2)
with torch.no_grad():
    layer.weight.copy_(torch.tensor([[0.5, 0.3], [0.2, -0.5]]))
    layer.bias.copy_(torch.tensor([0.1, -0.2]))

x_t = torch.tensor([[2.0, -1.0]], requires_grad=True)   # 形状 (1, 2)
z_t = layer(x_t)                                        # 仅算到预激活 z = [0.8, 0.7]
a_t = torch.sigmoid(z_t)                                # 激活输出 [0.6900, 0.6682]
loss = 0.5 * ((a_t - torch.tensor([[1.0, 0.0]])) ** 2).sum()
loss.backward()
print(layer.weight.grad, layer.bias.grad, x_t.grad)
```

实际工程中若 $\mathbf{a}$ 后接交叉熵损失，不要先算 `torch.sigmoid(z)` 再算对数损失，而是把 $\mathbf{z}$ 直接交给 `BCEWithLogitsLoss`（或 `CrossEntropyLoss`）以保持数值稳定（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §6）。

### 5. 常见误区 (Common Pitfalls)

* **以为 `nn.Linear` 已经包含激活函数**：在 PyTorch 中，`layer(x)` 只输出预激活 $\mathbf{z} = [0.8, 0.7]^T$，不包含 $\sigma$；漏写激活函数并直接叠下一层线性层，会导致两层坍塌成一层仿射变换（[Problem 49](./49-stack-two-linear-layers.md)）。
* **指望两个 Sigmoid 输出加起来等于 $1$**：逐元素 Sigmoid 的每个分量互相独立，总和在 $(0, 2)$ 之间（本题 $0.6900 + 0.6682 = 1.3582$）；要求输出和为 $1$ 的互斥多分类，必须用 Softmax 作用于 $\mathbf{z}$。
* **以为训练时必须保存手算的每一步中间值**：前向手算时常写出 $\mathbf{u} = \mathbf{W}\mathbf{x} = [0.7, 0.9]^T$，但反向穿 $+\,\mathbf{b}$ 时偏导恒为 $1$，$\mathbf{u}$ 并不参与梯度计算；训练真正需要缓存的是线性层输入 $\mathbf{x}$ 与激活处用于求局部斜率的 $\mathbf{a}$（或 $\mathbf{z}$）。

---

> **核心要点 (Key Takeaway)**:  
> **对 $\mathbf{x} = [2, -1]^T$、$\mathbf{W} = \begin{bmatrix} 0.5 & 0.3 \\ 0.2 & -0.5 \end{bmatrix}$、$\mathbf{b} = [0.1, -0.2]^T$，前向信号依次经过 $\mathbf{u} = \mathbf{W}\mathbf{x} = [0.7, 0.9]^T$、预激活 $\mathbf{z} = \mathbf{u} + \mathbf{b} = [0.8, 0.7]^T$ 与逐元素 Sigmoid，得到激活输出 $\mathbf{a} \approx [0.6900, 0.6682]^T$（两位小数为 $[0.69, 0.67]^T$）。**
>
> 严格划分职责，线性层只算到 $\mathbf{z}$，激活函数单独在后；前向把输入沿计算图逐节点送往输出，反向传播则沿同一张图逆序流回梯度——但前向中并非所有中间结果都需留存，只需缓存输入 $\mathbf{x}$ 与激活输出 $\mathbf{a}$（或 $\mathbf{z}$），加偏置前的 $\mathbf{u} = \mathbf{W}\mathbf{x}$ 用完即可丢弃。Sigmoid 输出互不归一、只在局部满足一阶雅可比近似，不能当作互斥分类概率或全局线性响应。
