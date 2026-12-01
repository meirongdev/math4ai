# 从单个输出神经元回溯输入：行切分与反向传播归因 (Trace a Single Output Neuron Back to Inputs: Row Slicing and Backprop Credit Assignment)

[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 用矩阵 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$ 把三维输入变换成二维输出，[Problem 39](./39-linear-layer-as-a-matrix-equation.md) 把全连接层的连线图完整写成了 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。本篇把镜头推近到**单个输出神经元 $z_1$**：沿计算图从 $z_1$ 往回追溯到输入 $\mathbf{x} = [x_1, x_2, x_3]^T$，分清哪些权重决定了 $z_1$，哪些对 $z_1$ 毫无影响。

这种“从输出往回找依赖路径”的练习，是理解**反向传播 (Backpropagation)** 如何把梯度归因到每个权重的起点：权重梯度是外积 $\boldsymbol{\delta}\mathbf{x}^T$，输入梯度是 $\mathbf{W}^T\boldsymbol{\delta}$（概念入门 §2）；层后接 Softmax/归一化或换成卷积层时，这种独立性会被打破（概念入门 §3）。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 计算图回溯：一个输出看一行，一个输入看一列

在 $\mathbf{z} = \mathbf{W}\mathbf{x}$（$\mathbf{W} \in \mathbb{R}^{m \times n}$、$\mathbf{x} \in \mathbb{R}^{n \times 1}$）中，可以从三个局部视角读同一张权重表（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1，[Problem 39](./39-linear-layer-as-a-matrix-equation.md) 概念入门 §1）：

| 追踪对象 | 在 $\mathbf{W}$ 中看哪里 | 计算图连接关系 | 依赖与影响结论 |
| --- | --- | --- | --- |
| **单个输出 $z_i$**（往回看） | 第 $i$ **行** $\mathbf{W}_{i,:}$ | $z_i = \sum_{j=1}^n W_{ij} x_j$ | $z_i$ 看见**全部输入**，但只用自己这一行的权重 |
| **单个输入 $x_j$**（往前看） | 第 $j$ **列** $\mathbf{W}_{:,j}$ | $x_j$ 通过 $W_{1j}, \ldots, W_{mj}$ 分流 | $x_j$ 同时影响**全部输出**（一对多扇出） |
| **单个权重 $W_{ij}$** | 第 $i$ 行第 $j$ 列的交叉点 | 唯一连接边 $x_j \to z_i$ | 只参与 $z_i$ 的计算，不进任何其他预激活 $z_{k \ne i}$ |

把第三行用偏导数写出来：第 $1$ 行权重对 $z_1$ 的灵敏度等于对应输入分量，第 $2$ 行权重不在 $z_1$ 的表达式里：

$$\frac{\partial z_1}{\partial W_{1j}} = x_j, \qquad \frac{\partial z_1}{\partial W_{2j}} = 0 \quad (j = 1, 2, 3)$$

### 2. 从前向回溯到反向传播的“责任分配”

设上游损失函数为 $L = L(z_1, z_2)$，各输出神经元的误差信号（上游梯度）为 $\delta_i = \frac{\partial L}{\partial z_i}$（[反向传播入门](../ai-primers/backpropagation.md)）。由上面的连接关系，链式法则给出两条不同的回传规则：

1. **权重梯度（精准归因，外积 $\boldsymbol{\delta}\mathbf{x}^T$）**：$W_{ij}$ 只通向 $z_i$，链式法则求和里只剩一条路径：
   $$\frac{\partial L}{\partial W_{ij}} = \frac{\partial L}{\partial z_i}\cdot\frac{\partial z_i}{\partial W_{ij}} = \delta_i \, x_j \quad\Longleftrightarrow\quad \nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$$
   每个权重的梯度只由**它指向的输出误差 $\delta_i$** 与**它读取的输入值 $x_j$** 决定，这就是“把输出回溯到输入”对应的权重归因（信用分配，Credit Assignment）。
2. **输入梯度（沿列汇总，转置 $\mathbf{W}^T\boldsymbol{\delta}$）**：$x_j$ 同时通向 $z_1$ 和 $z_2$，必须把两条路的贡献加起来：
   $$\frac{\partial L}{\partial x_j} = \sum_{i=1}^{2} \frac{\partial L}{\partial z_i}\cdot\frac{\partial z_i}{\partial x_j} = \delta_1 W_{1j} + \delta_2 W_{2j} \quad\Longleftrightarrow\quad \nabla_{\mathbf{x}}L = \mathbf{W}^T\boldsymbol{\delta}$$
   这与 [Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1 的结论一致。

### 3. 什么时候第 $2$ 行也会影响“第 $1$ 个输出”？三条边界

“第 $2$ 行权重完全不影响第 $1$ 个输出”只在**单层纯线性（或逐元素激活）的预激活 $z_1$** 上严格成立：

* **偏置与逐元素激活不破坏它**：$a_1 = \sigma(z_1 + b_1)$ 只用到 $b_1$ 和第 $1$ 行权重。
* **同层之后接跨神经元耦合算子会破坏它**：输出 $\mathbf{z}$ 送入 Softmax、LayerNorm 或 RMSNorm 时（如 $p_1 = e^{z_1}/(e^{z_1}+e^{z_2})$），分母或均值、方差同时包含 $z_1$ 与 $z_2$，改动第 $2$ 行权重也会改变 $p_1$（AI 拓展 §2 给出实测）。BatchNorm 不同：它对每个特征在整批样本上求统计量，耦合的是同一批里的不同样本，而不是同一样本的 $z_1$ 与 $z_2$。
* **下一层与权重共享会破坏它**：进入下一层后 $z_1$ 和 $z_2$ 会再次加权混合；卷积层或权重绑定中一个权重被多个输出共享，梯度从多个输出位置汇总到同一参数上（AI 拓展 §2）。

---

## 数学符号说明 (Notation)

- **权重矩阵 (Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{2 \times 3}$，第 $1$ 行 $\mathbf{W}_{1,:} = [W_{11}, W_{12}, W_{13}]$，第 $2$ 行 $\mathbf{W}_{2,:} = [W_{21}, W_{22}, W_{23}]$（[Problem 34](./34-layer-wise-matrix-transform-of-input.md)，[Problem 39](./39-linear-layer-as-a-matrix-equation.md)）
- **输入与输出向量 (Input & Output Vectors)**: $\mathbf{x} = [x_1, x_2, x_3]^T \in \mathbb{R}^{3 \times 1}$，$\mathbf{z} = \mathbf{W}\mathbf{x} = [z_1, z_2]^T \in \mathbb{R}^{2 \times 1}$
- **上游误差与梯度 (Upstream Error & Gradients)**: $\boldsymbol{\delta} = [\delta_1, \delta_2]^T = \left[\dfrac{\partial L}{\partial z_1},\ \dfrac{\partial L}{\partial z_2}\right]^T$；权重梯度 $\nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$，输入梯度 $\nabla_{\mathbf{x}}L = \mathbf{W}^T\boldsymbol{\delta}$（[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1）

---

## 实践练习 (Problem 40)

### 从单个输出神经元回溯输入 (Trace a Single Output Neuron Back to Inputs)

**难度等级**: Intermediate (中级)  
**核心概念**: 理解每个输出通过 $\mathbf{W}$ 的一整行连接到全部输入 (Understanding that each output is connected to all inputs via one row of $\mathbf{W}$)

#### 问题描述 (Problem Statement)

在一个权重矩阵为 $\mathbf{W}$（$2 \times 3$）、输入向量为 $\mathbf{x} = [x_1, x_2, x_3]^T$ 的线性层中，回溯第一个输出分量 $z_1$ 的计算过程，识别哪些权重对 $z_1$ 有贡献、哪些权重没有贡献。

#### 给定数值 (Given Values)

$$\mathbf{W} = \begin{bmatrix} 0.5 & -0.3 & 0.8 \\ 0.2 & 0.7 & -0.1 \end{bmatrix} \in \mathbb{R}^{2 \times 3}, \qquad \mathbf{x} = \begin{bmatrix} x_1 \\ x_2 \\ x_3 \end{bmatrix} \in \mathbb{R}^{3 \times 1}$$

列表形式为 `W = [[0.5, -0.3, 0.8], [0.2, 0.7, -0.1]]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “回溯第一个输出分量 $z_1$ 的计算” | 写出 $z_1 = (\mathbf{W}\mathbf{x})_1$ 的显式表达式 | 取出 $\mathbf{W}$ 的第 $1$ 行与 $\mathbf{x}$ 做点积（Step 1） |
| “识别哪些权重有贡献、哪些没有” | 检查各权重 $W_{ij}$ 是否进入 $z_1$（偏导 $\partial z_1/\partial W_{ij}$ 是否非零） | 对比第 $1$ 行与第 $2$ 行权重的作用范围（Step 2–4），再用数值与损失梯度验证（Step 5–6） |

#### 计算图回溯示意图 (Computation Graph Tracing Diagram)

```text
   Inputs x            Layer Weights W (2 x 3)            Outputs z

   ( x1 ) --+--[ W11 =  0.5 ]====================================> (+) ==> ( z1 )
            |                                                       ^^
            +--[ W21 =  0.2 ]...................+                   ||
                                                |                   ||
   ( x2 ) --+--[ W12 = -0.3 ]===================|===================+|
            |                                   |                    |
            +--[ W22 =  0.7 ]...................+........+           |
                                                         |           |
   ( x3 ) --+--[ W13 =  0.8 ]============================|===========+
            |                                            |
            +--[ W23 = -0.1 ]............................+.......> (+) ==> ( z2 )

   Legend:  ===  active path for z1 (Row 1 of W)
            ...  inactive for z1    (Row 2 of W, feeds z2 only)
```

实线 `===` 是 $z_1$ 的完整依赖子树：$3$ 个输入都流向 $z_1$，但只经过第 $1$ 行权重；虚线 `...`（第 $2$ 行）没有任何路径到达 $z_1$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出 $z_1$ 的点积表达式**

取 $\mathbf{W}$ 的第 $1$ 行 $\mathbf{W}_{1,:} = [0.5, -0.3, 0.8]$ 与输入列向量 $\mathbf{x}$ 做点积：

$$z_1 = \mathbf{W}_{1,:}\cdot\mathbf{x} = W_{11}x_1 + W_{12}x_2 + W_{13}x_3 = 0.5\,x_1 - 0.3\,x_2 + 0.8\,x_3$$

**Step 2: 找出对 $z_1$ 有贡献的权重（$\mathbf{W}$ 的第 $1$ 行）**

式子中出现的权重只有第 $1$ 行的三个元素：

$$W_{11} = 0.5\text{（连接 }x_1 \to z_1\text{）}, \qquad W_{12} = -0.3\text{（连接 }x_2 \to z_1\text{）}, \qquad W_{13} = 0.8\text{（连接 }x_3 \to z_1\text{）}$$

它们对 $z_1$ 的偏导分别为 $\dfrac{\partial z_1}{\partial W_{11}} = x_1$、$\dfrac{\partial z_1}{\partial W_{12}} = x_2$、$\dfrac{\partial z_1}{\partial W_{13}} = x_3$。

**Step 3: 找出对 $z_1$ 没有贡献的权重（$\mathbf{W}$ 的第 $2$ 行）**

第 $2$ 行的三个权重 $W_{21} = 0.2$、$W_{22} = 0.7$、$W_{23} = -0.1$ 只用来计算第 $2$ 个输出神经元：

$$z_2 = \mathbf{W}_{2,:}\cdot\mathbf{x} = 0.2\,x_1 + 0.7\,x_2 - 0.1\,x_3$$

它们不出现在 $z_1$ 的计算图中，对 $z_1$ 的贡献与偏导严格为 $0$：

$$\frac{\partial z_1}{\partial W_{21}} = \frac{\partial z_1}{\partial W_{22}} = \frac{\partial z_1}{\partial W_{23}} = 0$$

**Step 4: 归纳全连接层的连接规律**

每个输出神经元 $z_i$ 都“看见”全部输入分量 $x_1, x_2, x_3$，但只通过**专属于自己的一整行权重 $\mathbf{W}_{i,:}$** 读取输入；$z_1$ 与 $z_2$ 共享同一套输入，却拥有互不重叠的两组权重（若层含偏置 $\mathbf{b}$，则 $b_1$ 也只贡献给 $z_1$，$b_2$ 只贡献给 $z_2$）。

**Step 5（补充）: 代入数值验证“修改第 $2$ 行不影响 $z_1$”**

沿用 [Problem 34](./34-layer-wise-matrix-transform-of-input.md) 的输入 $\mathbf{x} = [2, -1, 3]^T$，先算出原输出：

$$z_1 = (0.5)(2) + (-0.3)(-1) + (0.8)(3) = 3.7, \qquad z_2 = (0.2)(2) + (0.7)(-1) + (-0.1)(3) = -0.6$$

若把第 $2$ 行权重改成 $[99, -50, 12]$，$z_2$ 变为 $99(2) - 50(-1) + 12(3) = 284.0$，而 $z_1$ 仍是 $3.7$。

**Step 6（补充）: 仅依赖 $z_1$ 的损失如何反向分配梯度？**

设损失函数只惩罚第 $1$ 个输出：$L = \frac{1}{2}(z_1 - 5.0)^2$。在 $\mathbf{x} = [2, -1, 3]^T$ 处，$z_1 = 3.7$，于是上游误差向量为 $\boldsymbol{\delta} = \left[\frac{\partial L}{\partial z_1},\ \frac{\partial L}{\partial z_2}\right]^T = [3.7 - 5.0,\ 0]^T = [-1.3,\ 0]^T$。按概念入门 §2 的外积公式 $\nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$：

$$\nabla_{\mathbf{W}}L = \begin{bmatrix} -1.3 \\ 0 \end{bmatrix}\begin{bmatrix} 2 & -1 & 3 \end{bmatrix} = \begin{bmatrix} -2.6 & 1.3 & -3.9 \\ 0 & 0 & 0 \end{bmatrix}$$

第 $1$ 行权重按输入 $[2, -1, 3]$ 分摊了 $\delta_1 = -1.3$ 的责任；第 $2$ 行从未连向 $z_1$，梯度全为 $0$。若损失同时包含 $z_2$（例如再加 $\frac{1}{2}(z_2 - 0.4)^2$，使 $\delta_2 = -1.0$），第 $2$ 行才获得梯度 $-1.0 \cdot [2, -1, 3] = [-2.0, 1.0, -3.0]$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 反向传播归因与批量训练、模型剪枝的联系

1. **梯度何时在某一行或某一列整片归零**：
   * **某行全零（神经元未激活）**：输出神经元 $i$ 后接 ReLU 且对某个样本 $z_i < 0$ 时，该样本的 $\delta_i = 0$，**第 $i$ 整行权重**从这个样本拿不到梯度。只有对**所有**训练样本都有 $z_i < 0$，这一行才永远得不到更新，即死亡 ReLU（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §2）。
   * **某列全零（输入为零）**：$x_j = 0$ 时 $\frac{\partial L}{\partial W_{ij}} = \delta_i x_j = 0$，**第 $j$ 整列权重**拿不到梯度（[Problem 37](./37-matrix-times-a-zero-vector.md) 概念入门 §3）。所以连向 $z_1$ 的权重也不一定收到非零梯度。
2. **批处理下的一行归因（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)）**：输入是 $N$ 个行样本 $\mathbf{X} \in \mathbb{R}^{N \times 3}$、权重按 PyTorch `nn.Linear(3, 2)` 存成 `(2, 3)` 时，第 $i$ 行权重的梯度对整批求和，仍只汇总第 $i$ 个输出的误差：
   $$\nabla_{\mathbf{W}_{i,:}}L = \sum_{n=1}^{N} (\mathbf{G}_{\mathbf{Z}})_{n,i}\,\mathbf{X}_{n,:} = (\mathbf{G}_{\mathbf{Z}})_{:,i}^T\mathbf{X}$$
3. **结构化剪枝 (Structured Pruning)**：$\mathbf{W}$ 的第 $i$ 行对应第 $i$ 个输出神经元、第 $j$ 列对应第 $j$ 个输入特征，所以删掉整行等于**剪掉一个输出神经元**（下一层输入维随之缩小），删掉整列等于**移除一个输入特征**，矩阵变小，推理真正加速。

### 2. 何时“每个输出只连自己那一行”不再成立？

1. **接在 Softmax 或 LayerNorm 之后（同层跨神经元耦合）**：
   对 Step 5 的 $\mathbf{z} = [3.7, -0.6]^T$ 做 Softmax 得 $\mathbf{p} = \left[\frac{e^{3.7}}{e^{3.7}+e^{-0.6}},\ \frac{e^{-0.6}}{e^{3.7}+e^{-0.6}}\right]^T \approx [0.9866,\ 0.0134]^T$。即使损失只读第 $1$ 类的 $L = -\ln p_1$，也有 $\delta_1 = p_1 - 1 \approx -0.0134$、$\delta_2 = p_2 \approx +0.0134$，第 $2$ 行收到非零梯度 $[0.0268, -0.0134, 0.0402]$：Softmax 的分母把所有输出耦合在了一起（LayerNorm、RMSNorm 同理）。
2. **局部感受野与权重共享（CNN 与注意力）**：
   * **CNN** 的一个输出像素只连接输入特征图上一个 $k \times k$ 局部窗口（**感受野 (Receptive Field)**）；同一个卷积核在所有空间位置上**共享**，反向传播时要把所有位置的 $\delta \cdot x$ 加总（[卷积神经网络入门](../ai-primers/convolutional-neural-networks.md)）。
   * **因果自注意力 (Causal Self-Attention)** 用掩码把未来位置的连接置零，第 $t$ 个输出只回溯到前 $t$ 个输入 token（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2）。
   * **权重绑定 (Weight Tying)** 让输入嵌入矩阵与输出投影共享同一张表，参数同时从两个方向收到梯度（[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §4）。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch

W_np = np.array([[0.5, -0.3,  0.8],
                 [0.2,  0.7, -0.1]])
x_np = np.array([2.0, -1.0, 3.0])

# 1. PyTorch autograd：损失只依赖 z1 时，第 2 行梯度全为 0
W_t = torch.tensor(W_np, dtype=torch.float64, requires_grad=True)
x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
z_t = W_t @ x_t
loss_z1 = 0.5 * (z_t[0] - 5.0) ** 2
loss_z1.backward()
print("仅 z1 损失的 W.grad:\n", W_t.grad.numpy())
# [[-2.6,  1.3, -3.9],
#  [ 0. , -0. ,  0. ]]
print("仅 z1 损失的 x.grad:", x_t.grad.numpy())     # [-0.65, 0.39, -1.04]

# 2. 联合损失验证：W.grad == outer(delta, x) 且 x.grad == W.T @ delta
W_t.grad.zero_()
x_t.grad.zero_()
z_t = W_t @ x_t
target = torch.tensor([5.0, 0.4], dtype=torch.float64)
loss_both = 0.5 * ((z_t - target) ** 2).sum()
loss_both.backward()
delta = np.array([-1.3, -1.0])
assert np.allclose(W_t.grad.numpy(), np.outer(delta, x_np))
assert np.allclose(x_t.grad.numpy(), W_np.T @ delta)

# 3. 边界实验：接 Softmax 后即使只看 -log(p1)，第 2 行也有非零梯度
W_t.grad.zero_()
p = torch.softmax(W_t @ x_t, dim=0)
(-torch.log(p[0])).backward()
print("Softmax(-log p1) 的 W.grad:\n", np.round(W_t.grad.numpy(), 4))
# [[-0.0268,  0.0134, -0.0402],
#  [ 0.0268, -0.0134,  0.0402]]
```

### 4. 常见误区 (Common Pitfalls)

* **以为第 $2$ 行永远不影响第 $1$ 路输出或梯度**：只对本层预激活 $z_1$ 成立；后接 Softmax / LayerNorm 或进入下一层后，第 $2$ 行会通过 $z_2$ 获得非零梯度（概念入门 §3，AI 拓展 §2）。
* **混淆“输出回溯看行”与“输入前推看列”**：回溯 $z_i$ 看第 $i$ 行；分析 $x_j$ 影响哪些输出、接收多少梯度，看第 $j$ 列（$\mathbf{W}^T\boldsymbol{\delta}$）。
* **把“全连接 + 权重独享”套到所有层**：CNN 只看局部感受野且共享卷积核，因果注意力用掩码阻断未来输入（AI 拓展 §2）。
* **以为连向 $z_1$ 的权重一定收到非零梯度**：$x_j = 0$ 或 $\delta_1 = 0$（激活函数零导数区）时梯度 $\delta_1 x_j$ 仍为 $0$（AI 拓展 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **在 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 中，第 $1$ 个输出 $z_1 = 0.5x_1 - 0.3x_2 + 0.8x_3$ 仅由权重矩阵 $\mathbf{W}$ 的第 $1$ 行与全部输入作点积算出；第 $2$ 行权重（$0.2, 0.7, -0.1$）只服务于 $z_2$，对预激活值 $z_1$ 的偏导与贡献严格为 $0$。**
>
> 这种连接结构决定了无共享全连接层的反向传播：权重梯度 $\partial L / \partial W_{ij} = \delta_i x_j$（外积 $\boldsymbol{\delta}\mathbf{x}^T$）只绑定它所连的输出误差与输入值，输入梯度 $\mathbf{W}^T\boldsymbol{\delta}$ 则沿列汇总所有输出误差。输出后接 Softmax、LayerNorm 等跨神经元耦合算子（或进入下一层）时，第 $2$ 行也会收到非零梯度；CNN 与因果注意力的连接和共享模式也与全连接层不同。
