# 从单个输出神经元回溯输入：行切分与反向传播归因 (Trace a Single Output Neuron Back to Inputs: Row Slicing and Backprop Credit Assignment)

[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 用矩阵 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$ 把三维输入变换成二维输出，[Problem 39](./39-linear-layer-as-a-matrix-equation.md) 把全连接层的连线图完整写成了 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。本篇把镜头推近到**单个输出神经元 $z_1$**：沿计算图从 $z_1$ 往回追溯到输入 $\mathbf{x} = [x_1, x_2, x_3]^T$，分清哪些权重真正决定了 $z_1$，哪些权重对 $z_1$ 毫无影响。

这种“从输出往回找依赖路径”的练习，正是理解**反向传播 (Backpropagation)** 梯度归因的钥匙：在全连接层里，权重 $W_{ij}$ 在计算图中只连接第 $j$ 个输入和第 $i$ 个输出，因此它的梯度 $\partial L / \partial W_{ij} = \delta_i x_j$ 精准地只取决于这两个端点；而反过来追溯输入 $x_j$ 时，因为它同时喂给了所有输出，输入梯度 $\mathbf{W}^T\boldsymbol{\delta}$ 才必须沿列把所有输出误差加起来。同时我们也会看清：一旦层后接了 Softmax/归一化或换成卷积层，这种“各自独立”的边界就会发生变化。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 计算图回溯：一个输出看一行，一个输入看一列

在列向量矩阵方程 $\mathbf{z} = \mathbf{W}\mathbf{x}$（$\mathbf{W} \in \mathbb{R}^{m \times n}$、$\mathbf{x} \in \mathbb{R}^{n \times 1}$）中，可以从三个不同的局部视角来读同一张权重表（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1，[Problem 39](./39-linear-layer-as-a-matrix-equation.md) 概念入门 §1）：

| 追踪对象 | 在 $\mathbf{W}$ 中看哪里 | 计算图连接关系 | 依赖与影响结论 |
| --- | --- | --- | --- |
| **单个输出 $z_i$**（往回看） | 第 $i$ **行** $\mathbf{W}_{i,:}$ | $z_i = \sum_{j=1}^n W_{ij} x_j$ | $z_i$ 看见**全部输入**，但只用自己这一行的权重 |
| **单个输入 $x_j$**（往前看） | 第 $j$ **列** $\mathbf{W}_{:,j}$ | $x_j$ 通过 $W_{1j}, \ldots, W_{mj}$ 分流 | $x_j$ 同时影响**全部输出**（一对多扇出） |
| **单个权重 $W_{ij}$** | 第 $i$ 行第 $j$ 列的交叉点 | 唯一连接边 $x_j \to z_i$ | 只参与 $z_i$ 的计算，不进任何其他预激活 $z_{k \ne i}$ |

把第三行用偏导数写出来，结论一目了然：

$$\frac{\partial z_1}{\partial W_{1j}} = x_j, \qquad \frac{\partial z_1}{\partial W_{2j}} = 0 \quad (j = 1, 2, 3)$$

第 $1$ 行的三个权重对 $z_1$ 的灵敏度恰好等于对应输入分量 $x_j$；第 $2$ 行的三个权重根本不在 $z_1$ 的表达式里，对 $z_1$ 的偏导严格为 $0$。

### 2. 从前向回溯到反向传播的“责任分配”

设上游损失函数为 $L = L(z_1, z_2)$，各输出神经元的误差信号（上游梯度）为 $\delta_i = \frac{\partial L}{\partial z_i}$（[反向传播入门](../ai-primers/backpropagation.md)）。借助上面的连接图，链式法则立刻给出两条截然不同的回传规则：

1. **权重梯度（精准归因，外积 $\boldsymbol{\delta}\mathbf{x}^T$）**：因为 $W_{ij}$ 只通向 $z_i$，链式法则求和里只剩下一条路径：
   $$\frac{\partial L}{\partial W_{ij}} = \frac{\partial L}{\partial z_i}\cdot\frac{\partial z_i}{\partial W_{ij}} = \delta_i \, x_j \quad\Longleftrightarrow\quad \nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$$
   每一个权重的梯度，都只由**它指向的那个输出误差 $\delta_i$** 与**它读取的那个输入值 $x_j$** 相乘决定——这就是为什么“把输出回溯到输入”直接对应反向传播中的权重归因。
2. **输入梯度（沿列汇总，转置 $\mathbf{W}^T\boldsymbol{\delta}$）**：因为 $x_j$ 同时通向 $z_1$ 和 $z_2$，它的变动会通过两条路影响损失，必须把各路贡献加起来：
   $$\frac{\partial L}{\partial x_j} = \sum_{i=1}^{2} \frac{\partial L}{\partial z_i}\cdot\frac{\partial z_i}{\partial x_j} = \delta_1 W_{1j} + \delta_2 W_{2j} \quad\Longleftrightarrow\quad \nabla_{\mathbf{x}}L = \mathbf{W}^T\boldsymbol{\delta}$$
   这也印证了 [Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §1 的结论：反向传播给输入传梯度需要 $\mathbf{W}^T$，而给权重算梯度则是外积 $\boldsymbol{\delta}\mathbf{x}^T$。

### 3. 什么时候第 $2$ 行也会影响“第 $1$ 个输出”？三条边界

“第 $2$ 行权重完全不影响第 $1$ 个输出”只在**单层纯线性（或逐元素激活）的预激活 $z_1$** 上严格成立。工程中存在三种常见例外：

* **偏置与逐元素激活**：若层包含偏置 $b_1$ 与逐元素激活 $a_1 = \sigma(z_1 + b_1)$，则 $b_1$ 参与计算 $a_1$（$b_2$ 依然不参与），第 $2$ 行权重仍不影响 $a_1$。
* **同层之后接跨神经元耦合算子**：如果输出 $\mathbf{z}$ 立刻送入 Softmax、LayerNorm 或 BatchNorm（例如 $p_1 = e^{z_1}/(e^{z_1}+e^{z_2})$），由于分母或方差统计量同时包含 $z_1$ 与 $z_2$，改动第 $2$ 行的权重也会改变 $p_1$（AI 拓展 §2 会给出实测）。
* **多层的下一层与权重共享层**：进入下一层后 $z_1$ 和 $z_2$ 会再次加权混合；而在卷积层（CNN）或权重绑定（Weight Tying）中，一个权重被多个输出共享，反向传播时梯度会从多个输出位置汇总到同一个参数上。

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
| “识别哪些权重有贡献、哪些没有” | 检查各权重 $W_{ij}$ 是否进入 $z_1$（偏导 $\partial z_1/\partial W_{ij}$ 是否非零） | 对比第 $1$ 行权重与第 $2$ 行权重的作用范围（Step 2–4） |
| “理解单个输出的连接模式” | 检验第 $2$ 行的零敏感度及其在反向传播中的后果 | 用具体数值和“仅依赖 $z_1$ 的损失”验证第 $2$ 行梯度为零（Step 5–6） |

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

* **实线 `===` 构成 $z_1$ 的完整依赖子树**：全部 $3$ 个输入 $x_1, x_2, x_3$ 都流向 $z_1$，但只经过第 $1$ 行的三个权重。
* **虚线 `...` 只通向 $z_2$**：第 $2$ 行的三个权重没有任何路径到达 $z_1$。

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

它们完全不出现在 $z_1$ 的计算图中，因此对 $z_1$ 的贡献与偏导严格为 $0$：

$$\frac{\partial z_1}{\partial W_{21}} = \frac{\partial z_1}{\partial W_{22}} = \frac{\partial z_1}{\partial W_{23}} = 0$$

**Step 4: 归纳全连接层的连接规律**

每个输出神经元 $z_i$ 都“看见”全部输入分量 $x_1, x_2, x_3$，但只通过**专属于自己的一整行权重 $\mathbf{W}_{i,:}$** 读取输入；$z_1$ 与 $z_2$ 共享同一套输入，却拥有互不重叠的两组权重（若层含偏置 $\mathbf{b}$，则 $b_1$ 也只贡献给 $z_1$，$b_2$ 只贡献给 $z_2$）。

**Step 5（补充）: 代入数值验证“修改第 $2$ 行不影响 $z_1$”**

沿用 [Problem 34](./34-layer-wise-matrix-transform-of-input.md) 的输入 $\mathbf{x} = [2, -1, 3]^T$，先算出原输出：

$$z_1 = (0.5)(2) + (-0.3)(-1) + (0.8)(3) = 3.7, \qquad z_2 = (0.2)(2) + (0.7)(-1) + (-0.1)(3) = -0.6$$

若把第 $2$ 行权重剧烈改成 $[99, -50, 12]$，$z_2$ 会变为 $99(2) - 50(-1) + 12(3) = 284.0$，而 $z_1$ 依然精确保持 $3.7$。

**Step 6（补充）: 仅依赖 $z_1$ 的损失如何反向分配梯度？**

设损失函数只惩罚第 $1$ 个输出：$L = \frac{1}{2}(z_1 - 5.0)^2$。在 $\mathbf{x} = [2, -1, 3]^T$ 处，$z_1 = 3.7$，于是上游误差向量为 $\boldsymbol{\delta} = \left[\frac{\partial L}{\partial z_1},\ \frac{\partial L}{\partial z_2}\right]^T = [3.7 - 5.0,\ 0]^T = [-1.3,\ 0]^T$。按概念入门 §2 的外积公式 $\nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$：

$$\nabla_{\mathbf{W}}L = \begin{bmatrix} -1.3 \\ 0 \end{bmatrix}\begin{bmatrix} 2 & -1 & 3 \end{bmatrix} = \begin{bmatrix} -2.6 & 1.3 & -3.9 \\ 0 & 0 & 0 \end{bmatrix}$$

第 $1$ 行权重按各输入分量 $[2, -1, 3]$ 分摊了 $\delta_1 = -1.3$ 的责任；第 $2$ 行权重因为从未连向 $z_1$，在这一步反向传播中梯度全部为 $0$。若损失同时包含 $z_2$（例如再加 $\frac{1}{2}(z_2 - 0.4)^2$，使 $\delta_2 = -1.0$），第 $2$ 行才获得梯度 $-1.0 \cdot [2, -1, 3] = [-2.0, 1.0, -3.0]$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 反向传播归因与批量训练、模型剪枝的联系

1. **梯度何时在某一行或某一列整片归零**：
   * **某行全零（神经元失活）**：如果输出神经元 $i$ 后面紧接 ReLU 且落在负半轴（$z_i < 0$，参见 [Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) 死亡 ReLU），则 $\delta_i = 0$，**第 $i$ 整行权重**在本步更新中全部拿不到梯度；
   * **某列全零（输入为零）**：如果第 $j$ 个输入特征 $x_j = 0$，则由 $\frac{\partial L}{\partial W_{ij}} = \delta_i x_j = 0$，**第 $j$ 整列权重**全部拿不到梯度（[Problem 37](./37-matrix-times-a-zero-vector.md) AI 拓展 §3）。
2. **批处理下的一行归因（[Problem 38](./38-multiply-batch-of-4-inputs-by-weight-matrix.md)）**：当输入是一批 $N$ 个行样本 $\mathbf{X} \in \mathbb{R}^{N \times 3}$、PyTorch `nn.Linear(3, 2)` 存成 `(2, 3)` 权重矩阵时，第 $i$ 行权重的梯度是整批 $N$ 个样本上第 $i$ 个输出误差的加权和：
   $$\nabla_{\mathbf{W}_{i,:}}L = \sum_{n=1}^{N} (\mathbf{G}_{\mathbf{Z}})_{n,i}\,\mathbf{X}_{n,:} = (\mathbf{G}_{\mathbf{Z}})_{:,i}^T\mathbf{X}$$
   依然保持“第 $i$ 行权重只汇总第 $i$ 个输出神经元在各样本上的误差”。
3. **结构化剪枝 (Structured Pruning)**：正因为 $\mathbf{W}$ 的第 $i$ 行完全对应第 $i$ 个输出神经元、第 $j$ 列完全对应第 $j$ 个输入特征，工程上删掉 $\mathbf{W}$ 的整行等价于**剪掉一个输出神经元**（压缩下一层输入维），删掉整列等价于**移除一个输入特征**（对应上一层删掉一个输出神经元），直接减少矩阵尺寸并真正加速推理。

### 2. 何时“每个输出只连自己那一行”不再成立？

1. **接在 Softmax 或 LayerNorm 之后（同层跨神经元耦合）**：
   延续 Step 5 的例子，若对 $\mathbf{z} = [3.7, -0.6]^T$ 做 Softmax 得到概率 $\mathbf{p} = \left[\frac{e^{3.7}}{e^{3.7}+e^{-0.6}},\ \frac{e^{-0.6}}{e^{3.7}+e^{-0.6}}\right]^T \approx [0.9866,\ 0.0134]^T$，即使损失只读第 $1$ 类的对数似然 $L = -\ln p_1$，求导得 $\delta_1 = p_1 - 1 \approx -0.0134$、$\delta_2 = p_2 \approx +0.0134$，第 $2$ 行依然会收到非零梯度 $[0.0268, -0.0134, 0.0402]$！这是因为 Softmax 的分母把所有输出节点耦合在了一起（LayerNorm、RMSNorm 同理）。
2. **局部感受野与权重共享（CNN 与注意力）**：
   * 在 **CNN** 中，一个输出像素只连接到输入特征图上一个 $k \times k$ 局部窗口（**感受野 (Receptive Field)**），并不看见全部输入；反过来，同一个卷积核权重在所有空间位置上**共享**，因此单个权重同时影响整张特征图上的所有输出像素，反向传播时必须把所有位置的 $\delta \cdot x$ 加总（[卷积神经网络入门](../ai-primers/convolutional-neural-networks.md)）。
   * 在 **因果自注意力 (Causal Self-Attention)** 中，掩码会把未来位置的连接权强行置零，使第 $t$ 个输出只回溯到前 $t$ 个输入 token（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2）。
   * 在 **权重绑定 (Weight Tying)** 中，输入嵌入矩阵与输出投影共享同一张表，参数同时从两个方向收到梯度（[Problem 35](./35-transpose-a-weight-matrix.md) AI 拓展 §3）。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch

W_np = np.array([[0.5, -0.3,  0.8],
                 [0.2,  0.7, -0.1]])
x_np = np.array([2.0, -1.0, 3.0])

# 1. 验证：大幅改写第 2 行权重，第 1 个输出 z1 完全不变
z = W_np @ x_np
W_mod = W_np.copy()
W_mod[1] = [99.0, -50.0, 12.0]
z_mod = W_mod @ x_np
print("原始 z:", z, "| 改写第 2 行后:", z_mod)       # [3.7, -0.6] | [3.7, 284.]
assert np.isclose(z[0], z_mod[0])

# 2. PyTorch：损失只依赖 z1 时，第 2 行梯度全为 0
W_t = torch.tensor(W_np, dtype=torch.float64, requires_grad=True)
x_t = torch.tensor(x_np, dtype=torch.float64, requires_grad=True)
z_t = W_t @ x_t
loss_z1 = 0.5 * (z_t[0] - 5.0) ** 2
loss_z1.backward()
print("仅 z1 损失的 W.grad:\n", W_t.grad.numpy())
# [[-2.6,  1.3, -3.9],
#  [ 0. , -0. ,  0. ]]
print("仅 z1 损失的 x.grad:", x_t.grad.numpy())     # [-0.65, 0.39, -1.04]

# 3. 联合损失验证：W.grad == outer(delta, x) 且 x.grad == W.T @ delta
W_t.grad.zero_()
x_t.grad.zero_()
z_t = W_t @ x_t
target = torch.tensor([5.0, 0.4], dtype=torch.float64)
loss_both = 0.5 * ((z_t - target) ** 2).sum()
loss_both.backward()
delta = np.array([-1.3, -1.0])
assert np.allclose(W_t.grad.numpy(), np.outer(delta, x_np))
assert np.allclose(x_t.grad.numpy(), W_np.T @ delta)

# 4. 边界实验：接 Softmax 后即使只看 -log(p1)，第 2 行也有非零梯度
W_t.grad.zero_()
p = torch.softmax(W_t @ x_t, dim=0)
(-torch.log(p[0])).backward()
print("Softmax(-log p1) 的 W.grad:\n", np.round(W_t.grad.numpy(), 4))
# [[-0.0268,  0.0134, -0.0402],
#  [ 0.0268, -0.0134,  0.0402]]
```

### 4. 常见误区 (Common Pitfalls)

* **以为“第 $2$ 行权重永远不会影响第 $1$ 路输出或梯度”**：第 $2$ 行只对本层的纯预激活值 $z_1$ 贡献为 $0$；一旦后接 Softmax / LayerNorm 等跨神经元耦合算子，或进入下一层网络，第 $2$ 行就会通过 $z_2$ 间接影响后续所有输出并获得非零梯度。
* **混淆“输出回溯看行”与“输入前推看列”**：计算或回溯 $z_i$ 看第 $i$ 行 $\mathbf{W}_{i,:}$；但分析输入分量 $x_j$ 如何影响输出或如何接收反向梯度，看的是第 $j$ 列 $\mathbf{W}_{:,j}$（即 $\mathbf{W}^T\boldsymbol{\delta}$）。
* **把全连接层的“全连接 + 权重独享”当成所有层都如此**：CNN 中每个输出只看局部感受野且共享卷积核权重，因果注意力还会用掩码阻断未来输入，不能直接套用“每个输出看见全部输入且权重独享”。
* **以为“连向 $z_1$ 的权重一定能收到非零梯度”**：反向梯度公式 $\delta_1 x_j$ 是输出误差与输入值的乘积——当 $x_j = 0$（零输入）或神经元 $1$ 处于激活函数零导数区（$\delta_1 = 0$）时，即使 $W_{1j}$ 参与了前向计算，该步梯度依然为 $0$。

### 5. 术语加油站 (Terminology Glossary)

* **计算图 (Computational Graph)**：把数学计算拆成节点（变量、算子）与有向边（数据依赖）的有向无环图，反向传播沿图逆序应用链式法则自动求导。
* **梯度归因 / 信用分配 (Credit Assignment)**：确定网络中每个参数对最终损失应负多大责任的过程；线性层权重通过 $\partial L/\partial W_{ij} = \delta_i x_j$ 把误差精准分配给对应连接边。
* **结构化剪枝 (Structured Pruning)**：直接移除权重矩阵整行（输出神经元）或整列（输入通道）以缩减矩阵尺寸、真正加速硬件推理的模型压缩方法。

---

> **核心要点 (Key Takeaway)**:  
> **在 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 中，第 $1$ 个输出 $z_1 = 0.5x_1 - 0.3x_2 + 0.8x_3$ 仅由权重矩阵 $\mathbf{W}$ 的第 $1$ 行与全部输入作点积算出；第 $2$ 行权重（$0.2, 0.7, -0.1$）只服务于 $z_2$，对预激活值 $z_1$ 的偏导与贡献严格为 $0$。**
>
> 这种“每个输出对应一行权重、每个元素 $W_{ij}$ 唯一连接 $x_j \to z_i$”的图结构，直接决定了无共享全连接层的反向传播机制：权重梯度 $\partial L / \partial W_{ij} = \delta_i x_j$（外积 $\boldsymbol{\delta}\mathbf{x}^T$）精准绑定它所连的那一个输出误差与输入值，而输入梯度 $\mathbf{W}^T\boldsymbol{\delta}$ 则须沿列汇总所有输出误差。工程中须留意两条边界：当输出后紧接 Softmax 或 LayerNorm 等跨神经元耦合算子（或进入下一层）时，第 $2$ 行权重会通过 $z_2$ 耦合进下游输出并收到非零梯度；而在 CNN（局部感受野与权重共享）和因果注意力中，连接与共享模式亦与全连接层不同。
