# 线性层的函数复合 L₂ ∘ L₁：齐次矩阵、省参阈值与分段线性腔室 (Layer Composition L₂ ∘ L₁: Homogeneous Matrices, Parameter Crossover, and Piecewise-Linear Chambers)

[Problem 49](./49-stack-two-linear-layers.md) 用首尾同维的 $3 \to 2 \to 3$ 说明了两层无激活网络会坍塌为一个秩不超过 $2$ 的线性层，并给出了有效自由度公式与打断坍塌的条件。本题换到首尾不同维的异构流水线 $L_2 \circ L_1 : \mathbb{R}^3 \to \mathbb{R}^2 \to \mathbb{R}^4$，从函数复合记号 $(L_2 \circ L_1)(\mathbf{x}) = L_2(L_1(\mathbf{x}))$ 出发，补齐三个高阶问题：

1. 怎样用**齐次坐标增广矩阵 (Homogeneous Matrix)** 把含偏置的仿射复合真正写成**一次矩阵乘法** $\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1$，并看清“图上从左到右、算子从右到左、行批矩阵又从左到右”的顺序翻转；
2. 为什么本题的两层参数（$20$）比合并后的单层（$16$）更多，而大模型里的低秩分解却能省掉 $98\%$ 以上的参数——分界点在哪里；
3. 在 $L_1$ 与 $L_2$ 之间插入 ReLU 后，复合函数怎样把 $\mathbb{R}^3$ 切成 $4$ 个拥有不同局部矩阵的腔室，以及为什么输出还要再经一次非线性才能在 $\mathbb{R}^4$ 中张开满 $4$ 维。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 复合记号 $L_2 \circ L_1$ 的顺序，以及齐次增广矩阵乘法

数学上，$L_2 \circ L_1$ 读作“先做 $L_1$，再把结果送进 $L_2$”：

$$(L_2 \circ L_1)(\mathbf{x}) = L_2\bigl(L_1(\mathbf{x})\bigr) = \mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$$

注意三种表记的左右顺序恰好相反或一致：

* **数据流图与按行堆叠的批代码**：从左往右依次经过第 $1$ 层、第 $2$ 层，批矩阵写作 `(X @ W1.T + b1) @ W2.T + b2`，合并权重满足 $\mathbf{W}'^T = \mathbf{W}_1^T\mathbf{W}_2^T$（[Problem 32](../chapter-03-matrix-multiplication/32-multiply-3x2-by-2x4-weight-matrix.md) 概念入门 §2）；
* **函数复合与列向量矩阵**：外层算子写在左边，$\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1$，先作用的 $\mathbf{W}_1$ 紧挨着右边的 $\mathbf{x}$。

在普通坐标里，$L_2 \circ L_1$ 等价于“一个矩阵 $\mathbf{W}'$ 加一个偏置 $\mathbf{b}'$”，还不是单独一个矩阵。若采用增广向量 $\tilde{\mathbf{x}} = [\mathbf{x};\, 1]$（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §5），把每层嵌进分块上三角的**齐次变换矩阵**：

$$\tilde{\mathbf{L}}_1 = \begin{bmatrix} \mathbf{W}_1 & \mathbf{b}_1 \\ \mathbf{0}_{1\times 3} & 1 \end{bmatrix} \in \mathbb{R}^{3 \times 4}, \qquad \tilde{\mathbf{L}}_2 = \begin{bmatrix} \mathbf{W}_2 & \mathbf{b}_2 \\ \mathbf{0}_{1\times 2} & 1 \end{bmatrix} \in \mathbb{R}^{5 \times 3}$$

那么两层的仿射复合就严格变成**一次分块矩阵相乘**（分块乘法见 [Problem 43](../chapter-03-matrix-multiplication/43-block-matrix-multiplication.md)）：

$$\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1 = \begin{bmatrix} \mathbf{W}_2 & \mathbf{b}_2 \\ \mathbf{0}^T & 1 \end{bmatrix}\begin{bmatrix} \mathbf{W}_1 & \mathbf{b}_1 \\ \mathbf{0}^T & 1 \end{bmatrix} = \begin{bmatrix} \mathbf{W}_2\mathbf{W}_1 & \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2 \\ \mathbf{0}_{1\times 3} & 1 \end{bmatrix} \in \mathbb{R}^{5 \times 4}$$

右上角自动拼出合并偏置 $\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2$，任意 $K$ 层无激活线性网络都只是 $\tilde{\mathbf{L}}_K\cdots\tilde{\mathbf{L}}_1$。

### 2. 两层何时比单层费参数，何时比单层省参数？

一般地，对 $n \to k \to m$ 两层带偏置线性层与等效形状 $n \to m$ 的单层：

$$P_{\text{two}} = (kn + k) + (mk + m) = k(m + n + 1) + m, \qquad P_{\text{single}} = mn + m$$

令 $P_{\text{two}} < P_{\text{single}}$，消去两侧相同的输出偏置个数 $m$，得到**省参临界条件**：

$$k < \frac{mn}{m + n + 1} \qquad \Bigl(\text{无偏置时为 } k < \frac{mn}{m + n}\Bigr)$$

* 本题 $n = 3,\ m = 4$，临界值为 $\frac{12}{8} = 1.5$：$k = 2 > 1.5$ 落在费参一侧（$20 > 16$），而若取 $k = 1 < 1.5$ 则只需 $1 \times 8 + 4 = 12 < 16$ 个参数；
* 在真实模型尺寸下（如 $n = 3000,\ m = 4000$），临界值高达 $\frac{1.2 \times 10^7}{7001} \approx 1714$，取瓶颈 $k = 20$ 时两层仅需 $144{,}020$ 个参数，比单层的 $12{,}004{,}000$ 省去 **$98.80\%$**。所以“无激活两层比单层参数更多”只是小维度且 $k$ 偏大时的现象，不是普遍规律。

---

## 数学符号说明 (Notation)

- **第 1 层算子 (Layer 1)**: $L_1(\mathbf{x}) = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1$，$\mathbf{W}_1 \in \mathbb{R}^{2 \times 3}$，$\mathbf{b}_1 \in \mathbb{R}^{2 \times 1}$（$\mathbb{R}^3 \to \mathbb{R}^2$）
- **第 2 层算子 (Layer 2)**: $L_2(\mathbf{h}) = \mathbf{W}_2\mathbf{h} + \mathbf{b}_2$，$\mathbf{W}_2 \in \mathbb{R}^{4 \times 2}$，$\mathbf{b}_2 \in \mathbb{R}^{4 \times 1}$（$\mathbb{R}^2 \to \mathbb{R}^4$）
- **函数复合与等效单层 (Composition & Equivalent Layer)**: $(L_2 \circ L_1)(\mathbf{x}) = \mathbf{W}'\mathbf{x} + \mathbf{b}'$，其中 $\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1 \in \mathbb{R}^{4 \times 3}$，$\mathbf{b}' = \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2 \in \mathbb{R}^{4 \times 1}$
- **齐次增广矩阵 (Homogeneous Matrix)**: $\tilde{\mathbf{L}}_i = \begin{bmatrix} \mathbf{W}_i & \mathbf{b}_i \\ \mathbf{0}^T & 1 \end{bmatrix}$，使复合化为单次矩阵乘法 $\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1$

---

## 实践练习 (Problem 59)

### 两层复合 L₂ ∘ L₁ 与维度追踪 (Layer Composition: L₂ ∘ L₁)

**难度等级**: Expert (高阶)  
**核心概念**: 复合两个异构线性层并追踪完整流水线的形状与容量 (Composing Two Layers and Tracking Dimensions and Capacity Through the Pipeline)

#### 问题描述 (Problem Statement)

第 $1$ 层 $L_1$ 将 $3$ 维输入映射到 $2$ 维（$\mathbf{W}_1$ 为 $2 \times 3$、$\mathbf{b}_1$ 为 $2 \times 1$）；第 $2$ 层 $L_2$ 将 $2$ 维中间向量映射到 $4$ 维（$\mathbf{W}_2$ 为 $4 \times 2$、$\mathbf{b}_2$ 为 $4 \times 1$）。写出复合函数 $(L_2 \circ L_1)(\mathbf{x})$，求等效单层的权重形状、偏置形状与两者的参数量对比。

#### 给定数值 (Given Values)

$$\mathbf{W}_1\ (2 \times 3),\quad \mathbf{b}_1\ (2 \times 1),\qquad \mathbf{W}_2\ (4 \times 2),\quad \mathbf{b}_2\ (4 \times 1)$$

数值验算（Step 6）取：

$$\mathbf{W}_1 = \begin{bmatrix} 1 & -1 & 0.5 \\ 0 & 1 & -1 \end{bmatrix},\ \mathbf{b}_1 = \begin{bmatrix} 0.5 \\ -0.5 \end{bmatrix},\quad \mathbf{W}_2 = \begin{bmatrix} 1 & 0 \\ 0 & 1 \\ 1 & -1 \\ 0.5 & 1 \end{bmatrix},\ \mathbf{b}_2 = \begin{bmatrix} 0.2 \\ -0.1 \\ 0 \\ 0.3 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的任务 | 数学操作 | 对应步骤 |
| --- | --- | --- |
| “追踪 $L_1$ 与 $L_2$ 的空间映射” | 核对 $\mathbb{R}^3 \xrightarrow{L_1} \mathbb{R}^2 \xrightarrow{L_2} \mathbb{R}^4$ 的内侧维度匹配 | Step 1–2 |
| “写出复合函数与等效单层” | 展开 $L_2(L_1(\mathbf{x}))$ 并核对 $\mathbf{W}'$、$\mathbf{b}'$ 的形状与秩 | Step 3–4，Step 6 |
| “对比两层与单层的参数量及有效自由度” | 比较 $20$ 个参数、单层 $16$ 个参数与实际有效自由度 $14$ | Step 5 |

#### 流水线与复合算子示意图 (Pipeline & Composition Diagram)

```text
Pipeline (left to right, 8 + 12 = 20 params):
+---------+   L1: W1(2x3), b1(2x1)   +---------+   L2: W2(4x2), b2(4x1)   +---------+
| x (3x1) |------------------------->| h (2x1) |------------------------->| z (4x1) |
+---------+        compress          +---------+          expand          +---------+

Equivalent single layer L2 o L1 (right-to-left product, 16 params, rank <= 2):
+---------+          W' = W2 W1 (4x3),  b' = W2 b1 + b2 (4x1)             +---------+
| x (3x1) |-------------------------------------------------------------->| z (4x1) |
+---------+                                                               +---------+
```

* 信号流从左向右完成 $\mathbb{R}^3 \to \mathbb{R}^2 \to \mathbb{R}^4$，而矩阵乘积按 $\mathbf{W}_2\mathbf{W}_1$ 从右向左消掉中间的维度 $2$；
* 合并后的 $\mathbf{W}'$ 虽然形状是 $4 \times 3$（普通满秩层最大秩为 $3$），但受中间瓶颈 $2$ 限制，$\operatorname{rank}(\mathbf{W}') \le 2$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 第 1 层 $L_1$（$\mathbb{R}^3 \to \mathbb{R}^2$ 压缩）**

$$\mathbf{h} = L_1(\mathbf{x}) = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1, \qquad (2 \times 3)(3 \times 1) + (2 \times 1) = (2 \times 1)$$

**Step 2: 第 2 层 $L_2$（$\mathbb{R}^2 \to \mathbb{R}^4$ 展开）**

$$\mathbf{z} = L_2(\mathbf{h}) = \mathbf{W}_2\mathbf{h} + \mathbf{b}_2, \qquad (4 \times 2)(2 \times 1) + (4 \times 1) = (4 \times 1)$$

**Step 3: 展开复合函数 $(L_2 \circ L_1)(\mathbf{x})$**

把 $\mathbf{h} = \mathbf{W}_1\mathbf{x} + \mathbf{b}_1$ 代入 $L_2$：

$$(L_2 \circ L_1)(\mathbf{x}) = \mathbf{W}_2(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2 = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$$

**Step 4: 等效单层的矩阵与偏置形状**

$$\mathbf{W}' = \mathbf{W}_2\mathbf{W}_1 \in \mathbb{R}^{4 \times 3} \quad\bigl((4 \times \mathbf{2})(\mathbf{2} \times 3) = 4 \times 3\bigr)$$

$$\mathbf{b}' = \mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2 \in \mathbb{R}^{4 \times 1} \quad\bigl((4 \times 2)(2 \times 1) + (4 \times 1) = 4 \times 1\bigr)$$

内侧维度 $2$ 在矩阵乘法中消去，但留下了秩上界 $\operatorname{rank}(\mathbf{W}') \le 2 < \min(4, 3) = 3$：输入侧至少有 $3 - 2 = 1$ 维零空间，输出侧则被困在 $\mathbb{R}^4$ 中的一张 $2$ 维仿射平面上（有 $4 - 2 = 2$ 个独立的左零约束）。

**Step 5: 参数量与有效自由度对比**

* **两层分开存**：$P_{L_1} = 2 \times 3 + 2 = 8$，$P_{L_2} = 4 \times 2 + 4 = 12$，合计 $8 + 12 = 20$ 个参数；
* **普通 $3 \to 4$ 单层**：$P_{\text{single}} = 4 \times 3 + 4 = 16$ 个参数（能表达任意秩 $\le 3$ 的 $4 \times 3$ 矩阵，有效自由度就是 $16$）；
* **两层复合的实际有效自由度**：按 [Problem 49](./49-stack-two-linear-layers.md) 概念入门 §3 的低秩自由度公式 $r(m + n - r) + m$（取 $r = 2, m = 4, n = 3$），只有 $2 \times (4 + 3 - 2) + 4 = 14$ 个有效自由度（$20 - 14 = 6$ 个参数冗余来自中间 $2 \times 2$ 可逆变换 $\mathbf{G}$ 与 $\mathbf{b}_1$ 的平移）。因此本题中无激活两层不仅比单层多占 $4$ 个参数，能表达的函数反而比单层少 $2$ 个自由度。

**Step 6（补充）: 齐次增广矩阵一次算出 $\mathbf{W}'$ 与 $\mathbf{b}'$**

把给定数值拼成 $5 \times 3$ 与 $3 \times 4$ 的齐次矩阵相乘：

$$\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1 = \begin{bmatrix} 1 & 0 & 0.2 \\ 0 & 1 & -0.1 \\ 1 & -1 & 0 \\ 0.5 & 1 & 0.3 \\ 0 & 0 & 1 \end{bmatrix}\begin{bmatrix} 1 & -1 & 0.5 & 0.5 \\ 0 & 1 & -1 & -0.5 \\ 0 & 0 & 0 & 1 \end{bmatrix} = \begin{bmatrix} 1 & -1 & 0.5 & 0.7 \\ 0 & 1 & -1 & -0.6 \\ 1 & -2 & 1.5 & 1.0 \\ 0.5 & 0.5 & -0.75 & 0.05 \\ 0 & 0 & 0 & 1 \end{bmatrix}$$

左上 $4 \times 3$ 块就是 $\mathbf{W}'$，第 $4$ 列前 $4$ 项就是 $\mathbf{b}' = [0.7, -0.6, 1.0, 0.05]^T$。代入 $\mathbf{x} = [2, 1, 0]^T$，逐层算得 $\mathbf{h} = [1.5, 0.5]^T \mapsto \mathbf{z} = [1.7, 0.4, 1.0, 1.55]^T$，与 $\mathbf{W}'\mathbf{x} + \mathbf{b}'$ 完全一致。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 插入 ReLU 后发生什么：四座局部线性腔室，以及输出子空间何时真正张满

把中间改写为带激活的复合 $(L_2 \circ \operatorname{ReLU} \circ L_1)(\mathbf{x}) = \mathbf{W}_2\operatorname{ReLU}(\mathbf{W}_1\mathbf{x} + \mathbf{b}_1) + \mathbf{b}_2$。第 $1$ 层的两个预激活分量 $h_1, h_2$ 按正负号给出门控向量 $\mathbf{g}(\mathbf{x}) = [\mathbf{1}[h_1 > 0],\ \mathbf{1}[h_2 > 0]]$，将输入空间 $\mathbb{R}^3$ 切成 **$4$ 个分段线性腔室 (Chambers)**，每个腔室内部各自拥有一个不同的等效 $4 \times 3$ 局部矩阵 $\mathbf{W}_{\text{eff}}(\mathbf{g}) = \mathbf{W}_2\operatorname{diag}(\mathbf{g})\mathbf{W}_1$：

| 腔室符号 $(h_1, h_2)$ | 代表输入 $\mathbf{x}$ | 门控 $\mathbf{g}$ | 局部有效矩阵 $\mathbf{W}_{\text{eff}}(\mathbf{g})$ | 局部矩阵的秩 |
| --- | --- | --- | --- | --- |
| $(+, +)$ | $[2, 1, 0]^T$ | $[1, 1]$ | $\mathbf{W}_2\mathbf{W}_1$（两路全开） | $2$ |
| $(+, -)$ | $[2, 0, 1]^T$ | $[1, 0]$ | $\mathbf{W}_{2,:,1}\mathbf{W}_{1,1,:}$（仅第 $1$ 个隐藏单元工作） | $1$ |
| $(-, +)$ | $[0, 2, 0]^T$ | $[0, 1]$ | $\mathbf{W}_{2,:,2}\mathbf{W}_{1,2,:}$（仅第 $2$ 个隐藏单元工作） | $1$ |
| $(-, -)$ | $[-1, 0, 0]^T$ | $[0, 0]$ | $\mathbf{0}_{4\times 3}$（两路全关，输出恒为 $\mathbf{b}_2$） | $0$ |

没有单个 $4 \times 3$ 矩阵能同时扮演这 $4$ 个不同秩的矩阵，所以线性坍塌被彻底打断（其他非线性部件如 LayerNorm、门控同样能打断坍塌，见 [Problem 49](./49-stack-two-linear-layers.md) AI 拓展 §3）。

**但还要注意一个更深层的几何事实**：如果只在 $L_1$ 和 $L_2$ **中间**加一次 ReLU，而 $L_2$ 的末尾不加激活，那么对所有输入 $\mathbf{x}$，$\mathbf{z} - \mathbf{b}_2 = \mathbf{W}_2\mathbf{a}_1$ 依然只是 $\mathbf{W}_2$ 两列的线性组合——所有输出在 $\mathbb{R}^4$ 里张成的子空间维数**仍然是 $2$**，并没有填满 $4$ 维空间。只有当 $L_2$ 的输出后面**再经过一层非线性激活**（如 $\operatorname{ReLU}(L_2(\operatorname{ReLU}(L_1(\mathbf{x}))))$），那张 $2$ 维折面在 $\mathbb{R}^4$ 坐标平面处再次折弯，全体输出张成的线性包才会扩展到满 $4$ 维（尽管流形本身的内在自由度仍不超过中间瓶颈的 $2$ 维）。

### 2. 结构重参数化：训练时故意多用参数，推理时无损合并回一层

既然 $20$ 个参数的无激活两层等价于 $16$ 个参数的单层，那有没有工程场景**故意**在训练时保留更多参数的无激活分支、推理时再把它们合并成单层？有，这称为**结构重参数化 (Structural Reparameterization)**：

* **LoRA 部署合并**：微调时在原权重 $\mathbf{W}_0 \in \mathbb{R}^{m \times n}$ 旁并联低秩分支 $\mathbf{B}\mathbf{A}$，推理前算一次 $\mathbf{W}_{\text{merged}} = \mathbf{W}_0 + \mathbf{B}\mathbf{A}$ 写回原层，线上推理延迟与原单层完全一致（[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §2）；
* **卷积与 BatchNorm / 多分支融合（如 RepVGG）**：训练时并联 $3 \times 3$ 卷积、$1 \times 1$ 卷积、恒等残差与 BatchNorm（改变训练动力学使优化更容易，见 [Problem 49](./49-stack-two-linear-layers.md) AI 拓展 §2）；因为推理态的 BatchNorm 和并联分支之间没有非线性激活，部署时通过齐次合并全部折算成**单个** $3 \times 3$ 卷积核与单个偏置，训练享有多分支收益而推理零额外开销。

### 3. 代码实现与数值细节

```python
import numpy as np

W1 = np.array([[1.0, -1.0,  0.5],
               [0.0,  1.0, -1.0]])
b1 = np.array([0.5, -0.5])
W2 = np.array([[1.0,  0.0],
               [0.0,  1.0],
               [1.0, -1.0],
               [0.5,  1.0]])
b2 = np.array([0.2, -0.1, 0.0, 0.3])

# Step 6：齐次增广矩阵一次相乘同时得到 W' 和 b'
L1_aug = np.block([[W1, b1[:, None]], [np.zeros((1, 3)), np.ones((1, 1))]])
L2_aug = np.block([[W2, b2[:, None]], [np.zeros((1, 2)), np.ones((1, 1))]])
Lp_aug = L2_aug @ L1_aug
Wp, bp = Lp_aug[:4, :3], Lp_aug[:4, 3]
x = np.array([2.0, 1.0, 0.0])
print(np.round(W2 @ (W1 @ x + b1) + b2, 4).tolist(), np.round(Wp @ x + bp, 4).tolist())
# [1.7, 0.4, 1.0, 1.55] [1.7, 0.4, 1.0, 1.55]

# AI 拓展 §1：四个 ReLU 腔室的局部矩阵秩分别为 2, 1, 1, 0
pts = [[2.0, 1.0, 0.0], [2.0, 0.0, 1.0], [0.0, 2.0, 0.0], [-1.0, 0.0, 0.0]]
ranks = [int(np.linalg.matrix_rank(W2 @ np.diag((W1 @ p + b1) > 0) @ W1)) for p in pts]
print(ranks)                                    # [2, 1, 1, 0]

# 只在中间加 ReLU 时输出偏移仍困在 2 维平面，输出端再加 ReLU 后线性张成升至 4 维
rng = np.random.default_rng(42)
X_rand = rng.standard_normal((50, 3))
Y_mid = np.maximum(X_rand @ W1.T + b1, 0.0) @ W2.T
Y_both = np.maximum(Y_mid + b2, 0.0)
print(int(np.linalg.matrix_rank(Y_mid)), int(np.linalg.matrix_rank(Y_both)))   # 2 4
```

在 PyTorch 中把两层 `nn.Sequential(L1, L2)` 无损重参数化合并进单个 `nn.Linear(3, 4)`：

```python
import torch
import torch.nn as nn

L1, L2 = nn.Linear(3, 2), nn.Linear(2, 4)
merged = nn.Linear(3, 4)
with torch.no_grad():
    merged.weight.copy_(L2.weight @ L1.weight)                  # (4, 2) @ (2, 3) -> (4, 3)
    merged.bias.copy_(L2.weight @ L1.bias + L2.bias)            # (4,)

X_t = torch.randn(5, 3)
print(torch.allclose(L2(L1(X_t)), merged(X_t), atol=1e-6))      # True
```

### 4. 常见误区 (Common Pitfalls)

* **把复合顺序写反成 $\mathbf{W}_1\mathbf{W}_2$**：流水线图上 $L_1$ 在左、$L_2$ 在右，但列向量复合 $(L_2 \circ L_1)(\mathbf{x}) = L_2(L_1(\mathbf{x}))$ 必须写成 $\mathbf{W}_2\mathbf{W}_1$（$(4 \times 2)(2 \times 3) = 4 \times 3$）；写成 $\mathbf{W}_1\mathbf{W}_2$ 会变成 $(2 \times 3)(4 \times 2)$，内侧 $3 \ne 4$ 直接维度不匹配（概念入门 §1）。
* **合并偏置时漏乘 $\mathbf{W}_2$，写成 $\mathbf{b}_1 + \mathbf{b}_2$**：$\mathbf{b}_1 \in \mathbb{R}^2$ 与 $\mathbf{b}_2 \in \mathbb{R}^4$ 甚至不在同一个维度空间里，连相加都无法进行；第 $1$ 层的偏置必须先经过第 $2$ 层权重映射为 $\mathbf{W}_2\mathbf{b}_1 \in \mathbb{R}^4$ 才能与 $\mathbf{b}_2$ 相加（Step 3–4）。
* **以为“无激活的两层参数量总是多于等效单层”**：只有当中间维度 $k > \frac{mn}{m + n + 1}$ 时才费参（本题 $2 > 1.5$）；当 $m, n$ 很大且 $k \ll \min(m, n)$ 时，无激活两层正是大幅省参与省算力的低秩分解结构（概念入门 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **对 $L_1 : \mathbb{R}^3 \to \mathbb{R}^2$ 与 $L_2 : \mathbb{R}^2 \to \mathbb{R}^4$，无激活复合 $(L_2 \circ L_1)(\mathbf{x}) = (\mathbf{W}_2\mathbf{W}_1)\mathbf{x} + (\mathbf{W}_2\mathbf{b}_1 + \mathbf{b}_2)$ 等价于单个 $4 \times 3$ 权重加 $4 \times 1$ 偏置（齐次坐标下即单次乘法 $\tilde{\mathbf{L}}_2\tilde{\mathbf{L}}_1$）；本题两层共 $20$ 个参数、等效单层 $16$ 个参数，而受 $\operatorname{rank}(\mathbf{W}') \le 2$ 限制实际有效自由度只有 $14$。**
>
> 两层参数多于单层只发生在 $k > \frac{mn}{m + n + 1}$ 时，高维窄瓶颈下反而大幅省参（或用于训练期结构重参数化、推理期合并回一层）。要让深度突破单个仿射映射的表达上限，层间必须引入非线性：在 $L_1, L_2$ 之间插入 ReLU 会把输入空间切成 $4$ 个不同局部矩阵的分段线性腔室，输出端再接非线性才能使表示张满整个 $\mathbb{R}^4$。
