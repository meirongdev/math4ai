# 权重矩阵的转置：行列互换与反向传播 (Transpose a Weight Matrix)

[Problem 31](./31-multiply-2x2-matrices.md)–[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 已经多次用到**转置 (Transpose)** $\mathbf{W}^T$：把“权重在左 $\mathbf{W}\mathbf{x}$”换成“输入在左 $\mathbf{X}\mathbf{W}^T$”，或在注意力中计算 $\mathbf{Q}\mathbf{K}^T$，都是把矩阵的行和列对调。本篇算一次转置，并看它在反向传播、推荐系统和权重绑定中的作用。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 怎么理解转置：不只是“翻个面”，更是“换视角读表”和“接口适配器”

把矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 的第 $i$ 行、第 $j$ 列元素搬到新矩阵的第 $j$ 行、第 $i$ 列，就得到转置 $\mathbf{W}^T \in \mathbb{R}^{n \times m}$：

$$(\mathbf{W}^T)_{ji} = W_{ij}$$

几何上，这是沿主对角线翻折（$2 \times 3$ 躺着的长方形翻成 $3 \times 2$ 站着的）。还有两种更有用的理解方式：

1. **换个视角读同一张表（按输出查输入 $\leftrightarrow$ 按输入查输出）**：
   $W_{ij}$ 记录“输入 $j$ 对输出 $i$ 的权重”。$\mathbf{W}$ 的每一行是一个输出神经元，读的是“神经元 $i$ 看重哪些输入”；**转置成 $\mathbf{W}^T$** 后数据没变，只是按行读“输入特征 $j$ 影响了哪些输出”。就像同一张订单表，原表按用户列出买了哪些商品，转置后按商品列出卖给了哪些用户。
2. **让矩阵乘法对齐的“接口适配器”**：
   矩阵乘法是“左边的行 $\times$ 右边的列”。注意力里 $\mathbf{Q}$ 与 $\mathbf{K}$ 都是“每行一个词”，批输入 $\mathbf{X}$ 与 PyTorch 权重 $\mathbf{W}$ 也都按行存，直接乘内侧对不上；**转置把右边的行“竖成列”**，于是有 `Q @ K.T` 和 `X @ W.T`。

转置有三条最常用的基本性质：
1. **转置两次回到自身（对合性）**：$(\mathbf{W}^T)^T = \mathbf{W}$（Step 6）。
2. **加法的转置直接拆开**：$(\mathbf{A} + \mathbf{B})^T = \mathbf{A}^T + \mathbf{B}^T$。
3. **乘积的转置必须反序**：$(\mathbf{A}\mathbf{B})^T = \mathbf{B}^T\mathbf{A}^T$（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §1）。

### 2. 为什么反向传播一定要用 $\mathbf{W}^T$？

在前向传播中，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 用 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$ 把 $3$ 维输入 $\mathbf{x}$ 汇总送到 $2$ 维输出 $\mathbf{z} = \mathbf{W}\mathbf{x}$；训练时的**反向传播**（完整原理见 [反向传播入门](../ai-primers/backpropagation.md)）则要把末端损失 $L$ 对 $\mathbf{z}$ 的误差梯度 $\boldsymbol{\delta}_{\mathbf{z}} = \frac{\partial L}{\partial \mathbf{z}} \in \mathbb{R}^{2 \times 1}$ 倒着送回输入层：

```text
Forward:   x     (3)  ---[ W   (2 x 3) ]-->  z     (2)
Backward:  dL/dx (3)  <--[ W^T (3 x 2) ]---  dL/dz (2)
```

* 前向：乘 $\mathbf{W}$，把 $3$ 个输入按行汇总给 $2$ 个输出；
* 反向：乘 $\mathbf{W}^T$，把 $2$ 个输出的误差按原来的权重分摊回 $3$ 个输入。

直觉是：**前向时哪条连线把信号送给了哪些输出，反向就沿同一张连线图、按相同的权重把责任收回来**。以第 $1$ 个输入 $x_1$ 为例，它以权重 $W_{11} = 1$ 连向 $z_1$、以权重 $W_{21} = 4$ 连向 $z_2$，因此链式法则给出：

$$\frac{\partial L}{\partial x_1} = W_{11}\frac{\partial L}{\partial z_1} + W_{21}\frac{\partial L}{\partial z_2} = 1 \cdot \delta_{z,1} + 4 \cdot \delta_{z,2}$$

这正好是 **$\mathbf{W}$ 的第 $1$ 列**（也就是 **$\mathbf{W}^T$ 的第 $1$ 行** $[1, 4]$）与 $\boldsymbol{\delta}_{\mathbf{z}}$ 的点积。把 $x_1, x_2, x_3$ 排在一起，就得到：

$$\frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^T \boldsymbol{\delta}_{\mathbf{z}}$$

形状也对得上：把 $2 \times 1$ 的误差变成 $3 \times 1$，左乘的矩阵必须是 $3 \times 2$。但形状只是必要条件（任何 $3 \times 2$ 矩阵都满足），确定它是 $\mathbf{W}^T$ 的是上面的链式法则。

---

## 数学符号说明 (Notation)

- **原矩阵与转置矩阵**: $\mathbf{W} \in \mathbb{R}^{m \times n}$，转置记作 $\mathbf{W}^T \in \mathbb{R}^{n \times m}$，满足 $(\mathbf{W}^T)_{ji} = W_{ij}$（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)，[Problem 31](./31-multiply-2x2-matrices.md)）
- **对合性 (Involution)**: $(\mathbf{W}^T)^T = \mathbf{W}$
- **对称矩阵 (Symmetric Matrix)**: 满足 $\mathbf{A}^T = \mathbf{A}$ 的方阵
- **损失对输入与输出的梯度**: $\boldsymbol{\delta}_{\mathbf{z}} = \dfrac{\partial L}{\partial \mathbf{z}}$、$\boldsymbol{\delta}_{\mathbf{x}} = \dfrac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$

---

## 实践练习 (Problem 35)

### 对权重矩阵做转置 (Transpose a Weight Matrix)

**难度等级**: Beginner (初学者)  
**核心概念**: 行列互换，反向传播的核心基础 (Swapping rows and columns, essential for backpropagation)

#### 问题描述 (Problem Statement)

给定 $2 \times 3$ 权重矩阵 $\mathbf{W} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$，通过行列互换计算它的转置 $\mathbf{W}^T$，并验证 $(\mathbf{W}^T)^T = \mathbf{W}$。

#### 给定数值 (Given Values)

$$\mathbf{W} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} \in \mathbb{R}^{2 \times 3}$$

代码列表形式为 `W = [[1, 2, 3], [4, 5, 6]]`。

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “计算转置 $\mathbf{W}^T$” | 对每个元素执行 $(\mathbf{W}^T)_{ji} = W_{ij}$ | 把 $\mathbf{W}$ 的两行依次写成新矩阵的两列（Step 1–4） |
| “验证 $(\mathbf{W}^T)^T = \mathbf{W}$” | 确认形状从 $2 \times 3 \to 3 \times 2 \to 2 \times 3$ 还原 | 把 $\mathbf{W}^T$ 的三行重新立成三列，逐项核对（Step 5–6） |

#### 转置示意图 (Transpose Diagram)

```text
W (2 x 3)                      W^T (3 x 2)
row 1: [ 1  2  3 ]  ------->   [ 1  4 ]
row 2: [ 4  5  6 ]  ------->   [ 2  5 ]
                               [ 3  6 ]
                                 ^  ^
                                 |  +-- col 2
                                 +----- col 1
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出转置的元素对应规则**

$$(\mathbf{W}^T)_{ij} = W_{ji}$$

即新矩阵第 $i$ 行第 $j$ 列的数，来自原矩阵第 $j$ 行第 $i$ 列的数（例如 $(\mathbf{W}^T)_{31} = W_{13} = 3$，$(\mathbf{W}^T)_{12} = W_{21} = 4$）。

**Step 2: 把 $\mathbf{W}$ 的第 $1$ 行变成 $\mathbf{W}^T$ 的第 $1$ 列**

$$\mathbf{W}_{1,:} = [1,\ 2,\ 3] \quad\longrightarrow\quad (\mathbf{W}^T)_{:,1} = \begin{bmatrix} 1 \\ 2 \\ 3 \end{bmatrix}$$

**Step 3: 把 $\mathbf{W}$ 的第 $2$ 行变成 $\mathbf{W}^T$ 的第 $2$ 列**

$$\mathbf{W}_{2,:} = [4,\ 5,\ 6] \quad\longrightarrow\quad (\mathbf{W}^T)_{:,2} = \begin{bmatrix} 4 \\ 5 \\ 6 \end{bmatrix}$$

**Step 4: 拼出转置矩阵 $\mathbf{W}^T$**

$$\mathbf{W}^T = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$$

代码列表形式为 `[[1, 4], [2, 5], [3, 6]]`。

**Step 5: 检查形状变化**

转置把行数和列数对调：

$$(2 \times 3) \;\longrightarrow\; (3 \times 2)$$

**Step 6: 验证 $(\mathbf{W}^T)^T = \mathbf{W}$**

对 $\mathbf{W}^T$ 再做一次同样的操作——把它的三行 $[1, 4]$、$[2, 5]$、$[3, 6]$ 分别立成三列：

$$(\mathbf{W}^T)^T = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix} = \mathbf{W} \;\checkmark$$

形状从 $(3 \times 2)$ 变回 $(2 \times 3)$，所有元素回到原位。

**Step 7（补充）: 走一遍微缩版前向 + 反向传播**

取输入 $\mathbf{x} = [1, 0, -1]^T$，先做前向传播 $\mathbf{z} = \mathbf{W}\mathbf{x}$：

$$\mathbf{z} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}\begin{bmatrix} 1 \\ 0 \\ -1 \end{bmatrix} = \begin{bmatrix} -2 \\ -2 \end{bmatrix}$$

假设上游传回误差梯度 $\boldsymbol{\delta}_{\mathbf{z}} = [0.5,\ -1.0]^T$，利用 $\mathbf{W}^T$ 把误差传回输入层：

$$\boldsymbol{\delta}_{\mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}\begin{bmatrix} 0.5 \\ -1.0 \end{bmatrix} = \begin{bmatrix} 0.5 - 4.0 \\ 1.0 - 5.0 \\ 1.5 - 6.0 \end{bmatrix} = \begin{bmatrix} -3.5 \\ -4.0 \\ -4.5 \end{bmatrix}$$

同时，算权重自身的梯度用到输入的转置 $\mathbf{x}^T$（外积），形状恰好与 $\mathbf{W}$ 一致（$2 \times 3$）：

$$\frac{\partial L}{\partial \mathbf{W}} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T = \begin{bmatrix} 0.5 \\ -1.0 \end{bmatrix}\begin{bmatrix} 1 & 0 & -1 \end{bmatrix} = \begin{bmatrix} 0.5 & 0 & -0.5 \\ -1.0 & 0 & 1.0 \end{bmatrix}$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 框架约定对照：为什么 `nn.Linear` 前向用了 $\mathbf{W}^T$，反向反而用 $\mathbf{W}$？

数学列约定写 $\mathbf{z} = \mathbf{W}\mathbf{x}$，所以反向传给输入用 $\mathbf{W}^T$。但在 PyTorch `nn.Linear(3, 2)` 等批优先框架里，样本按行排在左边 $\mathbf{X} \in \mathbb{R}^{N \times 3}$，而 `weight` 仍存成 $(2 \times 3)$ 的 $\mathbf{W}$（各框架的权重布局见 [Problem 39](./39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1），因此前向与反向用到的矩阵正好对调：前向乘 $\mathbf{W}^T$，误差传回输入时乘 $\mathbf{W}$：

| 传播阶段 | 数学列约定（$\mathbf{z} = \mathbf{W}\mathbf{x}$） | PyTorch 批约定（$\mathbf{Z} = \mathbf{X}\mathbf{W}^T$） |
| --- | --- | --- |
| 前向计算 | $\mathbf{W}\mathbf{x}$ | $\mathbf{X}\mathbf{W}^T$（已经转置了一次） |
| 误差传回输入 | $\boldsymbol{\delta}_{\mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$ | $\mathbf{G}_{\mathbf{X}} = \mathbf{G}_{\mathbf{Z}}\big(\mathbf{W}^T\big)^T = \mathbf{G}_{\mathbf{Z}}\mathbf{W}$ |
| 算权重梯度 | $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$ | $\mathbf{G}_{\mathbf{W}} = \mathbf{G}_{\mathbf{Z}}^T\mathbf{X}$（转置输出梯度） |

因为 $(\mathbf{W}^T)^T = \mathbf{W}$，当框架在前向先用了 $\mathbf{W}^T$，反向传回输入就恰好用回原矩阵 $\mathbf{W}$。另注意真实网络的反向传播不只乘权重转置，层间还必须**逐元素乘上激活函数导数** $\odot \sigma'(\mathbf{z})$（见 [反向传播入门](../ai-primers/backpropagation.md)）。

### 2. 算法底层如何实现转置：零拷贝步幅、分块搬运与 GEMM 融合

代码里的 `.T` 按“要不要真正搬动内存”分三种实现：

**① 逻辑视图转置（NumPy / PyTorch `.T` 的默认做法）—— $O(1)$ 零拷贝**

`W` 的 $6$ 个数在行优先内存里其实是连成一排的：

```text
Memory:       [  1  |  2  |  3  |  4  |  5  |  6  ]   (6 numbers, row-major)
Index:           0     1     2     3     4     5

W (2 x 3):    stride = (3, 1)   row step = 3, col step = 1  -> [[1,2,3], [4,5,6]]
W.T (3 x 2):  stride = (1, 3)   row step = 1, col step = 3  -> [[1,4], [2,5], [3,6]]
reshape(3,2): stride = (2, 1)   slice by 2 in memory        -> [[1,2], [3,4], [5,6]]
```

* `W.T` **一个字节也不复制**，只把形状改为 `(3, 2)`、把**步幅 (Stride)**（沿某维走一步跨过的元素数）从 `(3, 1)` 改成 `(1, 3)`（按 `float64` 的 8 字节计即 `(24, 8)` 变 `(8, 24)`）。
* 代价是 `W.T` 不再行优先连续。PyTorch 的 `.view(...)` 只能在不搬动内存的前提下重新解释形状，所以把转置后被交换过的两个轴合并（如把 `W.T` 展平成 `(6,)`）时 `.view` 会报错，须改用 `.reshape(...)` 或先 `.contiguous()`；只拆分某一轴或插入长度为 $1$ 的轴仍可 `.view`。

**② 物理重排转置（如 `.contiguous()` 触发真实搬运）—— 分块（Tiling）防 Cache Miss**

* 朴素二重循环 `B[j][i] = A[i][j]` 写 `B` 按行连续，读 `A` 却按列大跨步跳跃，大矩阵下会大量 Cache Miss。
* **分块转置 (Tiled Transpose)** 把矩阵切成能放进 L1 Cache 或 GPU 共享内存的小块（如 $32 \times 32$），整块连续读入、在片上换好行列，再连续写回（分块的一般原理见 [Problem 43](./43-block-matrix-multiplication.md)）。

**③ 矩阵乘法直接融合（BLAS / cuBLAS GEMM `transB=True`）—— 根本不单独转置**

* 计算 `X @ W.T` 或 `Q @ K.T` 时，底层**不先造出转置矩阵**，而是把 `transB=True` 传给 GEMM 内核，载入数据小块时直接按转置后的索引读取，省掉一整次读写全矩阵。

### 3. 三维以上张量的陷阱：`.T` vs. `.transpose(-2, -1)`

在 Transformer 注意力（如形状 `(B, H, T, d_k)` 的 $\mathbf{K}$）中计算 $\mathbf{Q}\mathbf{K}^T$（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)）：

* **`.T` 会把所有维度整个倒序**：`(B, H, T, d_k)` 经 `.T` 会变成 `(d_k, T, H, B)`，把批维度与头维度全部翻乱（新版本 PyTorch 对 3D+ 张量用 `.T` 会警告或报错）。
* 正确写法是只交换最后两个矩阵维度：**`K.transpose(-2, -1)`**（或 `K.mT`），只把 `(T, d_k)` 变成 `(d_k, T)`，保留 `(B, H)` 不动。

### 4. 实际业务与大模型里的两类应用

1. **推荐系统与数据分析中的“双面相似度”：$\mathbf{R}\mathbf{R}^T$ vs. $\mathbf{R}^T\mathbf{R}$**
   矩形矩阵 $\mathbf{R}$ 不能自己乘自己（[Problem 33](./33-identify-valid-vs-invalid-matrix-shapes.md)），但乘以自己的转置总是合法，且结果是**对称矩阵 (Symmetric Matrix)**（$\mathbf{S}^T = \mathbf{S}$）。例如 $\mathbf{R} = \begin{bmatrix} 5 & 1 & 0 \\ 4 & 0 & 1 \end{bmatrix}$ 是“$2$ 个用户 $\times$ $3$ 件商品”的评分表：
   * **$\mathbf{R}\mathbf{R}^T = \begin{bmatrix} 26 & 20 \\ 20 & 17 \end{bmatrix}$**（$2 \times 2$）：行与行做点积，算出**用户与用户的相似度**（两位用户都在第 $1$ 件商品打了高分，相似度 $20$）；
   * **$\mathbf{R}^T\mathbf{R} = \begin{bmatrix} 41 & 5 & 4 \\ 5 & 1 & 0 \\ 4 & 0 & 1 \end{bmatrix}$**（$3 \times 3$）：列与列做点积，算出**商品与商品的共现/相似度**（商品 $1$ 和 $2$ 有共同用户 $5$ 分，商品 $2$ 和 $3$ 毫无交集为 $0$）。
   同一个原理在特征工程里是协方差矩阵 $\frac{1}{N}\mathbf{X}^T\mathbf{X}$（$\mathbf{X}$ 须先按列减去各特征的均值；不中心化时得到的是二阶矩矩阵），在 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) 里是格拉姆矩阵，在正则化里是正交惩罚项 $\lVert\mathbf{W}\mathbf{W}^T - \mathbf{I}\rVert_F^2$。

2. **大模型里的权重绑定（Weight Tying）**
   GPT 等语言模型在输入端有一张词嵌入矩阵 $\mathbf{E} \in \mathbb{R}^{V \times d}$（$V$ 为词表大小，如 $50{,}000$；第 $k$ 行是第 $k$ 个词的向量）。末端把隐藏向量 $\mathbf{h} \in \mathbb{R}^d$ 映射回 $V$ 个词的 logits 时，许多模型**不另开一张权重**，而是用同一张表的转置 $\mathbf{E}^T \in \mathbb{R}^{d \times V}$：它的第 $k$ 列还是第 $k$ 个词的向量，与 $\mathbf{h}$ 做点积。这省掉数千万到上亿参数，并让“词的意思”和“词的预测”共用同一个向量空间。

### 5. 代码实现与数值细节

```python
import numpy as np

W = np.array([[1, 2, 3],
              [4, 5, 6]], dtype=float)   # (2, 3)

WT = W.T                                 # (3, 2): [[1, 4], [2, 5], [3, 6]]
assert np.array_equal(WT.T, W)           # 验证 (W^T)^T == W

# 1. 零拷贝步幅验证
print("共享内存:", np.shares_memory(W, WT))                # True
print("W strides:", W.strides, "WT strides:", WT.strides)  # (24, 8) -> (8, 24)
print("错把 reshape 当转置:\n", W.reshape(3, 2))           # [[1,2],[3,4],[5,6]] != W^T

# 2. 反向传播验证：z = W @ x -> delta_x = W.T @ delta_z
x = np.array([1.0, 0.0, -1.0])
delta_z = np.array([0.5, -1.0])
print("delta_x:", WT @ delta_z)                            # [-3.5, -4.0, -4.5]
print("grad_W:\n", np.outer(delta_z, x))

# 3. 推荐评分矩阵：用户-用户相似度 vs. 商品-商品相似度
R = np.array([[5, 1, 0],
              [4, 0, 1]])
print("用户相似度 R @ R.T:\n", R @ R.T)                    # [[26, 20], [20, 17]]
print("商品相似度 R.T @ R:\n", R.T @ R)                    # 3x3 对称矩阵
```

### 6. 常见误区 (Common Pitfalls)

* **把 `reshape(3, 2)` 当成转置**：`reshape` 按一维内存顺序硬切，得 `[[1,2],[3,4],[5,6]]`；转置互换行列索引，得 `[[1,4],[2,5],[3,6]]`（AI 拓展 §2 的内存图）。
* **以为反向传播永远只乘 `W.T`**：`nn.Linear` 前向已算了 `X @ W.T`，反向传给输入用的是 `W`；层间还要乘激活函数的导数（AI 拓展 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **对 $\mathbf{W} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$（$2 \times 3$）做转置，行列对调得到 $\mathbf{W}^T = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}$（$3 \times 2$），再转置一次又回到 $(\mathbf{W}^T)^T = \mathbf{W}$。**
>
> 转置不改数据，只换一个方向读同一张权重表，所以反向传播用它把误差按原来的权重分摊回输入：列约定下 $\boldsymbol{\delta}_{\mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}}$（Step 7 得 $[-3.5, -4.0, -4.5]^T$），PyTorch 的批约定前向已乘 `W.T`，反向则乘回 `W`，层间还要乘激活函数导数。代码里 `.T` 通常只是零拷贝的步幅视图，高维张量要用 `.transpose(-2, -1)`。
