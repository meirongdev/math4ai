# 稀疏矩阵与零权重：剪枝后的算力计数与存储现实 (Sparse Matrix — Zero Weights: Operation Counting and Storage Reality After Pruning)

[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md) 说明了 L1 正则化如何把不重要的权重压成 $0$，[Problem 37](./37-matrix-times-a-zero-vector.md) 分析了输入为零向量时的信息湮灭，[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md) 演示了删掉整行整列的结构化剪枝。本篇聚焦**非结构化稀疏权重矩阵 (Sparse Weight Matrix)**：把一个 $3 \times 3$ 稠密矩阵中的 $5$ 个权重剪成 $0$、只留 $4$ 个非零值，究竟能省下多少次乘法与加法？

表面看，乘法次数从 $9$ 次降到 $4$ 次，理论乘算量缩小到原来的 $4/9$（减少了 $55.6\%$）；但在真实 GPU 部署中，**把矩阵元素置零本身并不自动省下显存或跑得更快**。如果仍然用普通稠密数组存这 $9$ 个数，硬件依然会全量读写并乘以 $0$；如果改用压缩稀疏行（CSR）格式去省去零元素，索引开销又要求稀疏度足够高才划算，还会破坏 Tensor Core 所需的连续分块布局。只有看清“理论算术减少”“压缩存储盈亏平衡”与“硬件稀疏格式（如 2:4 半结构化稀疏与结构化剪枝）”之间的差距，才能把剪枝真正变成推理加速。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 稀疏度、非零元数 $\operatorname{nnz}$ 与精确算术计数

设权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$ 中非零元素的个数为 $\operatorname{nnz}(\mathbf{W})$（即按元素展平后的 $L_0$“范数”，见 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)），则矩阵的**稀疏度 (Sparsity)** 与**稠密度 (Density)** 定义为：

$$\text{Sparsity} = 1 - \frac{\operatorname{nnz}(\mathbf{W})}{mn} = \frac{\text{零元素个数}}{mn}, \qquad \text{Density} = \frac{\operatorname{nnz}(\mathbf{W})}{mn}$$

用 $\mathbf{W}$ 乘以列向量 $\mathbf{x} \in \mathbb{R}^{n \times 1}$ 时，如果跳过所有值为 $0$ 的乘法项 $0 \cdot x_j = 0$：

* **所需乘法次数**恰好等于非零元素个数 $\operatorname{nnz}(\mathbf{W})$；
* **所需加法次数**不仅取决于 $\operatorname{nnz}$，还取决于有多少个**非空行**（至少包含 $1$ 个非零元素的行数，记为 $r_{\text{nz}} \le m$）：第 $i$ 行有 $k_i \ge 1$ 个非零元时，只需做 $k_i - 1$ 次加法（若某行只有 $1$ 个非零元，做 $0$ 次加法；若某行全为 $0$，乘法和加法都是 $0$ 次），因此总加法次数为：
  $$\text{加法次数} = \sum_{k_i \ge 1} (k_i - 1) = \operatorname{nnz}(\mathbf{W}) - r_{\text{nz}}$$

对于 $3 \times 3$ 矩阵、$\operatorname{nnz} = 4$：若 $3$ 行都有非零元（如每行非零个数为 $2, 1, 1$），只需要 $4 - 3 = 1$ 次加法；若有一行全被剪空（如 $3, 1, 0$ 或 $2, 2, 0$），则只需要 $4 - 2 = 2$ 次加法——无论哪种排布，都远少于稠密矩阵的 $3 \times (3 - 1) = 6$ 次加法。

### 2. 为什么“置零”不等于“自动变小、变快”？CSR 存储的盈亏线

把矩阵里的数字改成 `0.0` 后，想真正跳过零乘法并省内存，就不能再用普通二维数组存储，必须改用专门的稀疏格式，最经典的是 **压缩稀疏行 (Compressed Sparse Row, CSR)**：

1. `values`：按行扫描，只存所有非零权重的值（长度 $\operatorname{nnz}$）；
2. `col_indices`：记录每个非零权重所在的列号（长度 $\operatorname{nnz}$）；
3. `row_ptr`：记录每一行在 `values` 中的起止下标（长度 $m + 1$）。

问题在于**索引本身也要占字节**：
* 对本文 $3 \times 3$（$\operatorname{nnz}=4$）的小矩阵：普通 `float32` 稠密存 $9 \times 4 = 36$ 字节；而 CSR 要存 $4$ 个 `float32` 值 $+ 4$ 个 `int32` 列号 $+ 4$ 个 `int32` 行指针 $= 48$ 字节——**CSR 反而比稠密矩阵多占 $33\%$ 空间**！
* 就算放大到 $4096 \times 4096$ 的权重矩阵（`float32` 稠密占 $64.0\text{ MiB}$）：每个非零元需存 `4B 值 + 4B 索引 = 8B`，因此直到稀疏度超过 $50\%$ 才刚刚打平；如果是大模型常用的 `float16 / bfloat16`（值占 $2\text{ B}$、索引占 $4\text{ B}$，共 $6\text{ B}$），稀疏度甚至必须**超过 $66.7\%$**，CSR 才开始比稠密矩阵更省空间！

### 3. 三种剪枝路线的工程对比

| 稀疏类型 | 形态特征 | 典型存储方式 | 对 GPU 实际推理速度的影响 |
| --- | --- | --- | --- |
| **非结构化剪枝 (Unstructured)** | 任意零散位置置零（如本题 $5/9$） | 稠密掩码（不省空间）或 CSR / COO | 稀疏度低于 $\sim 80\text{–}95\%$ 时因索引跳转与破坏分块，在 GPU 上往往**不升反降** |
| **半结构化剪枝 (2:4 Structured)** | 每连续 $4$ 个权重至多留 $2$ 个非零（严格 $50\%$ 稀疏） | 压缩值 + 每元素 $2$ bit 位掩码 | 规整且能直接喂进 Ampere 及以上架构 Tensor Core，理论算力翻倍（实测常得 $1.3\text{–}1.7\times$） |
| **结构化剪枝 (Structured)**（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)） | 整行、整列、整头或整通道删除 | **直接变成更小的稠密矩阵** | 无任何稀疏索引开销，参数量、显存和实际耗时**同步成比例下降** |

---

## 数学符号说明 (Notation)

- **稠密权重矩阵与稀疏权重矩阵**: $\mathbf{W}_{\text{dense}},\ \mathbf{W}_{\text{sparse}} \in \mathbb{R}^{3 \times 3}$
- **非零元素个数 (Number of Non-zeros)**: $\operatorname{nnz}(\mathbf{W})$，即非零权重的个数（[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md) 的 $L_0$“范数”）
- **非空行数**: $r_{\text{nz}}$，矩阵中至少含有一个非零权重的行数；稀疏矩阵向量乘 $\mathbf{W}\mathbf{x}$ 需要 $\operatorname{nnz}$ 次乘法和 $\operatorname{nnz} - r_{\text{nz}}$ 次加法
- **稀疏度 (Sparsity)**: $1 - \operatorname{nnz}(\mathbf{W})/(mn)$，零元素占总元素数的比例

---

## 实践练习 (Problem 44)

### 稀疏矩阵与零权重 (Sparse Matrix — Zero Weights)

**难度等级**: Intermediate (中级)  
**核心概念**: 理解将部分权重置零（剪枝）如何减少理论运算量及其工程边界 (How setting weights to zero reduces computation via pruning and its practical limits)

#### 问题描述 (Problem Statement)

将一个全非零的 $3 \times 3$ 稠密权重矩阵与一个将 $9$ 个权重中的 $5$ 个置零后的稀疏版本对比，分别统计计算 $\mathbf{W}\mathbf{x}$ 所需的乘法与加法次数，求出稀疏度与理论乘法缩减倍数。

#### 给定数值 (Given Values)

* **稠密矩阵 $\mathbf{W}_{\text{dense}}$**（$3 \times 3$）：$9$ 个非零权重；
* **稀疏矩阵 $\mathbf{W}_{\text{sparse}}$**（$3 \times 3$）：$4$ 个非零权重，$5$ 个零权重。

为方便具体验算，取一组典型的幅度剪枝前后对照矩阵（剪掉绝对值 $\le 0.2$ 的 $5$ 个小权重）与输入 $\mathbf{x} = [1.0,\ 2.0,\ -1.0]^T$：

$$\mathbf{W}_{\text{dense}} = \begin{bmatrix} 2.0 & -0.1 & 1.5 \\ 0.05 & 3.0 & -0.2 \\ -0.1 & 0.2 & 4.0 \end{bmatrix}, \qquad \mathbf{W}_{\text{sparse}} = \begin{bmatrix} 2.0 & 0 & 1.5 \\ 0 & 3.0 & 0 \\ 0 & 0 & 4.0 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “全非零 $3\times 3$ 稠密矩阵” | 计算 $\mathbf{W}_{\text{dense}}\mathbf{x}$ 的乘法和加法数 | 每行 $3$ 乘 $2$ 加，共 $9$ 乘 $6$ 加（Step 1） |
| “$9$ 个中 $5$ 个置零（剩 $4$ 个非零）” | 跳过 $0\cdot x_j$ 后需要多少乘法、加法和稀疏度 | 统计 $\operatorname{nnz}=4$、加法 $\operatorname{nnz}-r_{\text{nz}}$ 与稀疏度 $5/9$（Step 2–5） |
| “减少计算量与部署大小” | 理论乘法减少倍数 vs. 真实存储与耗时 | 比较稠密与 CSR 存储字节数及实际输出误差（Step 6） |

#### 剪枝与 CSR 存储示意图 (Pruning & CSR Storage Diagram)

```text
   Dense W (3 x 3) : 9 mults, 6 adds          Sparse W (3 x 3) : 4 mults, 1 add
   [  2.00  -0.10   1.50 ]                    [  2.00    .     1.50 ]   row 1: 2 mults, 1 add
   [  0.05   3.00  -0.20 ]    -- prune -->    [   .     3.00    .   ]   row 2: 1 mult,  0 add
   [ -0.10   0.20   4.00 ]     (|w|<=0.2)     [   .      .     4.00 ]   row 3: 1 mult,  0 add

   CSR storage of Sparse W (nnz = 4):
     values      = [ 2.0, 1.5, 3.0, 4.0 ]   (len 4)
     col_indices = [   0,   2,   1,   2 ]   (len 4)
     row_ptr     = [   0,   2,   3,   4 ]   (len 4)
```

* **`.` 表示被剪成 $0$ 的权重**：只有非零位置参与乘加。
* **CSR 用三个短数组代替二维表**：`row_ptr = [0, 2, 3, 4]` 说明第 $1$ 行在 `values[0:2]`（列 $0, 2$），第 $2$ 行在 `values[2:3]`（列 $1$），第 $3$ 行在 `values[3:4]`（列 $2$）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 统计稠密矩阵的计算量**

对于全非零的 $3 \times 3$ 矩阵 $\mathbf{W}_{\text{dense}}$，计算 $\mathbf{z} = \mathbf{W}_{\text{dense}}\mathbf{x}$ 时，每个输出分量做一次 $3$ 维点积（$3$ 次乘法、$2$ 次加法），$3$ 行合计：

$$\text{乘法次数} = 3 \times 3 = 9, \qquad \text{加法次数} = 3 \times (3 - 1) = 6, \qquad \text{总算术次数} = 15$$

**Step 2: 识别稀疏矩阵中可跳过的零乘法**

稀疏矩阵 $\mathbf{W}_{\text{sparse}}$ 中只有 $\operatorname{nnz} = 4$ 个非零权重；其余 $9 - 4 = 5$ 个位置的值为 $0$，对应乘法项恒为 $0 \cdot x_j = 0$，在稀疏执行路径中可以全部跳过。

**Step 3: 统计稀疏矩阵的乘法与加法次数**

稀疏矩阵只需执行 $\mathbf{W}_{\text{sparse}}\mathbf{x}$ 的非零项：
* **乘法次数**：等于非零元素个数，即 **$4$ 次**（比稠密少 $5$ 次）。
* **加法次数**：由概念入门 §1 的公式 $\operatorname{nnz} - r_{\text{nz}}$：
  * 当 $3$ 行均保留至少 $1$ 个非零元（如示例 $\mathbf{W}_{\text{sparse}}$ 各行分别有 $2, 1, 1$ 个非零元，$r_{\text{nz}} = 3$）时，第 $1$ 行 $z_1 = 2.0x_1 + 1.5x_3$ 需 $1$ 次加法，第 $2$ 行 $z_2 = 3.0x_2$ 与第 $3$ 行 $z_3 = 4.0x_3$ 均需 $0$ 次加法，共仅 **$1$ 次加法**（总算术操作从 $15$ 降为 $5$）；
  * 若某个输出行被全部剪空（例如各行非零元为 $3, 1, 0$ 或 $2, 2, 0$，即 $r_{\text{nz}} = 2$），则需 $4 - 2 = 2$ 次加法（总算术操作从 $15$ 降为 $6$）。

**Step 4: 计算理论乘法缩减倍数**

$$\text{乘法缩减倍数} = \frac{9}{4} = 2.25\times$$

即稠密乘法次数是稀疏的 $2.25$ 倍（乘法次数减少了 $5/9 \approx 55.6\%$；若计入加法，示例的总算术次数从 $15$ 降至 $5$，为 $3\times$ 缩减）。这里必须明确：**$2.25\times$ 是理论标量乘法数的比值，并不等于在真实 GPU 上的实际推理加速倍数**（概念入门 §2–§3）。

**Step 5: 计算稀疏度 (Sparsity Ratio)**

$$\text{稀疏度} = \frac{5}{9} \approx 55.6\%$$

共有 $55.6\%$ 的权重为零，对应稠密度为 $4/9 \approx 44.4\%$。

**Step 6（补充）: 数值误差检验与 CSR 存储实测**

代入输入 $\mathbf{x} = [1.0,\ 2.0,\ -1.0]^T$ 对比剪枝前后的实际输出：

$$\mathbf{W}_{\text{dense}}\mathbf{x} = \begin{bmatrix} 2.0 - 0.2 - 1.5 \\ 0.05 + 6.0 + 0.2 \\ -0.1 + 0.4 - 4.0 \end{bmatrix} = \begin{bmatrix} 0.30 \\ 6.25 \\ -3.70 \end{bmatrix}, \qquad \mathbf{W}_{\text{sparse}}\mathbf{x} = \begin{bmatrix} 2.0 - 1.5 \\ 6.0 \\ -4.0 \end{bmatrix} = \begin{bmatrix} 0.50 \\ 6.00 \\ -4.00 \end{bmatrix}$$

剪掉的 $5$ 个小权重给输出带来了最大 $0.30$ 的偏移（因此剪枝后往往需要少量微调恢复精度，或结合输入激活尺度选剪枝对象）。再看存储：`float32` 稠密矩阵占 $9 \times 4 = 36$ 字节，而 CSR 格式（$4$ 个 `float32` 值 $+ 4$ 个 `int32` 列号 $+ 4$ 个 `int32` 行指针）占 **$48$ 字节**，反而比稠密大——稀疏压缩只有在矩阵规模更大、且稀疏度跨过索引盈亏线后才真正省空间。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. “90%+ 权重都能剪掉且几乎不掉点”适用于所有模型吗？CNN vs. LLM 边界

剪枝文献中常提到的“$90\%+$ 稀疏度几乎不掉精度”，有非常明确的模型与训练条件限制：

* **早期过参数化视觉模型（如 VGG-16、早期 ResNet）**：参数高度冗余，配合剪枝后重训练（Fine-tuning）或迭代幅度剪枝（Lottery Ticket Hypothesis），确实常常能在 $80\%\text{–}90\%$ 非结构化稀疏度下保住准确率。
* **现代充分训练的大语言模型（LLM）则截然不同**：按照计算最优比例（Chinchilla Scaling）在万亿级词元上充分训练出来的 LLM，参数利用率远高于早期视觉模型。在不做高成本重训练的条件下，主流一次性剪枝方法（如 SparseGPT、Wanda）通常只能稳定推到约 **$50\%$ 非结构化稀疏或 2:4 半结构化稀疏**；一旦把 LLM 剪到 $70\%\text{–}90\%$ 稀疏，困惑度 (Perplexity) 和推理能力往往急剧崩塌。
* **幅度剪枝 vs. 激活感知剪枝 (Wanda)**：如果只看 $|W_{ij}|$ 剪掉小权重，可能会错删一个“虽然权重很小、但乘上的输入特征幅值极大”的关键通道！结合 [Problem 40](./40-trace-single-output-neuron-back-to-inputs.md) 中的输出公式 $z_i = \sum_j W_{ij} x_j$，剪掉某条边给输出带来的扰动取决于**权重与输入激活幅值的乘积** $|W_{ij}|\cdot \|\mathbf{X}_{:,j}\|_2$——这正是大模型剪枝方法 Wanda (Pruning by Weights and Activations) 的核心思想。

### 2. 从压缩比到真实加速：大矩阵 CSR、2:4 稀疏与 MoE

1. **CSR 在大矩阵上的真实压缩比（以 $4096 \times 4096$ `float32` 矩阵为例，稠密占 $64.0\text{ MiB}$）**：
   * $50.0\%$ 稀疏：CSR 占 $64.0\text{ MiB}$（$1.00\times$，完全没省空间）；
   * $55.6\%$ 稀疏（本题比例）：CSR 占 $56.8\text{ MiB}$（仅缩水 $1.13\times$）；
   * $90.0\%$ 稀疏：CSR 占 $12.8\text{ MiB}$（缩水 $4.99\times$，远不到 $10\times$，因为列索引占走了一半空间）。
2. **2:4 半结构化稀疏（NVIDIA Ampere / Hopper Tensor Core）**：强制每连续 $4$ 个权重里至少有 $2$ 个零（固定 $50\%$ 稀疏），只需极少硬件压缩位图，就能让 Tensor Core 跳过零值做密集矩阵乘法，在不依赖 $90\%$ 极高稀疏度的前提下真正兑现硬件加速。
3. **动态条件稀疏 (MoE) vs. 静态权重剪枝**：混合专家模型（MoE，[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md)）并不是把权重永久置零，而是保留所有专家参数、每次只为每个词元路由并激活前 $k$ 个专家——从而在不缩小显存容量占用的前提下，大幅降低单步实际计算量（FLOPs）。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch

# 1. NumPy：幅度剪枝对比稠密与稀疏输出、非零计数
W_dense = np.array([[ 2.0, -0.1,  1.5],
                    [ 0.05, 3.0, -0.2],
                    [-0.1,  0.2,  4.0]])
W_sparse = np.where(np.abs(W_dense) > 0.2, W_dense, 0.0)
x = np.array([1.0, 2.0, -1.0])

nnz = np.count_nonzero(W_sparse)
sparsity = 1.0 - nnz / W_sparse.size
print(f"nnz={nnz}, 稀疏度={sparsity:.1%}")              # nnz=4, 稀疏度=55.6%
print("稠密输出:", np.round(W_dense @ x, 4))          # [ 0.3,  6.25, -3.7 ]
print("稀疏输出:", np.round(W_sparse @ x, 4))         # [ 0.5,  6.0,  -4.0 ]

# 2. PyTorch：转为 CSR 稀疏张量并验证乘法等价
W_t = torch.tensor(W_sparse, dtype=torch.float32)
W_csr = W_t.to_sparse_csr()
x_t = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
assert torch.allclose(W_t @ x_t, W_csr @ x_t)
print("CSR crow_indices:", W_csr.crow_indices().tolist())  # [0, 2, 3, 4]
print("CSR col_indices :", W_csr.col_indices().tolist())   # [0, 2, 1, 2]
print("CSR values      :", W_csr.values().tolist())        # [2.0, 1.5, 3.0, 4.0]

# 3. 工程计算：CSR (float32 + int32) 空间占比随稀疏度变化
def csr_bytes(rows, cols, nnz_count):
    return nnz_count * 4 + nnz_count * 4 + (rows + 1) * 4

print("3x3 稠密 bytes:", 3 * 3 * 4, "| CSR bytes:", csr_bytes(3, 3, 4))  # 36 vs 48
N = 4096
dense_b = N * N * 4
for sp in (0.50, 0.556, 0.90):
    cb = csr_bytes(N, N, int(round(N * N * (1.0 - sp))))
    print(f"4096x4096 sp={sp:.1%}: CSR={cb/1024**2:.1f} MiB (压缩比 {dense_b/cb:.2f}x)")
```

### 4. 常见误区 (Common Pitfalls)

* **以为把张量中的元素设成 `0.0` 就自动省内存和提速**：普通稠密张量照样存所有 $0$ 并全部送进矩阵乘法器；必须改用稀疏格式（CSR/2:4）和稀疏内核，或者使用直接缩减矩阵尺寸的结构化剪枝，才能兑现显存与耗时收益。
* **把“理论乘法数少 $2.25\times$”等同于“GPU 实际跑快 $2.25\times$”**：非结构化稀疏会破坏连续访存与 Tensor Core 分块，在稀疏度仅为 $55.6\%$ 时，GPU 稀疏算子往往比稠密 cuBLAS GEMM 更慢。
* **忽略稀疏矩阵的索引存储开销**：小矩阵（如 $3 \times 3$）用 CSR 反而比稠密多占 $33\%$ 空间；`float16` 矩阵用 `int32` 列索引时，稀疏度甚至要超过 $66.7\%$ 才开始省内存。
* **把早期 CNN 的“$90\%+$ 剪枝无损”直接套用到现代大模型**：充分训练的 LLM 冗余度低得多，一次性非结构化剪枝或 2:4 剪枝通常止步于约 $50\%$ 稀疏度。
* **以为非结构化稀疏算子加法数永远不变**：每行有 $k_i \ge 1$ 个非零元只需要 $k_i - 1$ 次加法，总加法数为 $\operatorname{nnz} - r_{\text{nz}}$（本题可从 $6$ 次降至 $1$ 或 $2$ 次）。

### 5. 术语加油站 (Terminology Glossary)

* **稀疏性 (Sparsity)**：矩阵或向量中零元素所占的比例（$1 - \operatorname{nnz}/(mn)$），常通过 L1 正则化或训练后剪枝获得。
* **CSR 格式 (Compressed Sparse Row)**：用 `values`、`col_indices` 和 `row_ptr` 三个一维数组仅存放非零元素及坐标的稀疏矩阵格式，适合按行切片与稀疏矩阵向量乘，但稀疏度较低时索引开销突出。
* **2:4 半结构化稀疏 (2:4 Semi-Structured Sparsity)**：规定每连续 $4$ 个权重中至多保留 $2$ 个非零值（固定 $50\%$ 稀疏度）的硬件友好约束，可在现代 GPU Tensor Core 上获得接近 $2\times$ 的理论数学吞吐。
* **结构化剪枝 (Structured Pruning)**：直接删除整行、整列、整个注意力头或通道的剪枝方式，产出更小的稠密矩阵，无需稀疏索引即可立即省显存并加速。

---

> **核心要点 (Key Takeaway)**:  
> **将 $3 \times 3$ 矩阵中的 $5$ 个权重置零（稀疏度 $5/9 \approx 55.6\%$，保留 $\operatorname{nnz} = 4$ 个非零元）后，计算 $\mathbf{W}\mathbf{x}$ 所需的理论乘法从 $9$ 次降到 $4$ 次（缩减为 $1/2.25$），加法从 $6$ 次降到 $\operatorname{nnz} - r_{\text{nz}}$ 次（$1$ 或 $2$ 次）。**
>
> 但工程落地不能停留在“置零”：普通稠密数组里的零权重依然照常占位和参与乘法；非结构化 CSR 在 $3\times 3$（$48\text{ B} > 36\text{ B}$）乃至 $50\%$ 稀疏的 `float32` 大矩阵上都不省空间，还会破坏 GPU 分块访存；同时现代充分训练的大语言模型通常只在约 $50\%$（或 **2:4 半结构化稀疏**）下保持精度，远不同于早期过参数化 CNN 的 $90\%+$ 剪枝比例。若想稳健兑现部署加速与压缩，工程上优先采用 **2:4 硬件稀疏**或直接缩小矩阵维度的**结构化剪枝**。
