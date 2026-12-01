# 统计线性层的全部参数：从参数清单到整个模型 (Count Total Parameters in a Linear Layer: From an Inventory to a Whole Model)

参数量公式 $n_{\text{in}}n_{\text{out}} + n_{\text{out}}$ 已经在 [Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 推导过，[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 又讲了它的两种数法，以及怎样换算成显存与计算量。本题换一个 $3$ 输入、$4$ 输出的层，要求列出**参数清单 (Parameter Inventory)**：每个参数张量叫什么、什么形状、有多少个元素，最后求和。

对单个线性层，清单只是把公式展开写一遍；它的用处在于能原样推广到整个网络。本题用同样的方法逐项列出一个 Transformer 块，得到 GPT-2 风格的 $12d^2 + 13d$，再数出 GPT-2 small 与 LLaMA-7B 的全部参数，看“大模型的参数主要在线性层”这句话在什么条件下成立。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 参数清单：按张量逐项列出

参数清单的每一行是一个参数张量，记下它的名字、形状与元素个数（各维度相乘），总参数量就是最后一列之和。PyTorch 的 `named_parameters()` 给出的正是这样一张表（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §5）。按张量列清单比只套公式多两个好处：

* **每一项都能和代码对上**：形状写错、偏置有没有设，逐行对照就能发现；
* **能推广到任意结构**：网络里不只有线性层，还有嵌入矩阵、归一化层的缩放与平移参数，它们都按同样的方式各占一行。

清单里同一个张量只算一次。语言模型把输出头与词嵌入绑定时（[Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) AI 拓展 §4），输出头不再单独占一行。

---

## 数学符号说明 (Notation)

- **输入与输出维度 (Input / Output Dimensions)**: $n_{\text{in}} = 3$，$n_{\text{out}} = 4$
- **权重矩阵与偏置向量 (Weight Matrix & Bias Vector)**: $\mathbf{W} \in \mathbb{R}^{4 \times 3}$，元素 $W_{ij}$ 从输入 $x_j$ 连向输出 $z_i$；$\mathbf{b} \in \mathbb{R}^{4 \times 1}$
- **参数量 (Parameter Count)**: $P = n_{\text{in}}n_{\text{out}} + n_{\text{out}} = n_{\text{out}}(n_{\text{in}} + 1)$（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md)）
- **Transformer 的尺寸 (Transformer Sizes)**: $d$ 为隐藏维度，$L$ 为块数，$V$ 为词表大小，$T$ 为最大上下文长度，$d_{\text{ff}}$ 为前馈层中间维度（AI 拓展 §1–§2）

---

## 实践练习 (Problem 50)

### 统计线性层的全部参数 (Count Total Parameters in a Linear Layer)

**难度等级**: Beginner (初学者)  
**核心概念**: 为网络结构设计系统地统计参数 (Systematic Parameter Counting for Network Architecture Design)

#### 问题描述 (Problem Statement)

一个线性层有 $3$ 个输入、$4$ 个输出。列出包含全部权重与偏置的参数清单，并计算总参数量。

#### 给定数值 (Given Values)

$$n_{\text{in}} = 3, \qquad n_{\text{out}} = 4$$

#### 参数网格示意图 (Parameter Grid Diagram)

```text
                x1      x2      x3      1
            +-------+-------+-------+-------+
   z1 <---  |  W11  |  W12  |  W13  |   b1  |
            +-------+-------+-------+-------+
   z2 <---  |  W21  |  W22  |  W23  |   b2  |
            +-------+-------+-------+-------+
   z3 <---  |  W31  |  W32  |  W33  |   b3  |
            +-------+-------+-------+-------+
   z4 <---  |  W41  |  W42  |  W43  |   b4  |
            +-------+-------+-------+-------+
             <---------------------> <----->
                  W: 4 x 3 = 12        b: 4
```

* 每个格子是一个参数，共 $4 \times 4 = 16$ 格；这张网格就是增广矩阵 $[\mathbf{W}\ \ \mathbf{b}]$（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) 概念入门 §2）；
* 列标题是信号来源：$3$ 个输入与恒为 $1$ 的偏置节点（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) 概念入门 §3）；
* 第 $i$ 行是第 $i$ 个输出神经元拥有的全部参数：$3$ 个权重加 $1$ 个偏置。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 权重矩阵**

每个输出神经元占一行、每个输入特征占一列，$\mathbf{W}$ 的形状为 $4 \times 3$：

$$4 \times 3 = 12 \text{ 个权重}$$

**Step 2: 偏置向量**

每个输出神经元一个偏置，$\mathbf{b}$ 的形状为 $4 \times 1$（PyTorch 中存为一维的 `(4,)`）：

$$4 \text{ 个偏置}$$

**Step 3: 参数清单与合计**

| 张量 | 形状 | 元素 | 个数 |
| --- | --- | --- | --- |
| $\mathbf{W}$ 第 $1$ 行（汇入 $z_1$） | $1 \times 3$ | $W_{11}, W_{12}, W_{13}$ | $3$ |
| $\mathbf{W}$ 第 $2$ 行（汇入 $z_2$） | $1 \times 3$ | $W_{21}, W_{22}, W_{23}$ | $3$ |
| $\mathbf{W}$ 第 $3$ 行（汇入 $z_3$） | $1 \times 3$ | $W_{31}, W_{32}, W_{33}$ | $3$ |
| $\mathbf{W}$ 第 $4$ 行（汇入 $z_4$） | $1 \times 3$ | $W_{41}, W_{42}, W_{43}$ | $3$ |
| $\mathbf{b}$ | $4 \times 1$ | $b_1, b_2, b_3, b_4$ | $4$ |
| **合计** | | | $3 \times 4 + 4 = 16$ |

代码中的清单只有两行：`weight` 形状 `(4, 3)`、`bias` 形状 `(4,)`，各 $12$ 与 $4$ 个，合计同样是 $16$。

**Step 4: 用公式核对**

$$P = n_{\text{in}} \times n_{\text{out}} + n_{\text{out}} = 3 \times 4 + 4 = 16$$

**Step 5: 另一种写法**

$$P = n_{\text{out}} \times (n_{\text{in}} + 1) = 4 \times (3 + 1) = 16$$

每个输出神经元拥有 $n_{\text{in}} + 1 = 4$ 个参数，对应参数网格的一行。

**Step 6（补充）: 放大到 1024 → 1024**

$$P = 1024 \times 1024 + 1024 = 1{,}048{,}576 + 1{,}024 = 1{,}049{,}600$$

一个 $1024 \to 1024$ 的线性层就有一百多万个参数，其中偏置只占 $1{,}024 / 1{,}049{,}600 \approx 0.098\%$：权重随宽度平方增长，偏置只线性增长。这些参数怎样换算成显存与计算量，见 [Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2–§3。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 给一个 Transformer 块列参数清单：12d² + 13d

GPT-2 风格的块由两个子层组成：多头自注意力与前馈网络 (FFN)，各自前面有一个 LayerNorm，所有线性层都带偏置，前馈层中间维度为 $4d$（各部件见 [Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §1、[Problem 42](../chapter-03-matrix-multiplication/42-compute-output-shape-after-two-layer-multiplications.md) AI 拓展 §1、[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md) AI 拓展 §2）。按张量列清单：

| 部件 | 张量 | 形状 | 个数 |
| --- | --- | --- | --- |
| LayerNorm 1 | 缩放 $\boldsymbol{\gamma}$、平移 $\boldsymbol{\beta}$ | $d$、$d$ | $2d$ |
| 注意力：Q、K、V 投影 | 权重、偏置 | $3d \times d$、$3d$ | $3d^2 + 3d$ |
| 注意力：输出投影 $\mathbf{W}_O$ | 权重、偏置 | $d \times d$、$d$ | $d^2 + d$ |
| LayerNorm 2 | $\boldsymbol{\gamma}$、$\boldsymbol{\beta}$ | $d$、$d$ | $2d$ |
| FFN 升维 $d \to 4d$ | 权重、偏置 | $4d \times d$、$4d$ | $4d^2 + 4d$ |
| FFN 降维 $4d \to d$ | 权重、偏置 | $d \times 4d$、$d$ | $4d^2 + d$ |
| **合计** | | | $12d^2 + 13d$ |

几点观察：

* **$d^2$ 项全部来自线性层**：注意力 $4d^2$、前馈 $8d^2$，前馈层占 $2/3$；偏置与 LayerNorm 只贡献 $13d$。
* **头数不影响参数量**：$h$ 个头只是把 $d$ 维 Q、K、V 切成 $h$ 段，投影矩阵仍是 $3d \times d$。PyTorch 的 `nn.MultiheadAttention(768, h)` 取 $h = 1$、$12$ 或 $768$，参数都是 $4d^2 + 4d = 2{,}362{,}368$ 个。
* **$d = 768$ 时**：$12 \times 589{,}824 + 13 \times 768 = 7{,}077{,}888 + 9{,}984 = 7{,}087{,}872$。

换一种结构，清单的行跟着变。LLaMA 风格的块不设偏置、用 RMSNorm（只有缩放，$d$ 个参数），前馈层是带门控的三个矩阵（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §2），每块为 $4d^2 + 3d\,d_{\text{ff}} + 2d$。

### 2. 数出整个模型：“参数主要在线性层”什么时候成立

在块的清单之外，再加上块以外的张量：词嵌入 $V \times d$、可学习的位置嵌入 $T \times d$（RoPE 等按公式计算的位置编码没有参数）、最后一个归一化层，以及输出头（与词嵌入绑定时不另计）。

| | GPT-2 small | LLaMA-7B |
| --- | --- | --- |
| 尺寸 | $d = 768$，$L = 12$，$V = 50{,}257$，$T = 1{,}024$ | $d = 4{,}096$，$L = 32$，$V = 32{,}000$，$d_{\text{ff}} = 11{,}008$ |
| 词嵌入 | $50{,}257 \times 768 = 38{,}597{,}376$ | $32{,}000 \times 4{,}096 = 131{,}072{,}000$ |
| 位置嵌入 | $1{,}024 \times 768 = 786{,}432$ | 无（RoPE） |
| 所有块 | $12 \times 7{,}087{,}872 = 85{,}054{,}464$ | $32 \times 202{,}383{,}360 = 6{,}476{,}267{,}520$ |
| 最后的归一化层 | $2 \times 768 = 1{,}536$ | $4{,}096$ |
| 输出头 | 与词嵌入绑定，$0$ | 不绑定，$131{,}072{,}000$ |
| **合计** | $124{,}439{,}808$ | $6{,}738{,}415{,}616$ |
| 线性层占比 | $85{,}017{,}600$，约 $68.3\%$ | $6{,}607{,}077{,}376$（含输出头），约 $98.05\%$ |
| 嵌入占比 | $39{,}383{,}808$，约 $31.6\%$ | $131{,}072{,}000$，约 $1.95\%$ |
| 归一化层占比 | $38{,}400$，约 $0.03\%$ | $266{,}240$，约 $0.004\%$ |

LLaMA-7B 每块为 $4 \times 4096^2 + 3 \times 4096 \times 11008 + 2 \times 4096 = 67{,}108{,}864 + 135{,}266{,}304 + 8{,}192 = 202{,}383{,}360$。

“参数主要在线性层”对 LLaMA-7B 成立（约 $98\%$），对 GPT-2 small 只算勉强（约 $68\%$，词嵌入占了近三分之一）。原因是两类参数随尺寸增长的方式不同：块中的线性层约为 $12d^2L$，随宽度平方、深度线性增长；词嵌入为 $Vd$，只随宽度线性增长。两者之比约为 $12dL/V$，GPT-2 small 为 $12 \times 768 \times 12 / 50{,}257 \approx 2.2$。词表很大而模型较小时，嵌入的占比就不可忽略。

同一个模型在不同实现中的参数量也会差几万到几千万。GPT-2 small 若不绑定输出头，要再加一张 $38{,}597{,}376$ 的矩阵，合计 $163{,}037{,}184$；若 Q、K、V 投影不设偏置，每块少 $3d = 2{,}304$ 个，$12$ 块共少 $27{,}648$ 个，绑定与不绑定时分别为 $124{,}412{,}160$ 与 $163{,}009{,}536$。对照清单就能说清差别从哪里来。

### 3. 代码实现与数值细节

```python
import numpy as np

# Step 1-5：3 -> 4 的参数清单
n_in, n_out = 3, 4
inventory = {"weight": (n_out, n_in), "bias": (n_out,)}
counts = {name: int(np.prod(shape)) for name, shape in inventory.items()}
print(counts, sum(counts.values()), n_out * (n_in + 1))   # {'weight': 12, 'bias': 4} 16 16

# AI 拓展 §1：GPT-2 风格的块
block = lambda d: 2*d + (3*d*d + 3*d) + (d*d + d) + 2*d + (4*d*d + 4*d) + (4*d*d + d)
print(block(768), 12 * 768**2 + 13 * 768)                  # 7087872 7087872

# AI 拓展 §2：GPT-2 small 与 LLaMA-7B
d, L, V, T = 768, 12, 50257, 1024
gpt2 = V * d + T * d + L * block(d) + 2 * d
print(gpt2, gpt2 + V * d)                                  # 124439808 163037184
d, L, V, dff = 4096, 32, 32000, 11008
llama = L * (4*d*d + 3*d*dff + 2*d) + 2 * V * d + d
print(llama, round((L * (4*d*d + 3*d*dff) + V * d) / llama * 100, 2))   # 6738415616 98.05
```

用 PyTorch 自带的 Transformer 层核对 $12d^2 + 13d$：

```python
import torch.nn as nn

blk = nn.TransformerEncoderLayer(d_model=768, nhead=12, dim_feedforward=3072)
print(sum(p.numel() for p in blk.parameters()))            # 7087872
for name, p in blk.named_parameters():
    print(name, tuple(p.shape))                            # 即 AI 拓展 §1 的清单，Q、K、V 合并为 in_proj
```

### 4. 常见误区 (Common Pitfalls)

* **以为头数越多参数越多**：参数只取决于 $d$，头数只决定怎样切分（AI 拓展 §1）；改变的是每个头的维度 $d/h$。
* **把位置编码一律算作参数**：GPT-2 的位置嵌入是可学习的 $T \times d$ 矩阵，要计入；正弦位置编码与 RoPE 按公式计算，没有参数。
* **用参数量直接比较模型能力**：参数量换算显存与计算量（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2–§3），但它不等于表达能力，冗余参数与秩受限的结构都会让两者脱钩（[Problem 46](./46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §4、[Problem 49](./49-stack-two-linear-layers.md) Step 8）。

---

> **核心要点 (Key Takeaway)**:  
> **$3$ 输入、$4$ 输出的线性层：$\mathbf{W}$ 为 $4 \times 3$（$12$ 个权重），$\mathbf{b}$ 为 $4 \times 1$（$4$ 个偏置），合计 $16 = 3 \times 4 + 4 = 4 \times (3 + 1)$；$1024 \to 1024$ 的层则有 $1{,}049{,}600$ 个参数。**
>
> 按张量列参数清单的方法可以推广到整个网络：GPT-2 风格的 Transformer 块为 $12d^2 + 13d$，GPT-2 small 共 $124{,}439{,}808$ 个参数，LLaMA-7B 共 $6{,}738{,}415{,}616$ 个。“参数主要在线性层”对 LLaMA-7B 成立（约 $98\%$），但 GPT-2 small 的词嵌入占了约 $31.6\%$，词表大而模型小时嵌入不可忽略；参数量也不等于模型的表达能力。
