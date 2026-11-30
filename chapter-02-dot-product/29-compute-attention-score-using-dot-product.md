# 用点积计算注意力分数：Query、Key 与 Softmax 分配 (Compute Attention Score Using Dot Product: Queries, Keys, and Softmax Allocation)

如果把前面的神经元、卷积滤波器看作“拿着固定模板去筛选输入”，那么 Transformer 的**注意力机制 (Attention Mechanism)** 就更像一个动态搜索引擎：句子里的当前词发出一条“我想找什么信息”的 **Query（查询向量）**，其余每个词都挂出一块“我这里有什么信息”的 **Key（键向量）**，两者用一次点积算出匹配分数，再经 Softmax 转成权重，最后按权重把各个词真正携带内容的 **Value（值向量）** 加权求和起来（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

这一整套机制的最核心引擎，就是“用同一个 Query 批量去和一堆 Key 做点积”（[Problem 22](./22-batch-dot-product-across-four-inputs.md) 的矩阵乘向量视角，也是 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 里多个点积比大小的动态版本）。本篇用一个三维的最小注意力例子手算一遍匹配分数 $\mathbf{q}\cdot\mathbf{k}_i$，并把原式补全到工业级 Transformer 的全貌：**为什么真实公式一定要除以 $\sqrt{d_k}$、为什么要加因果掩码、以及 Key 只是索引而真正被融合的是 Value**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 注意力机制的三件套：Query、Key 与 Value

在数据库中查资料时，我们会区分“搜索关键词”“文章标题索引”和“文章正文内容”；注意力机制把每个词的隐藏向量分别乘以三套可学习的投影矩阵 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$，拆成三个各司其职的角色：

| 角色 | 符号 | 形象比喻 | 参与哪一步运算 |
| --- | --- | --- | --- |
| **Query（查询）** | $\mathbf{q} \in \mathbb{R}^{d_k}$ | 当前词发出的“检索需求” | 与每个 Key 做点积打分 |
| **Key（键）** | $\mathbf{k}_i \in \mathbb{R}^{d_k}$ | 第 $i$ 个候选词的“内容索引标签” | 与 Query 做点积，算出相关性分数 |
| **Value（值）** | $\mathbf{v}_i \in \mathbb{R}^{d_v}$ | 第 $i$ 个候选词真正携带的“信息正文” | 乘以 Softmax 权重 $\alpha_i$ 后加权求和 |

把 3 个 Key 按行排成矩阵 $\mathbf{K} \in \mathbb{R}^{3\times d_k}$，一次算出所有匹配分数就是矩阵乘向量（[Problem 22](./22-batch-dot-product-across-four-inputs.md)）：

$$\mathbf{s} = \mathbf{K}\mathbf{q} = \begin{bmatrix} \mathbf{k}_1^T \\ \mathbf{k}_2^T \\ \mathbf{k}_3^T \end{bmatrix}\mathbf{q} = \begin{bmatrix} \mathbf{q}\cdot\mathbf{k}_1 \\ \mathbf{q}\cdot\mathbf{k}_2 \\ \mathbf{q}\cdot\mathbf{k}_3 \end{bmatrix}$$

### 2. 从原始点积到完整的缩放点积注意力

真实 Transformer 并不是直接拿原始点积当最终权重，而是依次经过“**缩放 →（可选）掩码 → Softmax 归一化 → Value 加权求和**”四步（即著名的 **Scaled Dot-Product Attention**）：

$$\operatorname{Attention}(\mathbf{q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\left(\frac{\mathbf{q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{m}\right)\mathbf{V}$$

1. **为什么要除以 $\sqrt{d_k}$？**
   假设 $\mathbf{q}$ 与 $\mathbf{k}$ 的每个分量独立同分布（均值 $0$、方差 $1$），那么 $d_k$ 维点积的方差会线性膨胀为 $d_k$（标准差为 $\sqrt{d_k}$，见 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）。当 $d_k = 64$ 或 $128$ 时，原始点积很容易动辄达到几十，把 Softmax 推入梯度接近 $0$ 的饱和区（接近独热 argmax）；除以 $\sqrt{d_k}$ 把方差拉回 $1$，就像给 Softmax 调节温度（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。
2. **掩码 $\mathbf{m}$ 的作用**：
   不希望看到的候选位置（如填充位或未来词）在进 Softmax 之前加上 $-\infty$，由于 $e^{-\infty} = 0$，对应的注意力权重就会严格变成 $0$。
3. **Value 加权求和才是“凸组合”**：
   Softmax 输出的权重满足 $\alpha_i > 0$ 且 $\sum_i \alpha_i = 1$（或被掩码位置为 $0$）。最终输出 $\mathbf{o} = \sum_i \alpha_i \mathbf{v}_i$ 正是 [Problem 27](./27-weighted-voting-3-inputs-3-weights.md) 讲过的**概率单纯形上的加权平均**。

---

## 数学符号说明 (Notation)

- **查询向量 (Query Vector)**: $\mathbf{q} \in \mathbb{R}^{d_k}$（本篇 $d_k = 3$）
- **键向量 (Key Vectors)**: $\mathbf{k}_1, \mathbf{k}_2, \mathbf{k}_3 \in \mathbb{R}^{d_k}$，按行拼成键矩阵 $\mathbf{K} \in \mathbb{R}^{3 \times d_k}$
- **值向量 (Value Vectors)**: $\mathbf{v}_1, \mathbf{v}_2, \mathbf{v}_3 \in \mathbb{R}^{d_v}$，拼成值矩阵 $\mathbf{V} \in \mathbb{R}^{3 \times d_v}$
- **未缩放注意力分数 (Raw Attention Scores)**: $s_i = \mathbf{q}\cdot\mathbf{k}_i$；**缩放分数**: $\tilde{s}_i = \dfrac{\mathbf{q}\cdot\mathbf{k}_i}{\sqrt{d_k}}$
- **注意力权重 (Attention Weights)**: $\alpha_i = \operatorname{softmax}(\tilde{\mathbf{s}})_i = \dfrac{e^{\tilde{s}_i}}{\sum_{j=1}^3 e^{\tilde{s}_j}}$

---

## 实践练习 (Problem 29)

### 用点积计算注意力分数 (Compute Attention Score Using Dot Product)

**难度等级**: Intermediate (中等)  
**核心概念**: Query 与 Key 如何通过点积在注意力机制中交互 (How queries and keys interact via dot product in the attention mechanism)

#### 问题描述 (Problem Statement)

在一个简化的注意力机制中，给定一个查询向量 $\mathbf{q} = [2, 1, -1]$，以及三个候选键向量：$\mathbf{k}_1 = [1, 0, 1]$、$\mathbf{k}_2 = [2, 1, 0]$、$\mathbf{k}_3 = [-1, 1, 2]$。请计算每个 Key 的原始注意力分数 $\mathbf{q}\cdot\mathbf{k}_i$，判断谁与 Query 最相关，并分析 Softmax 归一化（以及缩放因子 $1/\sqrt{d_k}$）如何决定最终的注意力分配。

#### 给定数值 (Given Values)

$$\mathbf{q} = [2,\ 1,\ -1], \qquad \mathbf{k}_1 = [1,\ 0,\ 1], \qquad \mathbf{k}_2 = [2,\ 1,\ 0], \qquad \mathbf{k}_3 = [-1,\ 1,\ 2]$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “计算每个 Key 的注意力分数” | 求向量 $\mathbf{q}$ 与三个 $\mathbf{k}_i$ 的点积 | 逐一算 $\mathbf{q}\cdot\mathbf{k}_1,\ \mathbf{q}\cdot\mathbf{k}_2,\ \mathbf{q}\cdot\mathbf{k}_3$（Step 1–3） |
| “判断谁最相关” | 比较分数高低，并核对模长影响 | 排定大小顺序并补充余弦相似度验算（Step 4、Step 6） |
| “经过 Softmax 后的权重分配” | 把实数分数转化为和为 $1$ 的概率分布 | 对比未缩放 Softmax 与除以 $\sqrt{3}$ 后的缩放 Softmax（Step 5–6） |

#### 注意力交互示意图 (Attention Scoring Diagram)

```text
                +-- . K1 [ 1, 0, 1] ---> score = +1  (弱正相关)
                |
Query Q [2,1,-1]+-- . K2 [ 2, 1, 0] ---> score = +5  (最高分，主导注意力)
                |
                +-- . K3 [-1, 1, 2] ---> score = -3  (负分数，权重接近 0)
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算 $\mathbf{q}$ 与 $\mathbf{k}_1$ 的点积**

$$\mathbf{q}\cdot\mathbf{k}_1 = (2)(1) + (1)(0) + (-1)(1) = 2 + 0 - 1 = 1$$

**Step 2: 计算 $\mathbf{q}$ 与 $\mathbf{k}_2$ 的点积**

$$\mathbf{q}\cdot\mathbf{k}_2 = (2)(2) + (1)(1) + (-1)(0) = 4 + 1 + 0 = 5$$

**Step 3: 计算 $\mathbf{q}$ 与 $\mathbf{k}_3$ 的点积**

$$\mathbf{q}\cdot\mathbf{k}_3 = (2)(-1) + (1)(1) + (-1)(2) = -2 + 1 - 2 = -3$$

**Step 4: 汇总分数并比较相关性**

原始分数向量为：

$$\mathbf{s} = [\mathbf{q}\cdot\mathbf{k}_1,\ \mathbf{q}\cdot\mathbf{k}_2,\ \mathbf{q}\cdot\mathbf{k}_3] = [1,\ 5,\ -3]$$

其中 $\mathbf{k}_2$ 的分数最高（$5$），因此在本组 Key 中与 $\mathbf{q}$ 最相关；$\mathbf{k}_1$ 略正（$1$）；$\mathbf{k}_3$ 为负（$-3$），处于钝角反向区域。

**Step 5: Softmax 归一化后的权重定性判断**

经过 Softmax 函数 $\alpha_i = \dfrac{e^{s_i}}{\sum_j e^{s_j}}$ 后，由于指数函数单调递增，分数最高的 $\mathbf{k}_2$ 将获得最大注意力权重，而负分数 $\mathbf{k}_3$ 的权重会被指数函数压缩到接近 $0$（但仍严格为正，见 [Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2）。

**Step 6（补充）: 未缩放 vs. 缩放 Softmax、余弦相似度与 Value 输出完整演算**

1. **先检验各向量的模长与方向余弦（排除“长 Key 作弊”嫌疑）**：
   $$\|\mathbf{q}\| = \sqrt{2^2 + 1^2 + (-1)^2} = \sqrt{6} \approx 2.4495$$
   $$\|\mathbf{k}_1\| = \sqrt{2} \approx 1.4142, \qquad \|\mathbf{k}_2\| = \sqrt{5} \approx 2.2361, \qquad \|\mathbf{k}_3\| = \sqrt{6} \approx 2.4495$$
   代入余弦公式（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md)）：
   * $\cos\theta_1 = \dfrac{1}{\sqrt{6}\sqrt{2}} = \dfrac{1}{\sqrt{12}} \approx 0.2887$（$\theta_1 \approx 73.22^\circ$）
   * $\cos\theta_2 = \dfrac{5}{\sqrt{6}\sqrt{5}} = \sqrt{\dfrac{5}{6}} \approx 0.9129$（$\theta_2 \approx 24.09^\circ$）
   * $\cos\theta_3 = \dfrac{-3}{\sqrt{6}\sqrt{6}} = -0.5$（$\theta_3 = 120.00^\circ$）
   可以看到，虽然 $\mathbf{k}_2$ 也比 $\mathbf{k}_1$ 更长（$\sqrt{5} > \sqrt{2}$），但它在方向上也确实压倒性更对齐（夹角仅 $24.09^\circ$）。
2. **比较“直接用原始分数过 Softmax”与“除以 $\sqrt{d_k} = \sqrt{3}$ 后再过 Softmax”**：
   | 候选 Key | 原始分数 $s_i$ | 未缩放权重 $\alpha^{\text{raw}}_i$ | 缩放分数 $s_i / \sqrt{3}$ | 缩放后权重 $\alpha^{\text{scaled}}_i$ |
   | --- | --- | --- | --- | --- |
   | $\mathbf{k}_1$ | $1$ | $\approx 0.0180$（$1.80\%$） | $\approx 0.5774$ | $\approx 0.0895$（$8.95\%$） |
   | $\mathbf{k}_2$ | $5$ | $\approx 0.9817$（$98.17\%$） | $\approx 2.8868$ | $\approx 0.9016$（$90.16\%$） |
   | $\mathbf{k}_3$ | $-3$ | $\approx 0.0003$（$0.03\%$） | $\approx -1.7321$ | $\approx 0.0089$（$0.89\%$） |
   **关键观察**：即使在 $d_k = 3$ 这么小的维度下，如果不做 $1/\sqrt{d_k}$ 缩放，最高分与第二名差 $4$ 分就已导致 $\mathbf{k}_2$ 独吞 $98.17\%$ 权重、$\mathbf{k}_1$ 只剩 $1.80\%$；除以 $\sqrt{3} \approx 1.732$ 后，$\mathbf{k}_1$ 保留了近 $9\%$ 的权重，分布更柔和，也更不容易让梯度消失。
3. **算完权重之后，用 Value 合成最终输出**：
   假设三个位置各自携带 2 维内容向量 $\mathbf{v}_1 = [1, 0]$、$\mathbf{v}_2 = [0, 1]$、$\mathbf{v}_3 = [1, 1]$。注意力机制并不直接把 $\mathbf{k}_2$ 当作输出，而是按缩放权重加权混合 $\mathbf{v}_i$：
   $$\mathbf{o} = 0.0895\,[1, 0] + 0.9016\,[0, 1] + 0.0089\,[1, 1] = [0.0984,\ 0.9105]$$
   输出向量既以 $\mathbf{v}_2$ 为主（$0.91$），又温和地吸纳了约 $10\%$ 来自 $\mathbf{v}_1$ 与 $\mathbf{v}_3$ 的上下文补充。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 为什么完整 Self-Attention 要拆成三套投影（且是非对称的）？

在本题中，我们直接拿给定的 $\mathbf{q}$ 和 $\mathbf{k}_i$ 做点积。在实际 Transformer 层里，每个词 $i$ 只有一个输入向量 $\mathbf{x}_i$，模型必须通过三套独立矩阵 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ 把它变成不同角色：

$$\mathbf{q}_i = \mathbf{W}_Q \mathbf{x}_i, \qquad \mathbf{k}_j = \mathbf{W}_K \mathbf{x}_j, \qquad \mathbf{v}_j = \mathbf{W}_V \mathbf{x}_j$$

如果省掉 $\mathbf{W}_Q$ 和 $\mathbf{W}_K$、直接用 $\mathbf{x}_i \cdot \mathbf{x}_j$ 打分，会发生两件糟糕的事：
1. **只能算对称相似度（自己最像自己）**：$\mathbf{x}_i \cdot \mathbf{x}_j = \mathbf{x}_j \cdot \mathbf{x}_i$，而且 $\mathbf{x}_i$ 跟自己点积 $\|\mathbf{x}_i\|^2$ 往往最大，导致每个词几乎只顾着看自己；
2. **无法表达“A 需要 B，但 B 不需要 A”的有向关系**：比如代词 `it` 极其需要向前关注主语 `the animal`，但名词 `animal` 并不需要关注后面的 `it`。拆开 $\mathbf{W}_Q$ 和 $\mathbf{W}_K$ 后，注意力分数矩阵 $\mathbf{Q}\mathbf{K}^T$ 是**非对称**的，任意方向的信息检索都能轻松学出。

此外，当 $\mathbf{q}$ 来自一个序列（例如解码器或提问）、而 $\mathbf{K}, \mathbf{V}$ 来自另一个序列（例如编码器或外部记忆）时，这叫 **交叉注意力 (Cross-Attention)**；只有 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 全部投影自同一条序列时，才叫 **自注意力 (Self-Attention)**。

### 2. 因果掩码 (Causal Mask) 与多头注意力 (Multi-Head Attention)

实际大模型（如 GPT、LLaMA）还有两个与本题单头无掩码计算不同的工程设计：

* **因果掩码 (Causal Mask)**：在自回归文本生成中，第 $t$ 个词绝对不能偷看第 $t+1$ 个词及之后的“未来信息”。如果在 Step 6 中假设当前 Query 位于第 $2$ 个位置、$\mathbf{k}_3$ 是未来词，Softmax 之前就必须把第 $3$ 个分数设为 $-\infty$：缩放分数变为 $[0.5774,\ 2.8868,\ -\infty]$，权重立即变成 $[0.0903,\ 0.9097,\ 0]$，彻底切断未来信息流（若 $\mathbf{k}_2$ 处在未来，即便它原始得分高达 $5$，权重也会被强制清零！）。
* **多头注意力 (Multi-Head Attention, MHA)**：一个词往往同时需要关注多种不同关系（例如 1 号头专门找主语、2 号头专门找形容词修饰、3 号头专门看前一个邻近词）。因此 Transformer 把隐藏维度拆成多个平行的注意力头，每个头有自己独立的 $\mathbf{W}_Q^{(h)}, \mathbf{W}_K^{(h)}, \mathbf{W}_V^{(h)}$，各自算一遍点积打分和加权求和，再拼接汇总。

### 3. 点积长度干扰与现代大模型中的 `QK-Norm`

点积等于 $\|\mathbf{q}\|\,\|\mathbf{k}_i\|\cos\theta_i$，既看方向也看长度（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md) 概念入门 §1）。在长文本训练或超大规模模型（如 ViT-22B、Gemma 2、Qwen3）中，随着训练推进，某些特定 token（例如句首或标点符号的“注意力汇聚点” Attention Sink）的 $\|\mathbf{k}\|$ 或 $\|\mathbf{q}\|$ 会越学越大，导致点积绝对值飙升、Softmax 熵塌缩（几乎只看一个点）甚至引发梯度爆炸或 `bfloat16` 溢出。

为了从根源上抑制长度失控，现代架构流行在点积前增加 **`QK-Norm`**：先对 $\mathbf{q}$ 和 $\mathbf{k}_i$ 分别做 RMSNorm 或 LayerNorm，把向量长度强行锁在受控半径内，再计算 $\frac{\hat{\mathbf{q}}\cdot\hat{\mathbf{k}}_i}{\sqrt{d_k}}$（或配合可学习缩放系数，思路与 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3 及 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 余弦分类器一脉相承）。

### 4. 代码实现与数值细节

下面的 NumPy 脚本完整演示了原始分数计算、余弦检验、未缩放与缩放 Softmax 的差异、因果掩码清零，以及最终对 Value 向量的加权求和：

```python
import numpy as np

q = np.array([2.0, 1.0, -1.0])
K = np.array([
    [1.0, 0.0, 1.0],
    [2.0, 1.0, 0.0],
    [-1.0, 1.0, 2.0],
])
V = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [1.0, 1.0],
])

def softmax(logits):
    shifted = logits - np.max(logits)
    exps = np.exp(shifted)
    return exps / np.sum(exps)

# 1. 原始点积分数与余弦相似度
raw_scores = K @ q
cos_sims = raw_scores / (np.linalg.norm(q) * np.linalg.norm(K, axis=1))
print("原始点积分数:", raw_scores)
print("余弦相似度  :", np.round(cos_sims, 4))

# 2. 未缩放 Softmax vs 缩放点积 Softmax (d_k = 3)
alpha_raw = softmax(raw_scores)
d_k = q.shape[0]
scaled_scores = raw_scores / np.sqrt(d_k)
alpha_scaled = softmax(scaled_scores)
print("未缩放权重  :", np.round(alpha_raw, 4))
print("缩放后分数  :", np.round(scaled_scores, 4))
print("缩放后权重  :", np.round(alpha_scaled, 4))

# 3. 因果掩码示例：假设当前 Query 位于第 2 个位置，第 3 个 Key (K3) 处于未来
causal_scores = scaled_scores.copy()
causal_scores[2] = -np.inf
print("屏蔽未来 K3 后的权重:", np.round(softmax(causal_scores), 4))

# 4. 加权求和 Value 得到输出向量
output = alpha_scaled @ V
print("最终注意力输出 (Value 加权平均):", np.round(output, 4))
```

运行输出：

```text
原始点积分数: [ 1.  5. -3.]
余弦相似度  : [ 0.2887  0.9129 -0.5   ]
未缩放权重  : [1.800e-02 9.817e-01 3.000e-04]
缩放后分数  : [ 0.5774  2.8868 -1.7321]
缩放后权重  : [0.0895 0.9016 0.0089]
屏蔽未来 K3 后的权重: [0.0903 0.9097 0.    ]
最终注意力输出 (Value 加权平均): [0.0984 0.9105]
```

> **数值细节**：代码中的 `logits - np.max(logits)`（即 Safe Softmax）在工程中必不可少——如果原始点积非常大（例如 $1000$），直接算 `np.exp(1000)` 会在 `float32`/`float64` 中立刻溢出为 `inf` 并得出 `NaN`；减去最大值不改变 Softmax 数学结果，却能保证所有指数项严格不超过 $e^0 = 1$。

### 5. 常见误区 (Common Pitfalls)

* **误区 1：以为 Transformer 注意力直接拿 $\mathbf{q}\cdot\mathbf{k}_i$ 进 Softmax，忘了除以 $\sqrt{d_k}$**。维度 $d_k$ 较大时，不缩放会导致点积方差膨胀、Softmax 梯度消失。
* **误区 2：以为点积分数最高的 Key 就是注意力机制“输出的向量”**。Key 只负责算相关性打分；真正被按权重 $\alpha_i$ 加权混合输出的是 **Value 向量 $\mathbf{v}_i$**。
* **误区 3：以为注意力权重总是由 $\mathbf{q}\cdot\mathbf{k}_i$ 的绝对大小唯一决定**。实际输出还取决于是否施加了**因果掩码**（未来位置再相似也会被 $-\infty$ 清零）以及同组其他竞争 Key 的相对分数高低（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2）。
* **误区 4：忽略长 Key 对点积打分的拉偏效应**。点积同时受 $\|\mathbf{k}_i\|$ 和角度影响，某些高模长 token 可能凭长度抢占注意力权重，这正是现代大模型引入 `QK-Norm` 的原因。

### 6. 术语加油站 (Terminology Glossary)

* **注意力机制 / 缩放点积注意力 (Attention / Scaled Dot-Product Attention)**：用 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$ 算分数、再经 Softmax 对 Value 加权求和（[第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md#深度学习架构中的向量-vectors-in-deep-learning-architectures)）。
* **Value 向量 (Value Vector)**：注意力机制中实际承载输出内容、按权重 $\alpha_i$ 被加权求和的向量 $\mathbf{v}_i$。
* **因果掩码 (Causal Mask)**：自回归模型中在 Softmax 前将未来位置分数置为 $-\infty$、使对应权重严格为 $0$ 的屏蔽操作。
* **`QK-Norm`**：在点积之前对 Query 与 Key 向量施加 RMSNorm 或 LayerNorm，以控制模长、防止 Softmax 饱和的技术。
* **Self-Attention vs. Cross-Attention**：前者让 Q、K、V 投影自同一条输入序列；后者的 Q 来自当前序列，K、V 来自外部序列。

---

> **核心要点 (Key Takeaway)**:
> **在给定 Query $\mathbf{q} = [2, 1, -1]$ 与三个 Key 时，点积 $\mathbf{q}\cdot\mathbf{k}_i$ 直接给出了原始相关性分数 $[1, 5, -3]$；其中得分最高的 $\mathbf{k}_2$（$5$ 分，余弦 $0.9129$）在 Softmax 后会拿下绝对主导的注意力权重（未缩放 $98.17\%$，按 $\sqrt{3}$ 缩放后 $90.16\%$）。**
>
> 但从手算公式走向真实 Transformer 还有三块关键拼图：第一，高维下必须除以 $\sqrt{d_k}$ 控制方差、再用 Safe Softmax 防止溢出与饱和；第二，Key 只做检索索引，真正被按概率单纯形权重 $\alpha_i$ 融合输出的是各自投影出的 **Value 向量 $\mathbf{v}_i$**；第三，自回归生成还必须通过因果掩码屏蔽未来位置，现代大模型也常借助 `QK-Norm` 来约束向量的模长增长。
