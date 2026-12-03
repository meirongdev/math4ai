# 用点积计算注意力分数：Query、Key 与 Softmax 分配 (Compute Attention Score Using Dot Product: Queries, Keys, and Softmax Allocation)

前面的神经元、卷积滤波器都是拿固定模板去筛选输入；Transformer 的**注意力机制 (Attention Mechanism)** 则像一个动态搜索引擎：当前词发出一条“我想找什么信息”的 **Query（查询向量）**，每个词挂出一块“我这里有什么信息”的 **Key（键向量）**，两者用点积算出匹配分数，经 Softmax 转成权重，再按权重把各个词真正携带内容的 **Value（值向量）** 加权求和（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）。

核心计算是“用同一个 Query 批量与一组 Key 做点积”（[Problem 22](./22-batch-dot-product-across-four-inputs.md) 的矩阵乘向量，也是 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 多个点积比大小的动态版本）。本篇用一个三维的最小例子手算匹配分数 $\mathbf{q}\cdot\mathbf{k}_i$，再补全真实 Transformer 的计算：**为什么要除以 $\sqrt{d_k}$、为什么要加因果掩码，以及为什么 Key 只是索引、真正被融合的是 Value**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 注意力机制的三件套：Query、Key 与 Value

查资料时会区分“搜索关键词”“标题索引”和“正文内容”；注意力机制把每个词的隐藏向量分别乘以三个可学习的投影矩阵 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$，得到三个角色：

| 角色 | 符号 | 形象比喻 | 参与哪一步运算 |
| --- | --- | --- | --- |
| **Query（查询）** | $\mathbf{q} \in \mathbb{R}^{d_k}$ | 当前词发出的“检索需求” | 与每个 Key 做点积打分 |
| **Key（键）** | $\mathbf{k}_i \in \mathbb{R}^{d_k}$ | 第 $i$ 个候选词的“内容索引标签” | 与 Query 做点积，算出相关性分数 |
| **Value（值）** | $\mathbf{v}_i \in \mathbb{R}^{d_v}$ | 第 $i$ 个候选词真正携带的“信息正文” | 乘以 Softmax 权重 $\alpha_i$ 后加权求和 |

把 3 个 Key 按行排成矩阵 $\mathbf{K} \in \mathbb{R}^{3\times d_k}$，一次算出所有匹配分数就是矩阵乘向量（[Problem 22](./22-batch-dot-product-across-four-inputs.md)）：

$$\mathbf{s} = \mathbf{K}\mathbf{q} = \begin{bmatrix} \mathbf{k}_1^T \\ \mathbf{k}_2^T \\ \mathbf{k}_3^T \end{bmatrix}\mathbf{q} = \begin{bmatrix} \mathbf{q}\cdot\mathbf{k}_1 \\ \mathbf{q}\cdot\mathbf{k}_2 \\ \mathbf{q}\cdot\mathbf{k}_3 \end{bmatrix}$$

### 2. 从原始点积到完整的缩放点积注意力

真实 Transformer 不直接拿原始点积当权重，而是依次经过“**缩放 →（可选）掩码 → Softmax 归一化 → Value 加权求和**”四步，即**缩放点积注意力 (Scaled Dot-Product Attention)**：

$$\operatorname{Attention}(\mathbf{q}, \mathbf{K}, \mathbf{V}) = \operatorname{softmax}\left(\frac{\mathbf{q}\mathbf{K}^T}{\sqrt{d_k}} + \mathbf{m}\right)\mathbf{V}$$

1. **为什么要除以 $\sqrt{d_k}$？**
   假设 $\mathbf{q}$ 与 $\mathbf{k}$ 的各分量独立同分布（均值 $0$、方差 $1$），$d_k$ 维点积的方差就是 $d_k$（标准差 $\sqrt{d_k}$，见 [Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）。$d_k = 64$ 或 $128$ 时，原始点积常达到几十，把 Softmax 推入梯度接近 $0$ 的饱和区（接近独热的 argmax）；除以 $\sqrt{d_k}$ 把方差拉回 $1$，相当于给 Softmax 调节温度（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。
2. **掩码 $\mathbf{m}$ 的作用**：
   不应看到的位置（如填充位或未来词）在进 Softmax 之前加上 $-\infty$；由于 $e^{-\infty} = 0$，对应权重严格为 $0$。
3. **Value 加权求和才是“凸组合”**：
   Softmax 权重满足 $\alpha_i > 0$ 且 $\sum_i \alpha_i = 1$（被掩码的位置为 $0$），输出 $\mathbf{o} = \sum_i \alpha_i \mathbf{v}_i$ 正是 [Problem 27](./27-weighted-voting-3-inputs-3-weights.md) 的**概率单纯形上的加权平均**。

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

$\mathbf{k}_2$ 的分数最高（$5$），在本组 Key 中与 $\mathbf{q}$ 最相关；$\mathbf{k}_1$ 略正（$1$）；$\mathbf{k}_3$ 为负（$-3$），与 $\mathbf{q}$ 成钝角。

**Step 5: Softmax 归一化后的权重定性判断**

经过 Softmax $\alpha_i = \dfrac{e^{s_i}}{\sum_j e^{s_j}}$ 后，由于指数函数单调递增，分数最高的 $\mathbf{k}_2$ 获得最大权重；负分数的 $\mathbf{k}_3$ 被压缩到接近 $0$（但仍严格为正，见 [Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2）。

**Step 6（补充）: 未缩放 vs. 缩放 Softmax、余弦相似度与 Value 输出完整演算**

1. **先检验各向量的模长与方向余弦（排除“长 Key 作弊”嫌疑）**：
   $$\|\mathbf{q}\| = \sqrt{2^2 + 1^2 + (-1)^2} = \sqrt{6} \approx 2.4495$$
   $$\|\mathbf{k}_1\| = \sqrt{2} \approx 1.4142, \qquad \|\mathbf{k}_2\| = \sqrt{5} \approx 2.2361, \qquad \|\mathbf{k}_3\| = \sqrt{6} \approx 2.4495$$
   代入余弦公式（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md)）：
   * $\cos\theta_1 = \dfrac{1}{\sqrt{6}\sqrt{2}} = \dfrac{1}{\sqrt{12}} \approx 0.2887$（$\theta_1 \approx 73.22^\circ$）
   * $\cos\theta_2 = \dfrac{5}{\sqrt{6}\sqrt{5}} = \sqrt{\dfrac{5}{6}} \approx 0.9129$（$\theta_2 \approx 24.09^\circ$）
   * $\cos\theta_3 = \dfrac{-3}{\sqrt{6}\sqrt{6}} = -0.5$（$\theta_3 = 120.00^\circ$）
   $\mathbf{k}_2$ 虽然比 $\mathbf{k}_1$ 长（$\sqrt{5} > \sqrt{2}$），但它在方向上也确实最对齐（夹角仅 $24.09^\circ$），高分不是靠长度得来的。
2. **比较“直接用原始分数过 Softmax”与“除以 $\sqrt{d_k} = \sqrt{3}$ 后再过 Softmax”**：
   | 候选 Key | 原始分数 $s_i$ | 未缩放权重 $\alpha^{\text{raw}}_i$ | 缩放分数 $s_i / \sqrt{3}$ | 缩放后权重 $\alpha^{\text{scaled}}_i$ |
   | --- | --- | --- | --- | --- |
   | $\mathbf{k}_1$ | $1$ | $\approx 0.0180$（$1.80\%$） | $\approx 0.5774$ | $\approx 0.0895$（$8.95\%$） |
   | $\mathbf{k}_2$ | $5$ | $\approx 0.9817$（$98.17\%$） | $\approx 2.8868$ | $\approx 0.9016$（$90.16\%$） |
   | $\mathbf{k}_3$ | $-3$ | $\approx 0.0003$（$0.03\%$） | $\approx -1.7321$ | $\approx 0.0089$（$0.89\%$） |
   即使 $d_k = 3$，不缩放时最高分领先第二名 $4$ 分，就让 $\mathbf{k}_2$ 独占 $98.17\%$ 的权重、$\mathbf{k}_1$ 只剩 $1.80\%$；除以 $\sqrt{3} \approx 1.732$ 后，$\mathbf{k}_1$ 保留近 $9\%$，分布更平滑，梯度也不易消失。
3. **算完权重之后，用 Value 合成最终输出**：
   假设三个位置各自携带 2 维内容向量 $\mathbf{v}_1 = [1, 0]$、$\mathbf{v}_2 = [0, 1]$、$\mathbf{v}_3 = [1, 1]$。输出不是 $\mathbf{k}_2$，而是按缩放权重混合的 $\mathbf{v}_i$：
   $$\mathbf{o} = 0.0895\,[1, 0] + 0.9016\,[0, 1] + 0.0089\,[1, 1] = [0.0984,\ 0.9105]$$
   输出以 $\mathbf{v}_2$ 为主（$0.91$），也吸纳了约 $10\%$ 来自 $\mathbf{v}_1$ 与 $\mathbf{v}_3$ 的上下文。

把 Step 1–6 串起来，就是一次完整的缩放点积注意力（每行是一个 Key 所在的位置）：

```text
      score      scaled       weight
      q . k_i    / sqrt(3)    softmax       Value               a_i * v_i
k1    +1    -->  +0.5774 -->  0.0895   x    v1 = [1, 0]    =    [0.0895,      0]
k2    +5    -->  +2.8868 -->  0.9016   x    v2 = [0, 1]    =    [     0, 0.9016]
k3    -3    -->  -1.7321 -->  0.0089   x    v3 = [1, 1]    =    [0.0089, 0.0089]
                              ------                            ----------------  sum
                              1.0000                        o = [0.0984, 0.9105]
```

* 前三列是打分（Step 1–4）、缩放与 Softmax（Step 6）：权重一列之和为 $1$，$90.16\%$ 落在 $\mathbf{k}_2$ 上；
* 后两列是加权求和：每个位置的 Value 乘以自己的权重，再按列相加得到 $\mathbf{o}$。Key 只参与打分，输出只由 Value 混合而成。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 为什么完整 Self-Attention 要拆成三套投影（且是非对称的）？

本题的 $\mathbf{q}$ 和 $\mathbf{k}_i$ 是直接给定的。在实际 Transformer 层里，每个词 $i$ 只有一个输入向量 $\mathbf{x}_i$，要通过三个独立矩阵 $\mathbf{W}_Q, \mathbf{W}_K, \mathbf{W}_V$ 变成不同角色：

$$\mathbf{q}_i = \mathbf{W}_Q \mathbf{x}_i, \qquad \mathbf{k}_j = \mathbf{W}_K \mathbf{x}_j, \qquad \mathbf{v}_j = \mathbf{W}_V \mathbf{x}_j$$

如果省掉 $\mathbf{W}_Q$ 和 $\mathbf{W}_K$、直接用 $\mathbf{x}_i \cdot \mathbf{x}_j$ 打分，会有两个问题：
1. **只能算对称相似度（自己最像自己）**：$\mathbf{x}_i \cdot \mathbf{x}_j = \mathbf{x}_j \cdot \mathbf{x}_i$，而且 $\mathbf{x}_i$ 与自己的点积 $\|\mathbf{x}_i\|^2$ 往往最大，每个词几乎只看自己；
2. **无法表达“A 需要 B，但 B 不需要 A”的有向关系**：代词 `it` 需要向前关注主语 `the animal`，但 `animal` 并不需要关注后面的 `it`。拆开 $\mathbf{W}_Q$ 和 $\mathbf{W}_K$ 后，分数矩阵 $\mathbf{Q}\mathbf{K}^T$ 是**非对称**的，可以学出有方向的检索关系。

$\mathbf{Q}, \mathbf{K}, \mathbf{V}$ 都投影自同一条序列时叫**自注意力 (Self-Attention)**；$\mathbf{q}$ 来自一个序列（如解码器）、$\mathbf{K}, \mathbf{V}$ 来自另一个序列（如编码器或外部记忆）时叫**交叉注意力 (Cross-Attention)**。

### 2. 因果掩码 (Causal Mask) 与多头注意力 (Multi-Head Attention)

GPT、LLaMA 等实际大模型还有两处与本题的单头、无掩码计算不同：

* **因果掩码 (Causal Mask)**：自回归文本生成中，第 $t$ 个词不能看到第 $t+1$ 个词及之后的“未来信息”。假设 Step 6 中当前 Query 位于第 $2$ 个位置、$\mathbf{k}_3$ 是未来词，Softmax 之前就必须把第 $3$ 个分数设为 $-\infty$：缩放分数变为 $[0.5774,\ 2.8868,\ -\infty]$，权重变成 $[0.0903,\ 0.9097,\ 0]$，切断了来自未来位置的信息（若 $\mathbf{k}_2$ 处在未来，即便它原始得分高达 $5$，权重也会被清零）。
* **多头注意力 (Multi-Head Attention, MHA)**：一个词往往同时需要关注多种关系（例如一个头找主语、一个头找修饰语、一个头看前一个邻近词）。Transformer 因此把隐藏维度拆成多个并行的注意力头，每个头有自己的 $\mathbf{W}_Q^{(h)}, \mathbf{W}_K^{(h)}, \mathbf{W}_V^{(h)}$，各自做一遍点积打分、Softmax 和加权求和，再拼接汇总（完整张量流见 [Problem 30](./30-multi-head-dot-product-simplified.md) AI 拓展 §1）。

### 3. 点积长度干扰与现代大模型中的 `QK-Norm`

点积等于 $\|\mathbf{q}\|\,\|\mathbf{k}_i\|\cos\theta_i$，既看方向也看长度（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §1，[Problem 25](./25-dot-product-in-cosine-similarity-formula.md) 概念入门 §1）。在长时间训练的大模型中，部分 token 的 $\|\mathbf{q}\|$ 或 $\|\mathbf{k}\|$ 可能越学越大，使注意力 logit 的绝对值飙升：Softmax 的熵塌缩（几乎只看一个位置），严重时训练发散；ViT-22B（Dehghani et al., 2023）就观察到了这种发散。用 `float16` 训练时，过大的 logit 还可能溢出（`bfloat16` 的指数范围与 `float32` 相同，不易溢出，但尾数位少、精度低）。

常见的对策有两种：

* **`QK-Norm`**：在点积前先对 $\mathbf{q}$ 和 $\mathbf{k}_i$ 分别做 RMSNorm 或 LayerNorm，把向量长度控制在固定的量级（RMSNorm 后长度约为 $\sqrt{d_k}$，再乘可学习的增益），然后照常计算缩放点积。这时点积约为 $d_k\cos\theta$ 再受增益影响，并不严格等于余弦（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md) AI 拓展 §2）；只有 L2 归一化才得到严格的余弦（思路同 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 的余弦分类器）。ViT-22B、Gemma 3、Qwen3 都采用了它。
* **Logit 软截断 (Logit Soft-Capping)**：把注意力 logit $s$ 换成 $c\tanh(s/c)$，使它的绝对值不超过 $c$，而 $s$ 较小时几乎不变。Gemma 2 用的是这种做法（注意力 logit 取 $c = 50$）；Gemma 3 改用了 QK-Norm。

### 4. 代码实现与数值细节

下面的脚本依次演示原始分数与余弦、未缩放与缩放 Softmax、因果掩码清零，以及对 Value 的加权求和：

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

> **数值细节**：代码中的 `logits - np.max(logits)`（Safe Softmax）在工程中必不可少：若原始分数很大（如 $1000$），`np.exp(1000)` 在 `float32`/`float64` 中都会溢出为 `inf`，再相除得到 `NaN`。减去最大值不改变 Softmax 的结果，却保证所有指数项不超过 $e^0 = 1$。

### 5. 常见误区 (Common Pitfalls)

* **把得分最高的 Key 当成输出**：Key 只负责打分，按权重 $\alpha_i$ 混合输出的是 **Value 向量 $\mathbf{v}_i$**（Step 6 第 3 点）。
* **以为一个 Key 的权重只由它自己的 $\mathbf{q}\cdot\mathbf{k}_i$ 决定**：Softmax 看的是同组 Key 之间的相对分数（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2），因果掩码还会把未来位置清零，无论它多相似（AI 拓展 §2）。
* **忘了除以 $\sqrt{d_k}$，或忽略长 Key 的拉偏**：前者让高维下的 Softmax 饱和（概念入门 §2），后者让高模长 token 凭长度抢占权重（AI 拓展 §3）。

---

> **核心要点 (Key Takeaway)**:  
> **在给定 Query $\mathbf{q} = [2, 1, -1]$ 与三个 Key 时，点积 $\mathbf{q}\cdot\mathbf{k}_i$ 直接给出了原始相关性分数 $[1, 5, -3]$；其中得分最高的 $\mathbf{k}_2$（$5$ 分，余弦 $0.9129$）在 Softmax 后会拿下绝对主导的注意力权重（未缩放 $98.17\%$，按 $\sqrt{3}$ 缩放后 $90.16\%$）。**
>
> 走向真实 Transformer 还要补上三点：$d_k$ 变大时要除以 $\sqrt{d_k}$ 控制分数的方差、避免 Softmax 饱和（减去最大值的 Safe Softmax 只防止 `exp` 溢出，不改变结果，也缓解不了饱和）；Key 只负责打分，按权重 $\alpha_i$ 混合输出的是 Value 向量 $\mathbf{v}_i$；自回归生成还要用因果掩码屏蔽未来位置。
