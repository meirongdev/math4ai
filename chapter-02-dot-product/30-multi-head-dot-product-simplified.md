# 多头点积（简化版）：并行子空间与为什么必须有各头 Softmax (Multi-Head Dot Product (Simplified): Parallel Subspaces and Why Per-Head Softmax Matters)

在 [Problem 29](./29-compute-attention-score-using-dot-product.md) 中，我们看到单个注意力头是如何用 $\mathbf{q}\cdot\mathbf{k}_i$ 算匹配分数的。但现实语言里的关系往往不只一种：读到“他在公园里看见了那只昨晚丢失的小狗”时，模型可能想同时追踪**语法主语**（“他”）、**时间修饰**（“昨晚”）和**核心宾语**（“小狗”）。如果整个注意力层只有一套 Softmax 权重分布，往往顾此失彼。于是 Transformer 采用了**多头注意力 (Multi-Head Attention, MHA)**：把高维特征拆成多个更小的**子空间 (Subspace)**（称为“头”），让每个头独立算自己的点积与注意力分配，最后再拼回统一空间融合。

本篇用手算走一遍简化的“双头点积 → 拼接 → 投影”流程。不过在这一看似顺理成章的简化例子里，正藏着理解多头注意力最核心的一把钥匙：**如果各个头不先各自做非线性 Softmax（并对 Value 加权求和），而是直接把原始点积分数拼起来做线性投影，它在数学上就会退化成一次普通的单头点积——多头之所以比单头强，全靠“先按头独立 Softmax，再拼接 Value 输出”这一非线性分叉**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 拆分维度不增加总计算量，却换来了多个独立视角

假设模型隐藏维度为 $d_{\text{model}} = 4$，如果把它拆成 $H = 2$ 个头，每个头分得 $d_h = d_{\text{model}} / H = 2$ 维子空间：

* **单头（$4$ 维）**做一次点积 $\mathbf{q}\cdot\mathbf{k} = q_1 k_1 + q_2 k_2 + q_3 k_3 + q_4 k_4$，一共做 $4$ 次乘法；
* **双头（各 $2$ 维）**分别算 $\mathbf{q}_1\cdot\mathbf{k}_1 = q_1 k_1 + q_2 k_2$（$2$ 次乘法）与 $\mathbf{q}_2\cdot\mathbf{k}_2 = q_3 k_3 + q_4 k_4$（$2$ 次乘法），总乘法次数**依然是 $4$ 次**。

把 $d_{\text{model}}$ 拆成 $H$ 个独立头几乎不增加单个 token 对的点积乘加次数（FLOPs），却让不同头可以学出截然不同的投影子空间（[Problem 23](./23-reconstruct-input-signal-using-dot-product.md) 的子空间拆分视角），从而同时关注多类模式。

### 2. 为什么不能“拼接原始分数再线性投影”，而必须“先按头 Softmax”？

对比下面两种“拼接 + 投影”的结构差异：

1. **只拼接原始点积分数并线性加权**（即本篇练习采用的极简演示）：
   $$\text{输出} = w_{p,1}(\mathbf{q}_1\cdot\mathbf{k}_1) + w_{p,2}(\mathbf{q}_2\cdot\mathbf{k}_2)$$
   因为点积本身对各分量是线性的（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 概念入门 §1），把两个头重新拼成长向量 $\mathbf{q} = [\mathbf{q}_1; \mathbf{q}_2]$ 和 $\mathbf{k} = [\mathbf{k}_1; \mathbf{k}_2]$，上式恰好等于一次单头加权点积 $\mathbf{q}\cdot\operatorname{diag}(w_{p,1}\mathbf{I}_2,\ w_{p,2}\mathbf{I}_2)\,\mathbf{k}$！尤其是取 $\mathbf{w}_p = [0.5, 0.5]$ 时，它就是完整 $4$ 维点积 $\mathbf{q}\cdot\mathbf{k}$ 的 $0.5$ 倍——**线性叠加无法产生超越单头点积的新表达能力**。
2. **真实 Transformer 中的多头注意力**：
   $$\text{head}_h = \operatorname{softmax}\left(\frac{\mathbf{q}_h\mathbf{K}_h^T}{\sqrt{d_h}}\right)\mathbf{V}_h, \qquad \operatorname{MHA} = \operatorname{Concat}(\text{head}_1, \dots, \text{head}_H)\,\mathbf{W}_O$$
   **核心差别就在每个头内部的 Softmax**！Softmax 是强非线性的：它允许头 1 把 $99\%$ 权重投给词 A，同时头 2 把 $97\%$ 权重投给词 B；最后拼接的是各自聚合出来的 **Value 输出向量** $\text{head}_h$，再通过输出投影矩阵 $\mathbf{W}_O$ 把多头信息混合回主干隐藏空间。

---

## 数学符号说明 (Notation)

- **头 1 / 头 2 的查询与键向量 (Per-Head Queries & Keys)**: $\mathbf{q}_1, \mathbf{k}_1 \in \mathbb{R}^2$，$\mathbf{q}_2, \mathbf{k}_2 \in \mathbb{R}^2$
- **头 $h$ 的点积分数 (Per-Head Dot-Product Score)**: $s_h = \mathbf{q}_h\cdot\mathbf{k}_h$（本例 $h \in \{1, 2\}$）
- **拼接分数向量与投影权重 (Concatenated Scores & Projection Weight)**: $\mathbf{s} = [s_1, s_2]^T \in \mathbb{R}^2$，$\mathbf{w}_p = [0.5, 0.5]^T \in \mathbb{R}^2$
- **完整拼接向量 (Full 4D Vector)**: $\mathbf{q}_{\text{full}} = [\mathbf{q}_1;\ \mathbf{q}_2] \in \mathbb{R}^4$，$\mathbf{k}_{\text{full}} = [\mathbf{k}_1;\ \mathbf{k}_2] \in \mathbb{R}^4$
- **真实 MHA 输出投影矩阵 (Output Projection Matrix)**: $\mathbf{W}_O \in \mathbb{R}^{(H d_v)\times d_{\text{model}}}$，作用于拼接后的各头 Value 输出 $[\text{head}_1;\ \dots;\ \text{head}_H]$

---

## 实践练习 (Problem 30)

### 多头点积（简化版）(Multi-Head Dot Product (Simplified))

**难度等级**: Expert (高阶)  
**核心概念**: 多个注意力头如何在各自子空间并行计算独立点积 (How multiple attention heads compute independent dot products in parallel)

#### 问题描述 (Problem Statement)

在一个简化的双头注意力模型中，特征被拆分到两个 $2$ 维子空间。头 1 使用 $\mathbf{q}_1 = [2, 1]$ 和 $\mathbf{k}_1 = [1, 3]$，头 2 使用 $\mathbf{q}_2 = [-1, 2]$ 和 $\mathbf{k}_2 = [2, 1]$。请分别计算每个头的点积分数，将两个分数拼接成向量，并施加投影权重 $\mathbf{w}_p = [0.5, 0.5]$ 得到最终输出，最后结合真实 Transformer 讨论“投影原始分数”与“按头 Softmax 后投影 Value”的本质区别。

#### 给定数值 (Given Values)

$$\text{头 1: }\mathbf{q}_1 = [2, 1],\ \mathbf{k}_1 = [1, 3] \quad \Big| \quad \text{头 2: }\mathbf{q}_2 = [-1, 2],\ \mathbf{k}_2 = [2, 1] \quad \Big| \quad \mathbf{w}_p = [0.5, 0.5]$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “在两个子空间分别算注意力分数” | 分别算两个 $2$ 维点积 $s_1, s_2$ | 求 $\mathbf{q}_1\cdot\mathbf{k}_1$ 与 $\mathbf{q}_2\cdot\mathbf{k}_2$（Step 1–2） |
| “拼接两个头的分数” | 组合成 $2$ 维向量 $\mathbf{s}$ | 写成 $[s_1, s_2]$（Step 3） |
| “施加投影权重 $\mathbf{w}_p$” | 对 $\mathbf{s}$ 做点积 $\mathbf{s}\cdot\mathbf{w}_p$ | 计算线性融合标量（Step 4） |
| “讨论简化版与真实 MHA 的差异” | 无 Softmax 退化性与真实 Value 拼接 | 对比 $0.5(\mathbf{q}_{\text{full}}\cdot\mathbf{k}_{\text{full}})$ 与双头独立 Softmax（Step 5–6） |

#### 双头并行计算示意图 (Two-Head Parallel Dot Product Diagram)

```text
Subspace 1:  Q1 = [ 2, 1] . K1 = [1, 3]  --->  s1 = 5  ---+
                                                          |--> Concat [5, 0] . w_p [0.5, 0.5] = 2.5
Subspace 2:  Q2 = [-1, 2] . K2 = [2, 1]  --->  s2 = 0  ---+
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算头 1 的点积分数**

$$s_1 = \mathbf{q}_1\cdot\mathbf{k}_1 = (2)(1) + (1)(3) = 2 + 3 = 5$$

（用余弦核对：$\cos\theta_1 = \dfrac{5}{\sqrt{5}\sqrt{10}} = \dfrac{1}{\sqrt{2}} \approx 0.7071$，夹角恰好为 $45^\circ$，正向对齐较强。）

**Step 2: 计算头 2 的点积分数**

$$s_2 = \mathbf{q}_2\cdot\mathbf{k}_2 = (-1)(2) + (2)(1) = -2 + 2 = 0$$

（用余弦核对：$\cos\theta_2 = 0$，即 $\mathbf{q}_2 \perp \mathbf{k}_2$，在子空间 2 中正好旋转了 $90^\circ$。）

**Step 3: 拼接两个头的分数**

$$\mathbf{s} = \operatorname{Concat}(s_1, s_2) = [5,\ 0]$$

**Step 4: 用投影权重 $\mathbf{w}_p$ 组合输出**

$$\text{输出} = \mathbf{s}\cdot\mathbf{w}_p = [5,\ 0]\cdot[0.5,\ 0.5] = (5)(0.5) + (0)(0.5) = 2.5$$

**Step 5: 对结果与头 2 为零的解读**

在子空间 1 中 $\mathbf{q}_1$ 与 $\mathbf{k}_1$ 形成了强正匹配（$5$ 分），而在子空间 2 中 $\mathbf{q}_2$ 与 $\mathbf{k}_2$ 正交（$0$ 分）。经过 $\mathbf{w}_p = [0.5, 0.5]$ 均等加权后，总出力为 $2.5$（即两头分数的平均值）。

需要特别注意的是：**在真正的注意力机制中，“头 2 得 $0$ 分”并不自动意味着“头 2 没有输出”**——如果头 2 里还有另一个得 $-5$ 分的 Key，那么得 $0$ 分的 $\mathbf{k}_2$ 在头 2 的 Softmax 里反而会拿走几乎全部权重（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §2）。

**Step 6（补充）: 线性退化验算 vs. 引入“按头独立 Softmax”的威力**

1. **没有 Softmax 时，线性组合等价于单头 $4$ 维点积**：
   把两个头重新接成 $4$ 维完整向量 $\mathbf{q}_{\text{full}} = [2, 1, -1, 2]$、$\mathbf{k}_{\text{full}} = [1, 3, 2, 1]$，直接算 $4$ 维点积：
   $$\mathbf{q}_{\text{full}}\cdot\mathbf{k}_{\text{full}} = (2)(1) + (1)(3) + (-1)(2) + (2)(1) = 5 + 0 = 5$$
   乘以 $0.5$ 恰好就是 $2.5$！这证明了概念入门 §2 的论断：**在点积和投影之间如果不插入非线性的 Softmax 与 Value 聚合，拆成多头再线性加权在代数上毫无增益**。
2. **引入第二位候选词 B，见证真实 MHA 为何压倒单头注意力**：
   设语境中有两个词 A 和 B：A 就是本题的键向量（$\mathbf{k}_{1,A} = [1, 3],\ \mathbf{k}_{2,A} = [2, 1]$），再加入词 B（$\mathbf{k}_{1,B} = [-1, -1],\ \mathbf{k}_{2,B} = [-1, 2]$），两者的 Value 分别为 $\mathbf{v}_A = [1, 0]$ 与 $\mathbf{v}_B = [0, 1]$（两头同取简化）。按真实 MHA（除以 $\sqrt{d_h} = \sqrt{2}$ 后各自过 Softmax）：
   * **头 1 缩放分数**：$[5/\sqrt{2},\ (-3)/\sqrt{2}] \approx [3.5355,\ -2.1213] \xrightarrow{\text{softmax}} [0.9965,\ 0.0035]$ $\implies$ **头 1 几乎全盯着 A 看（$99.65\%$）**，$\text{head}_1 \approx [0.9965,\ 0.0035]$；
   * **头 2 缩放分数**：$[0/\sqrt{2},\ 5/\sqrt{2}] \approx [0,\ 3.5355] \xrightarrow{\text{softmax}} [0.0283,\ 0.9717]$ $\implies$ **头 2 几乎全盯着 B 看（$97.17\%$）**，$\text{head}_2 \approx [0.0283,\ 0.9717]$；
   * **拼接各头 Value 输出**：$\operatorname{Concat}(\text{head}_1, \text{head}_2) \approx [0.9965,\ 0.0035,\ 0.0283,\ 0.9717]$，再由 $\mathbf{W}_O$ 融合成同时包含 A 与 B 两类信息的新向量。
   * **反观单头 $4$ 维注意力**：它必须先把两个子空间混在一起算总点积（对 A 得 $5+0=5$，对 B 得 $-3+5=2$），再除以 $\sqrt{4}=2$ 得 $[2.5, 1.0]$，经单次 Softmax 后权重被迫折中为 $[0.8176, 0.1824]$——**单头只能“既看一点 A 又看一点 B”地模糊折中，而无法像双头那样让两个专家头各自 $99\%$ 聚焦于不同目标**！

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 真实 Transformer 多头注意力的完整张量流

在实际 PyTorch / JAX 实现中，为了把 $H$ 个头放进一次并行的批量矩阵乘法（[Problem 22](./22-batch-dot-product-across-four-inputs.md)），张量会经历“投影 → 拆头（reshape/transpose）→ 并行缩放点积注意力 → 合并头（concat）→ $\mathbf{W}_O$ 投影”五步：

| 步骤 | 张量形状（序列长 $L$，头数 $H$，每头维 $d_h$） | 数学含义 |
| --- | --- | --- |
| 1. 线性投影 | $(L, d_{\text{model}}) \to (L, d_{\text{model}})$ | 一次大矩阵乘同时算出所有头的 $\mathbf{Q}, \mathbf{K}, \mathbf{V}$ |
| 2. 拆分成多头 | $\to (H, L, d_h)$ | 零拷贝 `view` + `transpose`，把向量切进 $H$ 个独立子空间 |
| 3. 并行打分与聚合 | $(H, L, L) \to (H, L, d_h)$ | $H$ 个头互不干扰地做 $\operatorname{softmax}(\mathbf{Q}_h\mathbf{K}_h^T/\sqrt{d_h})\mathbf{V}_h$ |
| 4. 拼接多头输出 | $(H, L, d_h) \to (L, H d_h) = (L, d_{\text{model}})$ | 把每个头提取出的 Value 信息头尾相接 |
| 5. $\mathbf{W}_O$ 输出投影 | $(L, d_{\text{model}}) \times (d_{\text{model}}, d_{\text{model}})$ | 让来自不同头的信息充分交互混合，再加回残差流 |

**为什么最后还要乘一个 $\mathbf{W}_O$？** 如果第 4 步拼接完直接输出，第 1 头的维度永远只留在前 $d_h$ 槽位里，第 2 头永远留在后 $d_h$ 槽位里，各头看到的信息彼此隔离；$\mathbf{W}_O$ 负责把不同子空间抽回来的知识重新旋转混合进统一的特征表示中（在残差流视角下，它相当于每个头各自算完一个加回残差流的低秩贡献之和 $\sum_{h=1}^H \text{head}_h \mathbf{W}_{O,h}$）。

### 2. 从 MHA 到 MQA 与 GQA：如何破解大模型推理的显存瓶颈

标准 MHA 为每个 Query 头都配了一套独立的 Key 和 Value 头。在自回归大模型推理（生成第 10,000 个 token）时，为了不重复计算前面所有词的 $\mathbf{k}, \mathbf{v}$，系统会把历史每一层、每一个头的 Key 和 Value 缓存在显存里，称为 **`KV Cache`**。头数 $H$ 越多、`KV Cache` 显存占用和带宽读取开销（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §1 的内存受限问题）就越惊人！

于是现代大模型演化出两种经典改型：

| 架构 | Query 头数 | Key / Value 头数 | 核心权衡 | 代表模型 |
| --- | --- | --- | --- | --- |
| **MHA (Multi-Head)** | $H$ | $H$（一对一） | 表达能力最强，KV Cache 最大 | 初代 Transformer、GPT-3、LLaMA-1 |
| **MQA (Multi-Query)** | $H$ | $1$（所有 Q 头共享 1 组 KV） | KV Cache 缩减为 $1/H$，但质量略降 | PaLM、Falcon |
| **GQA (Grouped-Query)** | $H$ | $G$（每 $H/G$ 个 Q 头共享 1 组 KV） | 兼具接近 MHA 的质量与接近 MQA 的低显存 | LLaMA 2/3、Qwen、Mistral |

在 GQA 中，同一组内的多个 Query 头各自拥有不同的 $\mathbf{q}_h$（依然在各自子空间独立算点积），但读取显存里同一份共享的 $\mathbf{K}_g, \mathbf{V}_g$，用极小的精度代价把长上下文推理吞吐量提升了数倍。

### 3. 子空间专业化：多头学到了什么？

可解释性研究表明，训练完成的 Transformer 确实会在不同头上演化出分工明确的“专家”：
* 有的头专门关注**前一个或后一个邻近位置**（局部上下文头）；
* 有的头专门把动词连向它的**主语或宾语**（句法依存头）；
* 有的头叫 **Induction Head（归纳头）**：当前文出现过 `[A][B]` 且当前处于 `[A]` 时，专门把高权重投给前文 `[B]` 的位置，直接驱动了大模型的上下文学习 (In-Context Learning) 能力。

### 4. 代码实现与数值细节

下面的 NumPy 脚本完整复现了本题的简化双头计算、它与 4D 单头点积缩放的代数等价性，以及引入第二位候选词 B 后“真实 MHA（独立 Softmax + Value 拼接）”与单头注意力的鲜明对比：

```python
import numpy as np

def softmax(x):
    exps = np.exp(x - np.max(x))
    return exps / np.sum(exps)

# 1. 本题简化流程：两头各自点积 -> 拼接分数 -> 投影
q1, k1 = np.array([2.0, 1.0]), np.array([1.0, 3.0])
q2, k2 = np.array([-1.0, 2.0]), np.array([2.0, 1.0])
w_p = np.array([0.5, 0.5])

scores = np.array([q1 @ k1, q2 @ k2])
print("各头点积分数:", scores, "-> 线性投影:", scores @ w_p)

# 验证：无 Softmax 时线性组合分数等价于完整 4D 点积缩放
q_full = np.concatenate([q1, q2])
k_full = np.concatenate([k1, k2])
print("0.5 * (Q_full @ K_full):", 0.5 * (q_full @ k_full))

# 2. 真实 MHA（含独立 Softmax 与 Value 加权）对比单头 4D 注意力
K1 = np.array([[1.0, 3.0], [-1.0, -1.0]])  # 候选词 A, B 在头 1 的 Key
K2 = np.array([[2.0, 1.0], [-1.0, 2.0]])   # 候选词 A, B 在头 2 的 Key
V1 = np.array([[1.0, 0.0], [0.0, 1.0]])
V2 = np.array([[1.0, 0.0], [0.0, 1.0]])

alpha_h1 = softmax((K1 @ q1) / np.sqrt(2))
alpha_h2 = softmax((K2 @ q2) / np.sqrt(2))
head1_out = alpha_h1 @ V1
head2_out = alpha_h2 @ V2
mha_concat = np.concatenate([head1_out, head2_out])

alpha_single = softmax((np.concatenate([K1, K2], axis=1) @ q_full) / np.sqrt(4))
print("头 1 权重 [A, B]:", np.round(alpha_h1, 4))
print("头 2 权重 [A, B]:", np.round(alpha_h2, 4))
print("MHA 拼接输出    :", np.round(mha_concat, 4))
print("单头 4D 权重    :", np.round(alpha_single, 4))
```

运行输出：

```text
各头点积分数: [5. 0.] -> 线性投影: 2.5
0.5 * (Q_full @ K_full): 2.5
头 1 权重 [A, B]: [0.9965 0.0035]
头 2 权重 [A, B]: [0.0283 0.9717]
MHA 拼接输出    : [0.9965 0.0035 0.0283 0.9717]
单头 4D 权重    : [0.8176 0.1824]
```

### 5. 常见误区 (Common Pitfalls)

* **误区 1：以为真实 Transformer 是把各头的原始分数 $[s_1, s_2]$ 拼起来再做线性投影**。若不经过各自独立的 Softmax 和 Value 聚合，多头线性组合在代数上会退化成一次单头加权点积；真实 MHA 拼接并投影的是各头聚合出的 **Value 向量** $\text{head}_h$。
* **误区 2：以为多头注意力因为拆了多个头，计算量就会翻倍成 $H$ 倍**。每头维度缩小为 $d_h = d_{\text{model}} / H$，因此计算点积的总乘加次数与单个 $d_{\text{model}}$ 维的头完全同阶（多出的开销主要在 $H$ 份注意力矩阵的 Softmax 读写）。
* **误区 3：以为某头得 $0$ 分（正交）就说明该头没有输出任何信息**。注意力权重靠同组 Key 的相对分数决定；如果其他候选词在该头得负分，得 $0$ 分的词反而会主导该头的输出。

### 6. 术语加油站 (Terminology Glossary)

* **多头注意力 (Multi-Head Attention, MHA)**：将 Q、K、V 拆入多个低维子空间并行做缩放点积和 Softmax，再拼接各头 Value 输出并经 $\mathbf{W}_O$ 投影融合。
* **输出投影矩阵 ($\mathbf{W}_O$)**：多头注意力末尾的线性层，用于混合不同头提取的 Value 信息并映射回隐藏维度。
* **分组查询注意力 (Grouped-Query Attention, GQA)**：让多个 Query 头共享同一组 Key/Value 头，大幅压缩大模型推理的 `KV Cache` 显存与带宽开销。
* **`KV Cache`**：自回归生成时把历史 token 算好的 Key 和 Value 向量缓存在显存中，避免每生成一个新词就重算整个上文。

---

> **核心要点 (Key Takeaway)**:
> **在简化双头计算中，头 1 点积为 $5$、头 2 点积为 $0$，拼接为 $[5, 0]$ 后经 $\mathbf{w}_p = [0.5, 0.5]$ 投影得到 $2.5$；由于没有经过非线性 Softmax，这在代数上等价于把两头接成 $4$ 维单头点积后的 $0.5$ 倍（$0.5 \times 5 = 2.5$）。**
>
> 真正让 Transformer 多头注意力比单头更强大的核心机制，是在**拼接之前让每个头各自执行独立的 $\operatorname{softmax}(\mathbf{q}_h\mathbf{K}_h^T/\sqrt{d_h})\mathbf{V}_h$**：这使不同头能在互不干扰的子空间里同时聚焦于不同的目标词（如头 1 对 A 给 $99.65\%$、头 2 对 B 给 $97.17\%$，这是单头一次 Softmax 无法做到的），随后再拼接各头的 **Value 输出** 并经 $\mathbf{W}_O$ 融合成统一表征。
