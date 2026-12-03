# 大模型推理入门：从一次前向传播到逐个生成 token (LLM Inference Primer: From One Forward Pass to Token-by-Token Generation)

> **适合谁读**：读过 [神经元为什么这样计算](./neuron-forward-pass.md)，知道注意力用 Query 与 Key 的点积打分（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md)）、批量矩阵乘法为什么比逐个样本快（[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md)）的读者。

训练把权重调好，**推理 (Inference)** 用调好的权重处理新的输入。对图像分类器，推理就是一次前向传播：输入一张图，输出各类别的概率。对大语言模型 (Large Language Model, LLM)，一次前向传播只给出**下一个 token** 的概率分布；一段回答有多少个 token，前向传播就要循环多少次。

模型只训练一次，部署后却要为大量请求一个个地生成 token，推理因此成为大模型的主要开销之一。本文讲推理用到的数学：生成循环的概率含义，怎样从概率中选出下一个 token，KV Cache 省掉了什么，生成速度的上限由什么决定，以及量化、批处理、投机解码等方法各自改变了公式中的哪一项；最后按时间顺序回顾这些方法的来历和 2024–2026 年的进展。

一句话概括：**推理是用固定的权重做前向传播；大模型的生成是“算出下一个 token 的分布 → 选一个 token → 接到输入末尾”的循环，速度主要取决于每一步要从显存读多少字节。**

> 中文的“推理”也常指模型的推理能力 (Reasoning)，如“推理模型”。本文的“推理”都指 Inference，即运行训练好的模型；两者的联系见 §8。

---

## 数学符号说明 (Notation)

| 符号 | 含义 | 本文例子 |
| --- | --- | --- |
| $x_t$ | 第 $t$ 个 token（它在词表中的编号） | 提示词 $x_1, \dots, x_{T_p}$ |
| $T_p,\ n$ | 提示词的长度、生成的 token 数 | $T_p = 2000$ |
| $\mathbf{z}$ | logits：模型给词表中每个 token 的分数 | $[3, 2, 1.5, 1, -1]$ |
| $\mathbf{p}$ | 下一个 token 的概率分布，$\mathbf{p} = \operatorname{softmax}(\mathbf{z}/\tau)$ | $p_{\text{好}} = 0.5732$ |
| $\tau$ | 温度 (Temperature) | $0.5,\ 1,\ 2$ |
| $\mathbf{k}_j,\ \mathbf{v}_j$ | 位置 $j$ 的 Key 与 Value 向量（每层、每个 KV 头各一份） | KV Cache 缓存的就是它们 |
| $P$ | 模型参数量 | Llama 3.1 8B：$P \approx 8.03 \times 10^9$ |
| $B$ | 同一步一起解码的请求数（批大小） | $1,\ 32$ |
| $q,\ \alpha,\ \gamma$ | 投机解码中草稿模型的分布、草稿 token 的接受率、每轮草稿 token 数 | $\alpha \approx 0.8,\ \gamma = 4$ |
| $s$ | 量化的缩放系数 (Scale) | $s = 0.50/7$ |

---

## 1. 推理与训练有什么不同 (Inference vs. Training)

| | 训练 | 推理 |
| --- | --- | --- |
| 计算 | 前向 + 反向 + 更新权重 | 只有前向 |
| 权重 | 每一步都在变 | 固定不变 |
| 每个参数占的显存 | 混合精度 Adam 约 $16$ 字节，另加激活（[Problem 46](../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §2） | BF16 下 $2$ 字节，另加 KV Cache（§4） |
| 中间结果 | 激活要留到反向传播用完（[反向传播入门](./backpropagation.md) §4.2） | 用完即可丢弃，KV Cache 除外 |
| 一段文本的各个位置 | 同时计算 | 一个接一个生成 |
| 关心的指标 | 吞吐量、损失下降 | 延迟、吞吐量、每个 token 的成本 |

表中有两行需要解释：

* **代码中的切换**：PyTorch 推理前要调用 `model.eval()`，让 Dropout 不再随机丢弃、BatchNorm 改用训练时累计的均值与方差，此时它就是一个固定的仿射变换（[Problem 49](../chapter-04-linear-layers/49-stack-two-linear-layers.md) AI 拓展 §3）；再用 `torch.no_grad()` 或 `torch.inference_mode()` 关掉梯度记录，不再为反向传播保存激活。
* **训练能并行，生成只能串行**：训练时整段文本是已知的，因果掩码 (Causal Mask) 让每个位置只看到它之前的 token（[Problem 29](../chapter-02-dot-product/29-compute-attention-score-using-dot-product.md) AI 拓展 §2），一次前向传播就能同时算出每个位置对“下一个 token”的预测，再与真实文本逐一比较。生成时，第 $t+1$ 个 token 要等第 $t$ 个选出来才知道输入是什么，只能一步一步地算。后面几节都由这个差别而来。

---

## 2. 自回归生成：把一句话的概率拆成一串条件概率 (Autoregressive Generation)

一段文本 $x_1, \dots, x_T$ 的概率，按概率的乘法规则 (Chain Rule of Probability) 可以拆成一串条件概率：

$$P(x_1, \dots, x_T) = P(x_1)\,P(x_2 \mid x_1)\,P(x_3 \mid x_1, x_2)\cdots = \prod_{t=1}^{T} P(x_t \mid x_1, \dots, x_{t-1})$$

这一步不需要任何假设，任何联合分布都能这样拆。语言模型学的就是其中每个因子：输入前 $t$ 个 token，取最后一个位置的隐藏向量 $\mathbf{h}_t$，与 unembedding 矩阵 $\mathbf{W}_U$ 的每一行做点积，得到每个 token 的 logit $\mathbf{z} = \mathbf{W}_U\mathbf{h}_t$（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §1），再经 Softmax 得到 $P(x_{t+1} \mid x_1, \dots, x_t)$。

所以生成是**自回归 (Autoregressive)** 的：每选出一个 token，就把它接到输入末尾，作为下一步的条件。

```text
    +---------------------------------------------------------+
    |   append x_t+1 to the input, then repeat                |
    v                                                         |
x_1 .. x_t --> [ forward pass ] --> z_t --> [ sampler ] --> x_t+1
               weights W                    tau, top-k,
               + KV cache                   top-p, min-p
```

遇到结束符 (End-of-Sequence, EOS) 或达到长度上限时停止。一次请求分成两个阶段：

| 阶段 | 每次前向传播的输入 | 主要的矩阵运算 | 产出 |
| --- | --- | --- | --- |
| Prefill | 整段提示词，$T_p$ 个 token 一起算 | $(T_p \times d)$ 矩阵乘权重，GEMM | 第一个输出 token 的分布，以及提示词各位置的 K、V |
| Decode | 上一步选出的 $1$ 个 token | $(1 \times d)$ 向量乘权重，GEMV | 下一个 token 的分布 |

GEMM 与 GEMV 在 GPU 上的效率差别见 [Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1，§5 会用它估算生成速度。

---

## 3. 从 logits 到下一个 token：解码策略 (Decoding Strategies)

模型只给出分布，选哪个 token 由**解码策略 (Decoding Strategy)** 决定。解码策略不改变模型，只改变怎样从 $\mathbf{p}$ 中取 token，所以同一个模型换一种策略，回答的风格就会不同。

本节用同一个例子：提示词是“今天天气很”，设词表只有 $5$ 个候选，模型给出的 logits 如下（分母 $\sum_i e^{z_i} = 35.042$）。

| 候选 | 好 | 热 | 冷 | 晴朗 | 蓝 |
| --- | --- | --- | --- | --- | --- |
| logit $z_i$ | $3.0$ | $2.0$ | $1.5$ | $1.0$ | $-1.0$ |
| $e^{z_i}$ | $20.086$ | $7.389$ | $4.482$ | $2.718$ | $0.368$ |
| $p_i = e^{z_i}/35.042$ | $0.5732$ | $0.2109$ | $0.1279$ | $0.0776$ | $0.0105$ |

“很蓝”不通顺，模型只给了约 $1\%$ 的概率。下面几种策略的区别，主要在于怎样对待这种低概率的“长尾”。

### 3.1 贪心解码 (Greedy Decoding)

每一步取概率最大的 token（argmax），本例选“好”。它是确定的：同样的输入总得到同样的输出。缺点是总沿着局部最可能的路径走，容易生成平淡、重复的文本（§9 的小模型就出现了重复片段）。

### 3.2 温度：让分布变尖或变平

先把 logits 除以温度 $\tau$ 再做 Softmax：$\mathbf{p} = \operatorname{softmax}(\mathbf{z}/\tau)$。

* $\tau = 0.5$：$\mathbf{z}/\tau = [6, 4, 3, 2, -2]$，logit 之间的差距翻倍，$\mathbf{p} = [0.8307, 0.1124, 0.0414, 0.0152, 0.0003]$，分布变尖；
* $\tau = 2$：$\mathbf{z}/\tau = [1.5, 1, 0.75, 0.5, -0.5]$，差距减半，$\mathbf{p} = [0.3873, 0.2349, 0.1829, 0.1425, 0.0524]$，分布变平，“蓝”的概率升到约 $5\%$。

$\tau \to 0$ 时退化为贪心解码，$\tau = 1$ 是模型原本的分布。Softmax 只看 logit 之间的差（[Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §2），温度把所有差距按同一比例 $1/\tau$ 放大或缩小，所以只改变分布的尖锐程度，不改变候选的排序。它与余弦 logit 乘以缩放系数是同一个运算（[Problem 20](../chapter-02-dot-product/20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。

### 3.3 截断长尾，再重新归一化

真实词表有十几万个 token（Llama 3 是 $128{,}256$ 个），不通顺的 token 各自概率很小，加起来却可能不小。下面三种方法先删去一部分 token，再把剩下的概率除以它们的和，使总和回到 $1$（本例都在 $\tau = 1$ 的分布上截断）：

| 方法 | 保留哪些 token | 本例参数 | 保留 | 重新归一化后 |
| --- | --- | --- | --- | --- |
| Top-k 采样（Fan 等人，2018） | 概率最大的 $k$ 个 | $k = 2$ | 好、热（和为 $0.7840$） | $[0.7311,\ 0.2689]$ |
| Top-p 采样，即核采样 (Nucleus Sampling)（Holtzman 等人） | 按概率从大到小累加，直到累计概率首次达到 $p$ | $p = 0.9$ | 好、热、冷（累计 $0.5732 \to 0.7840 \to 0.9119$） | $[0.6285,\ 0.2312,\ 0.1402]$ |
| Min-p 采样（Nguyen 等人，ICLR 2025） | 概率不低于 $p_{\min}\cdot\max_i p_i$ 的 token | $p_{\min} = 0.1$，门槛 $0.0573$ | 除“蓝”以外的 $4$ 个 | $[0.5793,\ 0.2131,\ 0.1293,\ 0.0784]$ |

* **Top-k** 保留的个数固定：模型很有把握时（一个 token 占 $99\%$）仍保留 $k$ 个，没有把握时又可能删掉合理的候选。
* **Top-p** 按累计概率截断，保留的个数随分布自动变化。
* **Min-p** 的门槛与最大概率成正比：模型越有把握，门槛越高，候选越少。

### 3.4 按概率抽样

从保留下来的分布中抽一个 token。常用的做法是取一个 $[0, 1)$ 内均匀分布的随机数 $u$，看它落在累积概率的哪一段。上面 Top-p 分布的累积概率是 $[0.6285,\ 0.8598,\ 1]$：$u = 0.62$ 落在第一段，选“好”；$u = 0.70$ 落在第二段，选“热”。PyTorch 的 `torch.multinomial` 就是按给定的概率抽样。

### 3.5 束搜索 (Beam Search)

束搜索每一步保留总对数概率 $\sum_t \ln P(x_t \mid x_1, \dots, x_{t-1})$ 最高的 $b$ 条候选序列，追求整句的概率最大。它适合机器翻译、语音识别这类答案基本由输入决定的任务。用于开放式续写时，Holtzman 等人（2019 年发布于 arXiv，后发表于 ICLR 2020）发现，束搜索这类追求最大概率的方法让 GPT-2 的输出平淡并陷入重复循环；他们提出的核采样就是为了解决这个问题。对话模型因此通常用“温度 + 截断 + 抽样”，而不用束搜索。

---

## 4. KV Cache：用显存换掉重复计算 (The KV Cache)

### 4.1 为什么可以缓存

生成第 $t+1$ 个 token 时，最后一个位置在某一层、某个头的注意力输出是

$$\mathbf{o}_t = \sum_{j=1}^{t} a_j\,\mathbf{v}_j, \qquad a_j = \frac{\exp(\mathbf{q}_t\cdot\mathbf{k}_j/\sqrt{d_k})}{\sum_{i=1}^{t}\exp(\mathbf{q}_t\cdot\mathbf{k}_i/\sqrt{d_k})}$$

它要用到所有过去位置的 $\mathbf{k}_j$、$\mathbf{v}_j$。由于因果掩码，位置 $j$ 在每一层的隐藏向量只依赖 $x_1, \dots, x_j$，之后生成的 token 不会改变它，所以 $\mathbf{k}_j$、$\mathbf{v}_j$ 一旦算出就不再变化。把它们存在显存里，每一步只为新 token 计算一行 $\mathbf{q}$、$\mathbf{k}$、$\mathbf{v}$，这就是 **KV Cache**。Query 不用缓存：过去位置的 Query 只在它们自己那一步用过。

这个结论依赖因果掩码。BERT 这类双向编码器的每个位置都能看到后面的 token，序列变长后前面位置的 K、V 也会变，不能这样缓存。

### 4.2 省掉了什么，没省掉什么

不缓存时，各层的 K、V 依赖上一层所有位置的隐藏向量，每一步都要对全部位置重跑整个前向传播。设提示词 $T_p = 1000$，再生成 $n = 1000$ 个 token，第 $i$ 步的输入有 $999 + i$ 个位置，每个线性层一共要处理

$$1000 + 1001 + \cdots + 1999 = 1{,}499{,}500 \text{ 行}$$

用 KV Cache 时，Prefill 处理 $1000$ 行，之后 $999$ 步各处理 $1$ 行，共 $1999$ 行，少了约 $750$ 倍。

没省掉的是注意力本身：新 token 的 Query 仍要与全部 $t$ 个 Key 做点积，再对 $t$ 个 Value 加权求和，每一步的这部分计算和要读的缓存都与 $t$ 成正比。所以上下文越长，每一步越慢。

### 4.3 KV Cache 有多大

每个 token 要缓存的字节数（推导见 [Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §2）是

$$2 \times n_{\text{layers}} \times n_{\text{kv}} \times d_h \times (\text{每个数的字节数})$$

Llama 3.1 8B 有 $32$ 层、$8$ 个 KV 头（GQA）、$d_h = 128$，用 BF16 存储时每个 token 占 $2 \times 32 \times 8 \times 128 \times 2 = 131{,}072$ 字节，即 $128$ KiB。它支持 $128$K（$131{,}072$）个 token 的上下文，一条满长度序列的 KV Cache 是 $16$ GiB，比模型权重（$8.03 \times 10^9 \times 2$ 字节 $\approx 16.06$ GB $\approx 14.96$ GiB）还大。若改用每个 Query 头都有自己的 K、V 的 MHA（$32$ 个 KV 头），会再大 $4$ 倍。KV Cache 还随并发请求数线性增长：每个请求的 K、V 只属于它自己。

### 4.4 压缩 KV Cache 的五条路线

上面的公式再乘以序列长度 $L$，就是一条序列的 KV Cache。压缩它的方法，各自减小其中一个因子：

| 减小的因子 | 做法 | 代价与说明 |
| --- | --- | --- |
| KV 头数 $n_{\text{kv}}$ | MQA（Shazeer，2019）让所有 Query 头共享 $1$ 组 K、V；GQA（Ainslie 等人，2023）按组共享 | 见 [Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md) AI 拓展 §2 |
| $n_{\text{kv}} \times d_h$ | MLA（DeepSeek-V2，2024）只缓存一个低维潜向量，用时再投影出各头的 K、V | 见 [Problem 23](../chapter-02-dot-product/23-reconstruct-input-signal-using-dot-product.md) AI 拓展 §4；DeepSeek 报告 V2 的 KV Cache 比自家的稠密模型 DeepSeek 67B 少 $93.3\%$ |
| 每个数的字节数 | 用 FP8 等低精度格式存储 K、V | 要在目标任务上检查精度损失 |
| 长度 $L$ | 滑动窗口注意力 (Sliding Window Attention) 只保留最近 $W$ 个 token 的 K、V（Mistral 7B 用 $W = 4096$）；DeepSeek-V4（2026 年 4 月）把相邻 token 的 K、V 压缩合并，部分层再只对挑选出的条目做注意力 | 窗口之外的内容只能经多层间接传递；压缩与稀疏结构要在训练时就采用。DeepSeek 报告在 $100$ 万 token 的上下文下，V4-Pro 的 KV Cache 约为 V3.2 的 $10\%$ |
| 保留 KV Cache 的层数 | 线性注意力 (Linear Attention) 类的层把全部历史压缩成一个固定大小的状态，不随 $L$ 增长；Qwen3-Next（2025 年 9 月）与 Kimi Linear（2025 年 10 月）约每 $4$ 层中只有 $1$ 层是普通注意力 | Kimi Linear 报告 KV Cache 最多减少 $75\%$；固定大小的状态不能精确地回看任意一个早期 token |

---

## 5. 生成速度的上限：Prefill 算得多，Decode 读得多 (Speed Limits)

每一步的时间至少是“从显存读数据的时间”与“做计算的时间”中较大的那个：

$$t_{\text{step}} \ge \max\!\left(\frac{\text{要读的字节数}}{\text{显存带宽}},\ \frac{\text{浮点运算次数}}{\text{峰值算力}}\right)$$

这是屋顶线模型 (Roofline Model) 的另一种写法（[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。下面用 Llama 3.1 8B（BF16 权重 $16.06$ GB）在 NVIDIA H100 SXM 上估算：显存带宽约 $3.35$ TB/s，BF16 稠密峰值约 $989$ TFLOPS，拐点约 $989/3.35 \approx 295$ FLOP/byte。前向传播每个 token 约 $2P = 1.606 \times 10^{10}$ FLOPs（[Problem 46](../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §3）。下面都不计注意力分数的计算，得到的是理想化的下限。

**Step 1：Decode，$B = 1$，上下文 $4096$ 个 token**。

* 读数据：权重 $16.06\ \text{GB} / 3.35\ \text{TB/s} \approx 4.79$ ms；KV Cache $4096 \times 128$ KiB $= 512$ MiB $\approx 0.537$ GB，约 $0.16$ ms；合计约 $4.95$ ms。
* 计算：$1.606 \times 10^{10} / (989 \times 10^{12}) \approx 0.016$ ms。

读数据的时间是计算的约 $300$ 倍，GPU 的算力绝大部分闲着。每秒最多约 $1/4.95\ \text{ms} \approx 202$ 个 token。

**Step 2：Decode，$B = 32$，每个请求的上下文都是 $4096$ 个 token**。权重只读一次，由整批分摊；KV Cache 却是每个请求各读各的：

* 读数据：$16.06 + 32 \times 0.537 = 33.24$ GB，约 $9.92$ ms，其中 KV Cache 占 $17.18$ GB，已经超过权重；
* 计算：$32 \times 0.016 \approx 0.52$ ms，仍远小于读数据的时间。

总吞吐量约 $32 / 9.92\ \text{ms} \approx 3225$ token/s，是 $B = 1$ 的 $16$ 倍；每个用户却只有约 $101$ token/s，比 $B = 1$ 慢了一半。批处理分摊的只是权重：每个请求的 K、V 只被它自己的 Query 使用，这部分的算术强度不随 $B$ 增长。这就是 §4.4 要压缩 KV Cache 的原因。

**Step 3：Prefill，$T_p = 2000$**。计算 $2P \times 2000 = 3.21 \times 10^{13}$ FLOPs，约 $32.5$ ms；权重仍只读一次（$4.79$ ms）。算术强度约为 $T_p = 2000$，远高于拐点 $295$，是计算受限 (Compute-Bound)。提示词很长时，注意力中与 $T_p^2$ 成正比的部分不能再忽略，FlashAttention 让这部分不必在显存中写出 $T_p \times T_p$ 的分数矩阵（[Problem 43](../chapter-03-matrix-multiplication/43-block-matrix-multiplication.md) AI 拓展 §2）。

用户感受到的延迟分成两部分：

* **TTFT (Time to First Token)**：从发出请求到收到第一个 token，主要是排队加 Prefill（Step 3）；
* **TPOT (Time per Output Token)**：之后每个 token 的平均间隔，主要是一个 Decode 步（Step 1、Step 2）。

生成 $n$ 个 token 的总延迟约为 $\text{TTFT} + (n - 1)\times\text{TPOT}$。服务方增大批量可以提高总吞吐量，却会拉长每个用户的 TPOT（Step 2），这是推理服务最基本的权衡。实际系统达不到峰值带宽与峰值算力，上面的数字用来判断瓶颈在哪里、各种方法大约能省多少。

---

## 6. 让推理更省、更快 (Making Inference Cheaper and Faster)

§5 说明 Decode 的时间主要取决于读多少字节。下面四类方法分别是：让每个数占更少的字节，让一次读取服务更多请求，让一次读取产出多个 token，以及让每个 token 只读一部分参数。

### 6.1 量化：每个权重用更少的比特 (Quantization)

**对称量化 (Symmetric Quantization)** 把一组权重 $\mathbf{w}$ 映射成 $b$ 位有符号整数：

$$s = \frac{\max_i \lvert w_i\rvert}{2^{b-1} - 1}, \qquad q_i = \operatorname{round}\!\left(\frac{w_i}{s}\right), \qquad \hat{w}_i = s\,q_i$$

存储整数 $q_i$ 和一个缩放系数 $s$，使用时乘回 $s$ 得到近似值 $\hat{w}_i$。四舍五入的误差不超过半格：$\lvert w_i - \hat{w}_i\rvert \le s/2$。

**例子**：用 INT4（$b = 4$，取值 $-7, \dots, 7$）量化 $\mathbf{w} = [0.12, -0.50, 0.33, 0.07]$：

1. $s = 0.50/7 \approx 0.0714$；
2. $\mathbf{w}/s = [1.68, -7.00, 4.62, 0.98]$，四舍五入得 $\mathbf{q} = [2, -7, 5, 1]$；
3. $\hat{\mathbf{w}} = s\,\mathbf{q} \approx [0.1429, -0.5000, 0.3571, 0.0714]$，最大误差 $0.0271 \le s/2 \approx 0.0357$。

如果把其中的 $-0.50$ 换成离群值 (Outlier) $-5.0$，$s$ 就变成 $5/7 \approx 0.714$，其余三个权重除以 $s$ 后都小于 $0.5$，全部被舍入成 $0$。所以实际的做法是每一小组（如 $16$、$32$ 或 $128$ 个数）各用一个缩放系数（分块量化，[Problem 43](../chapter-03-matrix-multiplication/43-block-matrix-multiplication.md) AI 拓展 §3），并单独处理离群值。Jacob 等人（CVPR 2018）为手机上的 CNN 设计的整数推理方案还多了一个零点 (Zero Point) $Z$，写作 $r = s(q - Z)$，用来表示不以 $0$ 为中心的取值范围。

缩放系数本身也占空间，平均每个数的比特数是 $b + (\text{缩放系数的位数}) / (\text{组大小})$：

| 格式 | 计算 | 每个数的比特数 |
| --- | --- | --- |
| INT4，每 $128$ 个数共用一个 FP16 缩放系数 | $4 + 16/128$ | $4.125$ |
| MXFP4：4 位浮点数 (E2M1)，每 $32$ 个数共用一个 $8$ 位、只能取 $2$ 的幂的缩放系数 (E8M0) | $4 + 8/32$ | $4.25$ |
| NVFP4：4 位浮点数，每 $16$ 个数共用一个 FP8 (E4M3) 缩放系数，另有一个整张量共用的 FP32 系数 | $4 + 8/16$ | $4.5$ |

Llama 3.1 8B 的权重按 $4.25$ 比特存约 $4.27$ GB，§5 Step 1 中读权重的 $4.79$ ms 降到约 $1.27$ ms，理想情况下快约 $16/4.25 \approx 3.8$ 倍。OpenAI 2025 年 8 月发布的 gpt-oss-120b 约有 $1170$ 亿参数，占参数 $90\%$ 以上的 MoE 专家权重用 MXFP4 存储，检查点为 $60.8$ GiB，可以放进一张 $80$ GB 的 GPU；全部用 BF16 则约需 $234$ GB。

量化什么，决定了帮到哪个阶段：

* **只量化权重**（如 GPTQ、AWQ 的 $4$ 位方案）：减少的是读取量，相乘前仍要还原成 BF16，帮助的是内存受限的 Decode；
* **权重和激活都量化**（如 FP8 的 W8A8）：Tensor Core 直接做低精度乘法，H100 的 FP8 稠密峰值是 BF16 的 $2$ 倍，帮助的是计算受限的 Prefill。

### 6.2 批处理与 KV Cache 的显存管理 (Batching and Memory Management)

§5 Step 2 说明批处理能成倍提高吞吐量。难点在于各请求的长度不同、到达时间不同：

* **Continuous Batching**：按生成步而不是按请求调度，每一步都可以让完成的请求离开、让新请求加入（[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。提出这种调度的 Orca（OSDI 2022）报告，在 GPT-3 175B 上，同等延迟下的吞吐量是 FasterTransformer 的 $36.9$ 倍。
* **PagedAttention**（vLLM，SOSP 2023）：一个请求最终会生成多长，事先并不知道，早期系统按最大长度给每个请求预留一整段连续显存。PagedAttention 借用操作系统的分页 (Paging)：把 KV Cache 切成固定大小的块，按需分配，各块在显存中不必相连。例如一个请求最终有 $1000$ 个 token：按最大长度 $4096$ 预留，只用到 $1000/4096 \approx 24.4\%$；按每块 $16$ 个 token 分配，需要 $\lceil 1000/16\rceil = 63$ 块、$1008$ 个位置，只浪费最后一块中的 $8$ 个（$0.8\%$）。vLLM 论文测得，此前的系统中真正存放 token 状态的只占 KV Cache 显存的 $20.4\%$–$38.2\%$。
* **前缀缓存 (Prefix Caching)**：由 §4.1，一段前缀的 K、V 只取决于前缀本身。许多请求共用同一段系统提示词，多轮对话的每一轮都以之前的全部对话开头，这些前缀的 KV Cache 可以直接复用，跳过它们的 Prefill。SGLang 的 RadixAttention（NeurIPS 2024）用基数树 (Radix Tree) 组织可复用的前缀。
* **分块 Prefill (Chunked Prefill) 与 Prefill/Decode 分离 (Disaggregation)**：长提示词的 Prefill 要算几十毫秒以上，与 Decode 放在同一批中，会让其他用户的 TPOT 突然变长。分块 Prefill 把长 Prefill 切成小段，与 Decode 步交替执行。分离式部署（如 DistServe，OSDI 2024）把两个阶段放到不同的 GPU 上：Prefill 计算受限、Decode 内存受限，分开后可以各自选择并行方式和 GPU 数量，代价是要把 KV Cache 从 Prefill 的机器传到 Decode 的机器。2025 年起，NVIDIA Dynamo、vLLM、SGLang 等开源框架都支持这种部署；NVIDIA 2025 年 9 月发布的 Rubin CPX 是专为长上下文 Prefill 设计的 GPU，配的是比 HBM 便宜、带宽也低的 GDDR7 显存，与做 Decode 的 Rubin GPU 搭配使用。

### 6.3 投机解码：一次读取验证多个 token (Speculative Decoding)

Decode 内存受限，说明一次前向传播多处理几个位置几乎不增加时间：权重同样只读一次。这与 §5 Step 2 的批处理同理，只是多出的位置来自同一个请求。难点在于后面的 token 依赖前面的 token，无法提前知道。

**投机解码**（Leviathan 等人，2022 年 11 月发布于 arXiv，后发表于 ICML 2023；DeepMind 的 Chen 等人于 2023 年独立提出）先让一个小而快的**草稿模型 (Draft Model)** 猜 $\gamma$ 个 token，再让大模型（目标模型）一次检查：

1. 草稿模型按自己的分布 $q$ 依次生成 $\tilde{x}_1, \dots, \tilde{x}_\gamma$；
2. 目标模型做一次前向传播，像 Prefill 一样并行算出这些位置的分布 $p$；
3. 依次检查每个草稿 token $x$：以概率 $\min\!\left(1, p(x)/q(x)\right)$ 接受；一旦拒绝，就从 $\max(0, p - q)$ 归一化后的分布中重新抽一个 token，并丢弃后面的草稿；
4. $\gamma$ 个草稿全被接受时，再从目标模型在下一个位置的分布中多抽一个 token。

这个接受规则保证输出的分布与只用目标模型逐个采样完全相同：变的是速度，不是结果的分布。

**例子：接受率**。目标分布取 §3 的 $\mathbf{p} = [0.5732, 0.2109, 0.1279, 0.0776, 0.0105]$，草稿模型给出 $\mathbf{q} = [0.40, 0.35, 0.15, 0.05, 0.05]$。一个草稿 token 被接受的概率是

$$\alpha = \sum_x q(x)\min\!\left(1, \frac{p(x)}{q(x)}\right) = \sum_x \min\big(p(x), q(x)\big) = 0.40 + 0.2109 + 0.1279 + 0.05 + 0.0105 \approx 0.80$$

两个分布越接近，$\alpha$ 越接近 $1$。被拒绝时重新抽样用的 $\max(0, \mathbf{p} - \mathbf{q}) = [0.1732, 0, 0, 0.0276, 0]$，正好补上草稿模型给少了的“好”和“晴朗”，它的总和 $0.2008$ 等于 $1 - \alpha$（差别来自四舍五入）。

**每轮产出几个 token**：设每个草稿 token 都以概率 $\alpha$ 被接受、彼此独立，则前 $i$ 个全被接受的概率是 $\alpha^i$，被接受的草稿数的期望是 $\alpha + \alpha^2 + \cdots + \alpha^\gamma$。每轮还一定会多产出 $1$ 个 token（拒绝时重新抽的那个，或全部接受时多抽的那个），所以

$$E = 1 + \alpha + \alpha^2 + \cdots + \alpha^\gamma = \frac{1 - \alpha^{\gamma + 1}}{1 - \alpha}$$

$\alpha = 0.8$、$\gamma = 4$ 时，$E = (1 - 0.8^5)/0.2 = 3.3616$。每轮花费目标模型 $1$ 步加草稿模型 $\gamma$ 步；若草稿模型一步的耗时是目标模型的 $c = 0.05$ 倍，加速约为 $3.3616/(1 + 4 \times 0.05) \approx 2.8$ 倍。Leviathan 等人在 T5-XXL 上报告了 $2$–$3$ 倍的加速。

**草稿从哪里来**：独立的草稿模型通常要与目标模型使用同一个词表。后来的方法让目标模型自带草稿：Medusa 在最后一层之上加几个预测更远位置的输出头；EAGLE 系列训练一个很小的网络，根据目标模型的隐藏向量预测后续 token，EAGLE-3（NeurIPS 2025）已被 vLLM、SGLang 等推理框架支持。DeepSeek-V3（2024 年 12 月）训练时加入了多 token 预测 (Multi-Token Prediction, MTP) 模块，推理时把它当作草稿：$\gamma = 1$，报告第二个 token 的接受率为 $85\%$–$90\%$。代入公式，每步产出 $1 + \alpha = 1.85$–$1.9$ 个 token，与报告的每秒 token 数提高到 $1.8$ 倍相符。

**批越大，收益越小**：投机解码用闲置的算力换更少的步数。批越大，Decode 越接近计算受限，验证被拒绝的草稿就要占用真实的算力。EAGLE-3 论文报告单请求最高加速 $6.5$ 倍，而在 SGLang 中批大小为 $64$ 时吞吐量提高到 $1.38$ 倍。

### 6.4 每个 token 只读一部分参数：混合专家 (Mixture of Experts)

混合专家 (MoE) 模型把前馈层换成许多个“专家”，路由器为每个 token 只选出得分最高的少数几个（[Problem 24](../chapter-02-dot-product/24-compare-two-dot-products-choose-larger.md) AI 拓展 §1 的赢者通吃）。DeepSeek-V3 共有 $6710$ 亿参数，每个 token 只激活其中 $370$ 亿。Decode 时 $B = 1$ 每步只需读被选中的专家，读取量按 $370$ 亿参数计；显存却要装下全部 $6710$ 亿参数。批变大后，不同 token 会选中不同的专家，每一步要读的专家越来越多，§5 中“权重只读一次、由整批分摊”的好处就打了折扣。按参数量估算计算量时，同样要用激活参数而不是总参数（[Problem 46](../chapter-04-linear-layers/46-design-a-linear-layer-3-inputs-2-outputs.md) AI 拓展 §3）。

---

## 7. 发展简史 (A Brief History)

| 时间 | 事件 | 解决了什么问题 | 本文 |
| --- | --- | --- | --- |
| 2017 | Google 发表 TPU（后称 TPU v1）的论文：一块专做推理的芯片，有 $65{,}536$ 个 $8$ 位整数乘加单元 | 推理不需要训练那样的精度，低精度整数乘法就够用，速度与能效都高得多 | §6.1 |
| 2018 | Jacob 等人的整数推理方案（CVPR 2018） | 用缩放系数和零点做 INT8 整数推理，手机上的 CNN 精度接近浮点 | §6.1 |
| 2018–2019 | Top-k 采样（Fan 等人）、核采样（Holtzman 等人） | 追求最大概率的解码让开放式文本平淡、重复 | §3 |
| 2019 | MQA（Shazeer） | 指出增量解码受限于反复读取 K、V 所需的显存带宽，让所有头共享 K、V | §4.4 |
| 2022 | FlashAttention | 注意力不再在显存中写出 $T \times T$ 的分数矩阵 | §5 |
| 2022 | Orca（OSDI 2022） | 按请求组批时，先完成的请求要等最慢的那个 | §6.2 |
| 2022 | LLM.int8()、GPTQ | 把千亿参数模型的权重压到 $8$ 位、$4$ 位：前者把离群的维度留在 16 位单独计算，后者逐列量化并修正剩余权重来补偿误差 | §6.1 |
| 2022–2023 | 投机解码（Leviathan 等人；Chen 等人） | 每读一次权重只产出一个 token | §6.3 |
| 2023 | vLLM 与 PagedAttention（SOSP 2023）；Llama 2 70B 采用 GQA | KV Cache 的预留浪费与显存碎片；KV Cache 太大 | §6.2、§4.4 |
| 2024 | DeepSeek-V2 的 MLA；SGLang 的前缀缓存；Prefill/Decode 分离（DistServe 等） | 进一步压缩 KV Cache；相同前缀被反复 Prefill；两个阶段互相干扰 | §4.4、§6.2 |
| 2024–2025 | 推理模型 OpenAI o1（2024 年 9 月）、DeepSeek-R1（2025 年 1 月） | 用推理时多生成的 token 换更高的准确率 | §8 |
| 2025 | gpt-oss 以 MXFP4 发布权重；EAGLE-3；Qwen3-Next、Kimi Linear 的混合线性注意力 | 4 位浮点格式进入实际部署；草稿更准；长上下文的 KV Cache | §6.1、§6.3、§4.4 |
| 2026 | FlashAttention-4（3 月）；DeepSeek-V4（4 月，$100$ 万 token 上下文） | Blackwell GPU 上矩阵算力的增长快于片上带宽与指数运算单元；百万 token 级上下文的 KV Cache 与计算量 | §4.4 |

可以看出两条主线：一条是让 Decode 每读一次显存做更多有用的事（批处理、投机解码），另一条是让要读的字节更少（量化、GQA/MLA、稀疏与线性注意力）。

---

## 8. 最新趋势：推理成为主要成本 (Where Inference Is Heading)

德勤 (Deloitte) 在 2026 年的科技行业预测中估计，推理将占当年 AI 算力的约三分之二。主要有四个方向：

* **用推理时的计算换准确率 (Test-Time Compute)**：OpenAI 在 2024 年 9 月发布 o1 时报告，模型回答前“思考”得越久，也就是先生成越多的中间推理 token，数学竞赛题的准确率越高；DeepSeek-R1（2025 年 1 月）公开了用强化学习训练这类模型的方法和权重。这改变了推理的成本结构：回答前先生成上万个思考 token 时，总延迟 $\text{TTFT} + (n-1)\times\text{TPOT}$ 主要由第二项决定。按 §5 Step 2 的 TPOT 约 $9.9$ ms 计算，$10{,}000$ 个思考 token 就要约 $99$ 秒，所以 Decode 的每一项优化都更重要了。
* **上下文越来越长**：百万 token 级的上下文让 KV Cache 和注意力计算成为主要开销，§4.4 中按长度和层数压缩 KV Cache 的方法是 2025–2026 年新模型结构的主要变化之一。
* **两个阶段分开设计**：§6.2 的 Prefill/Decode 分离已从论文进入开源框架，硬件也开始按阶段分工。
* **不按顺序生成**：扩散语言模型 (Diffusion Language Model) 不逐个生成 token，而是每一步同时修改整段文本中的多个位置。Inception Labs 的 Mercury 和 Google DeepMind 的 Gemini Diffusion（均为 2025 年）报告每秒生成 $1000$ 个以上 token；也有研究发现，每一步同时确定的 token 越多，质量下降越明显。它能否取代自回归生成，还没有定论。

---

## 9. 代码：在 NumPy 中验证 KV Cache 与采样 (Code)

下面用一个随机权重的单层、单头注意力“语言模型”，分别按“每步重算”和“使用 KV Cache”两种方式做贪心生成，再复现 §3 与 §6.3 的数字：

```python
import numpy as np
np.set_printoptions(suppress=True)

rng = np.random.default_rng(0)
V, d = 8, 4                                   # 词表大小、隐藏维度
E = rng.normal(size=(V, d))                   # 嵌入表：第 i 行是 token i 的向量
Wq, Wk, Wv = (rng.normal(size=(d, d)) / np.sqrt(d) for _ in range(3))
WU = rng.normal(size=(V, d))                  # unembedding：第 i 行与 h 的点积是 token i 的 logit

def softmax(x):
    e = np.exp(x - x.max())
    return e / e.sum()

def next_logits(X, K, Vv):
    """最后一个位置的 Query 对全部（过去的）Key 做注意力，再接残差与输出层。"""
    a = softmax((X[-1] @ Wq) @ K.T / np.sqrt(d))
    return WU @ (X[-1] + a @ Vv)

def generate(prompt, n_new, use_cache):
    seq, kv_rows = list(prompt), 0            # kv_rows：一共算了多少行 k、v
    K = Vv = None
    for _ in range(n_new):
        X = E[seq]
        if not use_cache or K is None:        # 不缓存：每步重算整段；缓存：只在 Prefill 时算整段
            K, Vv = X @ Wk, X @ Wv
            kv_rows += len(seq)
        else:                                 # Decode：只为最新的 token 算一行 k、v
            K = np.vstack([K, X[-1] @ Wk])
            Vv = np.vstack([Vv, X[-1] @ Wv])
            kv_rows += 1
        seq.append(int(np.argmax(next_logits(X, K, Vv))))   # 贪心解码
    return seq, kv_rows

prompt = [1, 5, 2]
print(generate(prompt, 6, use_cache=False))  # ([1, 5, 2, 6, 4, 1, 2, 6, 4], 33)
print(generate(prompt, 6, use_cache=True))   # ([1, 5, 2, 6, 4, 1, 2, 6, 4], 8)

# §3 的例子：候选依次是 好 热 冷 晴朗 蓝
z = np.array([3.0, 2.0, 1.5, 1.0, -1.0])
p = softmax(z)
print(np.round(p, 4))                         # [0.5732 0.2109 0.1279 0.0776 0.0105]
print(np.round(softmax(z / 0.5), 4))          # [0.8307 0.1124 0.0414 0.0152 0.0003]
print(np.round(softmax(z / 2), 4))            # [0.3873 0.2349 0.1829 0.1425 0.0524]

def renorm(p, keep):
    out = np.where(keep, p, 0.0)
    return out / out.sum()

def top_k(p, k):
    return renorm(p, p >= np.sort(p)[-k])

def top_p(p, top):
    order = np.argsort(p)[::-1]
    n = np.searchsorted(np.cumsum(p[order]), top) + 1   # 累计概率首次达到 top 时的个数
    keep = np.zeros(len(p), bool)
    keep[order[:n]] = True
    return renorm(p, keep)

def min_p(p, m):
    return renorm(p, p >= m * p.max())

print(np.round(top_k(p, 2), 4))               # [0.7311 0.2689 0. 0. 0.]
print(np.round(top_p(p, 0.9), 4))             # [0.6285 0.2312 0.1402 0. 0.]
print(np.round(min_p(p, 0.1), 4))             # [0.5793 0.2131 0.1293 0.0784 0.]

def sample(p, u):                             # 逆累积分布：u 落在哪一段就选哪个 token
    return int(np.searchsorted(np.cumsum(p), u))

print(sample(top_p(p, 0.9), 0.62), sample(top_p(p, 0.9), 0.70))  # 0 1

# §6.3：草稿分布 q 与目标分布 p 的接受率，以及 alpha = 0.8、gamma = 4 时每轮产出的 token 数
q = np.array([0.40, 0.35, 0.15, 0.05, 0.05])
print(round(np.minimum(p, q).sum(), 4))       # 0.7993
print(round(sum(0.8 ** i for i in range(5)), 4))  # 3.3616
```

* 两种方式生成的 token 完全相同，算过的 K、V 行数却是 $33$ 对 $8$：不缓存时每步重算 $3, 4, \dots, 8$ 行，缓存时 Prefill 算 $3$ 行，之后 $5$ 步各算 $1$ 行。
* 这个随机小模型的贪心输出已经出现了重复片段 $2, 6, 4$。
* `sample` 中的 $0$ 和 $1$ 是 Top-p 分布中“好”与“热”的下标，与 §3.4 一致。

---

## 10. 常见误区 (Common Pitfalls)

* **以为 KV Cache 省掉了注意力的计算**：它省掉的是对过去位置的重算；新 token 仍要与全部缓存的 Key 做点积，每一步的时间随上下文长度增长（§4.2）。
* **以为温度为 $0$ 时输出一定逐位可复现**：贪心解码在数学上是确定的，但推理服务把不同请求拼成大小不同的批，GPU 内核的求和顺序随之改变，logits 的最后几位会不同；两个候选的分数几乎相等时，就可能选出不同的 token（[Problem 22](../chapter-02-dot-product/22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。
* **以为量化到 $4$ 位就一定快 $4$ 倍**：只在读权重是瓶颈时接近成立；缩放系数和还原成 BF16 都有开销，KV Cache 的读取量也不变；Prefill 是计算受限的，只量化权重帮不上忙（§6.1）。
* **以为投机解码会降低回答质量**：用 §6.3 的接受规则时，输出分布与目标模型逐个采样相同；部分实现为了提高接受率放宽了规则，这时输出才会与目标模型不同。
* **以为 MoE 模型只需按激活参数准备显存**：全部专家都要放进显存，只有每个 token 的读取量和计算量按激活参数计算（§6.4）。

---

> **核心要点 (Key Takeaway)**:  
> **大模型推理是把前向传播放进“算分布 → 选 token → 接到末尾”的循环；Decode 每一步都要读一遍权重和 KV Cache，Llama 3.1 8B 在 H100 上单请求每步至少约 $4.95$ ms，计算本身只需约 $0.016$ ms。**
>
> 因此推理优化大多在减少每个 token 要读的字节：KV Cache 免去重算，GQA、MLA 与量化缩小要读的数据，批处理让多个请求分摊一次权重读取，投机解码让一次读取产出多个 token。文中的时间都是理想化的下限，实际收益还受内核效率、调度与通信影响，要在目标硬件上测量。
