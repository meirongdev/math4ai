# 余弦相似度公式中的点积：剥离长度，度量纯粹方向 (Dot Product in Cosine Similarity Formula: Stripping Magnitude to Measure Pure Direction)

在 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 与 [Problem 17](./17-interpret-dot-product-as-similarity.md) 中，我们已经熟悉了点积的几何形式 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$。点积同时受到两个因素的影响：向量的**长度**（幅度、能量、出现频次）和它们之间的**夹角**（方向、模式、语义结构）。在 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 中，我们清楚地看到：一个神经元仅仅因为权重模长更大，就能在点积竞争中反超一个方向更匹配的神经元。

当我们只关心“两个向量的方向有多一致”、而不希望被它们的粗细或长短带偏时，就需要把模长从点积中剥离出去。本篇将把点积代入**余弦相似度 (Cosine Similarity)** 公式，手算一个具体的数值例子，并探究为什么这个公式在自然语言处理、大模型嵌入检索和向量数据库中占据着不可替代的统治地位。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么除以范数之积：尺度敏感 vs. 尺度不变

点积对向量的模长是线性的（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5）：如果把输入 $\mathbf{a}$ 放大 $10$ 倍，点积 $\mathbf{a}\cdot\mathbf{b}$ 就会随之放大 $10$ 倍。但在许多实际任务中，把特征向量整体缩放并不改变它所表达的内容（例如一篇文章被复制了一遍，词频全都翻倍，但主题完全没变）。

为了消除长度的干扰，把点积除以两个向量的 L2 范数之积，就得到了**余弦相似度**（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）：

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

* **尺度不变性 (Scale Invariance)**：对任意正标量 $s > 0$ 和 $t > 0$，同时缩放两个向量，分子变成 $st(\mathbf{a}\cdot\mathbf{b})$，分母变成 $(s\|\mathbf{a}\|)(t\|\mathbf{b}\|) = st\|\mathbf{a}\|\|\mathbf{b}\|$。分子分母的 $st$ 严格相消：
  $$\cos\big(s\mathbf{a},\ t\mathbf{b}\big) = \frac{st\,(\mathbf{a}\cdot\mathbf{b})}{st\,\|\mathbf{a}\|\,\|\mathbf{b}\|} = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \cos(\mathbf{a}, \mathbf{b})$$
  无论把向量拉伸还是压缩，余弦相似度保持恒定。
* **严格落在 $[-1, 1]$ 之间**：由柯西-施瓦茨不等式 $|\mathbf{a}\cdot\mathbf{b}| \le \|\mathbf{a}\|\,\|\mathbf{b}\|$（证明见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §2），分子的绝对值绝不会超过分母。两向量同向平行时取到最大值 $+1$；反向平行时取到最小值 $-1$；正交时为 $0$。

### 2. 几何等价：投影到单位超球面上算点积

把分母的范数拆开，分配到各自的向量下方：

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \left(\frac{\mathbf{a}}{\|\mathbf{a}\|}\right)\cdot\left(\frac{\mathbf{b}}{\|\mathbf{b}\|}\right) = \hat{\mathbf{a}}\cdot\hat{\mathbf{b}}$$

这里 $\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|$ 与 $\hat{\mathbf{b}} = \mathbf{b}/\|\mathbf{b}\|$ 是经过 L2 归一化后的**单位向量 (Unit Vector)**（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。

因此，计算余弦相似度在几何上完全等价于**先将两个向量投影到半径为 $1$ 的单位圆（高维中为单位超球面，Unit Hypersphere）上，然后再计算它们的普通点积**。

* **单位超球面上，余弦与欧氏距离单调绑定**：
  $$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\|^2 = \|\hat{\mathbf{a}}\|^2 + \|\hat{\mathbf{b}}\|^2 - 2\,\hat{\mathbf{a}}\cdot\hat{\mathbf{b}} = 1 + 1 - 2\cos\theta = 2 - 2\cos\theta$$
  夹角余弦越接近 $1$，两个单位向量在超球面上的欧氏距离就越近（弦长越短，见 [Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §4）。归一化之后，按余弦相似度排序与按欧氏距离排序完全等价。

### 3. 余弦与角度的非线性映射

余弦值与空间角度不是线性对应的。反余弦函数 $\theta = \arccos(\cos\theta)$ 把相似度映射为实际夹角：

* 在 $\theta$ 接近 $0^\circ$（$\cos\theta \approx 1$）附近，余弦函数非常平缓：小角度近似给出的变化是 $1 - \cos\theta \approx \theta^2/2$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) 概念入门 §4）。例如 $10^\circ$ 的余弦约是 $0.9848$，$20^\circ$ 的余弦约是 $0.9397$。
* 在 $\theta$ 接近 $90^\circ$（$\cos\theta \approx 0$）附近，余弦函数变化最快（导数绝对值接近 $1$）。
* **余弦距离 (Cosine Distance)** 通常定义为 $d_{\cos}(\mathbf{a}, \mathbf{b}) = 1 - \cos\theta \in [0, 2]$。它在同向时为 $0$、正交时为 $1$、反向时为 $2$。注意它不是严格的数学度量（不满足三角不等式），但满足非负性与对称性。

---

## 数学符号说明 (Notation)

- **输入向量 (Vectors)**: $\mathbf{a}, \mathbf{b} \in \mathbb{R}^2$，本题中 $\mathbf{a} = [2, 1]^T$，$\mathbf{b} = [1, 2.5]^T$
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = a_1b_1 + a_2b_2$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **L2 模长 (L2 Norm / Magnitude)**: $\|\mathbf{a}\| = \sqrt{a_1^2 + a_2^2}$（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）
- **单位向量 (Unit Vectors)**: $\hat{\mathbf{a}} = \mathbf{a}/\|\mathbf{a}\|$，$\hat{\mathbf{b}} = \mathbf{b}/\|\mathbf{b}\|$，满足 $\|\hat{\mathbf{a}}\| = \|\hat{\mathbf{b}}\| = 1$（[Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）
- **夹角 (Angle)**: $\theta = \arccos(\cos\theta) \in [0^\circ, 180^\circ]$（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）
- **方向角 (Direction Angles)**: $\alpha = \operatorname{atan2}(a_2, a_1)$，$\beta = \operatorname{atan2}(b_2, b_1)$（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）
- **余弦相似度 (Cosine Similarity)**: $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \hat{\mathbf{a}}\cdot\hat{\mathbf{b}} \in [-1, 1]$
- **余弦距离 (Cosine Distance)**: $d_{\cos}(\mathbf{a}, \mathbf{b}) = 1 - \cos\theta \in [0, 2]$
- **数值截断 (Clip Function)**: $\operatorname{clip}(x, -1, 1) = \max(-1, \min(1, x))$，防止浮点微小溢出

---

## 实践练习 (Problem 25)

### 余弦相似度公式中的点积 (Dot Product in Cosine Similarity Formula)

**难度等级**: Intermediate (中级)  
**核心概念**: 利用点积计算余弦相似度以比较向量 (Using dot product to compute cosine similarity for comparing vectors)

#### 问题描述 (Problem Statement)

给定两个二维向量 $\mathbf{a} = [2, 1]$ 与 $\mathbf{b} = [1, 2.5]$。使用公式 $\cos\theta = \dfrac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$ 计算它们之间的余弦相似度，并解读所得结果。

#### 给定数值 (Given Values)

$$\mathbf{a} = \begin{bmatrix} 2 \\ 1 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 1 \\ 2.5 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “计算余弦相似度” | 先算点积与各自范数，再相除 | 分别完成 $\mathbf{a}\cdot\mathbf{b}$、$\lVert\mathbf{a}\rVert$、$\lVert\mathbf{b}\rVert$ 三项基本计算（Step 1–4） |
| “解读结果” | $\cos\theta$ 对应的空间夹角几何含义是什么 | 通过反余弦函数求夹角 $\theta$，并与单位向量点积互相印证（Step 5） |
| “剥离长度” | 为什么不直接用点积 $4.5$ 衡量相似 | 放大向量对比点积与余弦的稳定性差异（Step 6） |

#### 几何示意图 (Geometry Diagram)

```text
    y
    ^
3.0 +
    |            *  b = [1, 2.5]  (||b|| ≈ 2.693, β ≈ 68.20°)
2.5 +           /
    |          /
2.0 +         /  .
    |        / θ ≈ 41.63°
1.5 +       /      .
    |      /          .
1.0 +     /              *  a = [2, 1]  (||a|| ≈ 2.236, α ≈ 26.57°)
    |    /          .  '
0.5 +   /      .  '
    |  /  .  '
0.0 + O----------------------------> x
    0.0   0.5   1.0   1.5   2.0   2.5
```

* 向量 $\mathbf{a}$ 偏向横轴（方向角 $\alpha \approx 26.57^\circ$），模长为 $\sqrt{5} \approx 2.236$；
* 向量 $\mathbf{b}$ 偏向纵轴（方向角 $\beta \approx 68.20^\circ$），模长为 $\sqrt{7.25} \approx 2.693$；
* 两者的夹角为 $\theta = \beta - \alpha \approx 41.63^\circ$，处在第一象限的锐角区间内。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算分子——两向量的点积**

对应分量相乘，再求和：

$$\mathbf{a}\cdot\mathbf{b} = 2 \times 1 + 1 \times 2.5 = 2 + 2.5 = 4.5$$

点积为正数，说明两向量夹角为锐角（$\theta < 90^\circ$，[Problem 17](./17-interpret-dot-product-as-similarity.md)）。但单看数字 $4.5$，无法知道它们到底贴得有多近，因为放大向量可以得到任意大的点积。

**Step 2: 计算分母项一——向量 $\mathbf{a}$ 的模长**

$$\|\mathbf{a}\| = \sqrt{2^2 + 1^2} = \sqrt{4 + 1} = \sqrt{5} \approx 2.236068$$

**Step 3: 计算分母项二——向量 $\mathbf{b}$ 的模长**

$$\|\mathbf{b}\| = \sqrt{1^2 + 2.5^2} = \sqrt{1 + 6.25} = \sqrt{7.25} = \frac{\sqrt{29}}{2} \approx 2.692582$$

**Step 4: 计算分母乘积，求出余弦相似度**

分母的模长乘积为：

$$\|\mathbf{a}\|\,\|\mathbf{b}\| = \sqrt{5} \times \sqrt{7.25} = \sqrt{5 \times 7.25} = \sqrt{36.25} \approx 6.020797$$

将点积除以该模长乘积：

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \frac{4.5}{\sqrt{36.25}} = \frac{4.5}{6.020797} \approx 0.747409 \approx 0.7474$$

* **柯西-施瓦茨不等式复核**：$|\mathbf{a}\cdot\mathbf{b}| = 4.5 \le 6.021 = \|\mathbf{a}\|\,\|\mathbf{b}\|$ $\checkmark$。
* 结果落在 $(0, 1)$ 区间内，验证了它们确实处于锐角范围。若保留中间舍入结果 $4.5 / (2.236 \times 2.693) = 4.5 / 6.021548 \approx 0.747316$，四舍五入到四位小数同样是 $0.7474$。

**Step 5: 解读结果——由反余弦求夹角**

通过反余弦函数 $\arccos$ 得到精确的几何夹角：

$$\theta = \arccos(0.747409) \approx 0.72664\ \text{rad} \approx 41.6335^\circ \approx 41.63^\circ$$

用两个向量的方向角作双重核对（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）：

$$\alpha = \operatorname{atan2}(1, 2) \approx 26.5651^\circ, \qquad \beta = \operatorname{atan2}(2.5, 1) \approx 68.1986^\circ$$

$$\beta - \alpha = 68.1986^\circ - 26.5651^\circ = 41.6335^\circ \;\checkmark$$

* **含义解读**：
  * 在二维平面几何中，$41.63^\circ$ 是一个明显的锐角（不到 $45^\circ$），表明两个向量在主方向上明显一致（都朝向第一象限深处），但还算不上“几乎平行”（平行要求 $\theta \to 0^\circ$、$\cos\theta \to 1$）。
  * 然而在几百维的 NLP 词向量与文本嵌入空间中，高维随机向量两两之间的余弦集中在 $0 \pm 1/\sqrt{d}$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5）。在 $768$ 维空间中随机方向的余弦仅约 $\pm 0.036$；此时高达 $0.7474$ 的余弦值意味着两段文本在语义上具有极强的关联度。

**Step 6（补充）: 尺度不变性实验——放大向量会怎样**

保持方向完全不变，把 $\mathbf{a}$ 放大 $10$ 倍得到 $\mathbf{a}' = [20, 10]$：

* **点积剧烈膨胀**：$\mathbf{a}'\cdot\mathbf{b} = 20 \times 1 + 10 \times 2.5 = 45.0$（原本是 $4.5$）；
* **欧氏距离急剧恶化**：原始两点间距离为 $\|\mathbf{a} - \mathbf{b}\| = \sqrt{(2-1)^2 + (1-2.5)^2} = \sqrt{1 + 2.25} \approx 1.803$；放大后距离变为 $\|\mathbf{a}' - \mathbf{b}\| = \sqrt{19^2 + 7.5^2} = \sqrt{417.25} \approx 20.427$，相差十倍以上；
* **余弦相似度完全不变**：
  $$\cos(\mathbf{a}', \mathbf{b}) = \frac{45.0}{\sqrt{500} \times \sqrt{7.25}} = \frac{45.0}{\sqrt{3625}} = \frac{45.0}{60.20797} \approx 0.7474 \;\checkmark$$

这直观证明了：在不需要考虑绝对幅度时，余弦相似度能稳健地捕捉纯粹的指向模式。

**Step 7（补充）: 单位向量点积复核与欧氏距离对比**

把 $\mathbf{a}$ 与 $\mathbf{b}$ 分别归一化为单位向量（概念入门 §2）：

$$\hat{\mathbf{a}} = \frac{[2, 1]}{\sqrt{5}} \approx \begin{bmatrix} 0.8944 \\ 0.4472 \end{bmatrix}, \qquad \hat{\mathbf{b}} = \frac{[1, 2.5]}{\sqrt{7.25}} \approx \begin{bmatrix} 0.3714 \\ 0.9285 \end{bmatrix}$$

计算单位向量点积：

$$\hat{\mathbf{a}}\cdot\hat{\mathbf{b}} = 0.8944 \times 0.3714 + 0.4472 \times 0.9285 \approx 0.3322 + 0.4152 = 0.7474 \;\checkmark$$

计算单位向量之间的欧氏距离（弦长）：

$$\|\hat{\mathbf{a}} - \hat{\mathbf{b}}\| = \sqrt{(0.8944 - 0.3714)^2 + (0.4472 - 0.9285)^2} = \sqrt{0.5230^2 + (-0.4813)^2} \approx \sqrt{0.5052} \approx 0.7108$$

用公式 $\sqrt{2 - 2\cos\theta}$ 核对：$\sqrt{2 - 2 \times 0.747409} = \sqrt{2 - 1.494818} = \sqrt{0.505182} \approx 0.7108$ $\checkmark$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 为什么 NLP 与文本检索偏爱余弦相似度：文档长度归一化

在自然语言处理与信息检索 (IR) 中，余弦相似度几乎是默认的度量工具。这主要是由**词频与文档长度的固有特性**决定的：

* **词频与文档长度 (TF-IDF)**：假设文档 A 是某篇技术白皮书的摘要（$200$ 字），文档 B 是该白皮书的完整全文（$10000$ 字）。两者谈论的都是同一个技术主题，词频分布的比例模式几乎一样，但文档 B 中各核心词的绝对词频可能是 A 的数十倍。
  * 如果用原始点积打分，文档 B 与查询的点积会远大于文档 A；
  * 如果用欧氏距离检索，由于文档 B 向量距离原点极远，A 和 B 之间的欧氏距离会非常大，导致模型误判它们“内容完全不同”；
  * 余弦相似度把文档向量的长度完全除掉，只比较词频的配比走向，准确识别出两者讨论同一主题。
* **Word2Vec / GloVe 中的词向量**：在早期静态词向量中，词频极高的高频词（如 *the*, *have*）通常因为参与了海量反向传播更新，其向量模长与低频专业词汇往往存在系统性差距。余弦相似度将所有词投射到单位超球面上比对，避免了高频词在相似度计算中霸榜。

### 2. 向量数据库的工程最佳实践：预先归一化，检索即点积 (MIPS)

在工程部署大规模向量检索系统（如 FAISS、Milvus、pgvector、Qdrant）时，直接调用公式 $\dfrac{\mathbf{q}\cdot\mathbf{d}}{\|\mathbf{q}\|\,\|\mathbf{d}\|}$ 是极其低效的：

* **千万级库上的算力浪费**：假设向量维度 $d = 768$，数据库中有 $1000$ 万条文本嵌入。如果每次接收一个查询 $\mathbf{q}$ 都要现场计算每个候选向量的 $\|\mathbf{d}\|$、求平方和再开根号，将消耗数以亿计的额外浮点指令与内存带宽。
* **工程标准解法（归一化入库）**：
  1. **入库前（离线）**：所有存入数据库的文档向量 $\mathbf{d}$，预先做一次 L2 归一化 $\mathbf{d} \leftarrow \mathbf{d}/\|\mathbf{d}\|$，存入索引中的每个向量长度严格为 $1$；
  2. **查询时（在线）**：用户发来查询 $\mathbf{q}$ 时，第一步先做单次归一化 $\mathbf{q} \leftarrow \mathbf{q}/\|\mathbf{q}\|$；
  3. **检索计算**：此时分母恒等于 $1 \times 1 = 1$，**余弦相似度完全退化为最朴素的点积**：
     $$\cos(\mathbf{q}, \mathbf{d}) = \mathbf{q}\cdot\mathbf{d}$$
  4. **矩阵加速**：批量查询矩阵 $\mathbf{Q}_{\text{norm}}$ 与库矩阵 $\mathbf{D}_{\text{norm}}$ 的点积可以直接调用现代硬件高度优化的 BLAS GEMM 矩阵乘法（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §1）。
* **三合一等价性**：当向量均为单位长度时：
  * 最大内积搜索 (MIPS)
  * 最小欧氏距离搜索 (L2 Distance, $\|\mathbf{q} - \mathbf{d}\|^2 = 2 - 2\,\mathbf{q}\cdot\mathbf{d}$)
  * 最大余弦相似度搜索
  
  三者的检索排序**完全一致**。因此向量数据库通常只需要实现一套最极致的点积引擎即可。

### 3. 剥离长度的代价：什么时候模长其实包含重要信息？

“余弦相似度完全忽略长度”是一把双刃剑。在现代深度学习表征中，模长并非纯粹的噪音：

* **嵌入模长编码语义特异性 (Specificity) 与置信度**：Schakel & Wilson (2015) 以及后续多项研究表明，词向量或句向量的 L2 范数往往与语义信息量正相关。涵盖宽泛语义的通用词（如 *entity*, *thing*）模长往往较小，而语义精确的专有名词（如 *mitochondria*, *Shakespeare*）模长往往较大。完全除掉范数，相当于强行抹平了模型对“该特征有多确定、信息密度有多高”的表达。
* **高维各向异性 (Anisotropy) 与表示锥**：Ethayarajh (2019) 指出，预训练语言模型（如 BERT、GPT）深层的隐藏表示常常存在严重的各向异性现象——大部分向量挤在一个狭窄的高维圆锥体内。这时哪怕两个完全无关的句子，它们的余弦相似度也可能高达 $0.7 \sim 0.9$。在做相似度阈值判定时，绝不能想当然地认为“余弦大于 $0.7$ 就代表相似”，必须在特定模型上重新校准基准线。
* **长度在多模态对齐中的作用**：在 CLIP 等图文对齐模型中，文本编码器与图像编码器输出的原始向量长度，往往反映了图文匹配的锐度。直接使用未归一化的点积可能会导致过长向量支配损失，因此 CLIP 采用将图文特征均做 L2 归一化、再乘以可学习的温度参数 $\tau$（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）的做法。

### 4. 除零风险与数值稳定性：`clip` 与 $\epsilon$

在编写余弦相似度的工程代码时，有两个致命的浮点陷阱：

1. **除零崩溃 (Division by Zero)**：当遇到未初始化的特征、掩码全零填充 (Padding) 向量或全零嵌入时，$\|\mathbf{a}\| = 0$。直接除以 $0$ 会产生 `NaN`，反向传播时将导致整个网络的梯度全部崩塌。工程标准做法是在分母加上极小的常数 $\epsilon$（如 $10^{-8}$ 或 $10^{-12}$）：
   $$\cos\theta \approx \frac{\mathbf{a}\cdot\mathbf{b}}{\max(\|\mathbf{a}\|\,\|\mathbf{b}\|,\ \epsilon)} \qquad\text{或}\qquad \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\| + \epsilon}$$
2. **`arccos` 遭遇浮点越界**：理论上 $\cos\theta \le 1$。但在计算机中，两个完全相同的浮点向量（例如归一化后的自身）做点积，由于舍入误差，结果可能是 `1.0000000000000002`。如果直接调用 `np.arccos(1.0000000000000002)`，Python 会抛出 `RuntimeWarning: invalid value encountered in arccos` 并返回 `NaN`！因此在反求夹角前，必须调用数值截断：
   $$\theta = \arccos\big(\operatorname{clip}(\cos\theta,\ -1.0,\ 1.0)\big)$$

### 5. 代码实现与数值细节

```python
import numpy as np

a = np.array([2.0, 1.0])
b = np.array([1.0, 2.5])

# 1. 直接按定义公式计算
dot = a @ b
norm_a = np.linalg.norm(a)
norm_b = np.linalg.norm(b)
cos_sim = dot / (norm_a * norm_b)
theta_deg = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))

print(f"dot: {dot}, norm_a: {norm_a:.4f}, norm_b: {norm_b:.4f}, cos: {cos_sim:.4f}, theta: {theta_deg:.2f}°")
# dot: 4.5, norm_a: 2.2361, norm_b: 2.6926, cos: 0.7474, theta: 41.63°

# 2. 向量检索推荐做法：预先单位化，余弦即点积
a_unit = a / norm_a
b_unit = b / norm_b
cos_sim_fast = a_unit @ b_unit
print(f"pre-normalized dot: {cos_sim_fast:.4f}")  # 0.7474

# 3. 批量查询与库的矩阵化计算
# 2 个查询 Q (2, 2)，3 个候选文档 D (3, 2)
Q = np.array([[2.0, 1.0], [0.0, 3.0]])
D = np.array([[1.0, 2.5], [2.0, 1.0], [-1.0, 0.0]])

# 沿行做 L2 归一化（注意 keepdims 保证广播形状）
Q_unit = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
D_unit = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)

# 一次矩阵乘法算出 2x3 的成对余弦矩阵
cos_matrix = Q_unit @ D_unit.T
print("Cosine similarity matrix:\n", np.round(cos_matrix, 4))
# [[ 0.7474  1.     -0.8944]
#  [ 0.9285  0.4472  0.    ]]

# 4. 浮点越界保护示范
bad_cos = 1.0000000000000002
safe_angle = np.degrees(np.arccos(np.clip(bad_cos, -1.0, 1.0)))
print(f"Safe angle: {safe_angle}°")  # 0.0°，不会返回 NaN
```

* **NumPy 中的广播归一化**：对二维矩阵执行 `np.linalg.norm(X, axis=1, keepdims=True)` 时，务必加上 `keepdims=True`，使结果保持 `(N, 1)` 形状，从而能利用广播机制正确除以每一行（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。
* **批量距离查询**：`Q_unit @ D_unit.T` 输出的每一行对应一个查询对所有文档的余弦相似度，配合 `np.argmax(cos_matrix, axis=1)` 即可瞬间完成 Top-1 匹配。

### 6. 常见误区 (Common Pitfalls)

* **以为点积大就代表方向相似**：若向量模长极大，即使方向偏了 $80^\circ$，点积依然可以是一个很大的正数；只有消除模长后的余弦才能衡量方向纯度（Step 6）。
* **以为余弦相似度满足距离度量公理**：余弦相似度越大代表越近，反直觉的是，余弦距离 $1 - \cos\theta$ **并不满足三角不等式**。例如三个单位向量之间的余弦距离可以不满足 $d(A, C) \le d(A, B) + d(B, C)$。如果必须使用严格的度量空间算法，应使用单位超球面上的**角距离 (Angular Distance)** $\theta/\pi = \arccos(\cos\theta)/\pi$。
* **在向量数据库检索时每次都临时算分母**：导致千万次不必要的开方除法运算；应在数据写入库时离线归一化（§2）。
* **直接把 `arccos` 作用在未截断的浮点结果上**：导致偶尔偶发的除零或微小越界产生 `NaN`，破坏数据管道（§4）。
* **把高维空间中的 $0.7$ 当成普通平面角**：忽略嵌入空间的各向异性导致阈值判定失真（§3）。

### 7. 术语加油站 (Terminology Glossary)

* **尺度不变性 (Scale Invariance)**：函数值在输入被任意正标量放大或缩小时保持不变的性质，即 $f(s\mathbf{x}, t\mathbf{y}) = f(\mathbf{x}, \mathbf{y})$。
* **余弦相似度 (Cosine Similarity)**：通过将点积除以两向量范数乘积得到的方向重合度度量 $\cos\theta \in [-1, 1]$。
* **余弦距离 (Cosine Distance)**：$1 - \cos\theta$，范围在 $[0, 2]$ 之间，用于将余弦相似度转化为“越近越小”的指标。
* **角距离 (Angular Distance)**：$\arccos(\cos\theta)/\pi \in [0, 1]$，是单位超球面上连接两点的真实测地线距离，满足严格的度量三公理。
* **单位超球面 (Unit Hypersphere)**：高维空间中所有满足 $\|\mathbf{x}\|_2 = 1$ 的点构成的集合；所有 L2 归一化后的向量都分布在其表面。
* **语义特异性 (Semantic Specificity)**：概念在语义空间中的精确度与信息密度；在很多无监督嵌入中，它往往与向量范数正相关。
* **各向异性 / 嵌入锥 (Anisotropy / Embedding Cone)**：高维嵌入向量未均匀分布在整个球面上，而是异常聚集在狭窄圆锥区域内的退化现象。

---

> **核心要点 (Key Takeaway)**:  
> **给定 $\mathbf{a} = [2, 1]$ 与 $\mathbf{b} = [1, 2.5]$，点积为 $4.5$，各自模长为 $\sqrt{5} \approx 2.236$ 与 $\sqrt{7.25} \approx 2.693$，代入公式算出余弦相似度为 $\cos\theta = \frac{4.5}{\sqrt{36.25}} \approx 0.7474$，对应几何夹角 $\theta \approx 41.63^\circ$。它完全等价于先将向量分别投影到单位圆（$\hat{\mathbf{a}}\cdot\hat{\mathbf{b}} \approx 0.7474$），剥离了向量自身的长度。**
>
> 余弦相似度的核心威力在于尺度不变性（$\cos(s\mathbf{a}, t\mathbf{b}) = \cos(\mathbf{a}, \mathbf{b})$），这使得它成为自然语言处理、文本检索中消除文档篇幅和词频规模差异的基准武器。在工业级向量数据库中，最佳实践并非在检索时计算分母，而是在向量入库与查询前离线做好 L2 归一化，将余弦检索完全转化为极致性能的最大内积搜索 (MIPS)。然而尺度并非纯噪音：在高级表征中，向量范数常承载语义特异性与置信度，高维嵌入也常面临各向异性基线漂移，工程使用时需结合场景权衡是否应当彻底丢弃长度。
