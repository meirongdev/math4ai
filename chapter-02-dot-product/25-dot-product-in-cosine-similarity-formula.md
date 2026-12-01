# 余弦相似度公式中的点积：剥离长度，度量纯粹方向 (Dot Product in Cosine Similarity Formula: Stripping Magnitude to Measure Pure Direction)

[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 与 [Problem 17](./17-interpret-dot-product-as-similarity.md) 已经用过点积的几何形式 $\mathbf{a}\cdot\mathbf{b} = \|\mathbf{a}\|\,\|\mathbf{b}\|\cos\theta$。点积同时受两个因素影响：向量的**长度**（幅度、能量、出现频次）和它们之间的**夹角**（方向、模式）。[Problem 24](./24-compare-two-dot-products-choose-larger.md) 中，一个神经元仅仅因为权重模长更大，就在点积比较中反超了方向更匹配的神经元。

只关心“两个向量的方向有多一致”、不希望被长度带偏时，就要把模长从点积中剥离出去。本篇把点积代入**余弦相似度 (Cosine Similarity)** 公式手算一个例子，再看余弦为什么是文本检索与向量数据库中最常用的相似度，以及剥离长度的代价。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 为什么除以范数之积：尺度敏感 vs. 尺度不变

点积对向量的模长是线性的（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5）：如果把输入 $\mathbf{a}$ 放大 $10$ 倍，点积 $\mathbf{a}\cdot\mathbf{b}$ 就会随之放大 $10$ 倍。但在许多实际任务中，把特征向量整体缩放并不改变它所表达的内容（例如一篇文章被复制了一遍，词频全都翻倍，但主题完全没变）。

为了消除长度的干扰，把点积除以两个向量的 L2 范数之积，就得到了**余弦相似度**（[Problem 7](../chapter-01-vector-foundations/07-vector-angle-cosine-similarity-attention-mechanisms.md)）：

$$\cos\theta = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|}$$

* **尺度不变性 (Scale Invariance)**：对任意正标量 $s > 0$ 和 $t > 0$，同时缩放两个向量，分子变成 $st(\mathbf{a}\cdot\mathbf{b})$，分母变成 $(s\|\mathbf{a}\|)(t\|\mathbf{b}\|) = st\|\mathbf{a}\|\|\mathbf{b}\|$。分子分母的 $st$ 严格相消：
  $$\cos\big(s\mathbf{a},\ t\mathbf{b}\big) = \frac{st\,(\mathbf{a}\cdot\mathbf{b})}{st\,\|\mathbf{a}\|\,\|\mathbf{b}\|} = \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\|} = \cos(\mathbf{a}, \mathbf{b})$$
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
| “解读结果” | $\cos\theta$ 对应的空间夹角几何含义是什么 | 通过反余弦函数求夹角 $\theta$，并与单位向量点积互相印证（Step 5） |
| “剥离长度” | 为什么不直接用点积 $4.5$ 衡量相似 | 放大向量对比点积与余弦的稳定性差异（Step 6） |

#### 几何示意图 (Geometry Diagram)

```text
      y
      ^
      |
  2.5 +       *  b = [1, 2.5]
      |      /
  2.0 +     /
      |     /
  1.5 +    /
      |   /
  1.0 +  /          ..*  a = [2, 1]
      | /        ...
  0.5 + /   .....
      |/ ...
      O---+---+---+---+---+---> x
      0   0.5 1.0 1.5 2.0 2.5
```

* 按比例绘制：横轴每 $0.5$ 为 $4$ 个字符，纵轴每 $0.5$ 为 $2$ 行。`/` 是从原点 `O` 到 $\mathbf{b}$ 的线段，`.` 是从 `O` 到 $\mathbf{a}$ 的线段。
* $\mathbf{a}$ 偏向横轴（方向角 $\alpha \approx 26.57^\circ$），$\mathbf{b}$ 偏向纵轴（$\beta \approx 68.20^\circ$），夹角 $\theta = \beta - \alpha \approx 41.63^\circ$（Step 5）。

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

* **柯西-施瓦茨不等式复核**：$|\mathbf{a}\cdot\mathbf{b}| = 4.5 \le 6.021 = \|\mathbf{a}\|\,\|\mathbf{b}\|$ $\checkmark$，结果落在 $(0, 1)$ 中，与锐角一致。
* **中间结果要多保留几位**：若先把两个模长舍入到三位小数，$4.5 / (2.236 \times 2.693) = 4.5 / 6.021548 \approx 0.747316$，四舍五入是 $0.7473$，与准确值 $0.7474$ 在第四位就不同了。中间结果应多保留一两位，或像 $\sqrt{36.25}$ 这样把根号留到最后一步再算。

**Step 5: 解读结果——由反余弦求夹角**

通过反余弦函数 $\arccos$ 得到精确的几何夹角：

$$\theta = \arccos\left(\frac{4.5}{\sqrt{36.25}}\right) \approx 0.72664\ \text{rad} \approx 41.6335^\circ \approx 41.63^\circ$$

用两个向量的方向角作双重核对（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）：

$$\alpha = \operatorname{atan2}(1, 2) \approx 26.5651^\circ, \qquad \beta = \operatorname{atan2}(2.5, 1) \approx 68.1986^\circ$$

$$\beta - \alpha = 68.1986^\circ - 26.5651^\circ = 41.6335^\circ \;\checkmark$$

* **含义解读**：
  * 在二维平面中，$41.63^\circ$ 是锐角，两个向量的方向大体一致，但算不上“几乎平行”（例如 $10^\circ$ 对应的余弦是 $0.985$）。
  * 在几百维的文本嵌入中，$0.7474$ 算高还是低要看具体模型。若嵌入方向是各向同性的，随机向量两两之间的余弦集中在 $0 \pm 1/\sqrt{d}$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §5），$768$ 维时约 $\pm 0.036$，$0.7474$ 远高于随机水平；但实际模型的嵌入常常各向异性，无关文本之间的余弦也可能很高（AI 拓展 §3）。所以要与同一个模型上的基线比较，不能只看绝对数值。

**Step 6（补充）: 尺度不变性实验——放大向量会怎样**

保持方向完全不变，把 $\mathbf{a}$ 放大 $10$ 倍得到 $\mathbf{a}' = [20, 10]$：

* **点积同样放大 $10$ 倍**：$\mathbf{a}'\cdot\mathbf{b} = 20 \times 1 + 10 \times 2.5 = 45.0$（原本是 $4.5$）；
* **欧氏距离也随之变大**：原始两点间距离为 $\|\mathbf{a} - \mathbf{b}\| = \sqrt{(2-1)^2 + (1-2.5)^2} = \sqrt{1 + 2.25} \approx 1.803$；放大后距离变为 $\|\mathbf{a}' - \mathbf{b}\| = \sqrt{19^2 + 7.5^2} = \sqrt{417.25} \approx 20.427$，约为原来的 $11.3$ 倍；
* **余弦相似度完全不变**：
  $$\cos(\mathbf{a}', \mathbf{b}) = \frac{45.0}{\sqrt{500} \times \sqrt{7.25}} = \frac{45.0}{\sqrt{3625}} = \frac{45.0}{60.20797} \approx 0.7474 \;\checkmark$$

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

长度会放大点积、检索中何时归一化、何时保留长度改用最大内积搜索 (MIPS)，见 [Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §1。文本检索中最典型的情形是：文档 A 是某篇技术白皮书 $200$ 字的摘要，文档 B 是 $10000$ 字的全文。两者主题相同，词频（或 TF-IDF）向量中各词所占的比例相近，但 B 的各项计数可能是 A 的数十倍。

* **原始点积**：长文档的向量更长，与查询的点积几乎总是更大，排序被篇幅主导；
* **欧氏距离**：A 与 B 相距很远，看起来像两篇不同的文档；
* **余弦相似度**：只比较各词所占的比例，能认出两者讨论同一主题（Step 6 的尺度不变性）。

### 2. 向量数据库的工程最佳实践：预先归一化，检索即点积 (MIPS)

向量检索系统（如 FAISS、Milvus、pgvector、Qdrant）通常不在查询时按定义计算 $\dfrac{\mathbf{q}\cdot\mathbf{d}}{\|\mathbf{q}\|\,\|\mathbf{d}\|}$，而是：

1. **入库时（离线）**：把每个文档向量归一化，$\mathbf{d} \leftarrow \mathbf{d}/\|\mathbf{d}\|$，库中所有向量的长度都是 $1$；
2. **检索时**：分母只剩 $\|\mathbf{q}\|$，它对同一个查询的所有文档都相同，不改变排序，所以直接按内积 $\mathbf{q}\cdot\mathbf{d}$ 检索即可，最大内积与最大余弦给出相同的结果。查询向量也归一化之后，分数才等于余弦值本身，便于设阈值或在不同查询之间比较：
   $$\cos(\mathbf{q}, \mathbf{d}) = \hat{\mathbf{q}}\cdot\mathbf{d} \qquad (\lVert\mathbf{d}\rVert = 1)$$
3. **批量计算**：多个查询与整个库的分数是一次矩阵乘法，可以直接调用高度优化的 GEMM（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §1）。

* **为什么不在查询时算分母**：以 $1000$ 万个 $768$ 维向量为例，一个查询的内积要 $768 \times 10^7 \approx 7.7 \times 10^9$ 次乘加；每次都重新计算各文档的 $\|\mathbf{d}\|$，又要再做同样多的乘加。预先归一化（或至少缓存范数）就省掉了这部分。
* **单位向量上三种检索等价**：由概念入门 §2，向量都是单位长度时，最大内积、最大余弦与最小欧氏距离给出相同的排序。

### 3. 剥离长度的代价：什么时候模长其实包含重要信息？

余弦完全忽略长度：长度只是噪声时，这是优点；长度携带信息时，这就是损失（这时应与训练方式保持一致，改用 MIPS，见 [Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §1）。

* **词向量的模长与词频、特异性有关**：Schakel & Wilson (2015) 观察到，word2vec 词向量的模长与词频有关，但并非单调关系；在出现次数相近的词中，总在相似上下文里出现、**语义特异性 (Semantic Specificity)** 高的词往往模长更大，出现在各种上下文里的词（如功能词）模长较小。他们据此用模长衡量词的重要性，而余弦恰好把这部分信息丢掉了。
* **各向异性 (Anisotropy) 让余弦的基线偏高**：实际模型的嵌入常常挤在一个狭窄的锥形区域里（[Problem 17](./17-interpret-dot-product-as-similarity.md) AI 拓展 §3）。Ethayarajh (2019) 发现，在 GPT-2 的最后一层，随机抽取的两个词的上下文表示，平均余弦接近 $1$。这时“余弦大于 $0.7$ 就算相似”这样的固定阈值没有意义，要在同一个模型上重新确定基线。
* **CLIP 的做法**：CLIP 把图像与文本嵌入都做 L2 归一化，相似度就是余弦。余弦只在 $[-1, 1]$ 中，送进 Softmax 之前还要**除以**可学习的温度 $\tau$；实现上是乘以可学习的 logit scale $e^t = 1/\tau$，初始值对应 $\tau = 0.07$，并截断在 $100$ 以内（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §3）。

### 4. 除零风险与数值稳定性：`clip` 与 $\epsilon$

余弦相似度代码有两个常见的浮点陷阱：

1. **除以零**：遇到全零的填充 (Padding) 向量或未初始化的特征时，$\|\mathbf{a}\| = 0$，直接相除得到 `NaN`（$0/0$）。`NaN` 一旦进入损失，就会在反向传播中扩散到所有参与计算的参数。常见做法是给分母设一个下限 $\epsilon$（如 $10^{-8}$ 或 $10^{-12}$）：
   $$\cos\theta \approx \frac{\mathbf{a}\cdot\mathbf{b}}{\max(\|\mathbf{a}\|\,\|\mathbf{b}\|,\ \epsilon)} \qquad\text{或}\qquad \frac{\mathbf{a}\cdot\mathbf{b}}{\|\mathbf{a}\|\,\|\mathbf{b}\| + \epsilon}$$
   两种写法在正常输入上几乎没有差别，零向量的余弦都是 $0$。
2. **`arccos` 遇到浮点越界**：理论上 $\lvert\cos\theta\rvert \le 1$，但舍入误差可能让一个归一化后的向量与自己的点积算出 `1.0000000000000002`。`np.arccos` 对它发出 `RuntimeWarning: invalid value encountered in arccos` 并返回 `nan`，Python 标准库的 `math.acos` 则直接抛出 `ValueError`。所以反求夹角前先截断：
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

print(dot, round(norm_a, 4), round(norm_b, 4))      # 4.5 2.2361 2.6926
print(round(cos_sim, 4), round(theta_deg, 2))      # 0.7474 41.63

# 2. 批量查询与库：预先单位化，余弦即点积
# 2 个查询 Q (2, 2)，3 个候选文档 D (3, 2)
Q = np.array([[2.0, 1.0], [0.0, 3.0]])
D = np.array([[1.0, 2.5], [2.0, 1.0], [-1.0, 0.0]])

# 沿行做 L2 归一化（注意 keepdims 保证广播形状）
Q_unit = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
D_unit = D / np.maximum(np.linalg.norm(D, axis=1, keepdims=True), 1e-12)

# 一次矩阵乘法算出 2x3 的成对余弦矩阵
cos_matrix = Q_unit @ D_unit.T
print(np.round(cos_matrix, 4))                      # [[ 0.7474  1.     -0.8944]
                                                    #  [ 0.9285  0.4472  0.    ]]

# 3. 浮点越界保护示范
bad_cos = 1.0000000000000002
safe_angle = np.degrees(np.arccos(np.clip(bad_cos, -1.0, 1.0)))
print(safe_angle)                                   # 0.0，不会返回 nan
```

* **广播归一化要加 `keepdims=True`**：`np.linalg.norm(X, axis=1, keepdims=True)` 保持 `(N, 1)` 形状，才能按行正确相除（[Problem 22](./22-batch-dot-product-across-four-inputs.md) AI 拓展 §5）。
* **批量查询**：`Q_unit @ D_unit.T` 的每一行是一个查询对所有文档的余弦，`np.argmax(cos_matrix, axis=1)` 给出每个查询的 Top-1 文档。

### 6. 常见误区 (Common Pitfalls)

* **以为余弦距离满足距离度量公理**：$1 - \cos\theta$ **不满足三角不等式**。例如方向角为 $0^\circ$、$45^\circ$、$90^\circ$ 的三个单位向量 $A$、$B$、$C$：$d(A, C) = 1$，而 $d(A, B) + d(B, C) = 2(1 - \cos 45^\circ) \approx 0.586$。需要严格度量时，用单位超球面上的**角距离 (Angular Distance)** $\theta/\pi = \arccos(\cos\theta)/\pi$。
* **以为点积大就代表方向相似、每次检索都重新计算文档范数、把 `arccos` 直接作用在未截断的结果上，或脱离模型基线解读余弦**：分别见 Step 6、§2、§4 与 §3。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{a} = [2, 1]$ 与 $\mathbf{b} = [1, 2.5]$ 的点积为 $4.5$，模长为 $\sqrt{5} \approx 2.236$ 与 $\sqrt{7.25} \approx 2.693$，余弦相似度 $\cos\theta = 4.5/\sqrt{36.25} \approx 0.7474$，夹角 $\theta \approx 41.63^\circ$；它等于两个单位向量的点积 $\hat{\mathbf{a}}\cdot\hat{\mathbf{b}}$。**
>
> 余弦相似度对两个向量各自的正数缩放不变（$\cos(s\mathbf{a}, t\mathbf{b}) = \cos(\mathbf{a}, \mathbf{b})$），所以文本检索用它消除文档篇幅的影响；向量数据库通常在入库时就把向量归一化，检索时直接算内积。代价是丢掉了长度携带的信息，而且在各向异性的嵌入中，余弦的绝对数值要与同一模型上的基线比较才有意义。
