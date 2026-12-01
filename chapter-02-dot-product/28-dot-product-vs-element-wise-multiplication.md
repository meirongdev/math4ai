# 点积 vs. 逐元素乘法：标量汇聚与向量门控 (Dot Product vs. Element-Wise Multiplication: Scalar Aggregation vs. Vector Gating)

刚接触 NumPy 或 PyTorch 的人常踩一个坑：想算两个向量的点积，写成了 `a * b`，程序不报错，却返回一个和原向量一样长的数组，而不是一个数。原因是代码里有两种都叫“乘法”的运算：**逐元素乘法（Hadamard 积）** `a * b` 与**点积** `a @ b`。

[Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md) 与 [Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) 已分别给出两者的定义。本篇在同一组三维向量上并排对比：两者第一步完全相同，第二步才分开；而且本题的数值里**点积恰好为 $0$（两向量正交），逐元素乘积却不是零向量**。分清这两种运算，也就看清了神经网络里“投影汇聚”与“通道门控”如何分工。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 同根生，两岔路：先配对相乘，再决定“留向量”还是“压成数”

给定同维度向量 $\mathbf{a}, \mathbf{b} \in \mathbb{R}^n$，两种乘法的起点相同：把第 $i$ 个位置上的分量配对相乘，得到 $a_i b_i$。

* **逐元素乘法 / Hadamard 积 (Hadamard Product)** $\mathbf{a}\odot\mathbf{b}$ 到此为止，把这 $n$ 个乘积按原位置装进新向量：
  $$\mathbf{a}\odot\mathbf{b} = [a_1 b_1,\ a_2 b_2,\ \dots,\ a_n b_n]^T \in \mathbb{R}^n$$
  **维度不变**：输出仍是 $n$ 维向量，每个通道的身份都保留下来。
* **点积 (Dot Product)** $\mathbf{a}\cdot\mathbf{b}$ 再多走一步，把这 $n$ 个乘积**全部加起来**：
  $$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{n} a_i b_i = \mathbf{1}\cdot(\mathbf{a}\odot\mathbf{b}) \in \mathbb{R}$$
  **维度坍缩**：无论原来有多少维，最终都压缩成**一个标量**，只留下总体的对齐程度，抹去了“哪一维贡献了多少”。

用函数签名记住两者的差异：

$$\odot : \mathbb{R}^n \times \mathbb{R}^n \to \mathbb{R}^n, \qquad (\cdot) : \mathbb{R}^n \times \mathbb{R}^n \to \mathbb{R}$$

### 2. 线性代数视角：对角矩阵乘法 vs. 行乘列

用矩阵乘法的语言，两种运算对应两种不同的矩阵形态：

$$\mathbf{a}\odot\mathbf{b} = \operatorname{diag}(\mathbf{a})\,\mathbf{b} = \begin{bmatrix} a_1 & 0 & \cdots & 0 \\ 0 & a_2 & \cdots & 0 \\ \vdots & \vdots & \ddots & \vdots \\ 0 & 0 & \cdots & a_n \end{bmatrix} \begin{bmatrix} b_1 \\ b_2 \\ \vdots \\ b_n \end{bmatrix}, \qquad \mathbf{a}\cdot\mathbf{b} = \mathbf{a}^T\mathbf{b} = \begin{bmatrix} a_1 & a_2 & \cdots & a_n \end{bmatrix} \begin{bmatrix} b_1 \\ b_2 \\ \vdots \\ b_n \end{bmatrix}$$

* Hadamard 积等价于用**对角矩阵**左乘 $\mathbf{b}$：每个坐标轴各自缩放（$b_i \mapsto a_i b_i$），轴与轴之间互不混合；
* 点积是 $1 \times n$ 行向量乘以 $n \times 1$ 列向量：所有坐标轴的乘积相加，合成一个标量。

### 3. 坐标系不变性：为什么点积“不挑坐标轴”，而 Hadamard 积“绑定坐标轴”

把坐标系旋转（对两个向量施加同一个正交矩阵 $\mathbf{Q}$，满足 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$）时，两者的表现不同：

* **点积保持不变**：$(\mathbf{Q}\mathbf{a})\cdot(\mathbf{Q}\mathbf{b}) = \mathbf{a}^T\mathbf{Q}^T\mathbf{Q}\mathbf{b} = \mathbf{a}^T\mathbf{b} = \mathbf{a}\cdot\mathbf{b}$。点积只依赖两个向量的夹角和长度，与坐标轴怎么取无关。
* **Hadamard 积一般会改变**：对一般的旋转 $\mathbf{Q}$，$(\mathbf{Q}\mathbf{a})\odot(\mathbf{Q}\mathbf{b})$ 不等于 $\mathbf{Q}(\mathbf{a}\odot\mathbf{b})$，模长通常也会变。例外是只调换坐标轴顺序的**置换矩阵 (Permutation Matrix)** $\mathbf{P}$：它只是把各分量换个位置，所以 $(\mathbf{P}\mathbf{a})\odot(\mathbf{P}\mathbf{b}) = \mathbf{P}(\mathbf{a}\odot\mathbf{b})$。

因此，**Hadamard 积只有在每个坐标轴本身有明确含义时才有意义**（例如第 $k$ 维就是某个具体特征、像素通道或门控开关）；若基底可以任意正交旋转，逐元素乘就没有几何上不变的意义。它只容忍坐标轴的重新排列（置换），不容忍坐标轴的混合。

---

## 数学符号说明 (Notation)

- **三维向量 (3D Vectors)**: $\mathbf{a} = [a_1, a_2, a_3]^T,\ \mathbf{b} = [b_1, b_2, b_3]^T \in \mathbb{R}^3$
- **逐元素乘法 / Hadamard 积 (Element-wise / Hadamard Product)**: $\mathbf{a}\odot\mathbf{b} = [a_1 b_1, a_2 b_2, a_3 b_3]^T \in \mathbb{R}^3$（[Problem 4](../chapter-01-vector-foundations/04-scalar-vector-multiplication-scaling-signals.md)）
- **点积 (Dot Product)**: $\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^3 a_i b_i = \mathbf{1}\cdot(\mathbf{a}\odot\mathbf{b}) \in \mathbb{R}$（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）
- **对角矩阵 (Diagonal Matrix)**: $\operatorname{diag}(\mathbf{a}) \in \mathbb{R}^{3\times 3}$，主对角线上为 $a_1, a_2, a_3$，其余位置为 $0$

---

## 实践练习 (Problem 28)

### 点积 vs. 逐元素乘法 (Dot Product vs. Element-wise Multiplication)

**难度等级**: Intermediate (中等)  
**核心概念**: 区分点积（标量输出）与 Hadamard 积（向量输出） (Distinguishing the dot product (scalar output) from Hadamard product (vector output))

#### 问题描述 (Problem Statement)

给定两个三维向量 $\mathbf{a} = [3, -1, 2]$ 和 $\mathbf{b} = [2, 4, -1]$，请分别计算它们的逐元素乘法（Hadamard 积）$\mathbf{a}\odot\mathbf{b}$ 与点积 $\mathbf{a}\cdot\mathbf{b}$，并对比两种输出的结构差异与数学联系。

#### 给定数值 (Given Values)

$$\mathbf{a} = [3,\ -1,\ 2], \qquad \mathbf{b} = [2,\ 4,\ -1]$$

#### 数据流对比示意图 (Dataflow Comparison Diagram)

```text
      a = [  3,   -1,    2 ]
      b = [  2,    4,   -1 ]
             |     |     |
             x     x     x      (第一步完全相同：按位置配对相乘)
             |     |     |
             v     v     v
  a o b = [  6,   -4,   -2 ]    ---> Hadamard 积到此为止：保留 3D 向量结构
             |     |     |
             +-----+-----+      (第二步：把所有分量汇总相加)
                   |
                   v
           a . b = 0            ---> 点积坍缩为单个标量
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算逐元素乘法（Hadamard 积）$\mathbf{a}\odot\mathbf{b}$**

将 $\mathbf{a}$ 与 $\mathbf{b}$ 的第 $1, 2, 3$ 个分量分别相乘：

$$\mathbf{a}\odot\mathbf{b} = [\,3 \times 2,\ (-1) \times 4,\ 2 \times (-1)\,] = [\,6,\ -4,\ -2\,]$$

结果是一个 **$3$ 维向量**。

**Step 2: 计算点积 $\mathbf{a}\cdot\mathbf{b}$**

把 Step 1 得到的三个逐项乘积相加：

$$\mathbf{a}\cdot\mathbf{b} = 6 + (-4) + (-2) = 0$$

结果是一个**标量**（$0$）。

**Step 3: 对比输出维度与结构**

| 对比项 | Hadamard 积 $\mathbf{a}\odot\mathbf{b}$ | 点积 $\mathbf{a}\cdot\mathbf{b}$ |
| --- | --- | --- |
| **具体数值** | $[6,\ -4,\ -2]$ | $0$ |
| **输出类型与维度** | 保留原有维度（仍是 $3$ 维向量） | 坍缩成 $1$ 个标量 |
| **保留的信息** | 每个通道各自的缩放与变号（看作 $\operatorname{diag}(\mathbf{a})\,\mathbf{b}$：通道 1 放大 $3$ 倍，$2 \to 6$；通道 2 变号，$4 \to -4$；通道 3 放大 $2$ 倍，$-1 \to -2$） | 仅保留整体是否线性对齐的总净和 |

**Step 4: 验证两者的内在联系**

点积严格等于 Hadamard 积所有分量之和：

$$\mathbf{a}\cdot\mathbf{b} = \sum_{i=1}^{3} (\mathbf{a}\odot\mathbf{b})_i = 6 + (-4) + (-2) = 0$$

写成点积记号，就是 Hadamard 积与全 $1$ 向量 $\mathbf{1} = [1, 1, 1]^T$ 的点积：$\mathbf{a}\cdot\mathbf{b} = \mathbf{1}\cdot(\mathbf{a}\odot\mathbf{b})$。

**Step 5（补充）: 正交但不全为零、模长大小关系与对角阵等价**

1. **点积为 $0$，为什么 Hadamard 积不是 $[0, 0, 0]$？**
   $\mathbf{a}\cdot\mathbf{b} = 0$ 说明 $\mathbf{a}$ 与 $\mathbf{b}$ **正交**（[Problem 19](./19-zero-dot-product-orthogonal-inputs.md)）。正交并不要求两个向量在每个坐标轴上都不同时非零：这里第 1 轴的正贡献 $+6$ 恰好与第 2、3 轴的负贡献 $-4$、$-2$ 相加抵消，所以 $\mathbf{a}\odot\mathbf{b} = [6, -4, -2] \ne \mathbf{0}$。反过来，$\mathbf{a}\odot\mathbf{b} = \mathbf{0}$ 说明两个向量的非零位置完全错开（支撑集不相交），这比正交苛刻得多。
2. **模长验证**：
   $$\|\mathbf{a}\| = \sqrt{3^2 + (-1)^2 + 2^2} = \sqrt{14} \approx 3.742, \qquad \|\mathbf{b}\| = \sqrt{2^2 + 4^2 + (-1)^2} = \sqrt{21} \approx 4.583$$
   $$\|\mathbf{a}\odot\mathbf{b}\| = \sqrt{6^2 + (-4)^2 + (-2)^2} = \sqrt{56} \approx 7.483$$
   $\|\mathbf{a}\odot\mathbf{b}\| \approx 7.483$ 远小于 $\|\mathbf{a}\|\,\|\mathbf{b}\| = \sqrt{294} \approx 17.146$，两者一般并不相等。一般地，$\sum a_i^2 b_i^2 \le (\sum a_i^2)(\sum b_i^2)$；L1 范数也满足 $\|\mathbf{a}\odot\mathbf{b}\|_1 = 6 + 4 + 2 = 12 \le \|\mathbf{a}\|_2\|\mathbf{b}\|_2$，这是对 $|a_i|, |b_i|$ 用柯西-施瓦茨不等式的结果。
3. **对角矩阵表示**：
   $$\operatorname{diag}(\mathbf{a})\,\mathbf{b} = \begin{bmatrix} 3 & 0 & 0 \\ 0 & -1 & 0 \\ 0 & 0 & 2 \end{bmatrix} \begin{bmatrix} 2 \\ 4 \\ -1 \end{bmatrix} = \begin{bmatrix} 6 \\ -4 \\ -2 \end{bmatrix} = \mathbf{a}\odot\mathbf{b} \;\checkmark$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 为什么深度学习同时需要这两种乘法：先投影（点积），再门控（Hadamard 积）

在真实的网络模块里，点积和 Hadamard 积常组成**“先线性混合，再逐维调制”**的两段结构：

1. **LSTM 中的细胞状态更新**：
   * 先通过矩阵乘法（大批点积）混合当前输入与历史隐状态，经 Sigmoid 算出取值在 $(0, 1)$ 的遗忘门 $\mathbf{f}_t$ 与输入门 $\mathbf{i}_t$，经 tanh 算出取值在 $(-1, 1)$ 的候选记忆 $\tilde{\mathbf{c}}_t$；
   * 随后用 **Hadamard 积**按维控制“保留多少旧记忆、写入多少新记忆”：
     $$\mathbf{c}_t = \mathbf{f}_t \odot \mathbf{c}_{t-1} + \mathbf{i}_t \odot \tilde{\mathbf{c}}_t$$
   Hadamard 积保留了全部通道，LSTM 才能只擦除第 12 个记忆槽位而放行第 57 个；如果用点积，整条记忆会被压成一个数。
2. **现代大语言模型的 SwiGLU 前馈层**（LLaMA、Qwen 等标配）：
   $$\operatorname{SwiGLU}(\mathbf{x}) = \mathbf{W}_2\big(\operatorname{SiLU}(\mathbf{W}_1\mathbf{x}) \odot \mathbf{W}_3\mathbf{x}\big)$$
   先由 $\mathbf{W}_1\mathbf{x}$ 和 $\mathbf{W}_3\mathbf{x}$ 通过**点积**生成两条特征向量，例如门控前分数 $\mathbf{g}_{\text{logit}} = [2.0, -2.0, 0.5]$、内容通路 $\mathbf{u} = [1.5, 3.0, -4.0]$；经 $\operatorname{SiLU}(z) = z\sigma(z)$ 得到门控向量 $[1.7616, -0.2384, 0.3112]$ 后，再与 $\mathbf{u}$ 做 **Hadamard 积**得到 $[2.6424, -0.7152, -1.2449]$，最后才送入 $\mathbf{W}_2$ 用点积映射回隐藏维度。

### 2. Hadamard 积在现代大模型中的四大高频场景

凡是要在**不改变向量维度**的前提下按通道调节强弱或屏蔽位置，用的都是 Hadamard 积：

| 应用场景 | 典型公式 | 第二个操作数（掩码 / 增益）的含义 |
| --- | --- | --- |
| **门控机制 (Gating)** | $\mathbf{g}\odot\mathbf{h}$ | LSTM 遗忘/输入门，或 SwiGLU 的 $\operatorname{SiLU}(\mathbf{W}_1\mathbf{x})$ |
| **随机失活 (Dropout)** | $\dfrac{1}{1-p}\,\mathbf{m}\odot\mathbf{x}$ | 伯努利二进制掩码 $m_i \in \{0, 1\}$，训练时随机关掉部分通道 |
| **归一化层可学习缩放** | $\boldsymbol{\gamma}\odot\hat{\mathbf{x}} + \boldsymbol{\beta}$ | LayerNorm / RMSNorm 对标准化后的每一维分别赋予可学习的增益 $\gamma_i$ |
| **旋转位置编码 (RoPE)** | $\mathbf{x}\odot\cos\boldsymbol{\theta} + \mathbf{x}_{\text{rot}}\odot\sin\boldsymbol{\theta}$ | 将成对维度按位置角 $\theta_k$ 旋转的高效逐元素实现 |

而**跨维度打分、匹配或投影**（全连接层 $\mathbf{W}\mathbf{x}$、注意力分数 $\mathbf{q}\cdot\mathbf{k}/\sqrt{d_k}$、词表 logits $\mathbf{W}_U\mathbf{h}$）用的是点积及其矩阵形式。

### 3. 工程陷阱：`a * b` 在广播机制下悄悄变成外积矩阵

在 NumPy / PyTorch 中，`*` 是 Hadamard 积，`@` 是点积 / 矩阵乘法。一维向量（形状 `(3,)`）写混 `*` 与 `@` 已经不易察觉；当向量带上二维形状时，**广播机制 (Broadcasting)** 会制造更隐蔽的 bug：

* `a` 的形状是 `(3, 1)`（列向量）、`b` 是 `(1, 3)`（行向量）时，`a * b` 的两维都触发长度为 1 的自动扩展，返回一个 **`(3, 3)` 的外积矩阵** $\mathbf{a}\mathbf{b}^T$（[Problem 23](./23-reconstruct-input-signal-using-dot-product.md)），既不报错，也不是 3 维向量。在动态形状的模型里，这会静默扩张成 $O(n^2)$ 的矩阵，引发显存暴涨或逻辑错误。
* 两个都是列向量 `(3, 1)` 时，`a @ b` 会报维度错误，要写 `(a * b).sum()` 或 `(a.T @ b).item()`。在张量运算里写 `shape` 断言，能避开大量这类静默 bug。

### 4. 代码实现与数值细节

下面的代码对比 Hadamard 积、点积与对角矩阵乘法，并复现 SwiGLU 门控示例和广播陷阱：

```python
import numpy as np

a = np.array([3.0, -1.0, 2.0])
b = np.array([2.0, 4.0, -1.0])

# 1. Hadamard 积 vs 点积
hadamard = a * b
dot = a @ b
print("Hadamard 积 a * b :", hadamard)
print("点积 a @ b        :", dot, "(= sum:", np.sum(hadamard), ")")
print("diag(a) @ b       :", np.diag(a) @ b)

# 2. SwiGLU 门控演示：SiLU(gate_logits) * up_vals
gate_logits = np.array([2.0, -2.0, 0.5])
up_vals = np.array([1.5, 3.0, -4.0])
silu_gate = gate_logits / (1.0 + np.exp(-gate_logits))
print("SwiGLU 门控输出   :", np.round(silu_gate * up_vals, 4))

# 3. 广播陷阱：(3, 1) * (1, 3) 默默变成 3x3 外积矩阵
outer_pitfall = a.reshape(3, 1) * b.reshape(1, 3)
print("广播陷阱形状      :", outer_pitfall.shape)
```

运行输出：

```text
Hadamard 积 a * b : [ 6. -4. -2.]
点积 a @ b        : 0.0 (= sum: 0.0 )
diag(a) @ b       : [ 6. -4. -2.]
SwiGLU 门控输出   : [ 2.6424 -0.7152 -1.2449]
广播陷阱形状      : (3, 3)
```

### 5. 常见误区 (Common Pitfalls)

* **混淆 `*`、`@` 及其名称**：`a * b` 是保持形状的逐元素乘法，会触发广播；`@` 是矩阵乘法运算符（`matmul`），两边为一维向量时算点积，二维及以上时做矩阵乘法 / 批量矩阵乘法。不要把 `*` 口头称作“点乘”。
* **以为点积为 $0$ 时 Hadamard 积也为零向量，或 $\|\mathbf{a}\odot\mathbf{b}\| = \|\mathbf{a}\|\,\|\mathbf{b}\|$**：两者都不成立（Step 5）。

---

> **核心要点 (Key Takeaway)**:  
> **对 $\mathbf{a} = [3, -1, 2]$ 与 $\mathbf{b} = [2, 4, -1]$，Hadamard 积 $\mathbf{a}\odot\mathbf{b} = [6, -4, -2]$ 保留了三维向量结构，而点积 $\mathbf{a}\cdot\mathbf{b} = 6 + (-4) + (-2) = 0$ 把各分量乘积全部相加坍缩为单个标量（点积即 Hadamard 积之和）。**
>
> 网络里两者常常前后搭配：点积（矩阵乘法）跨维度汇聚信号，结果不随坐标系旋转而变；Hadamard 积保留维度、按通道调节（LSTM 与 SwiGLU 的门控、Dropout 掩码、归一化层的缩放），只在每个坐标轴都有固定含义时才有意义。写代码时要分清 `a * b` 与 `a @ b`，并警惕 `(N, 1) * (1, N)` 被广播成外积矩阵。
