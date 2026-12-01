# 对图像像素行计算点积：卷积滤波器与局部特征响应 (Apply Dot Product to Image Pixel Row: Convolutional Filters and Local Feature Responses)

在全连接神经元里（[Problem 18](./18-dot-product-in-a-single-neuron.md)），权重向量连接**所有**输入特征；而一张 $224 \times 224$ 的图片（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)）有数万甚至十几万个像素值，让每个神经元连接整张图既浪费参数，又丢掉了“相邻像素才构成局部图案”的空间结构。卷积神经网络 (CNN) 改用一小块共享的权重模板（称为**卷积核**或**滤波器**），每次只盖住一小块局部区域算一次点积，再沿图像逐格滑动（完整架构见 [CNN 入门](../ai-primers/convolutional-neural-networks.md)）。

本篇只看卷积最微观的一步：**一行里的 $5$ 个灰度像素与一个 $5$ 维滤波器做一次点积**。计算本身就是逐项相乘再求和（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）；但灰度像素全是非负数（$0$ 到 $255$），滤波器却有正有负（[Problem 21](./21-dot-product-with-negative-weights.md)），由此带来一个容易被忽视的问题：**当滤波器权重之和不为 $0$ 时，正响应可能主要来自区域的平均亮度，而不是图案匹配**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 图像局部块就是高维空间里的一个向量

8 位灰度图像的每个像素是 $[0, 255]$ 内的整数（$0$ 为纯黑，$255$ 为纯白）。把某一行连续 $5$ 个像素的亮度从左到右排成一列，就是 $5$ 维非负向量 $\mathbf{x} \in \mathbb{R}^5$。同理，二维 CNN 常见的 $3 \times 3$ 窗口逐行拉平是 $9$ 维向量；RGB 三通道（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)）的 $3 \times 3 \times 3$ 图像块是 $27$ 维向量。所以对局部窗口做滤波与前几篇处理特征向量在数学上没有区别：**窗口像素就是输入向量 $\mathbf{x}$，滤波器参数就是权重向量 $\mathbf{w}$**。

### 2. 滤波器响应 = 局部点积（严格说是互相关）

把长度同为 $5$ 的滤波器 $\mathbf{w}$ 盖在像素窗口 $\mathbf{x}$ 上，不加偏置、不经激活函数时的原始**滤波器响应 (Filter Response)** 就是两者的点积：

$$r = \mathbf{x}\cdot\mathbf{w} = \sum_{i=1}^{5} x_i w_i = x_1 w_1 + x_2 w_2 + x_3 w_3 + x_4 w_4 + x_5 w_5$$

* **一次点积只算出特征图上的一个值**：把同一组权重 $\mathbf{w}$ 沿图像行（或二维网格）逐格滑动、在每个位置各算一次点积，结果按空间位置排起来才是完整的**特征图 (Feature Map)**。这与 [Problem 22](./22-batch-dot-product-across-four-inputs.md) 的权重复用相同，只是批处理对不同样本复用权重，卷积对同一张图的不同位置复用。
* **框架里的“卷积”实际上是互相关**：直接对应位置相乘再求和叫**互相关 (Cross-correlation)**；数学上的**卷积 (Convolution)** 要先把滤波器翻转（二维时旋转 $180^\circ$）再做点积。PyTorch 的 `nn.Conv1d` / `nn.Conv2d` 等框架实现的都是不翻转的互相关（数值对照见 AI 拓展 §4）。

### 3. 亮度基线 vs. 明暗起伏：把点积拆成两项看

为什么正响应不一定说明图案匹配？把任意窗口 $\mathbf{x} \in \mathbb{R}^k$ 拆成两部分的和：

$$\mathbf{x} = \bar{x}\mathbf{1} + \tilde{\mathbf{x}}, \qquad \text{其中 }\bar{x} = \frac{1}{k}\sum_{i=1}^{k} x_i,\quad \mathbf{1} = [1,\dots,1]^T,\quad \tilde{\mathbf{x}} = \mathbf{x} - \bar{x}\mathbf{1}$$

* $\bar{x}\mathbf{1}$ 是窗口的**直流分量 (DC Component)**：每个像素都取平均亮度 $\bar{x}$，不含明暗变化；
* $\tilde{\mathbf{x}}$ 是去均值后的**局部对比度分量**：各像素比平均亮度亮（正值）或暗（负值）多少。

由点积对加法的分配律（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5），响应拆成两项：

$$\mathbf{x}\cdot\mathbf{w} = (\bar{x}\mathbf{1} + \tilde{\mathbf{x}})\cdot\mathbf{w} = \underbrace{\bar{x}\left(\sum_{i=1}^{k} w_i\right)}_{\text{直流亮度项}} + \underbrace{\tilde{\mathbf{x}}\cdot\mathbf{w}}_{\text{对比度对齐项}}$$

1. **零和滤波器（$\sum w_i = 0$，即 $\mathbf{w}\perp\mathbf{1}$）**：如 [Problem 21](./21-dot-product-with-negative-weights.md) AI 拓展 §4 中的 $[-1, 0, 1]$ 与 Sobel 算子。第一项恒为 $0$，画面整体变亮或变暗（所有像素同加常数 $c$）都不影响响应，只有局部明暗变化 $\tilde{\mathbf{x}}\cdot\mathbf{w}$ 起作用。
2. **非零和滤波器（$\sum w_i \ne 0$）**：当 $\sum w_i > 0$ 时，即使是完全均匀、没有任何特征的纯灰区域（$\tilde{\mathbf{x}} = \mathbf{0}$），只要 $\bar{x} > 0$ 也会得到正响应。所以**正响应甚至高响应都不能直接说明存在边缘或纹理，要核对权重和与去均值后的贡献**。

---

## 数学符号说明 (Notation)

- **像素块向量 (Pixel Patch Vector)**: $\mathbf{x} = [x_1, x_2, x_3, x_4, x_5]^T \in \mathbb{R}^5$，图像某一行的局部灰度窗口，8 位灰度值范围为 $[0, 255]$
- **滤波器 / 卷积核权重向量 (Filter / Kernel Weight Vector)**: $\mathbf{w} = [w_1, w_2, w_3, w_4, w_5]^T \in \mathbb{R}^5$，与窗口同维度的局部权重模板
- **滤波器响应 (Filter Response)**: $r = \mathbf{x}\cdot\mathbf{w} = \sum_{i=1}^{5} x_i w_i$，当前位置的原始标量响应（未加偏置与激活函数）
- **全 $1$ 向量与窗口均值 (All-Ones Vector & Patch Mean)**: $\mathbf{1} = [1, 1, 1, 1, 1]^T$，$\bar{x} = \frac{1}{5}\sum_{i=1}^{5} x_i$；中心化图像块记作 $\tilde{\mathbf{x}} = \mathbf{x} - \bar{x}\mathbf{1}$
- **余弦相似度 (Cosine Similarity)**: $\cos\theta = \dfrac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|}$（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md)），只去掉两个向量的长度（对比度缩放 $\alpha\mathbf{x}$ 与权重尺度），不去掉平均亮度

---

## 实践练习 (Problem 26)

### 对图像像素行计算点积 (Apply Dot Product to Image Pixel Row)

**难度等级**: Intermediate (中等)  
**核心概念**: 卷积滤波器如何对局部像素块计算点积 (How convolutional filters use dot products on pixel patches)

#### 问题描述 (Problem Statement)

图像中某一行连续 $5$ 个灰度像素的值为 $\mathbf{x} = [120, 200, 50, 180, 90]$。一个一维卷积滤波器（权重向量）为 $\mathbf{w} = [0.3, -0.1, 0.5, 0.2, -0.4]$。请计算 $\mathbf{x}\cdot\mathbf{w}$ 以求得该位置的滤波器响应，并分析该结果在几何与图像滤波上的含义。

#### 给定数值 (Given Values)

$$\mathbf{x} = [120,\ 200,\ 50,\ 180,\ 90], \qquad \mathbf{w} = [0.3,\ -0.1,\ 0.5,\ 0.2,\ -0.4]$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “滤波器权重 $\mathbf{w}$” | 与像素窗口同维度的局部权重模板 $\mathbf{w} \in \mathbb{R}^5$ | 区分正权重（放大亮像素）与负权重（减去亮像素） |
| “计算 $\mathbf{x}\cdot\mathbf{w}$ 得到滤波器响应” | 五个像素与权重的逐项乘积之和 | 逐项相乘（Step 1–5），求和得响应 $r$（Step 6） |
| “分析响应的含义” | 正响应是否真代表局部纹理匹配 | 验算权重和、纯灰块对照与余弦相似度（Step 7–8） |

#### 滤波器对齐示意图 (Filter Alignment Diagram)

把滤波器 $\mathbf{w}$ 覆盖在像素行 $\mathbf{x}$ 上，上下对齐相乘，再横向累加：

```text
Pixel index:     1        2        3        4        5
              +-----+  +-----+  +-----+  +-----+  +-----+
Pixel x:      | 120 |  | 200 |  |  50 |  | 180 |  |  90 |  (灰阶亮度 0..255)
              +-----+  +-----+  +-----+  +-----+  +-----+
                 |        |        |        |        |
                 x        x        x        x        x     (逐位置相乘)
                 |        |        |        |        |
              +-----+  +-----+  +-----+  +-----+  +-----+
Filter w:     | 0.3 |  |-0.1 |  | 0.5 |  | 0.2 |  |-0.4 |  (sum(w) = +0.5，权重和)
              +-----+  +-----+  +-----+  +-----+  +-----+
                 |        |        |        |        |
                 v        v        v        v        v
Products:      +36      -20      +25      +36      -36     ---> r = 41 (求和)
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算第 1 个像素的乘积**

$$x_1 w_1 = 120 \times 0.3 = 36$$

**Step 2: 计算第 2 个像素的乘积**

$$x_2 w_2 = 200 \times (-0.1) = -20$$

**Step 3: 计算第 3 个像素的乘积**

$$x_3 w_3 = 50 \times 0.5 = 25$$

**Step 4: 计算第 4 个像素的乘积**

$$x_4 w_4 = 180 \times 0.2 = 36$$

**Step 5: 计算第 5 个像素的乘积**

$$x_5 w_5 = 90 \times (-0.4) = -36$$

**Step 6: 将五项乘积求和，得到点积（滤波器响应）**

$$\mathbf{x}\cdot\mathbf{w} = 36 + (-20) + 25 + 36 + (-36) = 41$$

（第 5 项的 $-36$ 恰好抵消一个 $+36$，净剩 $36 - 20 + 25 = 41$。）

**Step 7: 对响应 $41$ 的初步解读**

原始响应 $41 > 0$，说明 $\mathbf{x}$ 与 $\mathbf{w}$ 的夹角小于 $90^\circ$：第 1、4 位置的亮度（$120, 180$）落在正权重（$0.3, 0.2$）上，贡献 $+72$，压过了第 2、5 位置落在负权重上的 $-56$。**但 $41$ 说明图案匹配得好，还是仅仅因为画面整体偏亮？**

**Step 8（补充）: 拆解平均亮度、纯灰块对照与余弦相似度验算**

用概念入门 §3 的拆分检查本题数据：

1. **检查滤波器的权重之和**：
   $$\sum_{i=1}^{5} w_i = 0.3 - 0.1 + 0.5 + 0.2 - 0.4 = +0.5 \ne 0$$
   它不是零和滤波器，均匀亮度会带来正偏置。
2. **用同等平均亮度的“纯灰无纹理”图像块作对照**：
   原像素块的平均亮度为 $\bar{x} = (120 + 200 + 50 + 180 + 90)/5 = 640/5 = 128$。把毫无边缘和纹理的均匀灰块 $\mathbf{x}_{\text{flat}} = [128, 128, 128, 128, 128]$ 送入同一个滤波器：
   $$\mathbf{x}_{\text{flat}}\cdot\mathbf{w} = 128 \times 0.5 = 64 > 41$$
   均匀灰块反而比 $\mathbf{x}$ 得分更高；纯白块 $[255, 255, 255, 255, 255]$ 更是得到 $127.5$。
3. **拆解直流亮度项与局部对比度项**：
   去均值后的局部起伏为 $\tilde{\mathbf{x}} = \mathbf{x} - 128\mathbf{1} = [-8,\ +72,\ -78,\ +52,\ -38]$，它与 $\mathbf{w}$ 的点积：
   $$\tilde{\mathbf{x}}\cdot\mathbf{w} = (-8)(0.3) + 72(-0.1) + (-78)(0.5) + 52(0.2) + (-38)(-0.4) = -2.4 - 7.2 - 39.0 + 10.4 + 15.2 = -23$$
   于是总响应恰好是：
   $$\mathbf{x}\cdot\mathbf{w} = \underbrace{64}_{\text{平均亮度贡献}} + \underbrace{(-23)}_{\text{局部起伏对齐}} = 41$$
   **拉低对比度项的主要是第 3 像素：它比均值暗 $78$，却落在最大的正权重 $0.5$ 上（贡献 $-39.0$）；其次是很亮的第 2 像素（$200$）落在负权重 $-0.1$ 上**。去掉平均亮度后，这块像素的图案与滤波器是**微弱反向对齐**的，总分为正全靠 $+64$ 的亮度项撑起。
4. **用余弦相似度检验对齐角度**（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md)）：
   $$\|\mathbf{x}\| = \sqrt{120^2 + 200^2 + 50^2 + 180^2 + 90^2} = \sqrt{97{,}400} \approx 312.090$$
   $$\|\mathbf{w}\| = \sqrt{0.3^2 + (-0.1)^2 + 0.5^2 + 0.2^2 + (-0.4)^2} = \sqrt{0.55} \approx 0.7416$$
   $$\cos\theta = \frac{41}{\sqrt{97{,}400 \times 0.55}} = \frac{41}{\sqrt{53{,}570}} \approx 0.1771 \implies \theta \approx 79.80^\circ$$
   夹角接近 $80^\circ$，方向对齐很弱。余弦只去掉了长度、没去掉平均亮度，所以仍为正。把窗口和滤波器都先减去各自的均值（$\tilde{\mathbf{w}} = \mathbf{w} - 0.1\cdot\mathbf{1} = [0.2, -0.2, 0.4, 0.1, -0.5]$）再算余弦，得到零均值归一化互相关（ZNCC，见 AI 拓展 §3）：
   $$\frac{\tilde{\mathbf{x}}\cdot\tilde{\mathbf{w}}}{\|\tilde{\mathbf{x}}\|\,\|\tilde{\mathbf{w}}\|} = \frac{-23}{\sqrt{15{,}480} \times \sqrt{0.5}} \approx \frac{-23}{87.98} \approx -0.2614$$
   （分子仍是 $-23$，因为 $\tilde{\mathbf{x}}$ 的各分量之和为 $0$。）去掉亮度后，窗口与滤波器的图案是反向的，与第 3 点的对比度项 $-23$ 同号。
5. **把窗口滑起来看一段特征图**：
   假设这一行完整像素有 $7$ 格：$\mathbf{s} = [100, 120, 200, 50, 180, 90, 40]$（中间 5 格正是本题 $\mathbf{x}$）。以步幅 $1$、无填充滑过这 $7$ 个像素，共得到 $7 - 5 + 1 = 3$ 个窗口：
   * 窗口 1（$[100, 120, 200, 50, 180]$）：$30 - 12 + 100 + 10 - 72 = 56$
   * 窗口 2（$[120, 200, 50, 180, 90]$）：$36 - 20 + 25 + 36 - 36 = 41$（本题位置）
   * 窗口 3（$[200, 50, 180, 90, 40]$）：$60 - 5 + 90 + 18 - 16 = 147$
   得到的 1D 特征图是 $[56,\ 41,\ 147]$。窗口 3 的响应最高：最亮的 $200$ 落在正权重 $0.3$ 上，次亮的 $180$ 落在最大的正权重 $0.5$ 上，最暗的 $40$ 落在最负的权重 $-0.4$ 上。按第 3 点拆开，窗口 3 的均值为 $560/5 = 112$，直流亮度项是 $112 \times 0.5 = 56$，对比度项是 $147 - 56 = 91$：这次的高响应主要来自图案对齐，而不是亮度。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 从一次 1D 点积到完整的 CNN 卷积层：偏置、激活与多通道

本题的 $r = 41$ 只是单通道一维窗口在一个位置上的预激活点积。真实的卷积层（如 `nn.Conv2d`）在此之上还有三件事（通道、卷积核个数与输出形状见 [CNN 入门](../ai-primers/convolutional-neural-networks.md) §3.1、§5.1 与 §5.3）：

* **加偏置、接激活**：$y = \operatorname{ReLU}(\mathbf{x}\cdot\mathbf{w} + b)$，与 [Problem 18](./18-dot-product-in-a-single-neuron.md) 的单个神经元相同。ReLU 把负响应截成 $0$，所以检测两个方向的边缘需要两个方向相反的卷积核（[CNN 入门](../ai-primers/convolutional-neural-networks.md) §3.2）。
* **窗口贯穿所有输入通道**：$k_h \times k_w$ 窗口覆盖全部 $C_{\text{in}}$ 个输入通道，拉平后是 $k_h k_w C_{\text{in}}$ 维点积；在 $256$ 通道的特征图上，$3 \times 3$ 卷积核做的是 $3 \times 3 \times 256 = 2{,}304$ 维点积。
* **多个卷积核并行**：$C_{\text{out}}$ 个卷积核各自滑动，输出 $C_{\text{out}}$ 张特征图，相当于 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 中多个神经元同时匹配同一个输入。

### 2. 滑动窗口在 GPU 上是怎么算的：`im2col` 与矩阵乘法

按定义用多重 `for` 循环滑动窗口，GPU 跑不满。最直观的改写是 **`im2col` (Image to Column)**：

1. **展开局部窗口**：把所有要滑到的局部窗口拉成行向量，堆成矩阵 $\mathbf{X}_{\text{col}} \in \mathbb{R}^{M \times D}$（$M$ 是特征图上的位置总数，$D = k_h k_w C_{\text{in}}$ 是单个窗口的展开维度）；
2. **展开全部滤波器**：把 $C_{\text{out}}$ 个卷积核拉成列，拼成权重矩阵 $\mathbf{W} \in \mathbb{R}^{D \times C_{\text{out}}}$；
3. **一次矩阵乘法算完整层卷积**：
   $$\mathbf{Z} = \mathbf{X}_{\text{col}}\mathbf{W} + \mathbf{b}$$

卷积于是变回 [Problem 22](./22-batch-dot-product-across-four-inputs.md) 里的矩阵乘法（GEMM）：每个输出位置是一次行点积，同一张图上成千上万个空间位置构成一个大“批次”，共用同一份 $\mathbf{W}$，算术强度因此提高（[Problem 38](../chapter-03-matrix-multiplication/38-multiply-batch-of-4-inputs-by-weight-matrix.md) AI 拓展 §1）。

显式存下 $\mathbf{X}_{\text{col}}$ 会把相邻窗口重叠的像素复制约 $k_h k_w$ 份，很占显存。cuDNN 等现代库主要用**隐式 GEMM (Implicit GEMM)**：不真正存下 $\mathbf{X}_{\text{col}}$，在矩阵乘法内部按需读取窗口。无论用哪种算法，数学上算的都是上面这个矩阵乘法。

### 3. 亮度和对比度为何会欺骗卷积核：三类工程对策

Step 8 显示，当 $\sum w_i \ne 0$ 时，整体变亮就能抬高响应；而对比度放大 $\alpha$ 倍（$\mathbf{x} \to \alpha\mathbf{x}$）会让所有点积同样放大 $\alpha$ 倍。应对这两种干扰有三类手段：

1. **零和滤波核（消除亮度偏移 $\mathbf{x} + c\mathbf{1}$）**：Sobel、Prewitt、Laplacian 等手工边缘/角点算子都满足 $\sum w_i = 0$，对均匀纯色区域输出恰为 $0$（概念入门 §3）。
2. **输入像素缩放与标准化（避免预激活过大）**：本题权重只有 $0.1\text{–}0.5$，$[0, 255]$ 的像素仍让点积达到 $41$ 乃至 $147$，送入 Sigmoid 会落在梯度几乎为 $0$ 的饱和区（[Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §2）。所以工程上先把 `uint8` 像素除以 $255$ 缩放到 $[0, 1]$，再按数据集各通道的均值和标准差做 Z-score 标准化（如 ImageNet 标准化）；网络内部再用 BatchNorm / LayerNorm 稳住各层特征图的均值和方差。
3. **归一化互相关：消除对比度缩放，或同时消除亮度偏移**：
   **归一化互相关 (Normalized Cross-Correlation, NCC)**（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §1）把窗口和模板都除以各自的长度，即余弦相似度 $\frac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|}$。它只对对比度缩放 $\alpha\mathbf{x}$（$\alpha > 0$）不变，对亮度偏移 $\mathbf{x} + c\mathbf{1}$ 并不免疫。先把两者各自减去均值、再算余弦，$\frac{\tilde{\mathbf{x}}\cdot\tilde{\mathbf{w}}}{\|\tilde{\mathbf{x}}\|\,\|\tilde{\mathbf{w}}\|}$，才是**零均值归一化互相关 (Zero-mean Normalized Cross-Correlation, ZNCC)**：它等于两者的皮尔逊相关系数，对亮度偏移和对比度缩放都不变。以本题为例，把窗口整体加亮 $50$，余弦从 $0.1771$ 变成 $0.2134$，而 ZNCC 始终是 $-0.2614$（Step 8 第 4 点）。OpenCV 模板匹配的 `TM_CCORR_NORMED` 是前者，`TM_CCOEFF_NORMED` 是后者。

### 4. 卷积层算的是“互相关”，不是数学上的翻转卷积

框架的卷积层不翻转卷积核，算的是互相关（原因见 [CNN 入门](../ai-primers/convolutional-neural-networks.md) §3.3）。用 Step 8 的 7 像素行 $\mathbf{s}$ 看差别：与 $\mathbf{w}$ 做互相关（PyTorch `F.conv1d` 的行为）得到 $[56,\ 41,\ 147]$；先把滤波器翻转为 $\mathbf{w}_{\text{flip}} = [-0.4, 0.2, 0.5, -0.1, 0.3]$ 再做的数学卷积（`np.convolve(..., mode='valid')`）得到 $[133,\ 26,\ 23]$，完全不同。

训练时这个差别无关紧要，网络会直接学出需要的方向。只有把手工设计的非对称滤波器（如 $[-1, 0, 2]$ 或一阶导数核）放进框架验证时，才要记得框架不会翻转卷积核；对称核（均值核、高斯核、$[1, 2, 1]$）翻不翻转结果相同。

### 5. 代码实现与数值细节

下面的脚本用 `sliding_window_view` 演示 `im2col`，对照 `np.correlate` 与 `np.convolve` 的翻转差别，并验证 ZNCC 不受亮度偏移影响：

```python
import numpy as np

x = np.array([120.0, 200.0, 50.0, 180.0, 90.0])
w = np.array([0.3, -0.1, 0.5, 0.2, -0.4])
row = np.array([100.0, 120.0, 200.0, 50.0, 180.0, 90.0, 40.0])

# im2col：每个滑动窗口是一行，整条特征图就是一次矩阵-向量乘法
X_col = np.lib.stride_tricks.sliding_window_view(row, window_shape=5)
print("im2col 矩阵形状:", X_col.shape)
print("X_col @ w:", X_col @ w)
print("np.correlate（不翻转）:", np.correlate(row, w, mode="valid"))
print("np.convolve（先翻转 w）:", np.convolve(row, w, mode="valid"))

# 余弦随整体亮度变化，ZNCC 不变
cos = lambda a, b: a @ b / (np.linalg.norm(a) * np.linalg.norm(b))
zncc = lambda a, b: cos(a - a.mean(), b - b.mean())
for shift in (0, 50):
    print(f"加亮 {shift}: 余弦 = {cos(x + shift, w):.4f}, ZNCC = {zncc(x + shift, w):.4f}")
```

运行输出：

```text
im2col 矩阵形状: (3, 5)
X_col @ w: [ 56.  41. 147.]
np.correlate（不翻转）: [ 56.  41. 147.]
np.convolve（先翻转 w）: [133.  26.  23.]
加亮 0: 余弦 = 0.1771, ZNCC = -0.2614
加亮 50: 余弦 = 0.2134, ZNCC = -0.2614
```

> **实战提示**：PyTorch 的 `F.conv1d(row.view(1, 1, -1), w.view(1, 1, -1))` 计算的也是**不翻转**的互相关，返回 `tensor([[[ 56.,  41., 147.]]])`。

### 6. 常见误区 (Common Pitfalls)

* **把一个窗口的点积当成整层卷积的结果**：它只是特征图上一个位置的值（概念入门 §2）。
* **直接用原始 `[0, 255]` 像素做点积**：预激活过大，Sigmoid/tanh 容易饱和（AI 拓展 §3）。
* **用框架验证手工非对称核时忘了翻转**：框架的互相关与 `np.convolve` 结果不同（AI 拓展 §4）。

---

> **核心要点 (Key Takeaway)**:  
> **像素行 $\mathbf{x} = [120, 200, 50, 180, 90]$ 与滤波器 $\mathbf{w} = [0.3, -0.1, 0.5, 0.2, -0.4]$ 的点积是 $41$，即特征图上一个位置的响应；同一个滤波器滑过整行 $[100, 120, 200, 50, 180, 90, 40]$，得到特征图 $[56, 41, 147]$。**
>
> 响应高不等于检测到了图案：任何局部点积都等于平均亮度项 $\bar{x}\sum w_i$ 加上对比度项 $\tilde{\mathbf{x}}\cdot\mathbf{w}$。本题滤波器的权重和为 $+0.5$，没有纹理的纯灰块 $[128, 128, 128, 128, 128]$ 得到 $64$，比原窗口的 $41$ 还高；原窗口的对比度项是 $-23$，ZNCC 约为 $-0.26$。所以实际网络要先缩放、标准化输入像素，并在层间做归一化；手工设计的边缘检测核则取零和权重。
