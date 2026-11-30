# 对图像像素行计算点积：卷积滤波器与局部特征响应 (Apply Dot Product to Image Pixel Row: Convolutional Filters and Local Feature Responses)

在全连接神经元里（[Problem 18](./18-dot-product-in-a-single-neuron.md)），权重向量会一口气连接**所有**输入特征；而在处理图像时（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)），一张 $224 \times 224$ 的图片有数万甚至十几万个像素，让每个神经元连接整张图既浪费参数，又会破坏“相邻像素才有局部图案”的空间结构。卷积神经网络 (CNN) 的解法非常简洁：只用一小块共享的权重模板（称为**卷积核**或**滤波器**），每次只盖住图像的一小块局部区域计算一次点积，然后沿着图像一格一格滑动（完整架构见 [CNN 入门](../ai-primers/convolutional-neural-networks.md)）。

本篇把镜头拉近到卷积操作最微观的一步：**只看一行里的 $5$ 个灰度像素，与一个 $5$ 维滤波器做一次点积**。表面上看，这只是把对应分量相乘再求和（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md)）；但因为灰度像素**全是非负数**（$0$ 到 $255$），而滤波器里**既有正权重也有负权重**（[Problem 21](./21-dot-product-with-negative-weights.md)），这一步计算里藏着图像滤波中最关键、也最容易被忽视的陷阱：**当滤波器权重之和不为 $0$ 时，正的点积响应不一定代表“图案很匹配”，它很大一部分可能来自整块区域的平均亮度**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 图像局部块就是高维空间里的一个向量

对于 8 位灰度图像，每个像素是一个落在 $[0, 255]$ 的整数：$0$ 表示纯黑，$255$ 表示纯白，中间值表示不同深浅的灰。

当我们截取图像中某一行连续的 $5$ 个像素时，把这 $5$ 个亮度值按从左到右的顺序排成一列，它就是一个 $5$ 维空间中的非负向量 $\mathbf{x} \in \mathbb{R}^5$。同样地，二维 CNN 中常见的 $3 \times 3$ 像素窗口只要逐行拉平，就是一个 $9$ 维向量；如果是 RGB 三通道（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)），一个 $3 \times 3 \times 3$ 图像块就是 $27$ 维向量。

因此，“对图像局部窗口做滤波”和前面几篇处理特征向量没有任何数学本质区别：**窗口里的像素值就是输入向量 $\mathbf{x}$，滤波器的参数就是权重向量 $\mathbf{w}$**。

### 2. 滤波器响应 = 局部点积（严格说是互相关）

把长度同为 $5$ 的滤波器 $\mathbf{w}$ 盖在当前像素窗口 $\mathbf{x}$ 上，不加偏置、不经过激活函数时的原始**滤波器响应 (Filter Response)** 就是两者的点积：

$$r = \mathbf{x}\cdot\mathbf{w} = \sum_{i=1}^{5} x_i w_i = x_1 w_1 + x_2 w_2 + x_3 w_3 + x_4 w_4 + x_5 w_5$$

这里有两点需要分清：

* **一次点积只算出特征图上的一个像素**：本篇只算了一个固定窗口的响应 $r$；把同一组权重 $\mathbf{w}$ 沿图像行（或二维网格）逐格滑动，在每个窗口位置都算一次点积，把所有结果按空间位置排起来，才得到完整的**特征图 (Feature Map)**。这种“同一套滤波器扫遍所有位置”的机制，对应 [Problem 22](./22-batch-dot-product-across-four-inputs.md) 中的权重复用——区别只在于批处理是对不同样本复用权重，而卷积是对同一张图的不同空间位置复用权重。
* **框架里的“卷积”实际上是互相关**：直接把窗口像素与滤波器对应位置相乘再求和，在信号处理中叫**互相关 (Cross-correlation)**；数学定义上的**卷积 (Convolution)** 要先把滤波器左右（二维时旋转 $180^\circ$）翻转再做点积。PyTorch 的 `nn.Conv1d` / `nn.Conv2d` 和 TensorFlow 等框架实现的都是不翻转核的互相关（详见 AI 拓展 §4）。

### 3. 亮度基线 vs. 明暗起伏：把点积拆成两项看

为什么一个正的点积响应不一定说明“图像纹理匹配上了滤波器”？把任何像素窗口 $\mathbf{x} \in \mathbb{R}^k$ 拆成两部分的和，就能一眼看穿：

$$\mathbf{x} = \bar{x}\mathbf{1} + \tilde{\mathbf{x}}, \qquad \text{其中 }\bar{x} = \frac{1}{k}\sum_{i=1}^{k} x_i,\quad \mathbf{1} = [1,\dots,1]^T,\quad \tilde{\mathbf{x}} = \mathbf{x} - \bar{x}\mathbf{1}$$

* $\bar{x}\mathbf{1}$ 是这个窗口的**直流分量 (DC Component)**（平均亮度）：每个像素都取相同的平均值 $\bar{x}$，不含任何明暗变化；
* $\tilde{\mathbf{x}}$ 是去均值后的**局部对比度分量**：反映各个像素比窗口平均亮度亮多少（正值）或暗多少（负值）。

利用点积对加法的分配律（[Problem 16](./16-compute-dot-product-of-two-2d-vectors.md) AI 拓展 §5），滤波响应自然拆成两项：

$$\mathbf{x}\cdot\mathbf{w} = (\bar{x}\mathbf{1} + \tilde{\mathbf{x}})\cdot\mathbf{w} = \underbrace{\bar{x}\left(\sum_{i=1}^{k} w_i\right)}_{\text{直流亮度项}} + \underbrace{\tilde{\mathbf{x}}\cdot\mathbf{w}}_{\text{对比度对齐项}}$$

这条恒等式直接揭示了滤波器的两类行为：

1. **零和滤波器（$\sum w_i = 0$，即 $\mathbf{w}\perp\mathbf{1}$）**：如 [Problem 21](./21-dot-product-with-negative-weights.md) AI 拓展 §4 中的 $[-1, 0, 1]$ 与 Sobel 算子。此时第一项恒为 $0$，无论画面整体变亮还是变暗（所有像素同加常数 $c$），响应只取决于局部明暗变化 $\tilde{\mathbf{x}}\cdot\mathbf{w}$。
2. **非零和滤波器（$\sum w_i \ne 0$）**：当 $\sum w_i > 0$ 时，哪怕输入是一块完全均匀、没有任何特征的纯灰区域（$\tilde{\mathbf{x}} = \mathbf{0}$），只要整体足够亮（$\bar{x} > 0$），点积就会得到正响应！换句话说，**单纯看到正响应甚至高响应，并不能直接断定存在边缘或特定纹理，必须核对权重和与去均值后的贡献**。

---

## 数学符号说明 (Notation)

- **像素块向量 (Pixel Patch Vector)**: $\mathbf{x} = [x_1, x_2, x_3, x_4, x_5]^T \in \mathbb{R}^5$，代表图像某一行的局部灰度窗口，8 位灰度值范围为 $[0, 255]$
- **滤波器 / 卷积核权重向量 (Filter / Kernel Weight Vector)**: $\mathbf{w} = [w_1, w_2, w_3, w_4, w_5]^T \in \mathbb{R}^5$，与窗口同维度的局部权重模板
- **滤波器响应 (Filter Response)**: $r = \mathbf{x}\cdot\mathbf{w} = \sum_{i=1}^{5} x_i w_i$，当前位置点积得到的原始标量响应（未加偏置与激活函数）
- **全 $1$ 向量与窗口均值 (All-Ones Vector & Patch Mean)**: $\mathbf{1} = [1, 1, 1, 1, 1]^T$，$\bar{x} = \frac{1}{5}\sum_{i=1}^{5} x_i$；中心化图像块记作 $\tilde{\mathbf{x}} = \mathbf{x} - \bar{x}\mathbf{1}$
- **余弦相似度 (Cosine Similarity)**: $\cos\theta = \dfrac{\mathbf{x}\cdot\mathbf{w}}{\|\mathbf{x}\|\,\|\mathbf{w}\|}$（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md)），剥离亮度与权重尺度的纯粹方向对齐度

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
| “一行 $5$ 个灰度像素值 $\mathbf{x}$” | 非负输入向量 $\mathbf{x} \in \mathbb{R}^5$ | 按位置 $i = 1, \dots, 5$ 一一对齐各分量 |
| “滤波器权重 $\mathbf{w}$” | 同维度的局部权重模板 $\mathbf{w} \in \mathbb{R}^5$ | 区分正权重（放大亮像素）与负权重（减去亮像素） |
| “计算 $\mathbf{x}\cdot\mathbf{w}$ 得到滤波器响应” | 求五个局部像素与权重的逐项乘积之和 | 逐项相乘（Step 1–5），求和得响应 $r$（Step 6） |
| “分析响应的含义” | 正响应是否真代表局部纹理强匹配 | 验算权重和、纯灰块对照与余弦相似度（Step 7–8） |

#### 滤波器对齐示意图 (Filter Alignment Diagram)

把滤波器 $\mathbf{w}$ 直接覆盖在像素行 $\mathbf{x}$ 上，对应位置上下对齐相乘，再横向累加：

```text
Pixel index:     1        2        3        4        5
              +-----+  +-----+  +-----+  +-----+  +-----+
Pixel x:      | 120 |  | 200 |  |  50 |  | 180 |  |  90 |  (灰阶亮度 0..255)
              +-----+  +-----+  +-----+  +-----+  +-----+
                 |        |        |        |        |
                 x        x        x        x        x     (逐位置相乘)
                 |        |        |        |        |
              +-----+  +-----+  +-----+  +-----+  +-----+
Filter w:     | 0.3 |  |-0.1 |  | 0.5 |  | 0.2 |  |-0.4 |  (总和 sum(w) = +0.5)
              +-----+  +-----+  +-----+  +-----+  +-----+
                 |        |        |        |        |
                 v        v        v        v        v
Products:      +36      -20      +25      +36      -36     ---> 求和得 r = 41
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

（注意第 1 项与第 4 项均贡献 $+36$，第 5 项的 $-36$ 恰好抵消其中一个 $+36$，最终净剩余 $36 - 20 + 25 = 41$。）

**Step 7: 对响应 $41$ 的初步解读**

滤波器在当前窗口得到的原始响应为 $41 > 0$。从几何上看，正的点积意味着 $\mathbf{x}$ 与 $\mathbf{w}$ 处于同一半空间（夹角小于 $90^\circ$）：第 1、4 位置的高亮度（$120, 180$）落在正权重（$0.3, 0.2$）上，贡献了 $+72$，压过了落在负权重上的第 2、5 位置（合计 $-56$）。**但必须追问一步：$41$ 在这个滤波器下算“匹配得很好”，还是仅仅因为画面整体偏亮？**

**Step 8（补充）: 拆解平均亮度、纯灰块对照与余弦相似度验算**

我们用概念入门 §3 的工具对本题数据做一次“体检”：

1. **检查滤波器的权重之和**：
   $$\sum_{i=1}^{5} w_i = 0.3 - 0.1 + 0.5 + 0.2 - 0.4 = +0.5 \ne 0$$
   由于 $\sum w_i = 0.5 > 0$，它不是零和滤波器，会对均匀亮度产生正偏置。
2. **用同等平均亮度的“纯灰无纹理”图像块作对照**：
   原像素块的平均亮度为 $\bar{x} = (120 + 200 + 50 + 180 + 90)/5 = 640/5 = 128$。如果把一个**毫无边缘和纹理的均匀灰块** $\mathbf{x}_{\text{flat}} = [128, 128, 128, 128, 128]$ 送入同一个滤波器：
   $$\mathbf{x}_{\text{flat}}\cdot\mathbf{w} = 128 \times 0.5 = 64 > 41$$
   纯平淡的均匀灰块竟然比 $\mathbf{x}$ 得分更高！一块纯白块 $[255, 255, 255, 255, 255]$ 甚至会拿到 $127.5$。
3. **拆解直流亮度项与局部对比度项**：
   去均值后的局部起伏为 $\tilde{\mathbf{x}} = \mathbf{x} - 128\mathbf{1} = [-8,\ +72,\ -78,\ +52,\ -38]$。算一下它与 $\mathbf{w}$ 的点积：
   $$\tilde{\mathbf{x}}\cdot\mathbf{w} = (-8)(0.3) + 72(-0.1) + (-78)(0.5) + 52(0.2) + (-38)(-0.4) = -2.4 - 7.2 - 39.0 + 10.4 + 15.2 = -23$$
   于是总响应恰好是：
   $$\mathbf{x}\cdot\mathbf{w} = \underbrace{64}_{\text{平均亮度贡献}} + \underbrace{(-23)}_{\text{局部起伏对齐}} = 41$$
   **真正让 $\mathbf{w}$ 厌恶的是第 3 像素特别暗（$50$，比均值低 $78$）却偏偏撞上了最大的正权重 $0.5$（拉低 $39.0$），以及第 2 像素很亮（$200$）撞上了负权重 $-0.1$**。所以去掉平均亮度后，这块像素的纹理其实与滤波器是**微弱反向对齐**的；整体得分为正，完全是被 $+64$ 的平均亮度撑起来的！
4. **用余弦相似度检验绝对对齐角度**（[Problem 25](./25-dot-product-in-cosine-similarity-formula.md)）：
   $$\|\mathbf{x}\| = \sqrt{120^2 + 200^2 + 50^2 + 180^2 + 90^2} = \sqrt{97{,}400} \approx 312.090$$
   $$\|\mathbf{w}\| = \sqrt{0.3^2 + (-0.1)^2 + 0.5^2 + 0.2^2 + (-0.4)^2} = \sqrt{0.55} \approx 0.7416$$
   $$\cos\theta = \frac{41}{\sqrt{97{,}400 \times 0.55}} = \frac{41}{\sqrt{53{,}570}} \approx 0.1771 \implies \theta \approx 79.80^\circ$$
   两者夹角接近 $80^\circ$（只差 $10^\circ$ 就正交了），方向对齐其实很弱。
5. **把窗口滑起来看一段特征图**：
   假设这一行完整像素有 $7$ 格：$\mathbf{s} = [100, 120, 200, 50, 180, 90, 40]$（中间 5 格正是本题 $\mathbf{x}$）。以步幅 $1$、无填充滑过这 $7$ 个像素，一共得到 $7 - 5 + 1 = 3$ 个窗口：
   * 窗口 1（$[100, 120, 200, 50, 180]$）：$30 - 12 + 100 + 10 - 72 = 56$
   * 窗口 2（$[120, 200, 50, 180, 90]$）：$36 - 20 + 25 + 36 - 36 = 41$（本题位置）
   * 窗口 3（$[200, 50, 180, 90, 40]$）：$60 - 5 + 90 + 18 - 16 = 147$
   得到的 1D 特征图是 $[56,\ 41,\ 147]$。注意在窗口 3 中，最高亮像素 $180$ 恰好落在了最大正权重 $0.5$ 上、最暗像素 $40$ 落在了最负权重 $-0.4$ 上，才触发了真正的高响应 $147$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 从一次 1D 点积到完整的 CNN 卷积层：偏置、激活与多通道

实际深度学习框架里的卷积层（如 `nn.Conv2d`），是在本题这个核心点积的基础上叠加了四个维度：

| 层次 | 数学操作 | 本题对应的简化 |
| --- | --- | --- |
| **1. 加偏置与非线性激活** | $y = \operatorname{ReLU}(\mathbf{x}\cdot\mathbf{w} + b)$ | 本题只算了预激活点积 $r = \mathbf{x}\cdot\mathbf{w}$，尚未加偏置 $b$ 与激活函数（[Problem 18](./18-dot-product-in-a-single-neuron.md)）。若接 $\operatorname{ReLU}$，负响应全被截断为 $0$，因此 CNN 第一层往往会学出互为相反数的成对滤波器（正边缘与负边缘） |
| **2. 二维空间展平** | $3 \times 3$ 窗口拉平为 $9$ 维向量 | 本题是一维 $1 \times 5$ 窗口；二维图片只是把 $k_h \times k_w$ 个权重拉平做一次更长的点积 |
| **3. 跨输入通道求和** | 一次点积覆盖全部 $C_{\text{in}}$ 个通道，总维度 $k_h k_w C_{\text{in}}$ | 本题为单通道灰度（$C_{\text{in}} = 1$）；对 RGB 彩色图，$3 \times 3$ 卷积核实际上是一个 $27$ 维点积，对 ResNet 中间某层的 $256$ 通道特征图则是 $3 \times 3 \times 256 = 2{,}304$ 维点积 |
| **4. 多个滤波器并行输出** | $C_{\text{out}}$ 个卷积核各自滑动，堆出 $C_{\text{out}}$ 张特征图 | 本题只有 $1$ 个滤波器 $\mathbf{w}$；一个完整卷积层同时用 $64$ 或 $512$ 个不同的 $\mathbf{w}_m$ 去扫描同一个窗口，类似 [Problem 24](./24-compare-two-dot-products-choose-larger.md) 里多个神经元并行匹配同一个输入 |

### 2. 滑动窗口在 GPU 上是怎么算的：`im2col` 与矩阵乘法

如果按定义写四重 `for` 循环去滑动窗口，GPU 根本跑不满。在工业级推理和训练库（如 cuDNN、OneDNN）中，最经典的实现路线叫 **`im2col` (Image to Column)**：

1. **展开局部窗口**：把输入图像（或特征图）上所有要滑到的局部窗口全部提取出来，拉成行向量，上下堆成一个大矩阵 $\mathbf{X}_{\text{col}} \in \mathbb{R}^{M \times D}$（其中 $M$ 是特征图上的位置总数，$D = k_h k_w C_{\text{in}}$ 是单个窗口的展开维度）；
2. **展开全部滤波器**：把 $C_{\text{out}}$ 个卷积核拉成列，拼成权重矩阵 $\mathbf{W} \in \mathbb{R}^{D \times C_{\text{out}}}$；
3. **一次矩阵乘法搞定整层卷积**：
   $$\mathbf{Z} = \mathbf{X}_{\text{col}}\mathbf{W} + \mathbf{b}$$

这瞬间就把卷积变回了我们在 [Problem 22](./22-batch-dot-product-across-four-inputs.md) 里见过的标准矩阵乘法（GEMM）！每一个输出位置就是一个行点积，同一张图上成千上万个空间位置共同构成一个超大“批次”，复用同一份卷积核权重 $\mathbf{W}$，极大提高了 GPU 上的算术强度与 Tensor Core 利用率。

### 3. 亮度和对比度为何会欺骗卷积核：三类工程对策

在 Step 8 中我们看到，当 $\sum w_i \ne 0$ 时，单纯增加整体亮度 $\bar{x}$ 就能抬高响应；同时如果整张图片对比度放大 $\alpha$ 倍（$\mathbf{x} \to \alpha\mathbf{x}$），所有点积也都会等比例放大 $\alpha$ 倍。视觉系统和 CNN 通常用三类手段应对这两种干扰：

1. **零和滤波核（消除加法亮度偏移 $\mathbf{x} + c\mathbf{1}$）**：
   手工设计的边缘/角点算子（如 Sobel、Prewitt、Laplacian）刻意约束 $\sum w_i = 0$（即 $\mathbf{w}\perp\mathbf{1}$），确保对任何均匀纯色区域输出严格为 $0$（[Problem 21](./21-dot-product-with-negative-weights.md) AI 拓展 §4）。
2. **输入像素缩放与标准化（避免大像素值撑爆预激活）**：
   本题中未归一化的 8 位像素在 $[0, 255]$ 之间，即使权重只有 $0.1\text{–}0.5$，点积轻松突破 $40$ 甚至 $147$（若送入 Sigmoid，会直接锁死在梯度几乎为 $0$ 的饱和区，见 [Problem 18](./18-dot-product-in-a-single-neuron.md) AI 拓展 §2）。工程上从不直接把原始 `uint8` 整数喂进卷积层，而是先缩放到 $[0, 1]$（除以 $255$），再按数据集通道均值和标准差做 Z-score 标准化（如 ImageNet 标准化）；网络内部则通过 **BatchNorm / LayerNorm** 把每一层特征图的均值和方差稳住。
3. **余弦 / 归一化互相关（同时消除乘法对比度缩放 $\alpha\mathbf{x}$）**：
   如果要求对局部对比度变化也保持不变，传统视觉采用**归一化互相关 (NCC)**（[Problem 20](./20-maximum-dot-product-parallel-inputs.md) AI 拓展 §1），本质上就是先中心化再做余弦相似度 $\frac{\tilde{\mathbf{x}}\cdot\tilde{\mathbf{w}}}{\|\tilde{\mathbf{x}}\|\|\tilde{\mathbf{w}}\|}$；现代一些模型中的局部特征匹配与 **Cosine Conv** 也采用类似思想。

### 4. 卷积层算的是“互相关”，不是数学上的翻转卷积

把 Step 8 中的 7 像素行 $\mathbf{s} = [100, 120, 200, 50, 180, 90, 40]$ 分别送入**互相关**（直接使用 $\mathbf{w} = [0.3, -0.1, 0.5, 0.2, -0.4]$）和**数学卷积**（先将滤波器翻转为 $\mathbf{w}_{\text{flip}} = [-0.4, 0.2, 0.5, -0.1, 0.3]$）：

* **互相关特征图**（PyTorch `F.conv1d` 默认行为）：$[56,\ 41,\ 147]$；
* **数学翻转卷积输出**（`np.convolve(..., mode='valid')`）：$[133,\ 26,\ 23]$。

两组数字大相径庭！在深度学习训练中，因为 $\mathbf{w}$ 是反向传播学出来的，网络要哪个方向，梯度就会把 $\mathbf{w}$ 直接学成对应方向（学成 $\mathbf{w}$ 还是 $\mathbf{w}_{\text{flip}}$ 毫无区别），所以工程框架普遍省略了翻转步骤，把互相关直接叫作“卷积”。**只有在把手工设计的非对称滤波器（例如 $[ -1, 0, 2 ]$ 或非对称一阶导数核）直接放进框架验证时，才必须记得框架没有帮你翻转卷积核**。

### 5. 代码实现与数值细节

下面的 Python 脚本复现了单个局部点积、亮度/对比度拆分，以及用 `sliding_window_view` 手动演示 `im2col` 矩阵乘法（注意 `np.correlate` 与 `np.convolve` 在模式上的差别）：

```python
import numpy as np

# 1. 单个 5 像素局部块与滤波器的点积（互相关响应）
x = np.array([120.0, 200.0, 50.0, 180.0, 90.0])
w = np.array([0.3, -0.1, 0.5, 0.2, -0.4])

response = np.dot(x, w)
cos_sim = response / (np.linalg.norm(x) * np.linalg.norm(w))
angle_deg = np.degrees(np.arccos(np.clip(cos_sim, -1.0, 1.0)))
print(f"响应 = {response:.1f}, 余弦 = {cos_sim:.4f}, 夹角 = {angle_deg:.2f}°")

# 2. 拆解为“直流平均亮度项”与“局部对比度项”
x_mean = np.mean(x)
dc_term = x_mean * np.sum(w)
contrast_term = np.dot(x - x_mean, w)
print(f"直流亮度项 = {dc_term:.1f}, 对比度项 = {contrast_term:.1f}, 合计 = {dc_term + contrast_term:.1f}")

# 3. 滑动窗口（1D 互相关 vs 数学卷积）与 im2col 等价矩阵乘法
row = np.array([100.0, 120.0, 200.0, 50.0, 180.0, 90.0, 40.0])
# 手动构建 im2col 滑窗矩阵（3 个窗口，每个长 5）
X_col = np.lib.stride_tricks.sliding_window_view(row, window_shape=5)
feat_map = X_col @ w
math_conv = np.convolve(row, w, mode="valid")
print("im2col 矩阵形状:", X_col.shape)
print("滑动互相关特征图:", feat_map)
print("数学卷积（核翻转）:", math_conv)
```

运行输出：

```text
响应 = 41.0, 余弦 = 0.1771, 夹角 = 79.80°
直流亮度项 = 64.0, 对比度项 = -23.0, 合计 = 41.0
im2col 矩阵形状: (3, 5)
滑动互相关特征图: [ 56.  41. 147.]
数学卷积（核翻转）: [133.  26.  23.]
```

> **实战提示**：`np.correlate(row, w, mode="valid")` 同样会给出 `[56., 41., 147.]`；而 `np.convolve(row, w, mode="valid")` 会把第二个参数 `w` 翻转，给出 `[133., 26., 23.]`。在 PyTorch 中，`F.conv1d(row.view(1, 1, -1), w.view(1, 1, -1))` 计算的是**不翻转**的互相关，因此会返回 `tensor([[[ 56.,  41., 147.]]])`。

### 6. 常见误区 (Common Pitfalls)

* **误区 1：把“单个窗口算出的一个数”当成“整层卷积的结果”**。一次点积只算出特征图上某一个坐标的响应；必须用同一组权重沿空间位置滑动并收集所有结果（并经偏置与激活），才构成卷积层的输出特征图。
* **误区 2：以为点积响应为正就说明“图像块与滤波器模式一致”**。当滤波器权重和 $\sum w_i \ne 0$ 时，响应混入了整体平均亮度 $\bar{x}\sum w_i$。本题中一个纯均匀的灰块 $[128, 128, 128, 128, 128]$ 得分 $64$，比原块 $41$ 还要高；去掉均值后原块与滤波器的对齐度其实是负的（$-23$）。
* **误区 3：用原始 `[0, 255]` 整数像素直接和一般权重算点积，忽略量级与饱和**。未缩放到 $[0, 1]$ 或标准化的像素会让预激活动辄达到几十上百，极易导致 Sigmoid/tanh 梯度消失或训练不稳定。
* **误区 4：忽略数学卷积与框架互相关的翻转差异**。对于对称核（如均值核、高斯核、$[1, 2, 1]$）两者结果一致；对于非对称核（如边缘差分核 $[-1, 0, 1]$ 或本题的 $\mathbf{w}$），不翻转与翻转会得到完全不同的输出。

### 7. 术语加油站 (Terminology Glossary)

* **卷积核 / 滤波器 (Convolution Kernel / Filter)**：在输入空间窗口上滑动、与局部像素做点积的小型权重模板（[第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md#深度学习架构中的向量-vectors-in-deep-learning-architectures)）。
* **互相关 (Cross-correlation)**：不翻转滤波器、直接把对应位置元素相乘求和的滑动点积；深度学习框架的“卷积层”实际算的是它（[第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md#易混淆概念对照-commonly-confused-pairs)）。
* **直流分量 (DC Component)**：图像局部窗口内的常数平均亮度 $\bar{x}\mathbf{1}$；当滤波器权重和不为 $0$ 时，它会贡献额外偏置 $\bar{x}\sum w_i$。
* **零和卷积核 (Zero-Sum Kernel)**：权重之和为 $0$（$\mathbf{w}\perp\mathbf{1}$）的滤波器，对整体亮度变化完全免疫，只响应局部明暗对比。
* **`im2col`**：将滑动窗口全部展开为矩阵的行、再通过一次矩阵乘法并行算出整个特征图的工程优化技术。

---

> **核心要点 (Key Takeaway)**:
> **把局部灰度像素行 $\mathbf{x} = [120, 200, 50, 180, 90]$ 与滤波器 $\mathbf{w} = [0.3, -0.1, 0.5, 0.2, -0.4]$ 做点积，得到响应 $41$；CNN 中的卷积层正是通过将这种局部点积以滑动窗口的形式铺满整张图像（工程上通过 `im2col` 转化为矩阵乘法加速），来实现局部连接与权重共享。**
>
> 但工程直觉中不能把“响应为正或数值高”简单等同于“检测到目标图案”：任何局部点积都等于“平均亮度项 $\bar{x}\sum w_i$”与“局部对比度项 $\tilde{\mathbf{x}}\cdot\mathbf{w}$”之和。因为本题滤波器的权重和为 $+0.5$，完全没有纹理的纯灰块 $[128, 128, 128, 128, 128]$ 反而得到更高响应 $64$，而原像素块去除亮度后的对齐度是 $-23$（整体夹角高达 $79.80^\circ$）。实际视觉系统必须配合输入像素归一化、零和权重约束或偏置/归一化层，才能在复杂的光照变化下稳定提取真正的边缘与纹理特征。
