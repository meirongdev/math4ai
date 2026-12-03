# 卷积神经网络入门 (A Primer on Convolutional Neural Networks)

[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)、[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)、[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) 与 [Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) 都提到了卷积神经网络 (Convolutional Neural Network, CNN)，但每次只讲了与当前数学主题相关的一小部分。本文把 CNN 的基础概念放在一起讲清楚，从“层”与“通道”一直讲到一个完整的 CNN 如何从图片算出类别。阅读前最好已经了解：

* **点积**（[Problem 16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)）：对应分量相乘，再求和；
* **神经元**（[Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)）：$z = \mathbf{w}\cdot\mathbf{x} + b$，再经过激活函数；
* **像素是向量**（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)）：每个 RGB 像素是一个三维向量。

一句话概括：**CNN 用一组可学习的小权重块（卷积核）在图像上滑动，在每个位置做一次点积，检测局部图案；把很多这样的层堆起来，网络就能从“边缘”一路组合出“物体”。**

---

## 1. 先认识几个基础名词 (Basic Vocabulary)

### 1.1 神经元与权重 (Neuron & Weights)

由 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md)，一个神经元接收输入向量 $\mathbf{x} = [x_1, \ldots, x_n]$，计算

$$z = \mathbf{w}\cdot\mathbf{x} + b = w_1x_1 + w_2x_2 + \cdots + w_nx_n + b$$

再把 $z$ 送进激活函数（如 ReLU）。**权重 (Weights)** $w_1, \ldots, w_n$ 是神经元给每一个输入配的系数，所以**一个神经元有几个输入，就有几个权重**；**偏置 (Bias)** $b$ 每个神经元一个。权重和偏置统称**参数 (Parameters)**，即模型通过训练学到的全部数值（[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)）。

### 1.2 层 (Layer)

**一层就是一组并排工作的神经元**：它们接收**同一个**输入向量，各自用自己的权重计算，所有神经元的输出合起来是一个新向量，交给下一层作为输入。

```text
  input            layer 1           layer 2          output layer
  (n numbers)      (1000 neurons)    (500 neurons)    (10 neurons)

  x1 --+           o --+             o --+            o  -> class 1
  x2 --+---------> o --+-----------> o --+----------> o  -> class 2
  ..   |           ..  |             ..  |            ..
  xn --+           o --+             o --+            o  -> class 10
```

* **输入层 (Input Layer)**：原始数据本身，不做计算、没有参数，所以统计层数时通常不算它。
* **隐藏层 (Hidden Layer)**：输入与输出之间的层。
* **输出层 (Output Layer)**：最后一层，例如每个神经元对应一个类别的分数 (logit)。
* **深度 (Depth)**：网络的层数。“深度学习”的“深度”就是指层数多，例如 ResNet-152 有 $152$ 层。

**参数在连线上，不在节点上**：示意图把神经元画成节点，但权重属于连线。每一层拥有从上一层连进来的全部连线，外加本层每个神经元的偏置。上图的第 1 层在代码中就是 `nn.Linear(n, 1000)`：权重矩阵的形状为 $1000 \times n$，一行权重加一个偏置正好是一个神经元。所以上图画了 $4$ 列节点，代码中却只有 $3$ 个 `nn.Linear`（$n \to 1000 \to 500 \to 10$），这与“输入层不算层数”一致：它是一个 $3$ 层网络。激活函数没有参数，代码中单独写（如 `nn.ReLU()`）。

层有不同的**类型**，区别在于神经元如何连接、如何计算：全连接层、卷积层、池化层、注意力层等。

### 1.3 全连接层 (Fully Connected Layer)

**全连接层**中，每个神经元都连接上一层的**全部**输出。设输入有 $n$ 个数，这一层有 $m$ 个神经元：

* 每个神经元有 $n$ 个权重，$m$ 个神经元共有 $n \times m$ 个权重，外加 $m$ 个偏置；
* 把 $m$ 个权重向量按行叠起来，就是 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 中的权重矩阵 $\mathbf{W} \in \mathbb{R}^{m \times n}$，整层的计算是 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$。

**小例子**：输入有 $12$ 个数，接 $2$ 个神经元，则权重数为 $12 \times 2 = 24$，$\mathbf{W}$ 的形状是 $2 \times 12$。在 PyTorch 中，全连接层叫 `nn.Linear`：`nn.Linear(12, 2)` 的 `weight` 形状正是 `(2, 12)`，`bias` 形状是 `(2,)`。

### 1.4 图像在计算机里的样子：像素与通道 (Pixels & Channels)

一张彩色图片是一个三维数组，即**张量 (Tensor)**，形状为 $H \times W \times C$：高 $H$ 个像素、宽 $W$ 个像素、每个像素 $C$ 个数值。

* **通道 (Channel)**：彩色图片的每个像素有红、绿、蓝三个值，所以 $C = 3$，称为 R、G、B 三个**通道**。灰度图只有 $1$ 个通道。
* 固定一个位置 $(y, x)$，取出该位置所有通道的值，就是 [Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md) 中的 RGB 三维向量。
* 本文用 $H \times W \times C$ 书写形状；PyTorch 代码中的约定是 $(C, H, W)$，批量处理时再在最前面加一维样本数 $N$，即 $(N, C, H, W)$。

“层”和“通道”是两个完全不同的概念，也不要和图像编辑软件里的“图层”混为一谈：

| 说法 | 描述的是什么 | 例子 |
| --- | --- | --- |
| **层 (Layer)** | 网络的结构：一组神经元或一组卷积核 | 全连接层、卷积层 |
| **通道 (Channel)** | 数据的结构：每个位置上的不同分量 | 输入图片的 R、G、B；卷积层输出的各张特征图（§5.1） |
| 图层 | 图像编辑软件（如 Photoshop）中叠放的画面 | 深度学习中一般不用这个词 |

### 1.5 摊平 (Flatten)

全连接层只接收一维向量。要把图片送进全连接层，必须先**摊平 (Flatten)**：把 $H \times W \times C$ 个数按固定顺序排成一个长向量。一张 $224 \times 224$ 的 RGB 图片摊平后的长度是

$$224 \times 224 \times 3 = 150{,}528$$

---

## 数学符号说明 (Notation)

- **输入张量 (Input Tensor)**: $\mathbf{X}$，形状 $H \times W \times C_{\text{in}}$；$X(i, j, c)$ 表示第 $i$ 行、第 $j$ 列、第 $c$ 个通道的值
- **卷积核 (Convolution Kernel)**: $\mathbf{K}$，形状 $k \times k \times C_{\text{in}}$；$K(u, v, c)$ 是其中一个权重
- **偏置 (Bias)**: $b$，每个卷积核一个
- **特征图 (Feature Map)**: $S$，$S(i, j)$ 是卷积核放在位置 $(i, j)$ 时的输出值
- **卷积核大小、步幅、填充 (Kernel Size, Stride, Padding)**: $k$、$s$、$p$
- **输入 / 输出通道数 (Input / Output Channels)**: $C_{\text{in}}$、$C_{\text{out}}$；$C_{\text{out}}$ 等于卷积核的个数
- **输入 / 输出边长 (Input / Output Size)**: $n$、$n'$
- **向下取整 (Floor)**: $\lfloor x \rfloor$，不超过 $x$ 的最大整数，如 $\lfloor 111.5 \rfloor = 111$

---

## 2. 为什么不用全连接层处理图像？(Why Not Fully Connected Layers?)

把 $224 \times 224$ 的 RGB 图片摊平成 $150{,}528$ 维向量，接一个 $1000$ 个神经元的全连接层（$1000$ 是举例用的假设值）：

$$\text{权重数} = \underbrace{150{,}528}_{\text{每个神经元的输入个数}} \times \underbrace{1000}_{\text{神经元个数}} = 150{,}528{,}000 \approx 1.5\ \text{亿}$$

这会带来三个问题：

1. **参数太多**：每个权重用 32 位浮点数存储（4 字节），$1.5$ 亿个权重约占 $600$ MB，这还只是第一层。参数越多，需要的训练数据越多，也越容易过拟合。
2. **丢失了空间结构**：摊平之后，“这两个像素上下相邻”的信息不复存在，网络只能从数据里自己重新学出来。
3. **位置一变就要重新学**：同一只猫出现在图片左上角或右下角，对应的是向量里完全不同的分量，连到的是完全不同的权重。在左上角学会的“猫耳朵”，换到右下角就要再学一遍。

CNN 的设计正是为了解决这三个问题。

---

## 3. 卷积操作：卷积核的滑动点积 (The Convolution Operation)

### 3.1 卷积核与滑动窗口

**卷积核 (Convolution Kernel)**，也叫**滤波器 (Filter)**，是一个小的权重块，比如 $3 \times 3$。计算过程是：

1. 把卷积核盖在图片左上角的 $3 \times 3$ 区域（称为**窗口**）上；
2. 窗口内的像素与卷积核的权重**对应相乘，再求和**，加上偏置，得到一个输出值，这就是一次点积；
3. 把卷积核向右移动一格，重复第 2 步；到达行尾后，回到最左边并向下移动一格。像阅读一样，直到扫完整张图。

所有输出值按位置排列，构成一张**特征图 (Feature Map)**。单通道时，写成公式是：

$$S(i, j) = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1} X(i+u,\ j+v)\,K(u, v) + b$$

其中 $(i, j)$ 是窗口左上角的位置，$(u, v)$ 是窗口内的相对位置。把窗口里的 $k^2$ 个像素排成向量 $\mathbf{x}_{\text{local}}$、把卷积核排成向量 $\mathbf{w}$，这个式子就是 $S(i, j) = \mathbf{w}\cdot\mathbf{x}_{\text{local}} + b$，也就是一个神经元的计算。

### 3.2 动手算一算：检测竖直边缘 (Worked Example)

**给定数值**：一张 $3 \times 6$ 的灰度图，左半边亮（$10$），右半边暗（$0$）；一个 $3 \times 3$ 的卷积核，每行都是 $[1, 0, -1]$，即“左边减右边”；偏置 $b = 0$。

$$\mathbf{X} = \begin{bmatrix} 10 & 10 & 10 & 0 & 0 & 0 \\ 10 & 10 & 10 & 0 & 0 & 0 \\ 10 & 10 & 10 & 0 & 0 & 0 \end{bmatrix}, \qquad \mathbf{K} = \begin{bmatrix} 1 & 0 & -1 \\ 1 & 0 & -1 \\ 1 & 0 & -1 \end{bmatrix}$$

图片只有 $3$ 行，卷积核也是 $3$ 行，所以卷积核只能横向滑动，共有 $6 - 3 + 1 = 4$ 个位置。

四个窗口的位置如下（框内是窗口盖住的 $3 \times 3$ 像素，S 是该窗口的输出，Step 1–4 逐个计算）：

```text
window 1 (columns 1-3)            window 2 (columns 2-4)
+------------+                        +------------+
| 10  10  10 | 0   0   0            10| 10  10   0 | 0   0
| 10  10  10 | 0   0   0            10| 10  10   0 | 0   0
| 10  10  10 | 0   0   0            10| 10  10   0 | 0   0
+------------+                        +------------+
S = 0                             S = 30

window 3 (columns 3-5)            window 4 (columns 4-6)
        +------------+                        +------------+
  10  10| 10   0   0 | 0            10  10  10|  0   0   0 |
  10  10| 10   0   0 | 0            10  10  10|  0   0   0 |
  10  10| 10   0   0 | 0            10  10  10|  0   0   0 |
        +------------+                        +------------+
S = 30                            S = 0

feature map  S = [0, 30, 30, 0]
```

**Step 1: 窗口 1（第 1–3 列）**

窗口内每一行都是 $[10, 10, 10]$，与 $[1, 0, -1]$ 的点积为 $10 \times 1 + 10 \times 0 + 10 \times (-1) = 0$。三行相加：$S = 0 + 0 + 0 = 0$。这片区域颜色均匀，没有边缘。

**Step 2: 窗口 2（第 2–4 列）**

每一行都是 $[10, 10, 0]$：$10 \times 1 + 10 \times 0 + 0 \times (-1) = 10$。三行相加：$S = 30$。窗口跨过了亮暗交界，响应很强。

**Step 3: 窗口 3（第 3–5 列）**

每一行都是 $[10, 0, 0]$：$10 - 0 = 10$。三行相加：$S = 30$。

**Step 4: 窗口 4（第 4–6 列）**

每一行都是 $[0, 0, 0]$，$S = 0$。

**Step 5: 得到特征图**

$$S = \begin{bmatrix} 0 & 30 & 30 & 0 \end{bmatrix}$$

特征图标出了“竖直边缘在哪里”：只有跨过边缘的窗口有响应。

**Step 6: 符号表示方向**

如果反过来是左暗右亮（$[0, 0, 0, 10, 10, 10]$），同一个卷积核得到 $[0, -30, -30, 0]$。正负号说明了边缘的方向；如果后面接 ReLU，负响应会被截成 $0$。因此，要同时检测两种方向的边缘，就需要两个方向相反的卷积核。训练好的网络确实如此：Shang et al. (2016) 发现 AlexNet 浅层的卷积核常常成对出现，一对中的两个近似互为相反数。

> **卷积核是学出来的**：上面的卷积核是手工设计的，用来演示原理。在 CNN 中，卷积核的权重通过训练自动学习（§8.2）；训练好的网络，第一层卷积核通常确实很像各种方向的边缘检测器和颜色检测器。

### 3.3 一个命名上的细节：卷积 vs. 互相关

上面“直接把卷积核盖在窗口上做点积”的运算，严格来说叫**互相关 (Cross-correlation)**。数学上的**卷积 (Convolution)** 要先把卷积核翻转 $180^\circ$ 再做点积。PyTorch、TensorFlow 等框架的“卷积层”实际计算的都是互相关。由于卷积核是学出来的，网络会直接学成翻转后的样子，两者效果没有区别，所以业界沿用了“卷积”这个名字。只有使用手工设计的非对称卷积核时才需要区分（上下、左右都对称的核，如均值核、高斯核，翻转后不变）：§3.2 的卷积核翻转后每行变成 $[-1, 0, 1]$，对同一张左亮右暗的图片，真正的卷积得到 $[0, -30, -30, 0]$，正负号与互相关恰好相反（一维的数值例子见 [Problem 26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) AI 拓展 §4）。

---

## 4. 卷积层的三个关键思想 (Three Key Ideas)

### 4.1 局部连接、权重共享与平移等变

| 思想 | 含义 | 解决了 §2 中的哪个问题 |
| --- | --- | --- |
| **局部连接 (Local Connectivity)** | 每个输出只看输入中的一小块区域（如 $3 \times 3$），而不是整张图 | 保留了空间结构：只有相邻的像素会被放在一起计算 |
| **权重共享 (Weight Sharing)** | 同一个卷积核在整张图上滑动，每个位置用的都是同一组权重 | 参数量与图片大小无关 |
| **平移等变 (Translation Equivariance)** | 图案在输入中平移，它在特征图上的响应也跟着平移 | 同一个图案在任何位置都能被同一个卷积核认出 |

**平移等变的验证**：把 §3.2 中的边缘向右移动一列（输入每行变为 $[10, 10, 10, 10, 0, 0]$），特征图从 $[0, 30, 30, 0]$ 变为 $[0, 0, 30, 30]$，响应也恰好向右移动了一格。卷积核不需要重新学习，就能在新位置认出同一个边缘。

> **等变 vs. 不变**：**等变 (Equivariance)** 是“输入平移，输出跟着平移”；**不变 (Invariance)** 是“输入平移，输出完全不变”。卷积层本身是等变的（严格说，步幅大于 $1$ 或池化会让它只近似成立）。分类任务需要的是“猫在哪里都判为猫”的不变性，这要靠后面的池化，尤其是全局平均池化（§6）来实现。

这些事先内置在结构中的假设（“有意义的图案是局部的”“同一个图案可能出现在任何位置”）称为**归纳偏置 (Inductive Bias)**。正因为有它，CNN 在训练数据不多时也能学得好。

### 4.2 参数量对比

一个卷积层有 $C_{\text{out}}$ 个卷积核。处理 RGB 图片时，每个卷积核要贯穿全部 $3$ 个输入通道（[Problem 10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)），尺寸是 $3 \times 3 \times 3$。取 $C_{\text{out}} = 64$：

$$\text{权重数} = \underbrace{3 \times 3}_{k \times k} \times \underbrace{3}_{C_{\text{in}}} \times \underbrace{64}_{C_{\text{out}}} = 1{,}728, \qquad \text{参数数} = 1{,}728 + \underbrace{64}_{\text{偏置}} = 1{,}792$$

同样处理一张 $224 \times 224$ 的图片，§2 中的全连接层需要约 $1.5$ 亿个权重，而这个卷积层只需要 $1{,}728$ 个，相差约 $87{,}000$ 倍。

> **参数少不等于计算少**：这 $64$ 个卷积核要在 $224 \times 224$ 个位置上各做一次 $27$ 维的点积（取 $p = 1$ 使输出尺寸不变），共 $224 \times 224 \times 64 \times 27 \approx 8{,}670$ 万次乘加 (MAC)。卷积层的特点是“参数少、计算多”，因为同一组权重被反复使用。

---

## 5. 一个卷积层的完整形状 (Shapes in a Convolution Layer)

### 5.1 多通道输入与多个卷积核

* **多通道输入**：输入有 $C_{\text{in}}$ 个通道时，每个卷积核的尺寸是 $k \times k \times C_{\text{in}}$。卷积核在空间上滑动，但在通道方向上一次覆盖全部通道：

  $$S(i, j) = \sum_{u=0}^{k-1}\sum_{v=0}^{k-1}\sum_{c=1}^{C_{\text{in}}} X(i+u,\ j+v,\ c)\,K(u, v, c) + b$$

  每个位置仍然只输出**一个数**，这是一次 $k \times k \times C_{\text{in}}$ 维的点积。例如 RGB 输入上的 $3 \times 3$ 卷积是 $27$ 维点积，$256$ 个通道的中间特征图上则是 $3 \times 3 \times 256 = 2{,}304$ 维点积。
* **多个卷积核**：一层通常有几十到几百个卷积核，每个检测一种图案，各自输出一张特征图。$C_{\text{out}}$ 个卷积核就输出 $C_{\text{out}}$ 张特征图，叠在一起形成 $n' \times n' \times C_{\text{out}}$ 的输出张量。
* **通道的含义变了**：这些输出特征图就是下一层的“输入通道”。到了中间层，“通道”不再表示颜色，而是表示“第几个卷积核检测到的特征”。

**参数量公式**：每个卷积核有 $k \times k \times C_{\text{in}}$ 个权重和 $1$ 个偏置，共 $C_{\text{out}}$ 个卷积核：

$$\text{参数数} = (k \times k \times C_{\text{in}} + 1) \times C_{\text{out}}$$

### 5.2 步幅 (Stride) 与填充 (Padding)

* **步幅 $s$**：卷积核每次移动几格。§3.2 中 $s = 1$；$s = 2$ 表示每次跳两格，输出的边长约减半。
* **填充 $p$**：在输入四周补 $p$ 圈 $0$。不填充时，每做一次卷积，输出就比输入小一圈（§3.2 中宽度从 $6$ 变成 $4$），而且边缘像素被扫到的次数比中间少。当步幅 $s = 1$ 且 $k$ 为奇数时，取 $p = (k - 1)/2$（如 $k = 3$ 时 $p = 1$），可以让输出与输入尺寸相同。$k$ 为偶数时 $(k - 1)/2$ 不是整数，两侧需要补不同的圈数；$s > 1$ 时输出边长约为 $n/s$。

以 §3.2 的宽度 $n = 6$、$k = 3$、$p = 0$ 为例，窗口可以放在这些位置（数字是列号）：

```text
column       1  2  3  4  5  6
s = 1       [1  2  3]
               [2  3  4]
                  [3  4  5]
                     [4  5  6]    4 positions
s = 2       [1  2  3]
                  [3  4  5]       2 positions
```

$s = 2$ 时，下一个窗口要从第 $5$ 列开始，用到第 $5$–$7$ 列，超出了边界，所以只有 $2$ 个位置。

**输出边长公式**：

$$n' = \left\lfloor \frac{n + 2p - k}{s} \right\rfloor + 1$$

推导：填充后输入边长为 $n + 2p$。卷积核的左边缘可以放在位置 $0, s, 2s, \ldots$，只要不超出边界，即左边缘位置 $\le n + 2p - k$。这样的位置共有 $\lfloor (n + 2p - k)/s \rfloor + 1$ 个。

| 输入边长 $n$ | $k$ | $p$ | $s$ | 输出边长 $n'$ |
| --- | --- | --- | --- | --- |
| $6$（§3.2 的宽度） | $3$ | $0$ | $1$ | $(6 - 3)/1 + 1 = 4$ |
| $224$ | $3$ | $1$ | $1$ | $(224 + 2 - 3)/1 + 1 = 224$（尺寸不变） |
| $224$ | $3$ | $1$ | $2$ | $\lfloor 223/2 \rfloor + 1 = 111 + 1 = 112$（约减半） |

> **填充的副作用**：对 §3.2 的图片加 $p = 1$ 的零填充后，输出变成 $3 \times 6$，与输入尺寸相同；但左边界出现了 $-30$ 这样的响应。补上的 $0$ 与亮区相邻，被卷积核当成了一条“左暗右亮”的边缘。零填充会在图像边界制造“假边缘”，这是网络需要学会忽略的。

填充后的输入与输出：

```text
padded input (5 x 8)                        output (3 x 6)
    .    .    .    .    .    .    .    .
 +--------------+
 |  .   10   10 | 10    0    0    0    .     -20   0  20  20   0   0
 |  .   10   10 | 10    0    0    0    .     -30   0  30  30   0   0
 |  .   10   10 | 10    0    0    0    .     -20   0  20  20   0   0
 +--------------+
    .    .    .    .    .    .    .    .
```

* `.` 是填充的 $0$。框出的窗口每行都是 $[0, 10, 10]$，与 $[1, 0, -1]$ 的点积为 $-10$，三行合计 $-30$，即输出中间一行的第 $1$ 个值；中间一行的第 $2$–$5$ 个值就是不填充时的 $[0, 30, 30, 0]$。
* 输出第 $1$、$3$ 行的窗口各有一行全是填充的 $0$，所以数值是中间一行的 $2/3$。右边界没有假边缘：图像右侧本来就是 $0$，与填充的 $0$ 没有差别。

### 5.3 卷积之后接激活函数

每个卷积层后面通常接 **ReLU**（现代网络中常写成“卷积 → BatchNorm → ReLU”，BatchNorm 见 [Problem 6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md)）。原因与 [Problem 12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) 相同：卷积本身是线性运算，没有非线性激活，堆多少层都等价于一层。

在 PyTorch 中，一个卷积层是：

```python
import torch.nn as nn

conv = nn.Conv2d(in_channels=3, out_channels=64, kernel_size=3, stride=1, padding=1)
conv.weight.shape   # torch.Size([64, 3, 3, 3])：64 个卷积核，每个 3 x 3 x 3
conv.bias.shape     # torch.Size([64])
```

---

## 6. 池化 (Pooling)

**池化**用来缩小特征图。最常见的是 **$2 \times 2$ 最大池化 (Max Pooling)**，步幅为 $2$：把特征图切成不重叠的 $2 \times 2$ 小块，每块只保留最大值。

```text
input 4 x 4                    2 x 2 max pooling, stride 2
+-------+-------+
| 1   3 | 2   0 |              +---+---+
| 4   2 | 1   1 |              | 4 | 2 |
+-------+-------+   ------->   +---+---+
| 0   1 | 5   6 |              | 2 | 7 |
| 2   0 | 7   3 |              +---+---+
+-------+-------+
```

例如左上块 $\{1, 3, 4, 2\}$ 的最大值是 $4$。如果改为取平均，就是**平均池化 (Average Pooling)**，结果为 $\begin{bmatrix} 2.5 & 1 \\ 0.75 & 5.25 \end{bmatrix}$。

* **作用**：边长减半、计算量降为约四分之一；图案在小块内稍微移动，最大值不变，因此对微小的位置偏移不敏感。
* **没有参数**：池化只做取最大值或取平均，没有需要学习的权重。
* **对每个通道分别进行**：输入有 $C$ 个通道，输出仍是 $C$ 个通道。
* **全局平均池化 (Global Average Pooling, GAP)**：把每张特征图的全部值取平均，变成一个数。$C$ 张特征图就变成一个 $C$ 维向量，与图案的位置完全无关，常用在网络末端代替摊平。
* 现代网络也常用**步幅为 $2$ 的卷积**来代替池化完成缩小。

---

## 7. 层层堆叠：感受野与层级特征 (Stacking Layers)

### 7.1 感受野 (Receptive Field)

**感受野**是一个输出值能“看到”的原始输入区域。一层 $3 \times 3$ 卷积的感受野是 $3 \times 3$；但第二层的卷积核看的是第一层的输出，而第一层的每个输出又各看了输入的 $3 \times 3$。以一维为例：

```text
input  :  a  b  c  d  e
layer 1:     P  Q  R          P = f(a,b,c),  Q = f(b,c,d),  R = f(c,d,e)
layer 2:        T             T = g(P,Q,R)  -> depends on a, b, c, d, e
```

第二层的 $T$ 间接依赖 $5$ 个输入。一般地，叠 $L$ 层 $k \times k$、步幅为 $1$ 的卷积，感受野边长为 $1 + L(k - 1)$：一层 $3$，两层 $5$，三层 $7$。步幅和池化会让感受野增长得更快。

**VGG 的思路**：三层 $3 \times 3$ 卷积与一层 $7 \times 7$ 卷积的感受野相同，但参数更少。设输入、输出都是 $C$ 个通道（忽略偏置）：三层共 $3 \times (3 \times 3 \times C \times C) = 27C^2$ 个权重，一层 $7 \times 7$ 需要 $49C^2$ 个。而且三层之间多了两次非线性激活，表达能力更强。

### 7.2 层级特征 (Hierarchical Features)

深层的卷积核看的不是原始像素，而是上一层的特征图，也就是“上一层检测到了哪些图案”。因此每一层都在组合上一层的结果。对训练好的网络做可视化，通常能看到：

* **浅层**：边缘、颜色、简单的明暗变化；
* **中层**：纹理、角点，以及由边缘组合成的简单形状和部件（如眼睛、车轮）；
* **深层**：接近完整物体或类别的概念（如人脸、车）。

这种“由局部到整体、由简单到复杂”的组合，就是 CNN 的分层抽象 (Hierarchical Abstraction)。

---

## 8. 完整的 CNN：从图片到类别 (Putting It Together)

### 8.1 一个小型 CNN 的形状变化

下面是一个识别 $10$ 类 $32 \times 32$ 彩色小图片的简单网络（输入尺寸与 CIFAR-10 数据集相同）：

```text
32 x 32 x 3        input image (RGB)
    |  Conv 3x3, 16 kernels, padding 1, + ReLU     params: (3*3*3 + 1) * 16  =   448
32 x 32 x 16
    |  MaxPool 2x2, stride 2                       params: 0
16 x 16 x 16
    |  Conv 3x3, 32 kernels, padding 1, + ReLU     params: (3*3*16 + 1) * 32 = 4,640
16 x 16 x 32
    |  MaxPool 2x2, stride 2                       params: 0
 8 x  8 x 32
    |  Global Average Pooling                      params: 0
      32
    |  Fully Connected 32 -> 10                    params: 32*10 + 10        =   330
      10           logits  -> Softmax -> probabilities of 10 classes
```

整个网络只有 $448 + 4{,}640 + 330 = 5{,}418$ 个参数。可以看到典型的规律：**空间尺寸越来越小（$32 \to 16 \to 8 \to 1$），通道数越来越多（$3 \to 16 \to 32$）**，即逐步用更多种类的特征去描述更大范围的区域。

用 PyTorch 写出来：

```python
import torch
import torch.nn as nn

model = nn.Sequential(
    nn.Conv2d(3, 16, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.Conv2d(16, 32, kernel_size=3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
    nn.AdaptiveAvgPool2d(1),                      # 全局平均池化：(32, 8, 8) -> (32, 1, 1)
    nn.Flatten(),
    nn.Linear(32, 10),                            # 10 个类别的 logits
)

x = torch.randn(1, 3, 32, 32)                     # 1 张图片，形状 (N, C, H, W)
model(x).shape                                    # torch.Size([1, 10])
sum(p.numel() for p in model.parameters())        # 5418
```

### 8.2 卷积核如何学出来

训练开始时，卷积核的权重是随机初始化的。常用的 He 初始化（方差 $2/\text{fan-in}$，[Problem 15](../chapter-01-vector-foundations/15-which-vector-is-closer-to-the-origin.md)）最初就是为使用 ReLU 的深层 CNN 提出的；卷积核的 fan-in 是 $k \times k \times C_{\text{in}}$，第一层为 $3 \times 3 \times 3 = 27$。训练时，网络通过反向传播计算每个权重的梯度，并沿梯度的反方向调整权重（见 [反向传播入门](./backpropagation.md)）。反复迭代后，卷积核会自动变成对任务有用的图案检测器。

### 8.3 代表性模型

| 模型 | 年份 | 主要贡献 |
| --- | --- | --- |
| LeNet-5 | 1998 | 识别手写数字，奠定了“卷积 + 池化 + 全连接”的基本结构 |
| AlexNet | 2012 | 用 GPU 训练更深的网络并使用 ReLU，在 ImageNet 图像分类竞赛中大幅领先，开启了深度学习浪潮 |
| VGG | 2014 | 全部使用 $3 \times 3$ 小卷积核，把网络堆到 $16$–$19$ 层 |
| ResNet | 2015 | 引入残差连接（[Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md)），使上百层的网络可以训练 |

**今天的位置**：2020 年提出的 Vision Transformer (ViT) 用注意力机制处理图像，在大规模数据上表现很强，但 CNN 仍被广泛使用。ViT 的第一步是把图片切成 $16 \times 16$ 的小块 (patch) 并映射成向量，这在实现上通常就是一个卷积核大小与步幅都等于 $16$ 的卷积。

**不只用于图像**：一维卷积可以处理音频、时间序列和文本，三维卷积可以处理视频和 CT 等医学体数据。

---

## 9. 与本仓库数学的联系 (Connections to the Math Articles)

| CNN 中的概念 | 对应的数学 | 出处 |
| --- | --- | --- |
| 每个输出值 | 窗口向量与卷积核向量的点积 | [P10](../chapter-01-vector-foundations/10-plotting-3d-input-vectors.md)、[P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md) |
| 加偏置、接 ReLU | 仿射变换加非线性激活；没有非线性会线性坍塌 | [P12](../chapter-01-vector-foundations/12-linear-combination-neuron-input.md) |
| 响应越大，越“像”这个图案 | 点积同时受方向与长度影响，响应大也可能只是因为局部像素值大或整体偏亮 | [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)、[P26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) |
| 卷积层在 GPU 上的计算 | 常被改写成矩阵乘法（im2col / implicit GEMM），本质是大量点积并行执行 | [P16](../chapter-02-dot-product/16-compute-dot-product-of-two-2d-vectors.md)、[P26](../chapter-02-dot-product/26-apply-dot-product-to-image-pixel-row.md) |
| BatchNorm | 对每个通道，跨 batch 与所有空间位置做标准化 | [P6](../chapter-01-vector-foundations/06-vector-normalization-unit-length-stabilizing-training.md) |

---

## 10. 常见误区 (Common Pitfalls)

* **以为 RGB 图片上的 $3 \times 3$ 卷积核只有 $9$ 个权重**：它要贯穿全部输入通道，实际是 $3 \times 3 \times 3 = 27$ 个权重（§4.2）。
* **混淆输出通道数与输入通道数**：输出通道数等于卷积核的个数 $C_{\text{out}}$，与输入有几个通道无关（§5.1）。

---

> **核心要点 (Key Takeaway)**:  
> **CNN 的核心运算是卷积核在图像上的滑动点积：每个位置做一次“对应相乘、再求和”，得到一张标出“这种图案在哪里”的特征图。**
>
> 与全连接层相比，卷积层靠**局部连接**保留空间结构，靠**权重共享**把参数量从上亿降到几千，并具备**平移等变**：同一个图案在任何位置都能被同一个卷积核认出。“卷积 → 激活 → 池化”层层堆叠，感受野不断扩大，特征从边缘、纹理逐步组合成物体。
