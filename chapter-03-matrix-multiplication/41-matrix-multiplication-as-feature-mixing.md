# 把矩阵乘法理解为特征混合：组合旧特征生成新表示 (Matrix Multiplication as Feature Mixing: Creating New Representations from Old Features)

前几篇分别从形状（[Problem 34](./34-layer-wise-matrix-transform-of-input.md)）、矩阵方程（[Problem 39](./39-linear-layer-as-a-matrix-equation.md)）和计算图追踪（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)）拆解了 $\mathbf{z} = \mathbf{W}\mathbf{x}$。本篇换到**语义与表征**的视角：当输入向量是三个具体指标 $[\text{Height},\ \text{Weight},\ \text{Age}]^T$、输出是两个派生指标 $[\text{BMI-like},\ \text{Risk}]^T$ 时，乘以 $2 \times 3$ 权重矩阵 $\mathbf{W}$ 究竟在干什么？一句话概括，它是在做**特征混合 (Feature Mixing)**——用不同的权重配方，把原来的特征重新组合成更贴近任务的新特征。

不过，这组看似直观的例子里藏着三个极易误读的工程真相：第一，为什么派生特征只敢叫 **`BMI-like`（类 BMI 得分）** 而不是精确的 $\text{BMI} = \text{Weight}/\text{Height}^2$；第二，为什么不能直接拿未标准化的权重 $|W_{ij}|$ 去比较“哪个特征贡献更大”（否则把身高写成米或厘米会让权重差 $100$ 倍）；第三，单靠矩阵乘法堆多少层也变不出更抽象的非线性特征，必须交替配合**非线性激活函数**，并在现代架构里区分开**特征/通道混合 (Channel Mixing)** 与**空间/词元混合 (Token Mixing)**。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 特征混合的两种读法：行配方 vs. 列贡献

把原始特征 $\mathbf{x} = [\text{Height},\ \text{Weight},\ \text{Age}]^T \in \mathbb{R}^{3 \times 1}$ 乘以权重矩阵 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$：

$$\mathbf{z} = \mathbf{W}\mathbf{x} = \begin{bmatrix} W_{11} & W_{12} & W_{13} \\ W_{21} & W_{22} & W_{23} \end{bmatrix}\begin{bmatrix} \text{Height} \\ \text{Weight} \\ \text{Age} \end{bmatrix} = \begin{bmatrix} z_{\text{BMI-like}} \\ z_{\text{Risk}} \end{bmatrix}$$

这相当于同时做两件互补的事（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1）：

* **按行看（每个新特征一份专属配方）**：$\mathbf{W}$ 的第 $1$ 行 $[W_{11}, W_{12}, W_{13}]$ 决定如何把三个旧特征调配成 `BMI-like`；第 $2$ 行 $[W_{21}, W_{22}, W_{23}]$ 用同一批原材料，按另一套配方调配出 `Risk`。传统机器学习里需要领域专家手工构造“身体比例指数”“风险加权分”，而神经网络让梯度下降自动学习 $\mathbf{W}$ 的每一行。
* **按列看（每个原始特征的多面角色）**：把乘积写成列组合 $\mathbf{z} = \text{Height}\cdot\mathbf{W}_{:,1} + \text{Weight}\cdot\mathbf{W}_{:,2} + \text{Age}\cdot\mathbf{W}_{:,3}$。同一个原始特征（例如 `Weight`）可以通过第 $2$ 列 $\mathbf{W}_{:,2}$ 同时把信息分别注入多个下游派生特征中，实现特征信息的复用与分发。

### 2. 为什么叫 “BMI-like” 而不是 “BMI”？线性混合的边界

真实的体质指数定义是**非线性的比值**：

$$\text{BMI} = \frac{\text{Weight (kg)}}{\text{Height (m)}^2}$$

单次矩阵乘法 $\mathbf{W}\mathbf{x}$（即使加上偏置 $\mathbf{b}$）只能做**加权求和**，永远算不出除法或平方这种乘除交互项。它最多只能在常见成年人身高体重附近（例如 $H_0 = 1.70\text{ m},\ W_0 = 70\text{ kg}$）用切平面做**一阶线性近似**——给身高配负权重、给体重配正权重、给年龄配接近零的权重，因此才称为 **`BMI-like`（类 BMI 线性得分）**。

更重要的是：如果把多层网络写成纯矩阵乘法连乘 $\mathbf{W}_L \cdots \mathbf{W}_2 \mathbf{W}_1 \mathbf{x}$，由矩阵乘法结合律它依然坍塌成单一的等效线性混合 $\mathbf{W}_{\text{eq}}\mathbf{x}$（[Problem 31](./31-multiply-2x2-matrices.md) AI 拓展 §3，[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §3），面对 $\text{Weight}/\text{Height}^2$ 照样算不准。**只有把线性特征混合与非线性激活函数交替堆叠，深度网络才能真正逐层抽出非线性、更抽象的高阶特征**（Step 6 与 AI 拓展 §1 将实测对比）。

### 3. 权重大小真的能衡量“贡献多少”吗？量纲陷阱与 Z-score 标准化

“权重 $W_{ij}$ 决定第 $j$ 个输入对第 $i$ 个输出贡献多少”有一个常被忽略的前提：**输入各列必须在同一量纲尺度上**（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）。

看真实世界里三个特征的数量级差异：身高以米计约 $1.70\text{ m}$（标准差约 $0.10\text{ m}$），以厘米计则变成 $170\text{ cm}$；体重约 $70\text{ kg}$（标准差约 $14\text{ kg}$）；年龄约 $40$ 岁（标准差约 $12$ 岁）。对同一条 `BMI` 线性近似公式：

* **不标准化（米 + 千克）**：身高权重约 $-28.50$，体重权重仅约 $+0.346$——单看 $|W_{11}| \approx 28.5 \gg |W_{12}| \approx 0.35$，很容易误以为身高重要 $80$ 多倍；而一旦把身高改写成厘米，权重立刻缩小 $100$ 倍变成 $-0.285$！
* **按列做 Z-score 标准化后**（$\tilde{x}_j = (x_j - \mu_j)/\sigma_j$）：身高每波动 $1$ 个标准差（$0.10\text{ m}$）引起 BMI 变化约 $-2.85$，体重每波动 $1$ 个标准差（$14\text{ kg}$）引起 BMI 变化约 $+4.84$——在同尺度下反而看出**体重对 BMI 波动的贡献更大**。

此外，当特征之间高度相关（多重共线性，[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)）时，同一个组合可以有多种等价分摊方式，单看某个权重大小也要谨慎。

---

## 数学符号说明 (Notation)

- **原始输入特征向量 (Raw Input Feature Vector)**: $\mathbf{x} = [x_1, x_2, x_3]^T = [\text{Height}, \text{Weight}, \text{Age}]^T \in \mathbb{R}^{3 \times 1}$；按列做 Z-score 标准化后记为 $\tilde{\mathbf{x}}$（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）
- **特征混合权重矩阵 (Feature-Mixing Weight Matrix)**: $\mathbf{W} \in \mathbb{R}^{2 \times 3}$，第 $i$ 行 $\mathbf{W}_{i,:}$ 为第 $i$ 个派生特征的混合权重配方（[Problem 39](./39-linear-layer-as-a-matrix-equation.md)，[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)）
- **派生输出特征向量 (Derived Output Feature Vector)**: $\mathbf{z} = \mathbf{W}\mathbf{x} = [z_{\text{BMI-like}},\ z_{\text{Risk}}]^T \in \mathbb{R}^{2 \times 1}$

---

## 实践练习 (Problem 41)

### 把矩阵乘法理解为特征混合 (Matrix Multiplication as Feature Mixing)

**难度等级**: Intermediate (中级)  
**核心概念**: 理解矩阵乘法如何通过组合旧特征来创造新特征 (How matrix multiplication creates new features by combining old ones)

#### 问题描述 (Problem Statement)

三个原始特征（身高 Height、体重 Weight、年龄 Age）经过一个 $2 \times 3$ 权重矩阵 $\mathbf{W}$ 变换，得到两个派生特征（类 BMI 得分 BMI-like score、风险得分 Risk score）。请解释每个输出特征是如何把所有输入特征混合在一起的。

#### 给定数值 (Given Values)

$$\mathbf{x} = \begin{bmatrix} \text{Height} \\ \text{Weight} \\ \text{Age} \end{bmatrix} \in \mathbb{R}^{3 \times 1}, \qquad \mathbf{W} = \begin{bmatrix} W_{11} & W_{12} & W_{13} \\ W_{21} & W_{22} & W_{23} \end{bmatrix} \in \mathbb{R}^{2 \times 3}, \qquad \mathbf{z} = \begin{bmatrix} \text{BMI-like} \\ \text{Risk} \end{bmatrix} \in \mathbb{R}^{2 \times 1}$$

#### 题意解读 (Reading the Problem)

| 题目中的说法 | 数学上在问什么 | 要做的事 |
| --- | --- | --- |
| “经过 $2 \times 3$ 权重矩阵变换” | 执行 $\mathbf{z} = \mathbf{W}\mathbf{x}$，将 $3$ 维特征空间线性映射到 $2$ 维新空间 | 写出两行点积公式，展示新特征的构成（Step 1–2） |
| “解释每个输出如何混合所有输入” | 结构上每个输出都有权重连接全部 $3$ 个输入（也可学出 $0$ 权重实现特征选择） | 分析组合结构、权重作用及训练调节机制（Step 3–5） |
| “BMI-like 与不同输入量纲” | 线性近似与真实非线性指标的区别，以及标准化对解读权重的影响 | 用具体数值对比标准化前后权重与泰勒线性近似边界（Step 6） |

#### 特征混合示意图 (Feature Mixing Diagram)

```text
   Raw Features x (3x1)         Weight Matrix W (2x3)              Derived Features z (2x1)

   [ Height ] -----+---- W11 ------------------------------> (+) ---> [ BMI-like ]
                   |                                         ^ ^
                   +---- W21 ----+                           | |
                                 |                           | |
   [ Weight ] -----+---- W12 ----|---------------------------+ |
                   |             |                             |
                   +---- W22 ----+---+                         |
                                     |                         |
   [  Age   ] -----+---- W13 --------|-------------------------+
                   |                 |
                   +---- W23 --------+---------------------> (+) ---> [   Risk   ]
```

* **两条输出路径共享同一组原始输入**：`Height`、`Weight`、`Age` 分别通过两行不同权重同时参与 `BMI-like` 与 `Risk` 的合成。
* **同一份原始特征可以服务多个下游语义**：例如 `Weight` 既推高 `BMI-like`（$W_{12} > 0$），也推高健康 `Risk`（$W_{22} > 0$）；而 `Age` 可能对 `BMI-like` 贡献近零（$W_{13} \approx 0$），却对 `Risk` 贡献很大（$W_{23} > 0$）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出第一个派生特征 `BMI-like` 的混合式**

取 $\mathbf{W}$ 的第 $1$ 行与输入特征向量做点积：

$$z_{\text{BMI-like}} = W_{11}\cdot\text{Height} + W_{12}\cdot\text{Weight} + W_{13}\cdot\text{Age}$$

这把原先分散在三个独立字段里的信息压进了同一个标量里：在典型拟合中，$W_{11} < 0$（相同体重下越高越瘦）、$W_{12} > 0$（相同身高下越重 BMI 越高），从而形成了一个反映体型胖瘦的线性合成指标。

**Step 2: 写出第二个派生特征 `Risk` 的混合式**

取 $\mathbf{W}$ 的第 $2$ 行与**同一组**输入做点积：

$$z_{\text{Risk}} = W_{21}\cdot\text{Height} + W_{22}\cdot\text{Weight} + W_{23}\cdot\text{Age}$$

第 $2$ 行使用了完全不同的权重 $[W_{21}, W_{22}, W_{23}]$，因此可以从相同的三个原始字段里提炼出另一个维度的信息（例如把体重和年龄加权合并为综合健康风险分）。

**Step 3: 理解“加权组合所有输入”的结构与稀疏特例**

在全连接矩阵乘法里，每一个输出特征在结构上都拥有连接全部输入的通路，而不是只看单一特征——比如单独看 `Weight = 84 kg` 无法判断一个人是否超重，必须把 `Weight` 与 `Height` 组合在一起才具有身体比例意义。

同时也须留意边界：结构上“连着所有输入”不代表训练结束后每个权重都必须非零。例如年龄 `Age` 与体质指数本身无关，拟合 `BMI-like` 时训练或 L1 正则化完全可以把 $W_{13}$ 学成接近 $0$（[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)），从而自动忽略无关特征。

**Step 4: 权重正负号与大小如何控制混合方式**

* **正负号决定作用方向**：正权重让两个特征同向叠加，负权重构成差值或抵消项（如 `BMI-like` 中用正权重的 `Weight` 抵消负权重的 `Height`）。
* **大小决定各自话语权（前提是先做特征标准化）**：当输入各列已经过 Z-score 标准化后，$|W_{ij}|$ 越大，该输入每变化 $1$ 个标准差对第 $i$ 个输出的影响越强；但在量纲未统一的原始特征上，绝对值大小会受到单位选择（如米 vs. 厘米）的严重扭曲（概念入门 §3）。

**Step 5: 训练如何自动学会最有用的特征组合**

初始化时 $\mathbf{W}$ 是随机的，混合出来的 $\mathbf{z}$ 毫无业务意义。在训练循环中，模型拿 $\mathbf{z}$ 去预测下游任务目标并计算损失 $L$，通过反向传播算出权重梯度 $\nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)），再用梯度下降反复微调 $\mathbf{W}$。于是模型不需要人工手写特征工程公式，就能自动把有用的组合权重放大、把无关特征的权重压向零。

**Step 6（补充）: 具体数值实例——Z-score 标准化混合与非线性边界**

取成年人常见均值与标准差：$\text{Height} \sim (1.70\text{ m},\ 0.10\text{ m})$、$\text{Weight} \sim (70\text{ kg},\ 14\text{ kg})$、$\text{Age} \sim (40\text{ yr},\ 12\text{ yr})$。把 $\text{BMI} = \text{Weight}/\text{Height}^2$ 在均值点（此时 $\text{BMI}_0 \approx 24.22$）做一阶泰勒展开并转换到标准化输入 $\tilde{\mathbf{x}}$，得到一组具体权重矩阵：

$$\mathbf{W}_{\text{std}} = \begin{bmatrix} -2.85 & 4.84 & 0.00 \\ -0.80 & 2.10 & 3.20 \end{bmatrix}$$

对比两位个体的线性特征混合结果：

* **接近中心样本**：身高 $1.80\text{ m}$、体重 $84\text{ kg}$、年龄 $52$ 岁，标准化后 $\tilde{\mathbf{x}}_1 = [1, 1, 1]^T$：
  $$\mathbf{z}_1 = \mathbf{W}_{\text{std}}\tilde{\mathbf{x}}_1 = \begin{bmatrix} -2.85(1) + 4.84(1) + 0.00(1) \\ -0.80(1) + 2.10(1) + 3.20(1) \end{bmatrix} = \begin{bmatrix} 1.99 \\ 4.50 \end{bmatrix}$$
  加上中心基准得线性预测 $\text{BMI-like} = 24.22 + 1.99 = 26.21$，与真实非线性值 $84 / 1.80^2 \approx 25.93$ 十分接近。
* **偏离中心较远样本**：身高 $1.50\text{ m}$、体重 $98\text{ kg}$、年龄 $40$ 岁，标准化后 $\tilde{\mathbf{x}}_2 = [-2, 2, 0]^T$：
  $$\mathbf{z}_2 = \mathbf{W}_{\text{std}}\tilde{\mathbf{x}}_2 = \begin{bmatrix} -2.85(-2) + 4.84(2) + 0 \\ -0.80(-2) + 2.10(2) + 0 \end{bmatrix} = \begin{bmatrix} 15.38 \\ 5.80 \end{bmatrix}$$
  此时线性估计 $24.22 + 15.38 = 39.60$ 与真实值 $98 / 1.50^2 \approx 43.56$ 相差近 $4$ 个单位。这直观说明：**单次线性特征混合只能贴合局部切平面，无法真正学出除法与平方曲面**。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 深度网络如何真正“逐层抽象”：特征混合 + 非线性激活的交替

只靠矩阵乘法堆叠多层网络，**绝对无法**创造更抽象的非线性特征。以 §3 代码实测的 $500$ 名合成样本拟合真实 $\text{BMI} = \text{Weight}/\text{Height}^2$ 为例：

| 模型结构 | 隐藏层行为 | 拟合 $\text{BMI} = \text{Weight}/\text{Height}^2$ 的 MSE | 原因 |
| --- | --- | --- | --- |
| 1 层线性层 `3 -> 1` | 单次特征混合 | $0.4420$ | 只能拟合一个超平面 |
| 2 层纯线性 `3 -> 16 -> 1`（无激活函数） | 两次矩阵乘法连乘 | **$0.4420$**（丝毫未降） | 结合律导致 $(\mathbf{x}^T\mathbf{W}_1)\mathbf{W}_2 = \mathbf{x}^T(\mathbf{W}_1\mathbf{W}_2)$ 线性坍塌 |
| 2 层 MLP `3 -> 16 -> 1`（中间加 `ReLU`） | 特征混合 → 折弯截断 → 再混合 | **$0.0283$**（误差降约 $15\times$） | 第 1 层混合出多个局部超平面边界，ReLU 折叠出分段线性曲面，第 2 层再把各折片混合拼出 $\text{Weight}/\text{Height}^2$ 的弯曲形状 |

因此准确的表述是：**矩阵乘法负责线性特征混合（重新组合方向、筛选与投影子空间），非线性激活函数负责折弯空间，两者交替叠加才构成深度网络的逐层抽象能力**。

### 2. 现代深度学习架构的共通设计：特征/通道混合 vs. 空间/词元混合

在现代视觉和语言大模型中，几乎所有主流架构都把网络职责明确拆成了**特征混合（Channel / Feature Mixing）**和**位置混合（Spatial / Token Mixing）**两类算子：

| 架构 | 哪一步是本文讲的“特征混合”？ | 这一步作用在什么维度上？ | 与之配对的“位置/上下文混合” |
| --- | --- | --- | --- |
| **标准 MLP** | 每一层全连接 `X @ W.T + b` | 样本内的 $d_{\text{in}} \to d_{\text{out}}$ 特征通道 | 无（各样本独立） |
| **CNN $1\times 1$ 卷积** | 逐像素点卷积（Pointwise Conv） | 对每个像素 $(h, w)$ 的 $C_{\text{in}}$ 维通道做矩阵乘，生成 $C_{\text{out}}$ 个新特征通道 | $3\times 3$ 空间卷积 / 深度卷积（混合相邻像素） |
| **Transformer** | 前馈网络 FFN（$\mathbf{W}_{\text{up}} \to \sigma \to \mathbf{W}_{\text{down}}$）与多头输出投影 $\mathbf{W}_O$（[Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md)） | 对每个 token 各自内部的 $d_{\text{model}}$ 维通道做混合与重编码 | 自注意力 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})\mathbf{V}$（在序列各 token 之间混合信息） |
| **MLP-Mixer** | Channel-Mixing MLP | 沿通道轴 $C$ 做矩阵乘法 | Token-Mixing MLP（先转置，沿词元轴 $T$ 做矩阵乘法） |

在 Transformer 的每一层里，多头自注意力把上下文相关词的信息聚集到当前 token 的通道向量中，紧接着 FFN 再通过高维升维特征混合（如 $d \to 4d \to d$）把这些跨词信息重组成更抽象的语义表示，二者缺一不可。

### 3. 代码实现与数值细节

```python
import numpy as np
import torch
import torch.nn as nn

# 1. 生成 500 名合成样本，验证未标准化 vs Z-score 标准化后的权重差异
rng = np.random.default_rng(42)
H = rng.normal(1.70, 0.10, 500).clip(1.40, 2.05)    # 身高 (m)
W_kg = rng.normal(70.0, 14.0, 500).clip(40.0, 120.0) # 体重 (kg)
Age = rng.normal(40.0, 12.0, 500).clip(18.0, 80.0)   # 年龄 (yr)

X_raw = np.column_stack([H, W_kg, Age])
y_bmi = W_kg / (H ** 2)

# 未标准化线性拟合：Height 权重看起来比 Weight 大 80 多倍
X_raw_aug = np.column_stack([X_raw, np.ones(len(X_raw))])
w_raw, *_ = np.linalg.lstsq(X_raw_aug, y_bmi, rcond=None)
print("Raw weights (H, W, A, b):", np.round(w_raw, 3))
# [-28.692, 0.353, -0.002, 48.602]

# Z-score 标准化后：真实波动下 Weight 的贡献其实更大，Age 权重接近 0
X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
X_std_aug = np.column_stack([X_std, np.ones(len(X_std))])
w_std, *_ = np.linalg.lstsq(X_std_aug, y_bmi, rcond=None)
print("Std weights (H, W, A, b):", np.round(w_std, 3))
# [-2.752, 4.89, -0.026, 24.337]

# 2. PyTorch：2 层纯线性（坍塌） vs 2 层加 ReLU（拟合非线性 BMI）
torch.manual_seed(0)
X_t = torch.tensor(X_std, dtype=torch.float32)
y_t = torch.tensor(y_bmi, dtype=torch.float32).unsqueeze(1)

def train_mse(model, epochs=1500, lr=0.05):
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        opt.zero_grad()
        loss = nn.MSELoss()(model(X_t), y_t)
        loss.backward()
        opt.step()
    with torch.no_grad():
        return nn.MSELoss()(model(X_t), y_t).item()

pure_linear = nn.Sequential(nn.Linear(3, 16), nn.Linear(16, 1))
relu_mlp = nn.Sequential(nn.Linear(3, 16), nn.ReLU(), nn.Linear(16, 1))
print(f"2-layer pure linear MSE: {train_mse(pure_linear):.4f}")  # 0.4420
print(f"2-layer ReLU MLP   MSE: {train_mse(relu_mlp):.4f}")     # 0.0283
```

### 4. 常见误区 (Common Pitfalls)

* **直接按未标准化权重 $|W_{ij}|$ 判断谁对输出贡献更大**：当身高（约 $1.7\text{ m}$）和体重（约 $70\text{ kg}$）量纲差几十倍时，原始权重完全被单位缩放支配（米换厘米就会差 $100$ 倍）；只有按列做 Z-score 标准化后，权重大小才大致对应各特征每变动 $1$ 个标准差的影响。
* **以为单靠多层矩阵乘法就能学会任意抽象特征**：没有非线性激活函数时，再多层线性特征混合都会坍塌成一个等效的单层线性混合，算不出 $\text{Weight}/\text{Height}^2$ 或 XOR 这类非线性关系。
* **以为“混合所有输入”意味着所有权重都必须非零**：全连接矩阵提供了连接全部输入的通道，但对任务无关的输入（如预测 BMI 时的 `Age`），训练或稀疏正则化可以把对应权重压到接近 $0$。
* **把 CNN 的 $1\times 1$ 卷积误以为“没有任何作用”**：虽然它在空间上只看 $1\times 1$ 的单个像素、不混合邻居，但它正是在对每个像素执行完整的跨通道矩阵乘法 $\mathbf{W}\mathbf{x}$，是现代 CNN 和 ResNet 瓶颈块里最高效的特征混合器。

### 5. 术语加油站 (Terminology Glossary)

* **特征混合 / 通道混合 (Feature Mixing / Channel Mixing)**：通过矩阵乘法把同一个样本（或同一个像素、同一个 token）内部的多个特征分量线性加权重组，生成新特征表示的操作。
* **Token 混合 vs. 通道混合 (Token Mixing vs. Channel Mixing)**：前者沿序列或空间轴跨位置汇集信息（如自注意力、空间卷积），后者沿特征轴在单个位置内部重组维度（如 Transformer FFN、$1\times 1$ 卷积）。
* **一阶泰勒线性近似 (First-Order Taylor Approximation)**：在某基准点附近用切平面（线性函数 $\mathbf{w}\cdot\Delta\mathbf{x} + b$）局部近似非线性函数（如在 $(1.70\text{ m}, 70\text{ kg})$ 附近用 `BMI-like` 近似 $\text{Weight}/\text{Height}^2$）。

---

> **核心要点 (Key Takeaway)**:  
> **矩阵乘法 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 的本质是用 $\mathbf{W}$ 的每一行作为“配方”，把旧特征 $[\text{Height},\ \text{Weight},\ \text{Age}]^T$ 按正负权重重新加权混合，一次生成多个面向任务的新派生特征 $[\text{BMI-like},\ \text{Risk}]^T$；训练则通过反向传播自动调优这些配方权重。**
>
> 解读特征混合必须守住两条工程边界：第一，在未按列做 Z-score 标准化前，原始权重 $|W_{ij}|$ 受量纲支配，不能直接用来比较特征贡献（如 `m` 与 `kg` 下身高线性权重看似体重的 $80$ 余倍，标准化后反而体重占优）；第二，单靠矩阵乘法只能做线性混合（如局部近似 `BMI-like`），堆叠多层也会线性坍塌——只有把线性特征混合与 ReLU/GELU 等非线性激活函数交替组合，深度网络才能真正逐层抽象（如拟合 $\text{Weight}/\text{Height}^2$ 时将两层误差从 $0.4420$ 降到 $0.0283$），并在现代架构中与空间/词元混合算子分工协作。
