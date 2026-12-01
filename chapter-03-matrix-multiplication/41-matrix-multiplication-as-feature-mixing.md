# 把矩阵乘法理解为特征混合：组合旧特征生成新表示 (Matrix Multiplication as Feature Mixing: Creating New Representations from Old Features)

前几篇分别从形状（[Problem 34](./34-layer-wise-matrix-transform-of-input.md)）、矩阵方程（[Problem 39](./39-linear-layer-as-a-matrix-equation.md)）和计算图追踪（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)）拆解了 $\mathbf{z} = \mathbf{W}\mathbf{x}$。本篇换到**语义与表征**的视角：当输入向量是三个具体指标 $[\text{Height},\ \text{Weight},\ \text{Age}]^T$、输出是两个派生指标 $[\text{BMI-like},\ \text{Risk}]^T$ 时，乘以 $2 \times 3$ 权重矩阵 $\mathbf{W}$ 在做什么？答案是**特征混合 (Feature Mixing)**：用不同的权重配方，把原来的特征重新组合成更贴近任务的新特征。

这个例子也有三处容易误读：派生特征为什么只能叫 **`BMI-like`（类 BMI 得分）**（概念入门 §2）；为什么不能直接拿未标准化的 $\lvert W_{ij}\rvert$ 比较贡献（概念入门 §3）；为什么矩阵乘法堆多少层也变不出非线性特征，必须与**非线性激活函数**交替，并与**空间/词元混合 (Token Mixing)** 算子配合（AI 拓展 §1–§2）。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 特征混合的两种读法：行配方 vs. 列贡献

把原始特征 $\mathbf{x} = [\text{Height},\ \text{Weight},\ \text{Age}]^T \in \mathbb{R}^{3 \times 1}$ 乘以权重矩阵 $\mathbf{W} \in \mathbb{R}^{2 \times 3}$：

$$\mathbf{z} = \mathbf{W}\mathbf{x} = \begin{bmatrix} W_{11} & W_{12} & W_{13} \\ W_{21} & W_{22} & W_{23} \end{bmatrix}\begin{bmatrix} \text{Height} \\ \text{Weight} \\ \text{Age} \end{bmatrix} = \begin{bmatrix} z_{\text{BMI-like}} \\ z_{\text{Risk}} \end{bmatrix}$$

这相当于同时做两件互补的事（[Problem 34](./34-layer-wise-matrix-transform-of-input.md) 概念入门 §1）：

* **按行看（每个新特征一份配方）**：第 $1$ 行 $[W_{11}, W_{12}, W_{13}]$ 决定如何把三个旧特征调配成 `BMI-like`；第 $2$ 行用同一批原材料按另一套配方调配出 `Risk`。传统机器学习靠领域专家手工构造这类指标，神经网络则用梯度下降学习 $\mathbf{W}$ 的每一行。
* **按列看（每个原始特征的多重角色）**：$\mathbf{z} = \text{Height}\cdot\mathbf{W}_{:,1} + \text{Weight}\cdot\mathbf{W}_{:,2} + \text{Age}\cdot\mathbf{W}_{:,3}$，同一个原始特征（如 `Weight`）通过自己那一列同时把信息注入多个派生特征。

### 2. 为什么叫 “BMI-like” 而不是 “BMI”？线性混合的边界

真实的体质指数定义是**非线性的比值**：

$$\text{BMI} = \frac{\text{Weight (kg)}}{\text{Height (m)}^2}$$

单次矩阵乘法 $\mathbf{W}\mathbf{x}$（即使加上偏置 $\mathbf{b}$）只能做**加权求和**，算不出除法或平方。它最多在常见成年人身高体重附近（如 $H_0 = 1.70\text{ m},\ W_0 = 70\text{ kg}$）用切平面做**一阶泰勒近似 (First-Order Taylor Approximation)**：身高配负权重、体重配正权重、年龄配接近零的权重，所以只能叫 `BMI-like`。

多叠几层纯矩阵乘法也无济于事：$\mathbf{W}_L \cdots \mathbf{W}_2 \mathbf{W}_1 \mathbf{x}$ 仍是单一的线性混合 $\mathbf{W}_{\text{eq}}\mathbf{x}$（线性坍塌，[Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2）。**只有把线性特征混合与非线性激活函数交替堆叠，深度网络才能逐层组合出非线性的高阶特征**（Step 6 与 AI 拓展 §1 给出实测对比）。

### 3. 权重大小真的能衡量“贡献多少”吗？量纲陷阱与 Z-score 标准化

“权重 $W_{ij}$ 决定第 $j$ 个输入对第 $i$ 个输出贡献多少”有一个常被忽略的前提：**输入各列必须在同一量纲尺度上**（[Problem 8](../chapter-01-vector-foundations/08-feature-space-data-points-as-vectors.md)）。

身高约 $1.70\text{ m}$（标准差约 $0.10\text{ m}$，改用厘米则是 $170\text{ cm}$），体重约 $70\text{ kg}$（标准差约 $14\text{ kg}$）。对同一条 `BMI` 线性近似（Step 6 推导）：

* **不标准化（米 + 千克）**：身高权重约 $-28.50$，体重权重仅约 $+0.346$，看起来身高重要 $80$ 多倍；把身高改写成厘米，权重立刻缩小 $100$ 倍变成 $-0.285$。
* **按列做 Z-score 标准化后**（$\tilde{x}_j = (x_j - \mu_j)/\sigma_j$）：身高每波动 $1$ 个标准差引起 BMI 变化约 $-2.85$，体重约 $+4.84$，同尺度下反而是**体重对 BMI 波动的贡献更大**。

特征之间高度相关（多重共线性，[Problem 19](../chapter-02-dot-product/19-zero-dot-product-orthogonal-inputs.md)）时，同一个组合有多种等价分摊方式，单看某个权重大小也要谨慎。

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
| “解释每个输出如何混合所有输入” | 结构上每个输出都有权重连接全部 $3$ 个输入（也可学出 $0$ 权重实现特征选择） | 分析组合结构、权重作用及训练调节机制（Step 3–5），再代入数值（Step 6） |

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

两条输出路径共享同一组原始输入，同一个特征可以服务多个下游语义：`Weight` 既推高 `BMI-like`（$W_{12} > 0$）也推高 `Risk`（$W_{22} > 0$）；`Age` 对 `BMI-like` 贡献近零（$W_{13} \approx 0$），对 `Risk` 却很大（$W_{23} > 0$）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出第一个派生特征 `BMI-like` 的混合式**

取 $\mathbf{W}$ 的第 $1$ 行与输入特征向量做点积：

$$z_{\text{BMI-like}} = W_{11}\cdot\text{Height} + W_{12}\cdot\text{Weight} + W_{13}\cdot\text{Age}$$

三个字段的信息被压进同一个标量：典型拟合中 $W_{11} < 0$（相同体重下越高越瘦）、$W_{12} > 0$（相同身高下越重 BMI 越高），形成一个反映胖瘦的线性合成指标。

**Step 2: 写出第二个派生特征 `Risk` 的混合式**

取 $\mathbf{W}$ 的第 $2$ 行与**同一组**输入做点积：

$$z_{\text{Risk}} = W_{21}\cdot\text{Height} + W_{22}\cdot\text{Weight} + W_{23}\cdot\text{Age}$$

第 $2$ 行的权重完全不同，因此能从相同的三个字段里提炼出另一种信息（如把体重和年龄加权合并为健康风险分）。

**Step 3: 理解“加权组合所有输入”的结构与稀疏特例**

全连接矩阵乘法里，每个输出特征在结构上都有连接全部输入的通路：单看 `Weight = 84 kg` 无法判断是否超重，必须与 `Height` 组合才有身体比例意义。

但“连着所有输入”不代表训练后每个权重都非零：`Age` 与体质指数无关，拟合 `BMI-like` 时训练或 L1 正则化可以把 $W_{13}$ 学成接近 $0$（[Problem 9](../chapter-01-vector-foundations/09-comparing-l1-and-l2-norms.md)），自动忽略无关特征。

**Step 4: 权重正负号与大小如何控制混合方式**

* **正负号决定作用方向**：正权重让两个特征同向叠加，负权重构成差值或抵消项（如 `BMI-like` 中用正权重的 `Weight` 抵消负权重的 `Height`）。
* **大小决定话语权，前提是先标准化**：各列做过 Z-score 标准化后，$\lvert W_{ij}\rvert$ 越大，该输入每变化 $1$ 个标准差对输出的影响越强；原始特征上的权重大小受单位选择扭曲（概念入门 §3）。

**Step 5: 训练如何自动学会最有用的特征组合**

初始化时 $\mathbf{W}$ 是随机的，$\mathbf{z}$ 没有业务意义。训练时模型用 $\mathbf{z}$ 预测下游目标、计算损失 $L$，反向传播得到 $\nabla_{\mathbf{W}}L = \boldsymbol{\delta}\mathbf{x}^T$（[Problem 40](./40-trace-single-output-neuron-back-to-inputs.md)），再用梯度下降微调 $\mathbf{W}$，从而不靠手写特征工程，就把有用组合的权重放大、无关特征的权重压向零。

**Step 6（补充）: 具体数值实例——Z-score 标准化混合与非线性边界**

取成年人常见均值与标准差：$\text{Height} \sim (1.70\text{ m},\ 0.10\text{ m})$、$\text{Weight} \sim (70\text{ kg},\ 14\text{ kg})$、$\text{Age} \sim (40\text{ yr},\ 12\text{ yr})$。

* **第 $1$ 行（`BMI-like`）来自一阶泰勒展开**：把 $\text{BMI} = \text{Weight}/\text{Height}^2$ 在均值点展开（此时 $\text{BMI}_0 = 70/1.70^2 \approx 24.22$），两个偏导数为 $\partial\text{BMI}/\partial H = -2W_0/H_0^3 \approx -28.50$、$\partial\text{BMI}/\partial W = 1/H_0^2 \approx 0.346$。换到标准化输入 $\tilde{\mathbf{x}}$ 时再乘以各自的标准差：$-28.50 \times 0.10 \approx -2.85$，$0.346 \times 14 \approx 4.84$；BMI 与年龄无关，所以第 $3$ 个权重为 $0$。
* **第 $2$ 行（`Risk`）是示意值**：风险得分没有公认的公式，$[-0.80,\ 2.10,\ 3.20]$ 只是为演示而设定的一组权重（体重、年龄越大风险越高）。

合起来得到权重矩阵：

$$\mathbf{W}_{\text{std}} = \begin{bmatrix} -2.85 & 4.84 & 0.00 \\ -0.80 & 2.10 & 3.20 \end{bmatrix}$$

对比两位个体的线性特征混合结果：

* **接近中心样本**：身高 $1.80\text{ m}$、体重 $84\text{ kg}$、年龄 $52$ 岁，标准化后 $\tilde{\mathbf{x}}_1 = [1, 1, 1]^T$：
  $$\mathbf{z}_1 = \mathbf{W}_{\text{std}}\tilde{\mathbf{x}}_1 = \begin{bmatrix} -2.85(1) + 4.84(1) + 0.00(1) \\ -0.80(1) + 2.10(1) + 3.20(1) \end{bmatrix} = \begin{bmatrix} 1.99 \\ 4.50 \end{bmatrix}$$
  第 $1$ 个分量加上中心基准，得线性预测 $\text{BMI-like} = 24.22 + 1.99 = 26.21$，与真实非线性值 $84 / 1.80^2 \approx 25.93$ 十分接近。
* **偏离中心较远样本**：身高 $1.50\text{ m}$、体重 $98\text{ kg}$、年龄 $40$ 岁，标准化后 $\tilde{\mathbf{x}}_2 = [-2, 2, 0]^T$：
  $$\mathbf{z}_2 = \mathbf{W}_{\text{std}}\tilde{\mathbf{x}}_2 = \begin{bmatrix} -2.85(-2) + 4.84(2) + 0 \\ -0.80(-2) + 2.10(2) + 0 \end{bmatrix} = \begin{bmatrix} 15.38 \\ 5.80 \end{bmatrix}$$
  此时线性估计 $24.22 + 15.38 = 39.60$ 与真实值 $98 / 1.50^2 \approx 43.56$ 相差近 $4$：**单次线性特征混合只能贴合局部切平面，学不出除法与平方曲面**。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 深度网络如何真正“逐层抽象”：特征混合 + 非线性激活的交替

用 §3 代码中的 $500$ 名合成样本拟合真实 $\text{BMI} = \text{Weight}/\text{Height}^2$：

| 模型结构 | 隐藏层行为 | 拟合 $\text{BMI} = \text{Weight}/\text{Height}^2$ 的 MSE | 原因 |
| --- | --- | --- | --- |
| 1 层线性层 `3 -> 1` | 单次特征混合 | $0.4420$ | 只能拟合一个超平面 |
| 2 层纯线性 `3 -> 16 -> 1`（无激活函数） | 两次矩阵乘法连乘 | **$0.4420$**（丝毫未降） | 线性坍塌：两层等价于一层（[Problem 42](./42-compute-output-shape-after-two-layer-multiplications.md) 概念入门 §2） |
| 2 层 MLP `3 -> 16 -> 1`（中间加 `ReLU`） | 特征混合 → 折弯截断 → 再混合 | **$0.0283$**（误差降约 $15\times$） | 第 1 层混合出多个局部超平面边界，ReLU 折叠出分段线性曲面，第 2 层再把各折片混合拼出 $\text{Weight}/\text{Height}^2$ 的弯曲形状 |

矩阵乘法负责线性特征混合，非线性激活函数负责把空间折弯，两者交替才构成逐层抽象。

### 2. 两类混合算子：特征/通道混合 vs. 空间/词元混合

不少现代架构把**特征混合（Channel / Feature Mixing）**和**位置混合（Spatial / Token Mixing）**交给两类不同的算子；但这不是普遍规律，普通的 $3\times 3$ 卷积就在一次运算里同时混合通道与相邻位置。拆开的典型例子：

| 架构 | 哪一步是本文讲的“特征混合”？ | 这一步作用在什么维度上？ | 与之配对的“位置/上下文混合” |
| --- | --- | --- | --- |
| **标准 MLP** | 每一层全连接 `X @ W.T + b` | 样本内的 $d_{\text{in}} \to d_{\text{out}}$ 特征通道 | 无（各样本独立） |
| **CNN $1\times 1$ 卷积** | 逐像素点卷积（Pointwise Conv） | 对每个像素 $(h, w)$ 的 $C_{\text{in}}$ 维通道做矩阵乘，生成 $C_{\text{out}}$ 个新特征通道 | 深度卷积 (Depthwise Conv)：每个通道单独在 $3\times 3$ 邻域内混合像素（深度可分离卷积 = 深度卷积 + $1\times 1$ 卷积） |
| **Transformer** | 前馈网络 FFN（$\mathbf{W}_{\text{up}} \to \sigma \to \mathbf{W}_{\text{down}}$）与多头输出投影 $\mathbf{W}_O$（[Problem 30](../chapter-02-dot-product/30-multi-head-dot-product-simplified.md)） | 对每个 token 各自内部的 $d_{\text{model}}$ 维通道做混合与重编码 | 自注意力 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})\mathbf{V}$（在序列各 token 之间混合信息） |
| **MLP-Mixer** | Channel-Mixing MLP | 沿通道轴 $C$ 做矩阵乘法 | Token-Mixing MLP（先转置，沿词元轴 $T$ 做矩阵乘法） |

Transformer 每一层里，自注意力先把上下文信息聚到当前 token 的通道向量中，FFN 再升维混合（如 $d \to 4d \to d$）把它重组成新的表示。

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
print("Raw weights (H, W, A, b):", np.round(w_raw, 3).tolist())
# [-28.692, 0.353, -0.002, 48.602]

# Z-score 标准化后：真实波动下 Weight 的贡献其实更大，Age 权重接近 0
X_std = (X_raw - X_raw.mean(axis=0)) / X_raw.std(axis=0)
X_std_aug = np.column_stack([X_std, np.ones(len(X_std))])
w_std, *_ = np.linalg.lstsq(X_std_aug, y_bmi, rcond=None)
print("Std weights (H, W, A, b):", np.round(w_std, 3).tolist())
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

* **按未标准化的 $\lvert W_{ij}\rvert$ 比较贡献**：原始权重受单位支配，米换厘米就差 $100$ 倍（概念入门 §3）。
* **以为多层矩阵乘法就能学会任意抽象特征**：没有非线性激活时多层会坍塌成一层，连 XOR 这样的非线性关系也表示不了（AI 拓展 §1）。
* **以为“混合所有输入”意味着所有权重都非零**：无关输入的权重可以被训练或稀疏正则化压到接近 $0$（Step 3）。
* **以为 CNN 的 $1\times 1$ 卷积没有作用**：它不混合空间邻居，但对每个像素做完整的跨通道矩阵乘法 $\mathbf{W}\mathbf{x}$，ResNet 瓶颈块等结构正是用它做升降维的通道混合。

---

> **核心要点 (Key Takeaway)**:  
> **矩阵乘法 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 用 $\mathbf{W}$ 的每一行作为“配方”，把旧特征 $[\text{Height},\ \text{Weight},\ \text{Age}]^T$ 加权混合成新特征 $[\text{BMI-like},\ \text{Risk}]^T$；在均值点泰勒展开（标准化输入），`BMI-like` 的配方约为 $[-2.85,\ 4.84,\ 0]$，它在 $(1.80\text{ m}, 84\text{ kg})$ 处估得 $26.21$（真实 $25.93$），在 $(1.50\text{ m}, 98\text{ kg})$ 处估得 $39.60$（真实 $43.56$）。**
>
> 两条边界：未按列标准化时 $\lvert W_{ij}\rvert$ 受量纲支配，不能直接比较贡献（标准化后反而体重的影响更大）；线性混合只贴合局部切平面，多叠几层也会坍塌，必须与 ReLU、GELU 等非线性激活交替（本文实验中拟合 $\text{Weight}/\text{Height}^2$ 的 MSE 从 $0.4420$ 降到 $0.0283$）。
