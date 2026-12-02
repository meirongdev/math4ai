# 第 4 章术语表 (Chapter 4 Glossary)

收录第 4 章首次系统讲解的术语、符号与易混淆概念。每条只给出一两句定义，推导与例子见“出处”中的文章。全连接层、偏置、仿射变换、线性坍塌、超平面等在第 1 章已经出现的术语，见 [第 1 章术语表](../chapter-01-vector-foundations/GLOSSARY.md)；GEMV/GEMM、置换等变等在第 2 章已经出现的术语，见 [第 2 章术语表](../chapter-02-dot-product/GLOSSARY.md)；零空间、完全二分图、权重绑定等在第 3 章已经出现的术语，见 [第 3 章术语表](../chapter-03-matrix-multiplication/GLOSSARY.md)；使用说明与翻译约定见 [术语表索引](../GLOSSARY.md)。

> **状态**：编写中，术语随本章文章陆续加入。

* [符号速查 (Notation Quick Reference)](#符号速查-notation-quick-reference)
* [线性层 (Linear Layers)](#线性层-linear-layers)
* [易混淆概念对照 (Commonly Confused Pairs)](#易混淆概念对照-commonly-confused-pairs)
* [保留英文的术语 (Terms Kept in English)](#保留英文的术语-terms-kept-in-english)

---

## 符号速查 (Notation Quick Reference)

| 符号 | 含义 | 出处 |
| --- | --- | --- |
| $n_{\text{in}},\ n_{\text{out}}$ | 线性层的输入维度与输出维度（输出神经元数） | [P46][p46] |
| $P = n_{\text{in}}n_{\text{out}} + n_{\text{out}}$ | 带偏置线性层的参数量，等于 $n_{\text{out}}(n_{\text{in}} + 1)$ | [P46][p46] |
| $C \approx 6PD$ | 训练总计算量（FLOPs）的估算：$P$ 个参数，$D$ 个训练 token | [P46][p46] |
| $\partial\mathbf{z}/\partial\mathbf{x} = \mathbf{W}$ | 线性层输出对输入的雅可比矩阵，对任意改变量 $\Delta\mathbf{x}$ 精确成立 | [P47][p47] |
| $\mathbf{x}_0 = -b\,\mathbf{w}/\lVert\mathbf{w}\rVert^2$ | 决策边界上离原点最近的点，原点到边界的距离为 $\lvert b\rvert/\lVert\mathbf{w}\rVert$ | [P48][p48] |
| $r(m + n - r)$ | 秩不超过 $r$ 的 $m \times n$ 矩阵的自由度；$3 \to 2 \to 3$ 的两层合并后为 $2 \times 4 = 8$ | [P49][p49] |
| $12d^2 + 13d$ | GPT-2 风格 Transformer 块的参数量（$d$ 为隐藏维度），其中 $d^2$ 项全部来自线性层 | [P50][p50] |

## 线性层 (Linear Layers)

| 术语 | 定义 | 出处 |
| --- | --- | --- |
| 偏置节点 (Bias Node) | 连线图中恒输出 $1$ 的源节点，它连向 $z_i$ 的边的权重就是偏置 $b_i$。 | [P46][p46] |
| 优化器状态 (Optimizer States) | 优化器为每个参数额外保存的量，如 Adam 的一阶矩 $m$ 与二阶矩 $v$。 | [P46][p46] |
| 混合精度训练 (Mixed-Precision Training) | 前向与反向用 BF16/FP16，参数更新在 FP32 主副本上做；配 Adam 时每个参数约占 $16$ 字节。 | [P46][p46] |
| 有效自由度 (Effective Degrees of Freedom) | 真正能改变模型预测的独立参数个数；二分类的两个 logit 共 $8$ 个参数，只有 $4$ 个有效。 | [P46][p46], [P49][p49] |
| 分段线性 (Piecewise Linear) | 在若干区域内各自是线性（仿射）的函数。ReLU 层在各 $z_i$ 不变号的区域内线性，跨区域时雅可比改变。 | [P47][p47] |
| 先验偏置初始化 (Prior Bias Initialization) | 把输出层偏置设为 $\ln\big(\pi/(1-\pi)\big)$，使初始预测等于正类比例 $\pi$，初始损失降到先验的熵。 | [P48][p48] |
| 左零向量 (Left Null Vector) | 满足 $\mathbf{u}^T\mathbf{W} = \mathbf{0}^T$ 的非零向量；仿射层的输出总满足 $\mathbf{u}\cdot\mathbf{z} = \mathbf{u}\cdot\mathbf{b}$，落在一个固定平面上。 | [P49][p49] |
| 深度线性网络 (Deep Linear Network) | 层间没有非线性的多层线性网络；表达的函数与单层相同或更受限，训练动力学却不同。 | [P49][p49] |
| 鞍点 (Saddle Point) | 梯度为零、但沿某些方向上升沿另一些方向下降的点（Hessian 特征值有正有负），如 $\tfrac{1}{2}(w_1w_2 - 1)^2$ 的原点。 | [P49][p49] |
| 参数清单 (Parameter Inventory) | 按参数张量逐行列出名字、形状与元素个数，求和得到总参数量；共享的张量只计一次。 | [P50][p50] |
| 热图 (Heatmap) | 用颜色表示矩阵每个元素正负与大小的图；权重热图的行是输出神经元、列是输入特征。 | [P51][p51] |
| 发散色图 (Diverging Colormap) | 中心为白色、两侧分别加深成两种颜色的色图；画权重时上下限须关于 $0$ 对称，白色才代表 $0$。 | [P51][p51] |
| 隐藏单元的置换对称性 (Permutation Symmetry of Hidden Units) | 同时置换第一层权重的行、偏置与下一层权重的列，网络输出不变；$h$ 个隐藏单元有 $h!$ 种等价排列。 | [P51][p51] |

## 易混淆概念对照 (Commonly Confused Pairs)

| 易混项 | 区别 | 出处 |
| --- | --- | --- |
| 线性层 vs. 线性变换 vs. 线性模型 | 线性层是网络中计算 $\mathbf{W}\mathbf{x}+\mathbf{b}$ 的一层，带偏置时是仿射变换；线性变换是 $\mathbf{x}\mapsto\mathbf{W}\mathbf{x}$；线性模型是用仿射函数做预测的整个模型。 | [P46][p46] |
| 推理显存 vs. 训练显存 | 推理只存权重（$P \times$ 每个参数的字节数）；训练还要存梯度、优化器状态与激活，混合精度 Adam 不计激活就约 $16$ 字节/参数。 | [P46][p46] |
| 线性层的雅可比 vs. ReLU 层的雅可比 | 线性层的 $\partial\mathbf{z}/\partial\mathbf{x} = \mathbf{W}$ 处处相同；ReLU 层为 $\operatorname{diag}(\mathbf{1}[\mathbf{z} > 0])\,\mathbf{W}$，只在各 $z_i$ 不变号的区域内成立。 | [P47][p47] |
| `nn.Linear` 的输出 vs. Keras `Dense(activation=...)` 的输出 | 前者总是预激活值 $\mathbf{z}$；后者在 `activation` 不为空时已经过激活函数，输出 $\mathbf{a}$。 | [P47][p47] |
| 沿坐标轴的平移 vs. 沿法向的距离 | 偏置 $b$ 使边界沿第 $j$ 个坐标轴移动 $\lvert b/w_j\rvert$，沿法向只移动 $\lvert b\rvert/\lVert\mathbf{w}\rVert$；本题分别为 $1$ 与 $1/\sqrt{2}$。 | [P48][p48] |
| 函数等价 vs. 训练等价 | 无激活的多层与单层表达同一类函数，但损失在参数空间中非凸、有鞍点，梯度下降的过程不同。 | [P49][p49] |
| Dropout、推理 BatchNorm vs. 激活、归一化、门控 | 前两者对输入是线性（仿射）的，夹在两层之间挡不住线性坍塌；后三者是非线性的，能打断坍塌。 | [P49][p49] |
| 可学习的位置嵌入 vs. 正弦位置编码、RoPE | 前者是 $T \times d$ 的参数矩阵，计入参数量；后两者按公式计算，没有参数。 | [P50][p50] |
| 权重 $W_{ij}$ vs. 贡献 $W_{ij}x_j$ | 前者是灵敏度 $\partial z_i/\partial x_j$，与样本无关；后者是某个样本上的实际贡献，正负还取决于 $x_j$。 | [P51][p51] |
| 发散色图 vs. 顺序色图 | 发散色图以 $0$ 为白色、正负各用一种颜色，适合权重；顺序色图（如 viridis）亮度单调变化，适合非负数据。 | [P51][p51] |
| 初始权重 vs. 学到的权重 | 前者是训练前的随机抽样，热图没有结构；后者是训练更新后的值。画二者之差 $\Delta\mathbf{W}$，只看训练改了什么。 | [P51][p51] |
| 权重热图 vs. 注意力热图 | 前者画训练后固定的参数 $\mathbf{W}$，与输入无关；后者画注意力权重 $\operatorname{Softmax}(\mathbf{Q}\mathbf{K}^T/\sqrt{d_k})$，是每个输入现算的激活值。 | [P51][p51] |

## 保留英文的术语 (Terms Kept in English)

| 术语 | 含义 | 出处 |
| --- | --- | --- |
| Adam | 为每个参数维护梯度的滑动平均 $m$ 与梯度平方的滑动平均 $v$，按 $m/\sqrt{v}$ 调整步长的优化器。 | [P46][p46] |
| buffer | PyTorch 中随模型保存、但不由梯度更新的张量，如 BatchNorm 的 `running_mean`；不计入 `parameters()`。 | [P46][p46] |
| BF16 (bfloat16) | 16 位浮点格式：指数位与 FP32 相同，只有 8 位有效二进制位（约 2–3 位十进制有效数字）。 | [P46][p46], [P47][p47] |
| addmm | PyTorch 中计算 $\beta\mathbf{C} + \alpha\mathbf{A}\mathbf{B}$ 的算子；`nn.Linear` 对二维输入用它在同一次 GEMM 中加上偏置。 | [P47][p47] |
| Gradient × Input | 用 $\frac{\partial y}{\partial x_j}\,x_j$ 衡量输入 $j$ 对输出的贡献；线性层中就是 $W_{ij}x_j$，深层网络中随输入变化（显著性图）。 | [P51][p51] |

[p46]: ./46-design-a-linear-layer-3-inputs-2-outputs.md
[p47]: ./47-compute-pre-activation-output-z-wx-plus-b.md
[p48]: ./48-add-bias-term-to-a-linear-layer.md
[p49]: ./49-stack-two-linear-layers.md
[p50]: ./50-count-total-parameters-in-a-linear-layer.md
[p51]: ./51-visualize-weight-matrix-as-a-heatmap.md
