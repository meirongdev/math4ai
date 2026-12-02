# 手算核对线性层输出：中间量验算与静默 Bug 排查 (Verify Linear Layer Output by Hand: Intermediate Cross-Checks and Silent-Bug Debugging)

[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) 在 $3 \to 2$ 线性层上介绍了乘积表与校验和。本题回到一个 $2 \times 2$ 方阵线性层，专门针对**排错与核对 (Debugging & Verification)** 走完从分步手算、中间结果独立复核到线上模型排障的完整闭环。

为什么方阵层特别需要独立验算？因为对 $2 \times 2$（乃至大模型里常见的 $4096 \times 4096$）方阵线性层来说，权重忘记转置、偏置漏加载、输入特征顺序颠倒，形状全都合法，框架不会抛出任何维度异常，只会静默吐出另一组数字。学会用独立路径核对每一步中间量，并把这套思路变成大矩阵也能用的**基向量探针**，是定位这类静默 Bug 最直接的手段。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么才算真正的“逐步验算”：换一条计算路径

把同一行点积原样重算第二遍，很容易在同一个负负得正处再错一次。可靠的验算应当换一条代数等价但步骤不同的路径：

* **分阶段列和校验**：不仅在最终 $\mathbf{z}$ 上核对（[Problem 47](./47-compute-pre-activation-output-z-wx-plus-b.md) Step 7），还在加偏置之前的中间量 $\mathbf{u} = \mathbf{W}\mathbf{x}$ 上先核对一次 $(\mathbf{1}^T\mathbf{W})\mathbf{x} = \mathbf{1}^T\mathbf{u}$（[Problem 31](../chapter-03-matrix-multiplication/31-multiply-2x2-matrices.md) Step 8）——若 $\mathbf{z}$ 不对但 $\mathbf{u}$ 过了校验，立刻能把错锁定在加偏置那一步；
* **逆矩阵回代（方阵可逆时）**：当 $\det(\mathbf{W}) \ne 0$ 时，把算出的 $\mathbf{z}$ 代回 $\mathbf{W}^{-1}(\mathbf{z} - \mathbf{b})$，看能否精确还原回输入 $\mathbf{x}$（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §3）。

### 2. 零算术探测任意维度的线性层：全零探针与标准基探针

手算 $2 \times 2$ 很容易，遇到 $4096 \times 4096$ 的层又该怎样手工核对权重有没有装错？利用线性层对特殊输入的响应，一次乘法都不用算就能读出内部参数：

1. **全零探针 $\mathbf{x} = \mathbf{0}$**：$f(\mathbf{0}) = \mathbf{W}\mathbf{0} + \mathbf{b} = \mathbf{b}$（[Problem 37](../chapter-03-matrix-multiplication/37-matrix-times-a-zero-vector.md) 概念入门 §2），直接读出层内实际生效的偏置；
2. **标准基探针 $\mathbf{x} = \hat{\mathbf{e}}_j$**（第 $j$ 位为 $1$、其余为 $0$）：$f(\hat{\mathbf{e}}_j) - f(\mathbf{0}) = \mathbf{W}\hat{\mathbf{e}}_j = \mathbf{W}_{:,j}$，直接抽出权重矩阵的第 $j$ **列**——如果返回的是预期的第 $j$ **行**，当场就能抓获转置 Bug。

---

## 数学符号说明 (Notation)

- **权重矩阵与偏置 (Weight Matrix & Bias)**: $\mathbf{W} \in \mathbb{R}^{2 \times 2}$，$\mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **输入、乘法中间量与输出**: $\mathbf{x} \in \mathbb{R}^{2 \times 1}$，$\mathbf{u} = \mathbf{W}\mathbf{x} \in \mathbb{R}^{2 \times 1}$，$\mathbf{z} = \mathbf{u} + \mathbf{b} \in \mathbb{R}^{2 \times 1}$
- **全 1 向量与标准基探针**: $\mathbf{1} = [1, 1]^T$；$\hat{\mathbf{e}}_1 = [1, 0]^T$，$\hat{\mathbf{e}}_2 = [0, 1]^T$

---

## 实践练习 (Problem 60)

### 手算核对线性层的输出 (Verify Linear Layer Output by Hand)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过分步追踪与独立交叉核对排查线性层错误 (Manual Step-by-Step Verification of a Layer's Output for Debugging)

#### 问题描述 (Problem Statement)

给定权重矩阵 $\mathbf{W} = \begin{bmatrix} 0.3 & 0.5 \\ 0.7 & -0.2 \end{bmatrix}$、偏置向量 $\mathbf{b} = [0.1, -0.3]^T$ 与输入向量 $\mathbf{x} = [1, -2]^T$，分步计算 $\mathbf{z} = \mathbf{W}\mathbf{x} + \mathbf{b}$，并对中间结果与最终输出做独立验算。

#### 给定数值 (Given Values)

$$\mathbf{W} = \begin{bmatrix} 0.3 & 0.5 \\ 0.7 & -0.2 \end{bmatrix}, \qquad \mathbf{b} = \begin{bmatrix} 0.1 \\ -0.3 \end{bmatrix}, \qquad \mathbf{x} = \begin{bmatrix} 1 \\ -2 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的要求 | 数学操作 | 对应步骤 |
| --- | --- | --- |
| “分步计算 $\mathbf{W}\mathbf{x}$” | 逐行与 $\mathbf{x}$ 做点积得到中间向量 $\mathbf{u}$ | Step 1–3 |
| “加上偏置得到 $\mathbf{z}$” | 逐分量计算 $z_i = u_i + b_i$ | Step 4–6 |
| “核对每一个中间结果” | 列视角、分阶段校验和与逆矩阵回代 | Step 7 |

#### 分步计算与校验工作表 (Verification Worksheet Diagram)

```text
             x1 = 1     x2 = -2      u = Wx       bias b      z = u + b
          +----------+----------+------------+------------+------------+
  row 1   |  0.3(1)  |  0.5(-2) |            |            |            |
          |   0.3    |  -1.0    |    -0.7    |    0.1     |    -0.6    |
          +----------+----------+------------+------------+------------+
  row 2   |  0.7(1)  | -0.2(-2) |            |            |            |
          |   0.7    |   0.4    |     1.1    |   -0.3     |     0.8    |
          +----------+----------+------------+------------+------------+
  check   |   1.0    |  -0.6    |     0.4    |   -0.2     |     0.2    |
          +----------+----------+------------+------------+------------+
```

* 横向看 `row 1`、`row 2`：先横向相加前两格得到 `u = Wx`，再加上 `bias b` 得到 `z`；
* 纵向看底部的 `check` 行：先验证中间量 $1.0 + (-0.6) = 0.4 = -0.7 + 1.1$，再验证终值 $0.4 + (-0.2) = 0.2 = -0.6 + 0.8$。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 计算 $\mathbf{W}\mathbf{x}$ 的第 1 行**

$$u_1 = (0.3)(1) + (0.5)(-2) = 0.3 - 1.0 = -0.7$$

**Step 2: 计算 $\mathbf{W}\mathbf{x}$ 的第 2 行**

$$u_2 = (0.7)(1) + (-0.2)(-2) = 0.7 + 0.4 = 1.1$$

注意第二项 $(-0.2)(-2) = +0.4$，负负得正。

**Step 3: 汇总乘法中间向量 $\mathbf{u} = \mathbf{W}\mathbf{x}$**

$$\mathbf{u} = \begin{bmatrix} -0.7 \\ 1.1 \end{bmatrix}$$

**Step 4: 给第 1 个分量加上偏置 $b_1$**

$$z_1 = u_1 + b_1 = -0.7 + 0.1 = -0.6$$

**Step 5: 给第 2 个分量加上偏置 $b_2$**

$$z_2 = u_2 + b_2 = 1.1 + (-0.3) = 0.8$$

**Step 6: 写出最终输出**

$$\mathbf{z} = \begin{bmatrix} -0.6 \\ 0.8 \end{bmatrix}$$

**Step 7（补充）: 三重独立核对（中间量与终值）**

1. **列视角核对 $\mathbf{u}$**（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §1）：
   $$1\begin{bmatrix} 0.3 \\ 0.7 \end{bmatrix} + (-2)\begin{bmatrix} 0.5 \\ -0.2 \end{bmatrix} = \begin{bmatrix} 0.3 \\ 0.7 \end{bmatrix} + \begin{bmatrix} -1.0 \\ 0.4 \end{bmatrix} = \begin{bmatrix} -0.7 \\ 1.1 \end{bmatrix} = \mathbf{u} \;\checkmark$$
2. **两阶段校验和**：$\mathbf{W}$ 的列和为 $\mathbf{1}^T\mathbf{W} = [0.3 + 0.7,\ 0.5 - 0.2] = [1.0,\ 0.3]$。
   * 核对中间量 $\mathbf{u}$：$[1.0, 0.3]\cdot[1, -2]^T = 1.0 - 0.6 = 0.4$，而 $u_1 + u_2 = -0.7 + 1.1 = 0.4$ ✓；
   * 核对最终值 $\mathbf{z}$：$0.4 + (b_1 + b_2) = 0.4 + (0.1 - 0.3) = 0.2$，而 $z_1 + z_2 = -0.6 + 0.8 = 0.2$ ✓。
3. **逆矩阵回代核对**：$\det(\mathbf{W}) = (0.3)(-0.2) - (0.5)(0.7) = -0.06 - 0.35 = -0.41 \ne 0$，由二阶伴随公式还原输入：
   $$\mathbf{W}^{-1}(\mathbf{z} - \mathbf{b}) = -\frac{1}{0.41}\begin{bmatrix} -0.2 & -0.5 \\ -0.7 & 0.3 \end{bmatrix}\begin{bmatrix} -0.7 \\ 1.1 \end{bmatrix} = -\frac{1}{0.41}\begin{bmatrix} 0.14 - 0.55 \\ 0.49 + 0.33 \end{bmatrix} = -\frac{1}{0.41}\begin{bmatrix} -0.41 \\ 0.82 \end{bmatrix} = \begin{bmatrix} 1 \\ -2 \end{bmatrix} = \mathbf{x} \;\checkmark$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 方阵层最隐蔽的四类静默 Bug 与数值指纹

本题 $\mathbf{W}$ 是 $2 \times 2$ 非对称方阵，下面四种常见实现错误**都不会触发维度报错**，但在 $\mathbf{x} = [1, -2]^T$ 上会留下截然不同的输出指纹：

| Bug 类型 | 常见触发原因 | 实际算出的式子 | 在本题上的错误输出 |
| --- | --- | --- | --- |
| **转置方向反了** | 把 Keras `kernel` 直接拷进 `nn.Linear.weight` 未转置，或行样本写了 `x @ W`（[Problem 39](../chapter-03-matrix-multiplication/39-linear-layer-as-a-matrix-equation.md) AI 拓展 §1） | $\mathbf{W}^T\mathbf{x} + \mathbf{b}$ | $[-1.0,\ 0.6]^T$ |
| **偏置未生效** | `load_state_dict(..., strict=False)` 键名不匹配漏载偏置，或手写算子漏加 `b` | $\mathbf{W}\mathbf{x}$ | $[-0.7,\ 1.1]^T$ |
| **特征顺序颠倒** | 推理预处理列顺序与训练时不一致，把 $[x_1, x_2]$ 喂成 $[x_2, x_1]$ | $\mathbf{W}[-2, 1]^T + \mathbf{b}$ | $[0.0,\ -1.9]^T$ |
| **偏置重复相加** | 手写循环把 $b_i$ 加进了每一次乘法项 $\sum_j (W_{ij}x_j + b_i)$ | $\mathbf{W}\mathbf{x} + 2\mathbf{b}$ | $[-0.5,\ 0.5]^T$ |

跨框架加载一维扁平权重缓冲区（如从二进制文件读取 $6$ 个浮点数 `[1, 2, 3, 4, 5, 6]` 恢复 $2 \times 3$ 权重）还有一类更隐蔽的 **Reshape 错位 Bug**：若权重文件按行优先存成 `(2, 3)`，误写成 `buf.reshape(3, 2).T` 虽然形状也是 `(2, 3)`，矩阵却会变成 $\begin{bmatrix} 1 & 3 & 5 \\ 2 & 4 & 6 \end{bmatrix}$，元素位置全部打乱。

### 2. 面对真实大模型，怎样把“手算核对”落地成三步排障法

真实网络一层动辄 $4096 \times 4096$，不可能拿纸笔乘完 $1678$ 万个权重，工程上把本文的手算核对拆成三步：

1. **写单元测试时故意避开方阵，造一个“微缩孪生层”**：测试自定义算子或权重转换脚本时，把隐藏维缩小并取**不相等的输入输出维**（例如 $n_{\text{in}} = 3, n_{\text{out}} = 2$，永远不要设成 $2 \times 2$），先让形状错位直接报错崩溃，再拿手算值核对这 $6$ 个权重。
2. **对已加载的大模型打两发探针（零手算）**：如概念入门 §2 所示，在 `torch.no_grad()` 下喂全零向量 $\mathbf{0}$ 核对 `layer(0) == b`，再喂第 $1$ 个标准基向量 $\hat{\mathbf{e}}_1 = [1, 0, \dots, 0]$ 核对 `layer(e_1) - layer(0)` 是否等于期望权重的第 $1$ 列（在本题上，正确层返回第 $1$ 列 $[0.3, 0.7]$，转置错的层返回第 $1$ 行 $[0.3, 0.5]$，一眼分明）。
3. **逐层前向钩子定位首个分叉点，并留意硬件浮点容差**：模型整体输出不对时，用 `register_forward_hook` 抓取每一层的输出与参考实现比对，找到**第一个**超出容差的层；同时注意 Ampere 及更新架构的 NVIDIA GPU 在默认配置下可能用 TF32（$10$ 位尾数）加速 FP32 矩阵乘，相对误差在 $10^{-3}$ 量级属正常硬件行为，核对逻辑正确性时可临时关闭 TF32 或转成 FP64 比对。

### 3. 代码实现与数值细节

```python
import numpy as np

W = np.array([[0.3,  0.5],
              [0.7, -0.2]])
b = np.array([0.1, -0.3])
x = np.array([1.0, -2.0])

# Step 1-7：前向分步计算、校验和与逆矩阵回代
u = W @ x
z = u + b
print(np.round(u, 4).tolist(), np.round(z, 4).tolist())        # [-0.7, 1.1] [-0.6, 0.8]
print(round(float(W.sum(axis=0) @ x + b.sum()), 4), round(float(z.sum()), 4))  # 0.2 0.2
print(np.round(np.linalg.solve(W, z - b), 4).tolist())         # [1.0, -2.0]

# AI 拓展 §1：错用 reshape(3, 2).T 与直接 reshape(2, 3) 形状相同但元素全乱
buf = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
print(buf.reshape(2, 3).tolist(), buf.reshape(3, 2).T.tolist())
# [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]] [[1.0, 3.0, 5.0], [2.0, 4.0, 6.0]]

# AI 拓展 §2：用全零探针和标准基探针零算术抓出转置 Bug
e0, e1 = np.array([0.0, 0.0]), np.array([1.0, 0.0])
print(np.round((W @ e1 + b) - (W @ e0 + b), 4).tolist())       # [0.3, 0.7]：正确抽出第 1 列
print(np.round((W.T @ e1 + b) - (W.T @ e0 + b), 4).tolist())   # [0.3, 0.5]：暴露误用了转置
```

在 PyTorch 中加载权重时始终保持 `strict=True`（默认），并用钩子核对单层中间输出：

```python
import torch
import torch.nn as nn

layer = nn.Linear(2, 2)
state = {
    "weight": torch.tensor([[0.3, 0.5], [0.7, -0.2]]),
    "bias": torch.tensor([0.1, -0.3]),
}
layer.load_state_dict(state, strict=True)               # 键名拼错或漏项时立即报错

captured = {}
handle = layer.register_forward_hook(lambda m, inp, out: captured.setdefault("z", out.detach()))
out = layer(torch.tensor([1.0, -2.0]))
handle.remove()
print(torch.allclose(captured["z"], torch.tensor([-0.6, 0.8])))  # True
```

### 4. 常见误区 (Common Pitfalls)

* **单元测试只测方阵形状（如 `in_features = out_features = 2`）**：方阵会把缺少 `.T`、行样本与列样本混用、对称轴广播错位全部掩盖过去；测试代码的维度应永远选互不相等的数（如批大小 $2$、序列长 $3$、输入维 $5$、输出维 $4$）。
* **加载权重时随手加 `strict=False` 压制报错**：键名前缀不匹配（如多了一层 `module.`）时，`strict=False` 会让整层保留随机初始权重而不抛异常，排查时全零探针与基探针能立刻看出输出不是目标权重。
* **在 GPU 上用 `1e-7` 容差断言 FP32 大矩阵结果**：Ampere 及之后架构若开启 TF32，FP32 `Linear` 的尾数精度降为 $10$ 位，与 CPU 手算结果相差约 $10^{-3}$ 并不代表权重加载出错（AI 拓展 §2）。

---

> **核心要点 (Key Takeaway)**:  
> **对 $\mathbf{W} = \begin{bmatrix} 0.3 & 0.5 \\ 0.7 & -0.2 \end{bmatrix}$、$\mathbf{b} = [0.1, -0.3]^T$、$\mathbf{x} = [1, -2]^T$，先算 $\mathbf{u} = \mathbf{W}\mathbf{x} = [-0.7, 1.1]^T$（列和校验 $0.4$），再加偏置得 $\mathbf{z} = [-0.6, 0.8]^T$（总校验和 $0.2$，逆矩阵回代精确还原 $[1, -2]^T$）。**
>
> 真正的验算要换用列视角、分阶段校验和或逆矩阵回代等独立路径，而不是把原式重算一遍。在工程排障中，方阵层最容易隐藏转置反写（本题输出 $[-1.0, 0.6]^T$）、`reshape` 顺序错位与漏载偏置等不报错的静默 Bug；结合非方阵微缩测试、全零/标准基探针与逐层前向钩子，无需手乘大矩阵也能快速定位问题层。
