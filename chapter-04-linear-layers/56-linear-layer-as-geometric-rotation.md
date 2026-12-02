# 线性层的几何角色：二维旋转与正交变换 (Linear Layer as Geometric Rotation: 2D Rotation and Orthogonal Transforms)

[Problem 54](./54-linear-layer-without-bias-center-constraint.md) 说明不带偏置的线性层 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 始终保持原点不动；当权重矩阵 $\mathbf{W}$ 还是一个满足 $\mathbf{W}^T\mathbf{W} = \mathbf{I}$ 且 $\det(\mathbf{W}) = +1$ 的方阵时，它在几何上就对应一次**纯旋转 (Pure Rotation)**——既不改变任何向量的长度，也不改变向量之间的夹角。

本题用 $45^\circ$ 二维旋转矩阵乘三个具体向量，直观看到每个点怎样逆时针转过同一个角度，再进一步理清三件容易混在一起的几何事实：正交矩阵除了旋转（$\det = +1$）还包含反射（$\det = -1$）；一般的 $m \times n$ 线性层可以通过 SVD 分解为“旋转/反射 + 沿轴缩放/投影 + 平移”；单靠纯旋转并不能让线性不可分的数据变得可分。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 旋转矩阵两列从哪里来：看标准基向量转到哪里

在直角坐标系中，将平面上的点围绕原点**逆时针**旋转角度 $\theta$：

* 第 $1$ 个标准基向量 $\hat{\mathbf{e}}_1 = [1, 0]^T$ 转过 $\theta$ 后落在单位圆上的 $[\cos\theta,\ \sin\theta]^T$；
* 第 $2$ 个标准基向量 $\hat{\mathbf{e}}_2 = [0, 1]^T$ 原先指向 $+90^\circ$，再逆时针转过 $\theta$ 后落在 $[\cos(90^\circ + \theta),\ \sin(90^\circ + \theta)]^T = [-\sin\theta,\ \cos\theta]^T$。

由矩阵乘法的列视角，把这两列拼成矩阵就是二维旋转矩阵 $\mathbf{R}(\theta)$（与 [Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4 中 RoPE 的二维旋转块完全一致）：

$$\mathbf{R}(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix}, \qquad \mathbf{R}(\theta)\mathbf{x} = x_1\begin{bmatrix} \cos\theta \\ \sin\theta \end{bmatrix} + x_2\begin{bmatrix} -\sin\theta \\ \cos\theta \end{bmatrix}$$

### 2. 正交、保长与旋转的区别：还要看 $\det(\mathbf{W})$ 与偏置

两列单位正交（$\mathbf{R}^T\mathbf{R} = \mathbf{I}_2$）保证了线性变换保持所有向量的长度和任意两向量之间的点积与夹角（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4）：

$$\lVert\mathbf{R}\mathbf{x}\rVert^2 = \mathbf{x}^T(\mathbf{R}^T\mathbf{R})\mathbf{x} = \lVert\mathbf{x}\rVert^2, \qquad (\mathbf{R}\mathbf{x})\cdot(\mathbf{R}\mathbf{y}) = \mathbf{x}\cdot\mathbf{y}$$

但“是正交矩阵”还不足以断定“一定是旋转”：由 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$ 可推得 $\det(\mathbf{Q})^2 = 1$，所以 $\det(\mathbf{Q}) = \pm 1$：

* **$\det(\mathbf{Q}) = +1$**：保持手性（左右关系不变），在二维中就是纯旋转 $\mathbf{R}(\theta)$；
* **$\det(\mathbf{Q}) = -1$**：会翻转手性，对应**反射 (Reflection)**（例如 $\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$ 关于 $x_1$ 轴做镜像），它同样正交且保长，但不是旋转。

另外，保长 $\lVert\mathbf{W}\mathbf{x}\rVert = \lVert\mathbf{x}\rVert$ 只在**无偏置（$\mathbf{b} = \mathbf{0}$）**时成立；加上非零偏置 $\mathbf{W}\mathbf{x} + \mathbf{b}$ 后，变换保持的是两点之间的距离 $\lVert(\mathbf{W}\mathbf{x} + \mathbf{b}) - (\mathbf{W}\mathbf{y} + \mathbf{b})\rVert = \lVert\mathbf{x} - \mathbf{y}\rVert$（刚体运动），向量到原点的模长会改变。

---

## 数学符号说明 (Notation)

- **二维旋转矩阵 (2D Rotation Matrix)**: $\mathbf{W} = \mathbf{R}(45^\circ) = \begin{bmatrix} \cos 45^\circ & -\sin 45^\circ \\ \sin 45^\circ & \cos 45^\circ \end{bmatrix} \in \mathbb{R}^{2 \times 2}$
- **输入向量 (Input Vectors)**: $\mathbf{v}_1 = [2, 0]^T$，$\mathbf{v}_2 = [0, 2]^T$，$\mathbf{v}_3 = [1.5, 1]^T$
- **全象限极角函数**: $\operatorname{atan2}(y, x) \in (-\pi, \pi]$，用于计算向量相对 $+x_1$ 轴的有向角度（避免 $\arctan(y/x)$ 在 $x \le 0$ 象限出错）
- **奇异值分解 (SVD)**: $\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$（[Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）

---

## 实践练习 (Problem 56)

### 把线性层看作几何旋转 (Linear Layer as Geometric Rotation)

**难度等级**: Intermediate (中等)  
**核心概念**: 可视化权重矩阵如何旋转空间中的向量 (Visualizing How a Weight Matrix Rotates Vectors in Space)

#### 问题描述 (Problem Statement)

将二维 $45^\circ$ 旋转矩阵 $\mathbf{W} = \begin{bmatrix} \cos 45^\circ & -\sin 45^\circ \\ \sin 45^\circ & \cos 45^\circ \end{bmatrix}$ 作用到三个二维向量 $[2, 0]^T$、$[0, 2]^T$ 与 $[1.5, 1]^T$ 上，给出旋转前后的坐标位置与模长变化。

#### 给定数值 (Given Values)

$$\mathbf{W} = \mathbf{R}(45^\circ) = \begin{bmatrix} \cos 45^\circ & -\sin 45^\circ \\ \sin 45^\circ & \cos 45^\circ \end{bmatrix}, \qquad \mathbf{v}_1 = \begin{bmatrix} 2 \\ 0 \end{bmatrix}, \quad \mathbf{v}_2 = \begin{bmatrix} 0 \\ 2 \end{bmatrix}, \quad \mathbf{v}_3 = \begin{bmatrix} 1.5 \\ 1 \end{bmatrix}$$

#### 题意解读 (Reading the Problem)

| 题目中的要求 | 数学上在做什么 | 对应步骤 |
| --- | --- | --- |
| “写出 $45^\circ$ 旋转矩阵” | 代入 $\cos 45^\circ = \sin 45^\circ = \sqrt{2}/2$ 并检验正交与行列式 | Step 1 |
| “计算三个向量的旋转结果” | 分别算 $\mathbf{W}\mathbf{v}_1$、$\mathbf{W}\mathbf{v}_2$、$\mathbf{W}\mathbf{v}_3$ 及极角变化 | Step 2–4 |
| “检验长度是否保持不变” | 比较 $\lVert\mathbf{W}\mathbf{v}_i\rVert$ 与 $\lVert\mathbf{v}_i\rVert$ 及两两点积 | Step 5 |

#### 几何旋转示意图 (Geometric Rotation Diagram)

```text
                ^ x2
                B
                | C'
        B'      |       A'
          \     |     /  C
            \   |   /
              \ | /
----------------O-----------A----> x1
                |
```

* 横轴为 $x_1$（$6$ 字符代表 $1$ 单位）、纵轴为 $x_2$（$3$ 行代表 $1$ 单位），`O` 为原点；
* `/` 为 $45^\circ$ 射线、`\` 为 $135^\circ$ 射线；
* `A = [2, 0]` 逆时针转 $+45^\circ$ 到 `A' ≈ [1.414, 1.414]`；`B = [0, 2]` 逆时针转 $+45^\circ$ 到 `B' ≈ [-1.414, 1.414]`；`C = [1.5, 1]`（约 $33.69^\circ$）逆时针转 $+45^\circ$ 到 `C' ≈ [0.354, 1.768]`（约 $78.69^\circ$）。

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 写出数值矩阵 $\mathbf{W}$**

因为 $\cos 45^\circ = \sin 45^\circ = \dfrac{\sqrt{2}}{2} \approx 0.7071$（三位小数为 $0.707$）：

$$\mathbf{W} = \frac{\sqrt{2}}{2}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix} \approx \begin{bmatrix} 0.7071 & -0.7071 \\ 0.7071 & 0.7071 \end{bmatrix}$$

核对正交性与行列式：$\mathbf{W}^T\mathbf{W} = \frac{1}{2}\begin{bmatrix} 2 & 0 \\ 0 & 2 \end{bmatrix} = \mathbf{I}_2$，且 $\det(\mathbf{W}) = \frac{1}{2}(1 + 1) = +1$，确认是逆时针纯旋转。

**Step 2: 旋转水平向量 $\mathbf{v}_1 = [2, 0]^T$**

$$\mathbf{W}\mathbf{v}_1 = \frac{\sqrt{2}}{2}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 2 \\ 0 \end{bmatrix} = \begin{bmatrix} \sqrt{2} \\ \sqrt{2} \end{bmatrix} \approx \begin{bmatrix} 1.4142 \\ 1.4142 \end{bmatrix}$$

保留三位小数为 $[1.414, 1.414]^T$。向量从正 $x_1$ 轴（$0^\circ$）逆时针转到 $45^\circ$ 方向。

**Step 3: 旋转竖直向量 $\mathbf{v}_2 = [0, 2]^T$**

$$\mathbf{W}\mathbf{v}_2 = \frac{\sqrt{2}}{2}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 0 \\ 2 \end{bmatrix} = \begin{bmatrix} -\sqrt{2} \\ \sqrt{2} \end{bmatrix} \approx \begin{bmatrix} -1.4142 \\ 1.4142 \end{bmatrix}$$

保留三位小数为 $[-1.414, 1.414]^T$。用全象限 $\operatorname{atan2}(y, x)$ 检验角度：$\operatorname{atan2}(2, 0) = 90^\circ$，旋转后 $\operatorname{atan2}(\sqrt{2}, -\sqrt{2}) = 135^\circ$，恰好逆时针转了 $+45^\circ$（若误用 $\arctan(y/x)$，在 $x = 0$ 处无定义，且对 $x < 0$ 会把 $135^\circ$ 错算成 $-45^\circ$）。

**Step 4: 旋转一般向量 $\mathbf{v}_3 = [1.5, 1]^T$**

$$\mathbf{W}\mathbf{v}_3 = \frac{\sqrt{2}}{2}\begin{bmatrix} 1 & -1 \\ 1 & 1 \end{bmatrix}\begin{bmatrix} 1.5 \\ 1 \end{bmatrix} = \frac{\sqrt{2}}{2}\begin{bmatrix} 0.5 \\ 2.5 \end{bmatrix} = \begin{bmatrix} \sqrt{2}/4 \\ 5\sqrt{2}/4 \end{bmatrix} \approx \begin{bmatrix} 0.3536 \\ 1.7678 \end{bmatrix}$$

保留三位小数为 $[0.354, 1.768]^T$（用精确 $\sqrt{2}/2$ 计算四舍五入）。角度由 $\operatorname{atan2}(1, 1.5) \approx 33.69^\circ$ 变为 $\operatorname{atan2}(1.7678, 0.3536) \approx 78.69^\circ$，同样增加了 $45^\circ$。

**Step 5: 验证长度与夹角保持不变**

* $\lVert\mathbf{v}_1\rVert = 2$，$\lVert\mathbf{W}\mathbf{v}_1\rVert = \sqrt{(\sqrt{2})^2 + (\sqrt{2})^2} = 2$；
* $\lVert\mathbf{v}_2\rVert = 2$，$\lVert\mathbf{W}\mathbf{v}_2\rVert = \sqrt{(-\sqrt{2})^2 + (\sqrt{2})^2} = 2$；
* $\lVert\mathbf{v}_3\rVert = \sqrt{1.5^2 + 1^2} = \sqrt{3.25} \approx 1.8028$，$\lVert\mathbf{W}\mathbf{v}_3\rVert = \sqrt{(\sqrt{2}/4)^2 + (5\sqrt{2}/4)^2} = \sqrt{\frac{2}{16} + \frac{50}{16}} = \sqrt{3.25} \approx 1.8028$；
* 点积同样不变：$\mathbf{v}_1\cdot\mathbf{v}_3 = 2 \times 1.5 + 0 = 3.0$，$(\mathbf{W}\mathbf{v}_1)\cdot(\mathbf{W}\mathbf{v}_3) = \sqrt{2}\cdot\frac{\sqrt{2}}{4} + \sqrt{2}\cdot\frac{5\sqrt{2}}{4} = \frac{12}{4} = 3.0$。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 二维线性变换的四种基本动作与 SVD 统一

无偏置的 $2 \times 2$ 矩阵对应平面上的几何动作，可以通过**正交性**与**行列式**分成四类：

| 变换类型 | 典型矩阵 | 是否正交 ($\mathbf{W}^T\mathbf{W}=\mathbf{I}$) | $\det(\mathbf{W})$ | 改变了什么，保持了什么 |
| --- | --- | --- | --- | --- |
| **旋转 (Rotation)** | $\mathbf{R}(45^\circ)$ | 是 | $+1$ | 全体同转 $\theta$；长度、夹角与手性全不变 |
| **反射 (Reflection)** | $\begin{bmatrix} 1 & 0 \\ 0 & -1 \end{bmatrix}$ | 是 | $-1$ | 跨轴镜像翻转手性；长度与夹角不变 |
| **缩放 (Scaling)** | $\operatorname{diag}(s_1, s_2)$ | 否（除非 $\lvert s_i\rvert = 1$） | $s_1s_2$ | 沿坐标轴拉伸/压缩；一般改变长度与夹角 |
| **剪切 (Shearing)** | $\begin{bmatrix} 1 & 1 \\ 0 & 1 \end{bmatrix}$ | 否 | $+1$ | 保持面积，但改变长度（$\lVert\mathbf{v}_3\rVert$ 从 $1.8028$ 增到 $2.6926$）与夹角 |

然而真实的神经网络线性层往往**不是方阵**（$m \ne n$），而且经常带有偏置。为什么仍可以用这些基本几何动作理解任意一个线性层？答案是**奇异值分解 (SVD)**（[Problem 45](../chapter-03-matrix-multiplication/45-reconstruct-matrix-from-outer-product.md) AI 拓展 §1）：任意 $\mathbf{A} \in \mathbb{R}^{m \times n}$ 都可写成

$$\mathbf{A} = \mathbf{U}\mathbf{\Sigma}\mathbf{V}^T$$

例如把非正交的含剪切变换矩阵 $\mathbf{A} = \begin{bmatrix} 2 & 1 \\ 0 & 1 \end{bmatrix}$ 做 SVD，得到 $\mathbf{U} \approx \begin{bmatrix} 0.9732 & -0.2298 \\ 0.2298 & 0.9732 \end{bmatrix}$、$\mathbf{\Sigma} \approx \operatorname{diag}(2.2882,\ 0.8740)$、$\mathbf{V}^T \approx \begin{bmatrix} 0.8507 & 0.5257 \\ -0.5257 & 0.8507 \end{bmatrix}$，其中 $\det(\mathbf{U}) = \det(\mathbf{V}^T) = +1$。它依次做了三件事：

1. **输入旋转/反射 $\mathbf{V}^T$**：把输入坐标系旋转到主方向；
2. **沿轴缩放与维度裁剪 $\mathbf{\Sigma}$**：按奇异值拉伸或压缩各轴（当 $m < n$ 时截掉多余维度的投影，见 [Problem 53](./53-transform-4d-input-to-2d-output.md)）；
3. **输出旋转/反射 $\mathbf{U}$**：再旋进输出坐标系（如有偏置，最后整体平移 $+\,\mathbf{b}$）。

### 2. 为什么神经网络不能只靠“旋转”把数据分开

纯旋转有一个常被忽略的局限：**它本身不会提高线性可分性**。因为对任何正交矩阵 $\mathbf{Q}$，有 $(\mathbf{w}'\cdot\mathbf{Q}\mathbf{x} + b) = (\mathbf{Q}^T\mathbf{w}')\cdot\mathbf{x} + b$——如果数据转完之后能被一条直线分开，那转之前本来就能被另一条直线分开；转之前分不开的（如 XOR），转完也依然分不开。神经网络之所以能从混乱数据里分出边界，靠的是缩放与维度投影配合偏置及非线性激活去**折叠和拉开**空间（[Problem 34](../chapter-03-matrix-multiplication/34-layer-wise-matrix-transform-of-input.md) 概念入门 §3）。

那么纯旋转和正交矩阵在深度学习里有什么用？主要有三类场景：

* **稳定深层传播与初始化**：在深层或循环结构里限制矩阵奇异值接近 $1$，避免连乘时信号爆炸或消失（如 `torch.nn.init.orthogonal_` 与正交参数化 `torch.nn.utils.parametrizations.orthogonal`，[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4）；
* **只改变相对角度、不改变特征模长**：如注意力里的旋转位置编码 RoPE，通过二维旋转块让 Query 与 Key 的点积只依赖相对位置差（[Problem 13](../chapter-01-vector-foundations/13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4）；
* **可逆生成模型与特征对齐**：正交矩阵的逆就是转置（$\mathbf{Q}^{-1} = \mathbf{Q}^T$），在可逆网络和跨空间对齐（如正交 Procrustes 问题）里计算与求逆几乎零成本。

### 3. 代码实现与数值细节

```python
import numpy as np

theta = np.deg2rad(45.0)
W = np.array([[np.cos(theta), -np.sin(theta)],
              [np.sin(theta),  np.cos(theta)]])
V = np.array([[2.0, 0.0],
              [0.0, 2.0],
              [1.5, 1.0]])                     # 每行是一个二维向量

# Step 1-5：批量旋转与长度/角度核对
Z = V @ W.T
angles_in = np.rad2deg(np.arctan2(V[:, 1], V[:, 0]))
angles_out = np.rad2deg(np.arctan2(Z[:, 1], Z[:, 0]))
print(np.round(Z, 4).tolist())                 # [[1.4142, 1.4142], [-1.4142, 1.4142], [0.3536, 1.7678]]
print(np.round(angles_out - angles_in, 2).tolist())        # [45.0, 45.0, 45.0]
print(np.allclose(np.linalg.norm(Z, axis=1), np.linalg.norm(V, axis=1)))  # True

# AI 拓展 §1：含剪切的非正交矩阵通过 SVD 分解成 旋转 * 缩放 * 旋转
A = np.array([[2.0, 1.0], [0.0, 1.0]])
U, Sigma, Vt = np.linalg.svd(A)
print(round(float(np.linalg.det(U)), 4), np.round(Sigma, 4).tolist(), round(float(np.linalg.det(Vt)), 4))
# 1.0 [2.2882, 0.874] 1.0
```

在 PyTorch 中，用 `nn.Linear(2, 2, bias=False)` 并施加正交参数化来限制一层只做正交变换（初始化时用 `orthogonal_`）：

```python
import torch
import torch.nn as nn
from torch.nn.utils.parametrizations import orthogonal

rot_layer = orthogonal(nn.Linear(2, 2, bias=False))   # 参数化保证 weight^T @ weight == I
with torch.no_grad():
    rot_layer.weight = torch.tensor([[0.70710678, -0.70710678],
                                     [0.70710678,  0.70710678]])
v = torch.tensor([[2.0, 0.0], [0.0, 2.0], [1.5, 1.0]])
print(rot_layer(v))
```

### 4. 常见误区 (Common Pitfalls)

* **把“正交矩阵”直接当成“旋转矩阵”**：所有旋转矩阵都满足 $\mathbf{Q}^T\mathbf{Q} = \mathbf{I}$，但反过来正交矩阵还包含 $\det = -1$ 的反射矩阵；二者都保长、保夹角，但只有 $\det = +1$ 才是纯旋转（概念入门 §2）。
* **用 $\arctan(y/x)$ 来验证旋转前后的角度**：$\arctan(y/x)$ 无法区分第二、四象限且在 $x = 0$ 处无定义，会把 $[-1.414, 1.414]^T$ 算成 $-45^\circ$ 而不是 $135^\circ$；工程与验算应使用 `atan2(y, x)`（Step 3）。
* **以为“所有线性层都是旋转、反射、缩放、剪切”**：这只覆盖了无偏置的方阵线性变换；一般 $m \ne n$ 且带偏置的线性层还包含降维投影或升维嵌入以及平移 $+\,\mathbf{b}$，完整的几何描述是 SVD 分解加平移（AI 拓展 §1）。

---

> **核心要点 (Key Takeaway)**:  
> **将 $45^\circ$ 旋转矩阵 $\mathbf{W} = \mathbf{R}(45^\circ)$ 作用到 $[2, 0]^T$、$[0, 2]^T$ 与 $[1.5, 1]^T$，分别得到 $[1.4142, 1.4142]^T$、$[-1.4142, 1.4142]^T$ 与 $[0.3536, 1.7678]^T$（三位小数为 $[1.414, 1.414]^T$、$[-1.414, 1.414]^T$、$[0.354, 1.768]^T$），均逆时针转过 $45^\circ$ 且模长（$2$、$2$、$\sqrt{3.25} \approx 1.8028$）与点积不变。**
>
> 旋转属于 $\mathbf{W}^T\mathbf{W} = \mathbf{I}$ 且 $\det(\mathbf{W}) = +1$ 的正交变换（$\det = -1$ 则是同样保长的反射）；一般 $m \times n$ 线性层可通过 SVD 拆解为“输入旋转/反射 $\to$ 沿轴缩放或降维投影 $\to$ 输出旋转/反射”，有偏置时再加上平移。纯旋转本身不改变数据的线性可分性，真正拉开与折叠表征空间还依赖缩放、投影、偏置与非线性激活。
