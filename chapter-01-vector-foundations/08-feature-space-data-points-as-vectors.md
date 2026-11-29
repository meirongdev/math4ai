# 特征空间：数据点即向量 (Feature Space: Data Points as Vectors)

在前几章中，我们掌握了向量的模长、归一化与夹角运算。现在我们来到一个关键的转折点：**将抽象的数学向量与具体的数据样本对应起来。**

理解数据如何在特征空间中表示，不仅能帮我们建立几何直觉，还能理清深度学习中最容易混淆的三类数值控制手段：特征缩放、样本归一化与权重衰减。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么是特征空间 (Feature Space)？

在机器学习中，每一个样本 (Sample) 都可以表示为特征空间中的一个点，而这个点在数学上就是一个**向量 (Vector)**。特征空间并不是“真实物理空间”，而是一个**抽象的数学坐标系**——它的每个维度（轴）对应数据表中的一个特征列。

**从数据表到向量的映射**：

| 样本 | 身高 (X轴) | 体重 (Y轴) |
|------|-----------|-----------|
| 张三 | 5.8       | 3.2       |
| 李四 | 4.1       | 2.5       |
| 王五 | 6.5       | 4.8       |

当我们说“张三是一个向量 `[5.8, 3.2]`”时，实际在做的是：
- **2 个特征** $\rightarrow$ 2D 平面上的点 $(5.8, 3.2)$，可以直接画图
- **3 个特征** $\rightarrow$ 3D 空间中的点（见 [Problem 10](./10-plotting-3d-input-vectors.md) 的 RGB 像素）
- **784 个特征**（如 MNIST 的 $28\times 28$ 图像） $\rightarrow$ 784 维空间，无法画图但运算规则完全成立

### 2. 直角坐标与极坐标 (Cartesian vs. Polar Coordinates)

在平面上定位同一个数据点，有两套核心坐标系：
- **直角坐标 (Cartesian Coordinates)** $(x, y)$：沿着互相垂直的 $x$ 轴、$y$ 轴分别走 $x$ 和 $y$ 的距离，适合**存储原始表格特征**。
- **极坐标 (Polar Coordinates)** $(r, \theta)$（有时写作 $(\rho, \theta)$）：以原点 $O$ 为极点、$x$ 轴正方向为极轴，通过**到原点的距离（模长 $r$）**与**夹角（方向 $\theta$）**来定位。

两套坐标系可以无损互转：
- **直角坐标 $\rightarrow$ 极坐标**：$r = \sqrt{x^2 + y^2}$，$\theta = \operatorname{atan2}(y, x)$（当 $x > 0$ 时简化为 $\theta = \arctan(y/x)$）
- **极坐标 $\rightarrow$ 直角坐标**：$x = r\cos\theta$，$y = r\sin\theta$

---

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **样本/特征向量 (Feature Vector)**: $\mathbf{x} = [x_1, x_2, \ldots, x_n]$
- **分量/特征 (Components/Features)**: $x_i$（第 $i$ 个特征值）
- **模长 (Magnitude)**: $\|\mathbf{x}\| = \sqrt{\sum_{i=1}^{n} x_i^2}$
- **极坐标表示 (Polar Representation)**: $(r, \theta)$，其中 $r = \|\mathbf{x}\|$，$\theta = \operatorname{atan2}(y, x)$（第一、四象限即 $x > 0$ 时等同于 $\arctan(y/x)$）
- **象限 (Quadrant)**: 由坐标符号确定的平面四个区域

---

## 实践练习 (Problem 8)

### 在平面上表示一个 2D 特征向量 (Represent a 2D Feature Vector on a Plane)

**难度等级**: Beginner (初学者)  
**核心概念**: 将数据点视为特征空间中的向量 (Visualizing data points as vectors in feature space)

#### 问题描述 (Problem Statement)

给定一个样本，包含两个经过预处理缩放的特征：
* **身高 (Height)** = $5.8$
* **体重 (Weight)** = $3.2$

将其表示为二维向量 $\mathbf{x} = [5.8, 3.2]$。

**任务**:
1. 确定该向量所在的象限 (Quadrant)。
2. 计算其到原点 (Origin) 的距离（模长）。
3. 计算其与 X 轴的夹角 $\theta$。

#### 给定数值 (Given Values)

$$\mathbf{x} = [5.8, 3.2]$$

#### 几何示意图 (2D Plane Diagram)

```text
      Y (体重 Weight)
      ^
  4.0 +
      |               * x = (5.8, 3.2)
  3.2 +             . |
      |          .    |
      |       .  r ≈ 6.624
      |    .          |
      | .  θ ≈ 28.89° |
  0 --+---------------+---------> X (身高 Height)
      O              5.8
```

---

#### 逐步解析 (Step-by-Step Solution)

**Step 1: 确定象限 (Determine the Quadrant)**

检查两个分量的符号：
* $x_1 = 5.8 > 0$（正）
* $x_2 = 3.2 > 0$（正）

两个分量均为正数，因此该向量位于 **第一象限 (Quadrant I)**。

**Step 2: 计算模长 (Compute the Magnitude)**

$$\|\mathbf{x}\| = \sqrt{5.8^2 + 3.2^2} = \sqrt{33.64 + 10.24} = \sqrt{43.88} \approx 6.624$$

该点到原点的直线距离约为 $6.624$。

**Step 3: 计算与 X 轴的夹角 (Compute the Angle with the X-Axis)**

由于 $x_1 = 5.8 > 0$，在第一象限可以直接使用 $\arctan$：

$$\theta = \arctan\left(\frac{x_2}{x_1}\right) = \arctan\left(\frac{3.2}{5.8}\right) \approx 28.89°$$

> **工程提示 (`arctan` 与 `atan2`)**：在直角三角形中 $\tan\theta = \frac{\text{对边}}{\text{邻边}} = \frac{y}{x}$，但 $\arctan(y/x)$ 仅能返回 $(-90°, 90°)$ 的结果（例如 $[-5.8, -3.2]$ 和 $[5.8, 3.2]$ 相除都是正数，会得到完全相同的角度）。因此工程计算一般象限角度时统一使用 **`atan2(y, x)`**。

**综合表示 (Polar Form)**:
$$\mathbf{x} \approx (6.624,\; 28.89°)$$

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

做完上面的二维计算后，我们可以进一步看清“方向”、“模长”、“象限”和“极坐标视角”在现代 AI 工程中的真实分工。

### 1. 三个几何量各自解决什么实际问题？

| 几何量 | 重要性 | 解决的 AI 实际问题 |
|--------|--------|-------------------|
| **方向 (Angle / $\theta$)** | ★★★ 最核心 | 语义相似度、注意力权重分配 |
| **模长 (Magnitude / $r$)** | ★★☆ 重要 | 特征尺度失衡、样本归一化、权重正则化 |
| **象限 (Quadrant)** | ★☆☆ 教学引入 | 仅用于 2D/3D 可视化入门；高维下几乎无实用意义 |

#### ① 方向 —— 为什么往往比大小更重要？
考虑 Word2Vec 词向量：
* 词向量的模长往往受词频、上下文多样性等因素影响（并不是简单的“频率越高模长越大”）；
* 而**语义方向**主要由上下文共现模式决定：`"king"`（国王）与 `"monarch"`（君主）的共现模式相近，因此方向相近，都指向“王权/统治者”区域；
* 即使两者的模长不同，它们的余弦相似度依然很高。

因此 NLP 中比较两个词的语义接近度时，我们常**只看方向、忽略模长**——这正是余弦相似度（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）在做的事：

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$$

**在注意力机制 (Attention) 中**：Query 向量与 Key 向量的方向越接近，点积通常越大、注意力权重越高。同时，工程上会用 **LayerNorm / QK-Norm** 控制向量模长，并用缩放因子 $1/\sqrt{d_k}$ 抑制高维点积的方差膨胀，防止 Softmax 进入梯度极小的饱和区。

#### ② 模长与尺度控制 —— 极易混淆的“三种操作”对比
在机器学习与深度学习中，对“大小/尺度”的控制分为三个完全不同的层面，后续章节（[Problem 9](./09-comparing-l1-and-l2-norms.md)、[Problem 10](./10-plotting-3d-input-vectors.md)）都会用到这一区分：

| 机制名称 | 操作对象 | 数学实质 | 解决的核心痛点 |
| :--- | :--- | :--- | :--- |
| **按列特征缩放**<br>*(Z-score / Min-Max)* | 数据集的**某一列特征** | 对同一特征跨样本做平移与缩放 | 消除量纲差异（如 `[身高=5.8, 年收入=120000]` 若不按列缩放，身高会被彻底淹没；此时不能用单样本除以模长） |
| **样本级 L2 归一化**<br>*([Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) / [Problem 10](./10-plotting-3d-input-vectors.md))* | **单个样本向量** $\mathbf{x}$ | $\mathbf{\hat{u}} = \mathbf{x} / \|\mathbf{x}\|_2$，强制模长为 $1$ | 投射到单位超球面，剥离绝对强度/亮度干扰，使点积直接等价于余弦相似度 |
| **L2 权重衰减**<br>*([Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) / [Problem 9](./09-comparing-l1-and-l2-norms.md))* | 模型**权重参数** $\mathbf{w}$ | 在损失函数中对 $\|\mathbf{w}\|_2^2$ 施加惩罚 | 限制模型复杂度，抑制过拟合（同时有助于控制权重尺度） |

#### ③ 象限 —— 教学意义远大于实用意义
在 2D 平面里看象限直观清晰，但 $n$ 维空间共有 $2^n$ 个“超象限 (Orthant)”，高维下无法人工枚举，其主要价值是帮你完成从“数字列表”到“空间点位”的思维转换。

### 2. 为什么 AI 中需要极坐标视角？

| 对比维度 | 直角坐标 $(x, y)$ | 极坐标 $(r, \theta)$ |
|---------|------------------|---------------------|
| **定位基准** | 两条互相垂直的坐标轴 | 一个极点 $O$ + 一条基准射线 |
| **坐标分量** | 沿各轴的线性投影距离 | 径向距离 $r$（模长）与角度 $\theta$（方向） |
| **表示唯一性** | 每一点的 $(x, y)$ 唯一对应 | 同一点有无穷多种表示（$\theta + 2k\pi$） |
| **AI 典型角色** | 表格数据与张量的底层存储结构 | 解耦“强度 ($r$)”与“方向 ($\theta$)”的分析工具 |

转为极坐标视角的核心工程价值在于**解耦 (Decoupling)**：
* **旋转位置编码 (RoPE)**：现代大模型（如 LLaMA）并非直接在向量上加法注入位置信息，而是把 query/key 向量两两切分为二维子平面，在极坐标视角下**只旋转角度（$\theta + \Delta\theta$）而不改变模长 $r$**，从而自然编码相对位置。
* **周期性特征建模**：一天的时间（23 点与 0 点相邻）、风向方位角等周期数据，映射到圆周角 $\theta$ 后再用 $(\cos\theta, \sin\theta)$ 编码，能完美保留首尾相邻的连续几何关系。

---

> **核心要点 (Key Takeaway)**:
>
> **每一个数据点本质上都是特征空间 (Feature Space) 中的一个向量。**
>
> 每个向量可以分解为两个独立维度：
> * **方向 (Direction)** = 语义/相似度，是余弦相似度与注意力打分的核心（注意力中的点积同时也受模长影响）
> * **模长 (Magnitude)** = 特征强度 = 需要被缩放、归一化或正则化的对象
>
> **神经网络的学习过程，本质上是学习一种空间变换 (Transformation)。** 它通过调整参数，在特征空间中改变这些向量的方向与位置，使得属于不同类别 (Class) 的样本在最后一层的特征空间中，可以被一个超平面 (Hyperplane) 分开。这是以线性分类头结尾的神经网络完成分类任务 (Classification) 的核心思路。
