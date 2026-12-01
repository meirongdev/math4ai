# 特征空间：数据点即向量 (Feature Space: Data Points as Vectors)

在 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)、[Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) 与 [Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md) 中，我们掌握了向量的模长、归一化与夹角运算。本题把抽象的数学向量与具体的**数据样本**对应起来。

这一视角也能理清深度学习中最容易混淆的三类数值控制手段：特征缩放、样本归一化与权重衰减。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 什么是特征空间 (Feature Space)？

在机器学习中，每个样本 (Sample) 都是特征空间中的一个点，也就是一个**向量 (Vector)**。特征空间不是物理空间，而是一个**抽象的坐标系**：每个维度（轴）对应数据表中的一个特征列。

**从数据表到向量的映射**：

| 样本 | 身高 (X轴) | 体重 (Y轴) |
|------|-----------|-----------|
| 张三 | 5.8       | 3.2       |
| 李四 | 4.1       | 2.5       |
| 王五 | 6.5       | 4.8       |

把每一行看作一个向量，例如张三就是 `[5.8, 3.2]`：
- **2 个特征** $\rightarrow$ 2D 平面上的点 $(5.8, 3.2)$，可以直接画图
- **3 个特征** $\rightarrow$ 3D 空间中的点（见 [Problem 10](./10-plotting-3d-input-vectors.md) 的 RGB 像素）
- **784 个特征**（如 MNIST 的 $28\times 28$ 图像） $\rightarrow$ 784 维空间，无法画图但运算规则完全成立

### 2. 直角坐标与极坐标 (Cartesian vs. Polar Coordinates)

平面上定位同一个点有两套坐标系：
- **直角坐标 (Cartesian Coordinates)** $(x, y)$：沿互相垂直的 $x$ 轴、$y$ 轴分别走 $x$ 和 $y$，适合**存储原始表格特征**。
- **极坐标 (Polar Coordinates)** $(r, \theta)$（有时写作 $(\rho, \theta)$）：以原点 $O$ 为极点、$x$ 轴正方向为极轴，通过**到原点的距离（模长 $r$）**与**夹角（方向 $\theta$）**来定位。

两套坐标系可以无损互转：
- **直角坐标 $\rightarrow$ 极坐标**：$r = \sqrt{x^2 + y^2}$，$\theta = \operatorname{atan2}(y, x)$（当 $x > 0$ 时简化为 $\theta = \arctan(y/x)$）
- **极坐标 $\rightarrow$ 直角坐标**：$x = r\cos\theta$，$y = r\sin\theta$

---

## 数学符号说明 (Notation)

- **样本/特征向量 (Feature Vector)**: $\mathbf{x} = [x_1, x_2, \ldots, x_n]$
- **分量/特征 (Components/Features)**: $x_i$（第 $i$ 个特征值）
- **模长 (Magnitude)**: $\|\mathbf{x}\| = \sqrt{\sum_{i=1}^{n} x_i^2}$
- **极坐标表示 (Polar Representation)**: $(r, \theta)$，其中 $r = \|\mathbf{x}\|$，$\theta = \operatorname{atan2}(x_2, x_1)$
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
      |
  3.2 + - - - - - - - - * x = [5.8, 3.2]
      |             .   :
      |          .      :
      |  r   .          :
      |   .  theta      :
  0 --+-----------------+------> X (身高 Height)
      O                5.8
```

* `*` 是样本 $\mathbf{x} = [5.8, 3.2]$，竖直的 `:` 是它到 X 轴的垂线，长度为 $3.2$；
* 从 O 到 `*` 的斜线 r 是 $\mathbf{x}$ 到原点的距离 $r \approx 6.624$（Step 2）；
* theta 是这条斜线与 X 轴正方向的夹角 $\theta \approx 28.89°$（Step 3）。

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

> **工程提示 (`arctan` 与 `atan2`)**：直角三角形中 $\tan\theta = y/x$（对边/邻边），但 $\arctan(y/x)$ 只返回 $(-90°, 90°)$ 内的角：$[-5.8, -3.2]$ 与 $[5.8, 3.2]$ 的比值相同，会得到同一个角度。一般象限应使用 **`atan2(y, x)`**。

**综合表示 (Polar Form)**:
$$(r, \theta) \approx (6.624,\; 28.89°)$$

注意不要写成 $\mathbf{x} = (6.624, 28.89°)$：$\mathbf{x}$ 的分量始终是直角坐标 $[5.8, 3.2]$，$(r, \theta)$ 只是描述同一个点的另一组数。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 三个几何量各自解决什么实际问题？

| 几何量 | 重要性 | 解决的 AI 实际问题 |
|--------|--------|-------------------|
| **方向 (Angle / $\theta$)** | ★★★ 最核心 | 语义相似度、注意力权重分配 |
| **模长 (Magnitude / $r$)** | ★★☆ 重要 | 特征尺度失衡、样本归一化、权重正则化 |
| **象限 (Quadrant)** | ★☆☆ 教学引入 | 2D/3D 可视化入门 |

#### ① 方向 —— 为什么往往比大小更重要？
以 Word2Vec 词向量为例：模长受词频、上下文多样性等因素影响（并不是简单的“频率越高模长越大”），而**语义方向**主要由上下文共现模式决定。`"king"`（国王）与 `"monarch"`（君主）的上下文相近，因此方向相近；即使模长不同，余弦相似度依然很高。所以比较两个词的语义接近度时，常**只看方向、忽略模长**，这正是余弦相似度（[Problem 7](./07-vector-angle-cosine-similarity-attention-mechanisms.md)）所做的事：

$$\cos(\theta) = \frac{\mathbf{a} \cdot \mathbf{b}}{\|\mathbf{a}\| \|\mathbf{b}\|}$$

**在注意力机制 (Attention) 中**：Query 与 Key 的方向越接近，点积通常越大；但点积也受模长影响，所以工程上用 **LayerNorm / QK-Norm** 控制模长（长度何时会干扰排序见 [Problem 17](../chapter-02-dot-product/17-interpret-dot-product-as-similarity.md) AI 拓展 §1），并用 $1/\sqrt{d_k}$ 抑制高维点积的方差膨胀、防止 Softmax 饱和。

#### ② 模长与尺度控制 —— 极易混淆的“三种操作”对比
对“大小/尺度”的控制分为三个完全不同的层面：

| 机制名称 | 操作对象 | 数学实质 | 解决的核心痛点 |
| :--- | :--- | :--- | :--- |
| **按列特征缩放**<br>*(Z-score / Min-Max)* | 数据集的**某一列特征** | 对同一特征跨样本做平移与缩放 | 消除量纲差异（如 `[身高=5.8, 年收入=120000]` 若不按列缩放，身高会被彻底淹没；此时不能用单样本除以模长） |
| **样本级 L2 归一化**<br>*([Problem 6](./06-vector-normalization-unit-length-stabilizing-training.md) / [Problem 10](./10-plotting-3d-input-vectors.md))* | **单个样本向量** $\mathbf{x}$ | $\mathbf{\hat{u}} = \mathbf{x} / \lVert\mathbf{x}\rVert_2$，强制模长为 $1$ | 投射到单位超球面，剥离绝对强度/亮度干扰，使点积直接等价于余弦相似度 |
| **L2 权重衰减**<br>*([Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) / [Problem 9](./09-comparing-l1-and-l2-norms.md))* | 模型**权重参数** $\mathbf{w}$ | 在损失函数中对 $\lVert\mathbf{w}\rVert_2^2$ 施加惩罚 | 限制模型复杂度，抑制过拟合（同时有助于控制权重尺度） |

**按列特征缩放的公式（补充）**：设第 $j$ 列特征在 $N$ 个样本上的取值为 $x_{1j}, \ldots, x_{Nj}$。

* **均值 (Mean)**：$\mu_j = \frac{1}{N}\sum_{i=1}^{N} x_{ij}$，即这一列的平均水平；
* **方差与标准差 (Variance & Standard Deviation)**：$\sigma_j^2 = \frac{1}{N}\sum_{i=1}^{N}(x_{ij} - \mu_j)^2$，$\sigma_j = \sqrt{\sigma_j^2}$，衡量这一列的分散程度（这里除以 $N$，与 scikit-learn 的 `StandardScaler` 一致；估计总体方差时常除以 $N - 1$）；
* **Z-score 标准化 (Standardization)**：$x'_{ij} = \dfrac{x_{ij} - \mu_j}{\sigma_j}$，处理后该列均值为 $0$、标准差为 $1$；
* **Min-Max 缩放 (Min-Max Scaling)**：$x'_{ij} = \dfrac{x_{ij} - \min_j}{\max_j - \min_j}$，处理后该列落在 $[0, 1]$ 区间。

用前文的三样本表格计算（身高列 $[5.8, 4.1, 6.5]$，体重列 $[3.2, 2.5, 4.8]$）：

| 列 | $\mu_j$ | $\sigma_j$ | Z-score 结果 | Min-Max 结果 |
| --- | --- | --- | --- | --- |
| 身高 | $5.467$ | $1.008$ | $[0.331,\ -1.356,\ 1.025]$ | $[0.708,\ 0,\ 1]$ |
| 体重 | $3.500$ | $0.963$ | $[-0.312,\ -1.039,\ 1.350]$ | $[0.304,\ 0,\ 1]$ |

* 每一列用的都是**它自己的** $\mu_j$、$\sigma_j$（或 $\min_j$、$\max_j$），这就是“按列”的含义；样本级 L2 归一化则是让每一**行**除以该行自己的模长。
* **数据泄漏 (Data Leakage)**：$\mu_j$、$\sigma_j$、$\min_j$、$\max_j$ 只能在**训练集**上统计，再用同一组数值变换验证集和测试集；用全部数据统计会让测试集信息泄漏进训练，评估结果偏乐观。

#### ③ 象限 —— 教学意义远大于实用意义
$n$ 维空间共有 $2^n$ 个“超象限 (Orthant)”，高维下无法人工枚举；象限的价值主要是帮助完成从“数字列表”到“空间点位”的思维转换。

### 2. 为什么 AI 中需要极坐标视角？

| 对比维度 | 直角坐标 $(x, y)$ | 极坐标 $(r, \theta)$ |
|---------|------------------|---------------------|
| **表示唯一性** | 每一点的 $(x, y)$ 唯一对应 | 同一点有无穷多种表示（$\theta + 2k\pi$） |
| **AI 典型角色** | 表格数据与张量的底层存储结构 | 解耦“强度 ($r$)”与“方向 ($\theta$)”的分析工具 |

极坐标视角的工程价值在于**解耦 (Decoupling)**：
* **旋转位置编码 (RoPE)**：LLaMA 等模型不把位置向量加到 query/key 上，而是把它们两两切成二维子平面，**只旋转角度（$\theta + \Delta\theta$）、不改变模长 $r$**，从而编码相对位置（推导见 [Problem 13](./13-identify-basis-vectors-in-2d-space.md) AI 拓展 §4）。
* **周期性特征**：一天中的时刻、风向等周期数据映射到圆周角 $\theta$ 后用 $(\cos\theta, \sin\theta)$ 编码，23 点与 0 点在圆上相邻，首尾不会断开。

---

> **核心要点 (Key Takeaway)**:  
> **样本 $\mathbf{x} = [5.8, 3.2]$ 是特征空间 (Feature Space) 第一象限中的一个点：它到原点的距离 $r = \sqrt{43.88} \approx 6.624$，与 X 轴的夹角 $\theta \approx 28.89°$；极坐标 $(r, \theta)$ 与直角坐标 $[5.8, 3.2]$ 描述的是同一个点。**
>
> 在机器学习中，方向（$\theta$）常用来衡量语义相似度，模长（$r$）则是需要缩放、归一化或正则化的对象；但注意力中的点积同时受两者影响。按列特征缩放、样本级 L2 归一化与 L2 权重衰减作用于不同的对象，不能互相替代；象限只在 2D/3D 中有直观意义。
