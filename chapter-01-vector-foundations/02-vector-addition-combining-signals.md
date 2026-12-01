# 向量加法：信号的汇聚 (Vector Addition: Combining Neural Signals)

[Problem 1](./01-introduction-to-scalars-and-vectors.md) 区分了标量与向量。本题开始对向量做运算，第一种是**向量加法 (Vector Addition)**：把两个同维度向量的对应分量相加。

神经网络中，把来自不同来源的信息合在一起，最直接的方式就是相加：残差连接把模块的输出加回它的输入，Transformer 把位置信息加到词嵌入上，每一层还要把偏置加到加权求和的结果上。本题用两个传感器通道的信号练习这个运算，并说明它的几何意义。

---

## 核心概念入门 (Conceptual Bridge)

### 1. 逐元素运算 (Element-wise Operation)

对两个**同维度**的向量，在每个位置上分别做同一种运算，得到的结果仍是同维度的向量，这类运算称为逐元素运算。向量加法就是逐元素相加：

$$\mathbf{a} + \mathbf{b} = [a_1 + b_1,\ a_2 + b_2,\ \ldots,\ a_n + b_n]$$

* **维度必须相同**：$3$ 维向量与 $2$ 维向量没有对应关系，不能相加。
* **各位置互不干扰**：第 $1$ 个分量只与第 $1$ 个分量相加，结果的第 $i$ 个分量只由两个输入的第 $i$ 个分量决定。
* 后面的向量减法（[Problem 3](./03-vector-subtraction-measuring-displacement.md)）和逐元素乘法（[Problem 4](./04-scalar-vector-multiplication-scaling-signals.md) AI 拓展 §2）也是逐元素运算。

### 2. 加法的基本性质

因为每个分量就是普通的实数加法，实数加法的性质原样搬到向量上：

* **交换律**：$\mathbf{a} + \mathbf{b} = \mathbf{b} + \mathbf{a}$；**结合律**：$(\mathbf{a} + \mathbf{b}) + \mathbf{c} = \mathbf{a} + (\mathbf{b} + \mathbf{c})$。多个向量相加时可以不写括号、不管顺序（[Problem 14](./14-add-three-input-feature-vectors.md) 概念入门 §1）。
* **零向量 (Zero Vector)**：所有分量都为 $0$ 的向量 $\mathbf{0}$，满足 $\mathbf{a} + \mathbf{0} = \mathbf{a}$。
* **相反向量**：把每个分量变号得到 $-\mathbf{a}$，满足 $\mathbf{a} + (-\mathbf{a}) = \mathbf{0}$。减法就是加上相反向量（[Problem 3](./03-vector-subtraction-measuring-displacement.md) 概念入门 §1）。

---

## 数学符号说明 (Notation)

- **向量 (Vectors)**: $\mathbf{a}, \mathbf{b}, \mathbf{c} \in \mathbb{R}^3$
- **分量 (Components)**: $a_i, b_i, c_i$，$i$ 表示向量中的第 $i$ 个位置
- **向量加法 (Vector Addition)**: $\mathbf{c} = \mathbf{a} + \mathbf{b}$，即 $c_i = a_i + b_i$
- **零向量 (Zero Vector)**: $\mathbf{0}$，所有分量都为 $0$
- **模长 (Magnitude)**: $\|\mathbf{a}\|$，向量的长度（AI 拓展 §3 使用，计算方法见 [Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md)）

---

## 实践练习 (Problem 2)

### 向量加法：合并两个神经元输入 (Add Two 3D Vectors Representing Neuron Inputs)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过向量加法合并来自多个来源的信号 (Vector addition as combining signals)

#### 问题描述 (Problem Statement)

两个传感器通道 (Sensor Channel) 向一个神经网络提供数据：

*   第一个通道提供向量 $\mathbf{a} = [2, 5, -1]$
*   第二个通道提供向量 $\mathbf{b} = [4, -3, 6]$

两个向量的同一个位置表示同一种读数。**任务**: 通过**逐元素相加 (Element-wise Addition)** 计算合并后的输入向量 $\mathbf{c} = \mathbf{a} + \mathbf{b}$。

#### 给定数值 (Given Values)

$$\mathbf{a} = [2, 5, -1], \quad \mathbf{b} = [4, -3, 6]$$

---

#### 逐步解析 (Step-by-Step Solution)

向量加法的规则是：把两个向量相同位置的分量分别相加。两个向量都是 $3$ 维，可以相加。

**Step 1: 第一个分量**

$$c_1 = a_1 + b_1 = 2 + 4 = 6$$

**Step 2: 第二个分量**

$$c_2 = a_2 + b_2 = 5 + (-3) = 2$$

**Step 3: 第三个分量**

$$c_3 = a_3 + b_3 = (-1) + 6 = 5$$

**Step 4: 写出结果**

$$\mathbf{c} = \mathbf{a} + \mathbf{b} = [6, 2, 5]$$

结果仍是 $3$ 维向量。注意第 $2$、$3$ 个分量：两个通道的读数符号相反，相加时一部分互相抵消（$5$ 与 $-3$ 只剩 $2$）。交换顺序也得到同样的结果：$\mathbf{b} + \mathbf{a} = [4 + 2,\ -3 + 5,\ 6 + (-1)] = [6, 2, 5]$。

**Step 5（补充）: 几何意义——首尾相接与平行四边形**

逐元素相加回答“怎么算”，几何上它回答“结果在哪里”。三维向量不便画图，用一个二维例子：$\mathbf{a} = [2, 1]$，$\mathbf{b} = [1, 3]$，$\mathbf{a} + \mathbf{b} = [3, 4]$。

```text
  O --a--> [2, 1] --b--> [3, 4]    <- 路径 1：先走 a，再走 b
  O --b--> [1, 3] --a--> [3, 4]    <- 路径 2：先走 b，再走 a
```

* **首尾相接法则 (Head-to-Tail Rule)**：把 $\mathbf{b}$ 的起点平移到 $\mathbf{a}$ 的终点，从原点 $O$ 指向 $\mathbf{b}$ 终点的箭头就是 $\mathbf{a} + \mathbf{b}$。把向量理解为“位移”：先走 $\mathbf{a}$、再走 $\mathbf{b}$，总位移就是二者之和。
* **平行四边形法则 (Parallelogram Rule)**：上面两条路径恰好是以 $\mathbf{a}$、$\mathbf{b}$ 为邻边的平行四边形的两组边，终点相同，对角线就是 $\mathbf{a} + \mathbf{b}$。这也直观地说明了交换律。
* 两条法则在任意维度都成立，只是高维时画不出来。[Problem 13](./13-identify-basis-vectors-in-2d-space.md) 把向量拆成“沿各坐标轴各走几步”，用的就是首尾相接。

---

## AI 工程深入与拓展 (Engineering Insights & Deep Dive)

### 1. 神经网络中的向量加法

* **加偏置**：一层 $m$ 个神经元算出加权求和的向量后，再加上偏置向量 $\mathbf{b} \in \mathbb{R}^m$（[Problem 1](./01-introduction-to-scalars-and-vectors.md) AI 拓展 §1，[Problem 12](./12-linear-combination-neuron-input.md) AI 拓展 §3）。
* **残差连接 (Residual Connection)**：把模块的输出加回输入，$\mathbf{x} + F(\mathbf{x})$，是 ResNet 与 Transformer 能够堆得很深的关键（[Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §1）。
* **嵌入相加**：原始 Transformer、BERT、GPT-2 把位置嵌入加到词嵌入上，作为每个 token 的输入（[Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §2）；使用 RoPE 的模型（如 LLaMA）改为在注意力中旋转 Query、Key，不做这一步加法。
* **参数更新**：新参数 = 旧参数 + 更新量，更新量是 $-\eta\,\mathbf{g}$（[Problem 1](./01-introduction-to-scalars-and-vectors.md) 概念入门 §3）。

这些加法都要求两个向量**维度相同**，而且**同一位置的含义相同**：如果一个向量的第 $1$ 个分量是温度，另一个的第 $1$ 个分量是湿度，相加虽然算得出来，却没有意义（[Problem 14](./14-add-three-input-feature-vectors.md) 概念入门 §2）。

### 2. 求和与平均：一批向量的汇总

把许多向量相加，再除以个数，就得到它们的平均向量。本题两个通道的平均是 $(\mathbf{a} + \mathbf{b})/2 = [3, 1, 2.5]$（除以 $2$ 是标量乘法，见 [Problem 4](./04-scalar-vector-multiplication-scaling-signals.md)）。

* **平均池化 (Mean Pooling)**：把一句话中所有 token 的向量取平均，得到整句话的一个向量，是生成句子嵌入的常用做法之一。
* **小批量梯度 (Mini-batch Gradient)**：一批样本各自给出一个梯度向量，它们的平均就是这一步更新所用的梯度（[反向传播入门](../ai-primers/backpropagation.md)）。
* **多条路径的梯度相加**：同一个量在网络中被用到两次时，它的梯度是两条路径传回的梯度之和。残差连接 $\mathbf{x} + F(\mathbf{x})$ 正是如此：梯度既经过 $F$ 传回，也沿着“直通”的加法路径原样传回（[反向传播入门](../ai-primers/backpropagation.md) §4.3）。

### 3. 相加之后，原来的信号还在吗

* **相加会丢失来源信息**：只看 $\mathbf{c} = [6, 2, 5]$，无法反推出 $\mathbf{a}$、$\mathbf{b}$。$[0, 0, 0] + [6, 2, 5]$ 与 $[1, 1, 1] + [5, 1, 4]$ 也得到同一个 $\mathbf{c}$。需要分开保留各来源时，应改用**拼接 (Concatenation)**：$[2, 5, -1, 4, -3, 6] \in \mathbb{R}^6$。两者的对比见 [Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §3。
* **符号相反的分量会抵消**（Step 4），因此和的长度一般小于两个长度之和：
  $$\|\mathbf{c}\| = \sqrt{65} \approx 8.062 \;<\; \|\mathbf{a}\| + \|\mathbf{b}\| = \sqrt{30} + \sqrt{61} \approx 5.477 + 7.810 = 13.287$$
  这就是**三角不等式 (Triangle Inequality)**（[Problem 5](./05-vector-magnitude-l2-norm-weight-decay.md) Step 3），只有两个向量方向相同时才取等号。
* **网络仍可能把信号分开读出**：如果不同来源的信号落在彼此正交的方向上，相加后仍可以各自读出来。这是理解残差流 (Residual Stream) 的关键，见 [Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §5。

### 4. 代码实现与数值细节

```python
import numpy as np

a = np.array([2, 5, -1])
b = np.array([4, -3, 6])
print(a + b)                          # 逐元素相加
print([2, 5, -1] + [4, -3, 6])        # Python 列表的 + 是拼接
print((a + b.reshape(3, 1)).shape)    # 形状不同，相加时会广播
pixels = np.array([200, 100], dtype=np.uint8)
print(pixels + np.uint8(100))         # uint8 超过 255 会回绕
# [6 2 5]
# [2, 5, -1, 4, -3, 6]
# (3, 3)
# [ 44 200]
```

* **Python 列表不是向量**：列表的 `+` 把两个列表首尾拼接，得到 $6$ 个元素。做数值运算要先转换为 NumPy 数组或 PyTorch 张量。
* **形状不同时，框架可能不报错**：`(3,)` 与 `(2,)` 相加会直接报错；但 `(3,)` 与 `(3, 1)` 相加会被**广播 (Broadcasting)** 成 `(3, 3)` 的矩阵，悄悄得到错误的结果（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md) AI 拓展 §3）。有意使用的广播也很常见：形状为 `(B, m)` 的一批输出加上形状为 `(m,)` 的偏置，就是给每一行加上同一个 $\mathbf{b}$。
* **整数溢出 (Integer Overflow)**：图像像素常以 `uint8`（$0$ 到 $255$ 的无符号整数）存储，$200 + 100$ 不会得到 $300$，而是回绕成 $300 - 256 = 44$。相加之前先转换为更宽的整数或浮点数。
* **浮点数的求和顺序**：数学上加法满足结合律，但浮点运算有舍入误差，不同的求和顺序可能在最后几位上略有差别（[Problem 14](./14-add-three-input-feature-vectors.md) 概念入门 §1）。

### 5. 常见误区 (Common Pitfalls)

* **让广播“凑出”结果**：框架不报错不代表结果正确，维度不一致的向量相加本身就是错误（§4）。
* **把神经元的加权求和当作向量加法**：神经元先把每个输入乘以各自的权重再相加，结果是标量，这是线性组合（[Problem 12](./12-linear-combination-neuron-input.md)），不是本题两个向量的逐元素相加。

---

> **核心要点 (Key Takeaway)**:  
> **$\mathbf{c} = \mathbf{a} + \mathbf{b} = [2 + 4,\ 5 + (-3),\ -1 + 6] = [6, 2, 5]$：同维度向量逐分量相加，结果仍是同维度向量；几何上，它是先走 $\mathbf{a}$、再走 $\mathbf{b}$ 的总位移。**
>
> 偏置、残差连接、位置嵌入都靠向量加法把信号汇聚到同一组坐标上。相加的前提是维度相同、每个位置的含义相同；相加之后各来源的信息混在一起，需要分开保留时应改用拼接（[Problem 14](./14-add-three-input-feature-vectors.md) AI 拓展 §3）。
