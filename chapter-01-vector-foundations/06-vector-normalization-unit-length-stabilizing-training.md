# 向量归一化：单位长度与训练稳定性 (Vector Normalization: Unit Length and Training Stability)

在掌握了如何计算向量模长之后，我们现在学习一个至关重要的工程实践：**向量归一化 (Vector Normalization)**。

如果说 L2 范数是用来“衡量”大小的工具，那么归一化就是用来“规范”大小的手段。在深度学习中，它是控制数值尺度、稳定训练的重要数学手段之一。

## 数学符号说明 (Notation)

为了便于阅读，本文档采用以下符号体系：

- **向量 (Vectors)**: $\mathbf{x}, \mathbf{\hat{u}}$
- **单位向量 (Unit Vector)**: $\mathbf{\hat{u}}$，指模长 $\|\mathbf{\hat{u}}\| = 1$ 的向量。
- **模长 (Magnitude/Norm)**: $\|\mathbf{x}\|$
- **元素级除法 (Element-wise Division)**: 指将向量的每个分量都除以同一个标量。

---

## 实践练习 (Problem 6)

### 归一化向量：转换为单位向量 (Normalize a Vector to Unit Length)

**难度等级**: Beginner (初学者)  
**核心概念**: 通过归一化把向量的长度统一为 $1$，只保留方向信息 (Vector normalization for stable computation)。

#### 问题描述 (Problem Statement)

给定一个向量 $\mathbf{x} = [6, 0, 8]$，请将其归一化为一个单位向量 $\mathbf{\hat{u}}$（即使其模长等于 1），并验证结果。

#### 给定数值 (Given Values)
$\mathbf{x} = [6, 0, 8]$

---

#### 逐步解析 (Step-by-Step Solution)

归一化的本质是将向量除以它自身的模长。

**Step 1: 计算向量 $\mathbf{x}$ 的模长**
$$\|\mathbf{x}\| = \sqrt{6^2 + 0^2 + 8^2} = \sqrt{36 + 0 + 64} = \sqrt{100} = 10$$

**Step 2: 执行归一化操作 (得到单位向量 $\mathbf{\hat{u}}$)**
$$\mathbf{\hat{u}} = \frac{\mathbf{x}}{\|\mathbf{x}\|} = \left[ \frac{6}{10}, \frac{0}{10}, \frac{8}{10} \right] = [0.6, 0.0, 0.8]$$

**Step 3: 验证结果 (Verification)**
计算 $\mathbf{\hat{u}}$ 的模长，确保它等于 1：
$$\|\mathbf{\hat{u}}\| = \sqrt{0.6^2 + 0^2 + 0.8^2} = \sqrt{0.36 + 0 + 0.64} = \sqrt{1.0} = 1.0 \quad \checkmark$$

---

### 补充：零向量不能归一化 (Zero Vector Cannot Be Normalized)

归一化要除以 $\|\mathbf{x}\|$，所以前提是 $\mathbf{x} \neq \mathbf{0}$：

* **零向量**：$\|\mathbf{0}\| = 0$，$\mathbf{0}/\|\mathbf{0}\|$ 是 $0/0$，没有定义。几何上零向量也没有方向，“只保留方向”无从谈起。
* **模长极小的向量**同样危险：除以一个接近 $0$ 的数，会把微小的噪声放大成长度为 $1$ 的向量，得到的方向几乎是随机的。
* **工程做法**：加一个很小的数值稳定项 $\epsilon$。例如 PyTorch 的 `torch.nn.functional.normalize` 计算 $\mathbf{x} / \max(\|\mathbf{x}\|, \epsilon)$，默认 $\epsilon = 10^{-12}$。下文 LayerNorm、RMSNorm 公式中的 $\epsilon$ 也是为了避免除以零。

---

> **核心要点 (Key Takeaway)**:  
> **归一化把向量的整体长度统一为 $1$ (Normalization ensures uniform magnitude)，消除了不同样本之间绝对强度的差异，只保留方向信息。**
> 
> 需要区分两个层面的“数值失衡”：（1）输入特征之间量纲差异巨大（如身高与年收入）时，模型会倾向于过度关注数值大的特征，此时应使用**按列的特征缩放**（Z-score、Min-Max，详见 [Problem 8](./08-feature-space-data-points-as-vectors.md)）；单个样本除以自身模长并不能解决这个问题，因为它不改变各分量之间的相对比例。（2）网络内部中间激活的数值范围在训练中不断漂移时，则使用如下的**归一化层**：
> * **Layer Normalization (层归一化)**：对单个样本的特征向量，先减去均值、再除以标准差。它与本章的向量归一化关系密切：忽略数值稳定项 $\epsilon$ 与可学习增益时，输出的 L2 范数恒为 $\sqrt{d}$（$d$ 为特征维度），相当于把**中心化后**的向量缩放到固定长度。
> * **RMSNorm (Root Mean Square Normalization)**：LLaMA 等主流大模型采用的简化版本，**不减均值**，直接除以均方根 $\operatorname{RMS}(\mathbf{x}) = \sqrt{\tfrac{1}{d}\sum_i x_i^2} = \|\mathbf{x}\|/\sqrt{d}$。忽略 $\epsilon$ 与可学习增益时，$\operatorname{RMSNorm}(\mathbf{x}) = \mathbf{x}/\operatorname{RMS}(\mathbf{x}) = \sqrt{d}\cdot\mathbf{x}/\|\mathbf{x}\|$，即本章单位向量的 $\sqrt{d}$ 倍，是这几种归一化层中与本章最接近的一个。以本题 $\mathbf{x} = [6, 0, 8]$（$d = 3$）为例：$\operatorname{RMS} = \sqrt{100/3} \approx 5.774$，$\operatorname{RMSNorm}(\mathbf{x}) \approx [1.039, 0, 1.386] = \sqrt{3} \times [0.6, 0, 0.8]$ ✓。
> * **Batch Normalization (批归一化)**：沿 batch 维度，对每个特征通道做标准化（减均值、除以标准差），并不是对单个向量做单位长度归一化。
> 
> 它们的共同思想是：对**激活值**做标准化，把数值限制在一个稳定的范围内，从而帮助训练稳定并加速收敛。
