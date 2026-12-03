# 反向传播入门：神经网络如何从错误中学习 (Backpropagation Primer: How Neural Networks Learn from Errors)

> **适合谁读**：看过 [神经元为什么这样计算](./neuron-forward-pass.md)，知道“前向传播”是怎么从输入算出结果的读者；不需要先修大学微积分。

前向传播只解决了一半问题：给定权重，算出预测结果。但训练开始时权重全是随机的，网络算得一塌糊涂——**网络怎么知道每个权重该调大还是调小、具体改多少？**

答案就是**反向传播 (Backpropagation)**：

> **前向传播算“错了多少（损失）”，反向传播从最终误差出发，沿原路倒推回去，给每一个参数算出它该负的责任（梯度）。**

---

## 0. 为什么不能“试一试再改”？

假设一个网络只有 $2$ 个权重 $w_1, w_2$。最笨的学习办法叫**有限差分（试探法）**：
1. 保持其他不动，把 $w_1$ 加 $0.001$，重跑一遍整个网络，看误差变大了还是变小了；
2. 复原 $w_1$，再把 $w_2$ 加 $0.001$，再重跑一遍……

如果模型有 $10$ 亿个参数（如常见大模型），每走一步就要重跑 $10$ 亿零 $1$ 遍网络，根本训不完。

**反向传播的妙处在于**：它按**从后往前**的顺序，利用微积分里的**链式法则 (Chain Rule)** 把中间算好的下游误差缓存并逐层复用，**只需从输出倒推走 $1$ 遍，就能一次性算出所有 $10$ 亿个参数的梯度**，代价与一次前向传播同一量级。

---

## 数学符号说明 (Notation)

| 符号 | 含义 | 本文例子 |
| --- | --- | --- |
| $x,\ \mathbf{x}$ | 输入数据 | $x = 2$ 或 $[1, 0, -0.5]^T$ |
| $w,\ \mathbf{W}$ | 需要学习的参数（权重） | $w_1 = 3,\ w_2 = 0.5$ |
| $\hat{y},\ y$ | 模型的预测值与真实目标值 | $\hat{y} = 3,\ y = 5$ |
| $L$ | 损失函数 (Loss)：衡量预测错得有多离谱，越大越差 | $L = \frac{1}{2}(\hat{y} - y)^2 = 2$ |
| $\dfrac{\partial L}{\partial w}$ | $w$ 的梯度：把 $w$ 增加 $1$ 份时，损失 $L$ 的瞬时变化率（责任大小） | $\dfrac{\partial L}{\partial w_2} = -12$ |
| $\eta$ | 学习率 (Learning Rate)：每次按梯度调整权重的步长 | $\eta = 0.02$ |

---

## 1. 先看懂一件事：把责任“一层层往回传”

把微积分里的链式法则翻译成大白话，只有一句话：**“接力传话的放大倍数相乘”**。

假设一个两步的接力：
* 把 $w_1$ 调大一点，中间结果 $h$ 的增加量是 $w_1$ 增加量的 $2$ 倍（$\frac{\partial h}{\partial w_1} = 2$）；
* 中间结果 $h$ 每增加一点，最终损失 $L$ 就减少同样多（$\frac{\partial L}{\partial h} = -1$）。

那么把 $w_1$ 调大一点，最终损失 $L$ 会变多少？直接把两步的倍数乘起来：

$$\frac{\partial L}{\partial w_1} = \underbrace{\frac{\partial L}{\partial h}}_{\text{下游传回的误差}} \times \underbrace{\frac{\partial h}{\partial w_1}}_{\text{本层局部变化率}} = (-1) \times 2 = -2$$

关键在于：**$\frac{\partial L}{\partial h}$ 在算后面那一层时就已经算好了，往前一层传时直接拿来乘，不需要从头再算**。§0 说的“只倒推 $1$ 遍”就靠这种复用。

---

## 2. 手算一遍两层小网络：前向 → 反向 → 改权重 → 误差下降

用一个只有两个数字权重的小网络，完整走完一次学习过程：

```text
Forward :  x = 2  --(* w1=3)-->  h = 6  --(* w2=0.5)-->  y_hat = 3  -->  L = 2
Backward:        dL/dw1 = -2 <-- dL/dh = -1          <-- dL/dy_hat = -2
                                             dL/dw2 = -12
```

### 第 1 步：前向传播——算出预测值与损失

设输入 $x = 2$，真实目标 $y = 5$，初始权重 $w_1 = 3,\ w_2 = 0.5$：
1. 第 1 层：$h = w_1 x = 3 \times 2 = 6$；
2. 第 2 层：$\hat{y} = w_2 h = 0.5 \times 6 = 3$；
3. 损失（误差平方的一半，系数 $\frac{1}{2}$ 只是为了让求导后的常数干净消掉）：
   $$L = \frac{1}{2}(\hat{y} - y)^2 = \frac{1}{2}(3 - 5)^2 = 2$$

预测值 $3$ 比目标 $5$ 小了 $2$，损失为 $2$。接下来从右往左追究责任。

### 第 2 步：反向传播——从损失倒推，逐个算出梯度

1. **终点误差**：对 $L = \frac{1}{2}(\hat{y} - y)^2$ 关于 $\hat{y}$ 求导，得 $\frac{\partial L}{\partial \hat{y}} = \hat{y} - y$：
   $$\frac{\partial L}{\partial \hat{y}} = 3 - 5 = -2$$
   **符号怎么读**：$-2 < 0$，意思是**“把 $\hat{y}$ 调大一点，损失就会往负方向走（变小）”**——这完全符合直觉，因为 $3$ 偏小了，应该往 $5$ 靠近。

2. **倒退过第 2 层（$\hat{y} = w_2 h$）**：乘法对其中一个因子求导，结果就是另一个因子：
   * **$w_2$ 该负的责任（用来改 $w_2$）**：
     $$\frac{\partial L}{\partial w_2} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial w_2} = (-2) \times h = (-2) \times 6 = -12$$
   * **继续往上一层递给 $h$ 的误差**：
     $$\frac{\partial L}{\partial h} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial h} = (-2) \times w_2 = (-2) \times 0.5 = -1$$

3. **倒退过第 1 层（$h = w_1 x$）**：直接复用刚算好的 $\frac{\partial L}{\partial h} = -1$：
   * **$w_1$ 该负的责任（用来改 $w_1$）**：
     $$\frac{\partial L}{\partial w_1} = \frac{\partial L}{\partial h} \cdot \frac{\partial h}{\partial w_1} = (-1) \times x = (-1) \times 2 = -2$$

注意：**到这一步为止，$w_1$ 和 $w_2$ 的值都还没有变。** 反向传播的唯一任务就是把梯度算出来。

### 第 3 步：参数更新（梯度下降）——验证损失真的变小了

取学习率 $\eta = 0.02$，沿着梯度的**反方向**更新参数（梯度为负就调大，梯度为正就调小）：

$$\begin{aligned}
w_1^{\text{new}} &= w_1 - \eta\,\frac{\partial L}{\partial w_1} = 3 - 0.02 \times (-2) = 3.04 \\
w_2^{\text{new}} &= w_2 - \eta\,\frac{\partial L}{\partial w_2} = 0.5 - 0.02 \times (-12) = 0.74
\end{aligned}$$

用新权重重新跑一遍前向传播：

$$h^{\text{new}} = 3.04 \times 2 = 6.08, \qquad \hat{y}^{\text{new}} = 0.74 \times 6.08 = 4.4992$$

新损失降为：

$$L^{\text{new}} = \frac{1}{2}(4.4992 - 5)^2 \approx 0.1254 \ll 2$$

仅仅更新 $1$ 步，损失就从 $2$ 降到了 $0.1254$。

---

## 3. 升级到真实神经网络：ReLU 阀门与矩阵转置 $\mathbf{W}^T$

真实神经网络不是一个接一个的标量乘法，而是**线性矩阵乘法 + 非线性激活函数**交替堆叠。下面用 [Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) 的权重矩阵 $\mathbf{W} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}$ 走一遍，看激活函数和矩阵转置在反向传播中各起什么作用。

设输入 $\mathbf{x} = [1, 0, -0.5]^T$，隐藏层先做 $\mathbf{z} = \mathbf{W}\mathbf{x}$ 再过 $\operatorname{ReLU}(u) = \max(0, u)$ 得到 $\mathbf{a}$，最后用输出权重 $\mathbf{v} = [2, -1]$ 算出 $\hat{y} = \mathbf{v}\cdot\mathbf{a}$，目标 $y = 1$。整个过程如下图：左列是前向算出的值，右列是反向传回的梯度，即损失 $L$ 对该行变量的导数，与该行变量形状相同；两列之间标出每一步的运算。

```text
         forward                       backward: dL/d(.), same shape
x        [1, 0, -0.5]                  [8, 10, 12]    dL/dx
           |  z = W x                    ^  W^T (3 x 2): 2 numbers back to 3
           v                             |
z        [-0.5, 1]                     [0, 2]         delta_z
           |  a = ReLU(z)                ^  times ReLU slopes [0, 1]
           v                             |
a        [0, 1]                        [-4, 2]        dL/da
           |  y_hat = v . a              ^  times v = [2, -1]
           v                             |
y_hat    -1                            -2             dL/dy_hat
           |  L = (y_hat - y)^2 / 2      ^  times (y_hat - y) = -2
           v                             |
L        2  ------------------------>  1              dL/dL

dL/dW = delta_z x^T       x1 = 1    x2 = 0    x3 = -0.5
            delta_1 = 0        0         0            0
            delta_2 = 2        2         0           -1
```

* 反向一列从最下面的 $\partial L/\partial L = 1$ 出发，每往上一行乘以这一步的局部导数（§1 的“放大倍数相乘”）：经过 ReLU 时，第 $1$ 路的 $-4$ 乘以斜率 $0$ 被截断；经过线性层时，$\mathbf{W}^T$ 把 $2$ 维误差送回 $3$ 维。
* 最下面的表是 $\partial L/\partial\mathbf{W} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$：第 $i$ 行第 $j$ 列是 $\delta_i x_j$，像一张乘法表（下面列表的第 3 项）。

逐步计算如下：

1. **前向传播**：
   $$\mathbf{z} = \begin{bmatrix} 1 & 2 & 3 \\ 4 & 5 & 6 \end{bmatrix}\begin{bmatrix} 1 \\ 0 \\ -0.5 \end{bmatrix} = \begin{bmatrix} -0.5 \\ 1.0 \end{bmatrix} \;\xrightarrow{\operatorname{ReLU}}\; \mathbf{a} = \begin{bmatrix} 0 \\ 1 \end{bmatrix} \;\xrightarrow{\mathbf{v}\cdot\mathbf{a}}\; \hat{y} = -1, \qquad L = \frac{1}{2}(-1 - 1)^2 = 2$$

2. **穿过输出层与 ReLU（“开关阀门”）**：
   * $\dfrac{\partial L}{\partial \hat{y}} = -1 - 1 = -2$，传回给 $\mathbf{a}$ 的梯度是 $\dfrac{\partial L}{\partial \mathbf{a}} = (-2)\mathbf{v} = [-4,\ 2]^T$。
   * **经过 ReLU**：$\operatorname{ReLU}(z)$ 在 $z > 0$ 时斜率为 $1$，在 $z < 0$ 时斜率为 $0$。前向时 $z_1 = -0.5 < 0$ 被关掉了，所以反向经过这一步，第 $1$ 路梯度直接乘 $0$ 截断。把每一路的斜率排成向量 $[0, 1]^T$，与传回的梯度逐个位置相乘：
     $$\boldsymbol{\delta}_{\mathbf{z}} = \frac{\partial L}{\partial \mathbf{a}} \odot \begin{bmatrix} 0 \\ 1 \end{bmatrix} = \begin{bmatrix} -4 \times 0 \\ 2 \times 1 \end{bmatrix} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}$$
     符号 $\odot$ 表示**逐元素乘法 (Element-wise Multiplication)**：两个同样长的向量对应位置相乘，结果仍是同样长的向量（[Problem 28](../chapter-02-dot-product/28-dot-product-vs-element-wise-multiplication.md)）。注意这只说明**这个样本**不会更新第 $1$ 个神经元；只有当某个 ReLU 神经元对**所有**样本都有 $z < 0$ 时，它才永远收不到梯度，这叫“死亡 ReLU”（[Problem 18](../chapter-02-dot-product/18-dot-product-in-a-single-neuron.md) AI 拓展 §2）。

3. **穿过线性层 $\mathbf{z} = \mathbf{W}\mathbf{x}$（这里要用到矩阵转置 $\mathbf{W}^T$）**：
   * **算本层权重 $\mathbf{W}$ 的梯度**（用外积 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$）：
     $$\frac{\partial L}{\partial \mathbf{W}} = \begin{bmatrix} 0 \\ 2 \end{bmatrix}\begin{bmatrix} 1 & 0 & -0.5 \end{bmatrix} = \begin{bmatrix} 0 & 0 & 0 \\ 2 & 0 & -1 \end{bmatrix}$$
     被 ReLU 关掉的第 $1$ 个神经元梯度全为 $0$，不更新；只有激活的第 $2$ 个神经元按输入 $\mathbf{x}$ 的比例更新。

     逐个元素看，$\partial L/\partial W_{ij} = \delta_i x_j$，一步梯度下降让每条连接改变 $\Delta W_{ij} = -\eta\,\delta_i x_j$：只有输出 $i$ 收到误差、输入 $j$ 又有信号时，这条连接才会改变，所以第 $2$ 列也全为 $0$（$x_2 = 0$）。取 $\eta = 0.1$，$W_{21}$ 从 $4$ 变为 $4 - 0.1 \times 2 = 3.8$，$W_{23}$ 从 $6$ 变为 $6 - 0.1 \times (-1) = 6.1$。$W_{23}$ 变大，但 $x_3 = -0.5$ 是负的，新的 $z_2 = 3.8 - 0.5 \times 6.1 = 0.75$ 比原来的 $1$ 小，$\hat{y}$ 从 $-1$ 升到 $-0.75$，向目标 $1$ 靠近。成千上万步这样的更新之后，$\mathbf{W}$ 的取值就是网络“学到的”权重。
   * **把误差继续往上一层传给 $\mathbf{x}$**（必须用 $\mathbf{W}^T$ 把 $2$ 维误差送回 $3$ 维输入，详见 [Problem 35](../chapter-03-matrix-multiplication/35-transpose-a-weight-matrix.md) 概念入门 §2）：
     $$\frac{\partial L}{\partial \mathbf{x}} = \mathbf{W}^T\boldsymbol{\delta}_{\mathbf{z}} = \begin{bmatrix} 1 & 4 \\ 2 & 5 \\ 3 & 6 \end{bmatrix}\begin{bmatrix} 0 \\ 2 \end{bmatrix} = \begin{bmatrix} 8 \\ 10 \\ 12 \end{bmatrix}$$

---

## 4. 工程中必须知道的四个核心事实

### 4.1 一次标准训练循环的 4 步

在 PyTorch 里，代码几乎永远长这样：

<!-- verify: skip -->
```python
optimizer.zero_grad()   # 4. 清空上一轮残余的梯度（PyTorch 默认累加梯度）
loss = criterion(model(x), y)  # 1. 前向传播：构建计算图并缓存中间激活
loss.backward()         # 2. 反向传播：只计算梯度，不修改权重
optimizer.step()        # 3. 优化器（SGD / AdamW）根据梯度真正更新权重
```

记住：**`loss.backward()` 只负责算梯度，真正改权重的是 `optimizer.step()`**。

### 4.2 为什么训练比推理吃多得多的显存？

看上面第 3 节的权重梯度公式：$\frac{\partial L}{\partial \mathbf{W}} = \boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$，并且 ReLU 反向需要知道前向时 $\mathbf{z}$ 的正负号。这意味着：

> **前向传播算出来的每一层中间激活值（$\mathbf{x}$、$\mathbf{z}$ 等），必须全部留在显存里，一直等到反向传播退回到这一层用完才能释放。**

推理时不需要算梯度（`torch.no_grad()`），算完一层就可以丢掉上一层的中间结果；训练时却要把所有层的激活同时攥在手里。遇到显存不够时，工程上常用 **激活检查点 (Activation Checkpointing)**：前向时只挑关键节点存下来，反向退到某一段时现场重算那几层的激活，用算力换显存。

### 4.3 梯度消失、梯度爆炸与残差连接

反向传播是一路把各层的局部导数连乘回去：
* 如果每层都把信号缩小成 $0.5$ 倍，乘过 $20$ 层就变成 $0.5^{20} \approx 10^{-6}$——浅层几乎收不到任何更新信号，称为**梯度消失 (Vanishing Gradients)**；
* 如果每层放大 $2$ 倍，乘过 $20$ 层就变成 $2^{20} \approx 10^6$，称为**梯度爆炸 (Exploding Gradients)**。用这样的梯度更新，一步就可能把权重推得很远、让损失骤增；如此反复，数值会超出浮点数的范围（fp16 最大约为 $6.5 \times 10^4$）变成 `inf`，再参与运算（如 $\infty - \infty$）就得到 `NaN`。常用的对策之一是梯度裁剪（[Problem 5](../chapter-01-vector-foundations/05-vector-magnitude-l2-norm-weight-decay.md)）。
* **残差连接 (Residual Connection)**：ResNet 和 Transformer 让每一块的输出等于输入加上这一块的计算结果，$\mathbf{y} = \mathbf{x} + F(\mathbf{x})$。反向传播时，误差可以沿着“$+\,\mathbf{x}$”这条支路原样传回，不必穿过 $F$ 的连乘，深层的误差因此能直接到达浅层。推导与数值例子见 [Problem 14](../chapter-01-vector-foundations/14-add-three-input-feature-vectors.md) AI 拓展 §1。

### 4.4 常见误区

* **忘记 `zero_grad()`**：PyTorch 的 `.backward()` 会把新梯度**加到**原有 `.grad` 上（方便做梯度累加模拟大批量），每步更新前忘了清零，梯度就会越积越大。
* **忽略激活函数的平坦区**：Sigmoid 两端导数趋近 $0$、ReLU 负半轴导数为 $0$，落在这些区域的样本几乎传不回梯度（§3 的 ReLU 阀门）。

---

> **核心要点 (Key Takeaway)**:  
> **反向传播是用链式法则沿计算图从后往前复用中间梯度、只需一遍倒推就同时算出全部参数梯度的算法。**
>
> 训练时，前向传播把输入层层算成损失 $L$ 并暂存中间激活；反向传播沿原路把误差传回每一层（线性层用 $\mathbf{W}^T$ 送回误差、用 $\boldsymbol{\delta}_{\mathbf{z}}\mathbf{x}^T$ 算权重梯度，激活函数处乘上局部斜率）；最后由优化器根据梯度更新参数。
