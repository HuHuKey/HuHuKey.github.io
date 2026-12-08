---
title: 参数平均与模型融合：从 Polyak–Ruppert、EMA、SWA 到 Model Soups
date: 2026-12-08 23:10:00
categories:
  - 机器学习与信息论
tags:
  - 参数平均
  - EMA
  - SWA
  - Model Soups
  - 强化学习
katex: true
description: 系统梳理预测集成与参数空间融合的本质差异，拆解 Polyak–Ruppert、EMA、SWA、Lookahead、Mean Teacher、DINO 与 Model Soups 的数学机制、失效边界与强化学习应用。
---

在深度学习与强化学习训练中，我们经常会遇到各种“把多个权重合在一起”的做法：有时是推理前把几个检查点求平均（SWA / Model Soups），有时是训练时维护一个动量影子网络（EMA / Target Network），有时则是多模型输出投票（Snapshot Ensembles）。它们公式长得非常像，但**平均的对象、历史依赖以及是否反馈进训练闭环**却截然不同。

## 一、两种融合空间：预测空间 vs 参数空间

设模型为 $f_\theta(x)$，非负权重系数满足 $\sum_i w_i = 1$：

- **预测空间融合（Output / Prediction Ensemble）**：保留多个独立模型，推理时分别前向计算再聚合输出：
  $$
  \hat{y} = \sum_i w_i f_{\theta_i}(x)
  $$
  在分类任务中，硬多数投票、概率平均与 logits 平均对应不同的聚合规则。优势是容忍异构架构，代价是推理开销随成员数 $M$ 线性增长。
- **参数空间融合（Weight Averaging / Model Fusion）**：先在权重空间求加权平均 $\bar{\theta} = \sum_i w_i \theta_i$，再只做一次前向计算 $f_{\bar{\theta}}(x)$。

需要警惕一个常见误区：对于非线性神经网络，一般有

$$
f_{\bar{\theta}}(x) \neq \sum_i w_i f_{\theta_i}(x)
$$

一个简单的标量反例：设 $f_\theta(x) = \theta^2 x$，三个候选参数为 $1, 2, 3$，在 $x=1$ 处预测空间的等权平均输出为 $(1+4+9)/3 = 14/3$，而参数均值 $\bar{\theta}=2$ 对应的输出是 $4$。因此**参数平均并不是预测集成的无损压缩**，也并不天然保证性能提升。

---

## 二、主流方法谱系与横向对照

| 方法 | 参数来源与平均机制 | 是否反馈进训练 | 核心用途 |
| :--- | :--- | :--- | :--- |
| **Polyak–Ruppert**（1988–1992） | 同一随机优化轨迹累积等权平均 | 否 | 降低随机逼近方差、改善渐近收敛 |
| **EMA**（指数移动平均） | 同一轨迹指数衰减加权 | 视用法而定 | 平滑参数波动、稳定目标跟踪 |
| **Snapshot Ensembles**（2017） | 周期余弦退火快照，**输出空间**聚合 | 否 | 单次训练低成本获得多模型集成 |
| **Mean Teacher**（2017） | 学生参数 EMA 更新教师 | 间接（一致性损失） | 半监督学习 |
| **SWA**（2018） | 训练后期高/周期学习率采样，等权平均 | 否 | 寻找低损失宽谷中心，提升泛化 |
| **Lookahead**（2019） | 快慢权重周期插值并**回写**快权重 | 直接 | 稳定内层优化器轨迹 |
| **DINO**（2021） | 学生 EMA 动量教师 + 中心化/锐化 | 间接（跨视图蒸馏） | 无标签自监督表征学习 |
| **Model Soups**（2022） | 共同预训练起点的多组微调变体平均 | 否 | 跨超参/训练方案融合 |

### 1. Polyak–Ruppert 与 EMA 的递推视角

累积等权平均可写为递推形式：

$$
\bar{\theta}_t = \bar{\theta}_{t-1} + \frac{\theta_t - \bar{\theta}_{t-1}}{t}
$$

而指数移动平均（EMA）按固定衰减系数 $\beta \in (0, 1)$ 更新：

$$
\bar{\theta}_t = \beta \bar{\theta}_{t-1} + (1 - \beta)\theta_t = \beta^t \bar{\theta}_0 + (1 - \beta)\sum_{i=1}^{t} \beta^{t-i}\theta_i
$$

其半衰期为 $\ln(0.5)/\ln\beta$，有效记忆尺度约为 $1/(1-\beta)$ 步。$\beta$ 越大，短期噪声压制越强，但跟踪新分布的滞后也越明显。工程实践中必须明确更新频率、初始化方式以及是否做初期偏差校正。

### 2. SWA、Lookahead 与 Model Soups

- **SWA（Stochastic Weight Averaging）**：标准 SWA 不只是事后把几个 checkpoint 随便平均，而是配合训练后期的恒定或周期学习率让参数在低损失区域边界持续探索，再计算 $\theta_{\text{SWA}} = \frac{1}{K}\sum_{k=1}^K \theta_{t_k}$。如果网络包含 Batch Normalization，平均后必须重新统计其运行均值与方差。
- **Lookahead**：内层优化器先走 $k$ 步得到快权重 $\theta_f$，再由慢权重插值 $\theta_s \leftarrow \theta_s + \alpha(\theta_f - \theta_s)$ 并**回写** $\theta_f \leftarrow \theta_s$，直接改变下一轮优化的起点。
- **Model Soups**：从**同一个预训练模型**出发微调出多个变体。`Uniform Soup` 对所有候选等权平均；`Greedy Soup` 则按验证集表现排序，逐个尝试加入，仅保留能提升验证指标的成员（切忌用测试集筛选）。

---

## 三、参数平均为何有效？又在何时失效？

参数平均能否奏效，取决于损失地形的三个几何性质：

1. **平坦极小值（Flat Minima）**：在驻点附近做局部二次展开 $L(\theta+\epsilon) \approx L(\theta) + \frac{1}{2}\epsilon^\top H \epsilon$。同一轨迹或相邻解的平均往往落向曲率更低的平坦区域，但平坦性依赖参数化方式，本身并非泛化的充分条件。
2. **线性模式连通性（Linear Mode Connectivity, LMC）**：考察插值路径 $\theta(\alpha) = (1-\alpha)\theta_A + \alpha\theta_B, \alpha \in [0, 1]$ 上的损失变化。若两点间存在高损失屏障（Barrier），直接线性平均就会严重掉点。
3. **神经元置换对称性（Permutation Symmetry）**：隐藏层神经元交换位置不改变网络函数，因此独立随机初始化训练出的两个网络即使结构完全相同，参数语义也可能错位，盲目平均几乎必然失效。共享预训练起点或同一轨迹的后期快照才是安全候选。

此外，当特征顺序、归一化统计量、动作空间定义或输出标度不一致时禁止直接平均；整型或布尔型 buffer 以及优化器内部动量状态也不应默认算术平均。

---

## 四、在强化学习中的边界与选型建议

强化学习文献常把目标网络更新 $\theta_{\text{target}} \leftarrow (1-\tau)\theta_{\text{target}} + \tau \theta_{\text{critic}}$ 称为 *Polyak averaging*，但从数学上看它其实是 $\beta = 1-\tau$ 的 **EMA**，核心作用是稳定自举（bootstrapping）目标，而不是直接构造部署策略。

在策略梯度类算法（如 PPO）中，旧策略 $\pi_{\text{old}}$ 是采样时的行为策略快照，绝不能直接替换成 EMA 教师去改写重要性采样比率的分母。更稳妥的实验验证顺序通常是：

1. 先对同源训练轨迹的后期快照做事后平均，与单点最优 checkpoint 及预测空间集成做严格对照；
2. 确认参数空间存在正向收益后，再逐步引入学习率调度（SWA）、共同起点 Policy Soups 或 Lookahead 优化器，避免同时改动多个变量导致归因模糊。

---

## 延伸文献

- Polyak & Juditsky (1992), *Acceleration of Stochastic Approximation by Averaging*
- Huang et al. (2017), *Snapshot Ensembles: Train 1, Get M for Free* ([arXiv:1704.00109](https://arxiv.org/abs/1704.00109))
- Tarvainen & Valpola (2017), *Mean teachers are better role models* ([arXiv:1703.01780](https://arxiv.org/abs/1703.01780))
- Izmailov et al. (2018), *Averaging Weights Leads to Wider Optima and Better Generalization* ([arXiv:1803.05407](https://arxiv.org/abs/1803.05407))
- Zhang et al. (2019), *Lookahead Optimizer: k steps forward, 1 step back* ([arXiv:1907.08610](https://arxiv.org/abs/1907.08610))
- Caron et al. (2021), *Emerging Properties in Self-Supervised Vision Transformers (DINO)* ([arXiv:2104.14294](https://arxiv.org/abs/2104.14294))
- Wortsman et al. (2022), *Model Soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time* ([ICML 2022](https://proceedings.mlr.press/v162/wortsman22a.html))
