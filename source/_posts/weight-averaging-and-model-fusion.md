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
description: 深度推导预测空间集成与参数空间融合的数学与几何本质：涵盖损失地形二阶泰勒曲率增益、Polyak–Ruppert 渐近最优协方差、EMA 半衰期与频域滤波、SWA 高维高斯球壳采样与 BN 重校准、Lookahead 双环动力学、DINO 防坍塌中心化锐化、Model Soups 切空间近似与置换对称性屏障，以及强化学习与扩散模型工程实战规范。
---

在现代深度学习、自监督表征、扩散生成与深度强化学习的训练代码中，“对多组模型权重求线性组合”几乎无处不在：有时是在单个随机梯度轨迹上实时维护指数滑动影子权重（**EMA**，如扩散模型 DiT/KiT 中的 $\beta=0.9999$ 或 DQN/SAC 中的 Target Network），有时是在训练尾声用高学习率环游损失盆地后求等权算术平均（**SWA**），有时是在快慢双环之间周期性插值回写（**Lookahead**），有时则是把共享预训练起点的几十个不同超参微调变体在推理前直接融合成单模型（**Model Soups**）。

这些方法写出来的更新式往往只有短短一行 $\bar{\theta} = \sum_i w_i \theta_i$，但如果混淆了**它们作用于参数空间还是函数输出空间**、**是否反向介入后续梯度求值闭环**、以及**线性模式连通性（LMC）与归一化统计量绑定边界**，轻则白白损失验证集精度，重则在强化学习重要性采样或批归一化网络中引发静默崩溃。本文将整条技术谱系的数学推导、高维损失几何与工程禁区彻底讲透。

## 一、函数空间集成 vs 参数空间融合：非线性失配与二阶泰勒曲率推导

设神经网络参数化映射为 $f_\theta: \mathcal{X} \to \mathbb{R}^C$，给定 $M$ 组候选参数 $\{\theta_1, \dots, \theta_M\}$ 及满足单纯形约束的非负混合系数 $w_i \ge 0, \sum_{i=1}^M w_i = 1$，存在两种截然不同的聚合空间：

1. **函数/预测空间集成（Prediction / Function-Space Ensemble）**：保留全部 $M$ 组参数，推理时对每个输入 $x$ 独立执行 $M$ 次前向传播后聚合输出：
   $$
   \hat{f}_{\mathrm{ens}}(x) = \sum_{i=1}^{M} w_i f_{\theta_i}(x)
   $$
   （注：在多分类问题中，对概率向量求算术平均 $\sum_i w_i \mathrm{softmax}(z_i)$ 与对 Logits 求平均后再归一化 $\mathrm{softmax}(\sum_i w_i z_i)$ 并不等价——后者在代数上对应各模型预测概率的**加权几何平均并重归一化**，往往具有更锐利的置信度边界。）由于逐点损失 $\ell(y, \hat{y})$（如均方误差、交叉熵、KL 散度）关于预测值 $\hat{y}$ **普遍是严格凸函数**，由琴生不等式（Jensen's Inequality）无条件成立：
   $$
   \ell\left(y,\ \sum_{i=1}^{M} w_i f_{\theta_i}(x)\right) \le \sum_{i=1}^{M} w_i \,\ell\big(y, f_{\theta_i}(x)\big)
   $$
   即**预测空间集成在数学上几乎无条件不劣于成员平均损失**，且支持异构网络混合；唯一硬伤是推理算力、延迟与显存随成员数 $M$ 严格线性膨胀。

2. **参数/权重空间融合（Weight Averaging / Parameter-Space Fusion）**：在离线或在线阶段直接压缩为单一参数向量 $\bar{\theta} = \sum_{i=1}^{M} w_i \theta_i$，推理时仅做**单次前向计算** $f_{\bar{\theta}}(x)$，享受**零额外推理延迟与显存开销**。

### 为什么参数平均不满足全局 Jensen 不等式，却依然在局部奏效？

深度神经网络关于参数 $\theta$ 是高度非凸非线性的，一般而言 $f_{\bar{\theta}}(x) \neq \sum_i w_i f_{\theta_i}(x)$。当 $\theta_1, \theta_2$ 分处两个被高损失山脊隔开的独立局部极小值盆地时，中点 $\frac{1}{2}(\theta_1 + \theta_2)$ 的损失甚至可能退化到随机猜测水平。

然而，**当所有候选参数 $\{\theta_i\}_{i=1}^M$ 落在同一个局部近似凸的损失盆地（Basin）内部**，满足 $\|\theta_i - \bar{\theta}\|$ 适度小且局部 Hessian 矩阵 $H = \nabla^2_\theta \mathcal{L}(\bar{\theta}) \succeq 0$ 半正定时，在质心 $\bar{\theta} = \frac{1}{M}\sum_{i=1}^M \theta_i$ 处对总体损失 $\mathcal{L}(\theta_i)$ 做二阶泰勒展开：

$$
\mathcal{L}(\theta_i) \approx \mathcal{L}(\bar{\theta}) + \nabla_\theta \mathcal{L}(\bar{\theta})^\top (\theta_i - \bar{\theta}) + \frac{1}{2}(\theta_i - \bar{\theta})^\top H (\theta_i - \bar{\theta})
$$

对 $i = 1, \dots, M$ 求算术平均，注意到一阶线性梯度项因 $\sum_{i=1}^M (\theta_i - \bar{\theta}) = \mathbf{0}$ **精确抵消为零**，立即得到参数平均相对于成员平均损失的**曲率增益方程**：

$$
\frac{1}{M}\sum_{i=1}^{M}\mathcal{L}(\theta_i) - \mathcal{L}(\bar{\theta}) \approx \frac{1}{2M}\sum_{i=1}^{M} (\theta_i - \bar{\theta})^\top H (\theta_i - \bar{\theta}) = \frac{1}{2}\mathrm{Tr}\big(H \cdot \Sigma_\theta\big) \ge 0
$$

其中 $\Sigma_\theta = \frac{1}{M}\sum_{i=1}^M (\theta_i - \bar{\theta})(\theta_i - \bar{\theta})^\top$ 是候选检查点在参数空间的样本协方差矩阵！这个极简公式揭示了参数平均最核心的物理图景：
- 在随机梯度噪声驱动下，单个检查点 $\theta_i$ 在损失峡谷的**陡峭高曲率方向**（$H$ 的大特征值方向）来回剧烈震荡，贡献了高昂的二次波动损失；
- 求质心 $\bar{\theta}$ 恰好将高曲率正交方向上的随机振荡正负抵消，把参数精准推回峡谷底部的中心轴线，增益幅度精确正比于 $\frac{1}{2}\mathrm{Tr}(H \Sigma_\theta)$！

## 二、主流参数平均与融合谱系全景对照

按“参数来源是单条轨迹还是多分支微调”以及“平均权重是否回流改变后续训练梯度”，主流方法可归纳为一张清晰的演化谱系表：

| 方法名称 | 候选参数生成机制 | 权重分配策略 | 是否回流干预训练闭环 | 核心解决痛点与典型场景 |
| :--- | :--- | :--- | :---: | :--- |
| **Polyak–Ruppert**（1988–1992） | 单条 SGD 轨迹后段连续迭代点 | 累积等权算术平均 $1/t$ | 否（纯事后/旁路统计） | 消除大步长随机逼近稳态噪声，达渐近最优协方差 |
| **EMA**（指数滑动平均） | 单条优化轨迹全过程迭代点 | 指数衰减权重 $(1-\beta)\beta^{t-i}$ | 视角色而定（生成评估否；RL 目标是） | 压制高频梯度抖动（扩散模型 $\beta=0.9999$ 标配） |
| **Snapshot Ensembles**（2017） | 单次训练周期余弦退火跳入多个盆地 | **输出概率空间**等权平均 | 否 | 跨不同盆地不满足线性连通，故只能在输出端集成 |
| **Mean Teacher**（2017） | 学生网络在线轨迹 | 学生权重的 EMA 影子教师 | **间接**（提供一致性监督损失） | 半监督学习在无标签样本上构造平稳伪目标 |
| **SWA**（2018） | 训练后 25% 阶段恒定高/周期学习率环游 | 离散周期快照等权平均 $1/K$ | 否（需事后重算 BN 统计量） | 跳出尖锐极小值，收敛至宽平坦盆地几何质心 |
| **Lookahead**（2019） | 内层快优化器向前探索 $k$ 步 | 慢权重线性插值 $\alpha$ | **直接强回写**（$\theta_{\text{fast}} \leftarrow \theta_{\text{slow}}$） | 在线压缩内层高方差优化器（如 Adam/SGD）振荡 |
| **DINO / BYOL**（2020–2021） | 学生网络多视角增强训练轨迹 | 余弦退火 EMA 动量教师 + 中心化锐化 | **间接**（自监督跨视图蒸馏目标） | 无负样本自监督学习防止表征坍塌的动力学支柱 |
| **Model Soups**（2022） | **共享同一预训练起点**的多组超参微调分支 | 等权（Uniform）或验证集贪心子集（Greedy） | 否（单次前向零开销部署） | 吸收多超参微调多样性，显著提升 ID 与 OOD 泛化 |

## 三、单轨迹时间平均：Polyak–Ruppert 渐近最优性与 EMA 工程细节

### 1. Polyak–Ruppert 定理：为什么“大步长探索 + 轨迹求平均”能达理论下界？

在随机梯度下降 $\theta_{t+1} = \theta_t - \eta_t \big(\nabla \mathcal{L}(\theta_t) + \xi_t\big)$（其中 $\mathbb{E}[\xi_t]=0, \mathrm{Cov}(\xi_t)=S$）中，经典 Robbins–Monro 收敛定理偏好 $\eta_t = \eta_0 / t$ 的步长衰减；但 $\eta_t \propto 1/t$ 存在一个致命工程缺陷：如果初始步长 $\eta_0$ 小于最小曲率特征值倒数 $\frac{1}{2\lambda_{\min}(H)}$，收敛速度会退化得极其缓慢，而实际训练中我们根本不知道 $H$ 的最小特征值！

Polyak (1990) 与 Ruppert (1988) 证明了一个震撼随机逼近领域的结论：**故意采用衰减更慢的大步长 $\eta_t = \eta_0 t^{-\alpha}$，其中 $\alpha \in (1/2, 1)$**（允许单点 $\theta_t$ 在最优解 $\theta^*$ 周围保持较大振幅持续游走而不迅速冻死），同时在旁路维护算术递推平均：

$$
\bar{\theta}_t = \bar{\theta}_{t-1} + \frac{1}{t}(\theta_t - \bar{\theta}_{t-1}) = \frac{1}{t}\sum_{i=1}^{t} \theta_i
$$

则平均估计量 $\sqrt{t}(\bar{\theta}_t - \theta^*)$ 依分布渐近收敛于零均值正态分布：

$$
\sqrt{t}(\bar{\theta}_t - \theta^*) \xrightarrow{d} \mathcal{N}\Big(\mathbf{0},\ H^{-1} S H^{-1}\Big)
$$

注意极限协方差矩阵 $H^{-1} S H^{-1}$ **与初始步长常数 $\eta_0$ 完全无关**，且精确达到了局部参数估计的 **Cramér–Rao 信息下界**！这就是“优化用较大步长防卡死、评估用轨迹平均消方差”在数学上的最深层根基。

### 2. EMA 的有效记忆窗口、偏差校正与更新频率换算坑点

在非凸深度学习漫长的训练前期，参数距离收敛盆地很远，若像累积等权平均那样把第 1 个 Epoch 的垃圾权重一直保留 $1/T$ 权重会造成严重拖尾。**指数移动平均（EMA）**相当于给历史轨迹加了一扇指数衰减的低通滤波器：

$$
\bar{\theta}_t = \beta \bar{\theta}_{t-1} + (1 - \beta)\theta_t = \beta^t \bar{\theta}_0 + (1 - \beta)\sum_{i=1}^{t} \beta^{t-i}\theta_i, \qquad \beta \in (0, 1)
$$

工程调参时绝不能靠感觉拍 $\beta$，必须结合总更新步数换算其**有效记忆尺度 $N_{\mathrm{eff}} \approx \frac{1}{1-\beta}$** 与**权重半衰期 $T_{1/2} = \frac{\ln 0.5}{\ln \beta} \approx \frac{0.693}{1-\beta}$**：

| 衰减系数 $\beta$ | 有效记忆步数 $N_{\mathrm{eff}}$ | 半衰期 $T_{1/2}$（权重衰减 50% 步数） | 99% 历史权重覆盖窗口（$\approx 4.6 N_{\mathrm{eff}}$） | 典型适用总步数与代表场景 |
| :---: | :---: | :---: | :---: | :--- |
| `0.99` | 100 步 | 69 步 | 458 步 | 短周期微调或每若干 Epoch 才更新一次 |
| `0.995` | 200 步 | 138 步 | 919 步 | 强化学习软目标网络（对应 $\tau = 0.005$，如 SAC/TD3） |
| `0.999` | 1,000 步 | 693 步 | 4,603 步 | 中等规模视觉/语言监督训练（几万步级） |
| `0.9999` | **10,000 步** | **6,931 步** | **46,050 步** | 大规模扩散与流匹配基础模型（DiT 400K 步、KiT 50K 步） |

**三个极易踩中的工程陷阱**：
1. **短训练配超大 $\beta$ 的欠热身事故**：如果整个微调只有 $5,000$ 个 step，却照抄扩散大模型论文设 $\beta = 0.9999$，那么训练结束时初始权重 $\bar{\theta}_0$ 的残留比例仍高达 $0.9999^{5000} \approx \mathbf{60.65\%}$！解决方法要么采用随步数增长的动态预热调度 $\beta_t = \min\big(\beta_{\max},\ \frac{1+t}{10+t}\big)$，要么以训练起点的活跃权重直接拷贝初始化 $\bar{\theta}_0 \leftarrow \theta_0$（注意：若以 $\mathbf{0}$ 初始化则必须除以 $1 - \beta^t$ 做零偏置校正，但拷贝初始化时严禁再除以 $1-\beta^t$，否则初期权重范数会爆表）。
2. **隔 $k$ 步更新一次的等效衰减率换算**：为省显存带宽，很多框架（如 Diffusion-TS 每 10 步更新一次 EMA）并非每步更新。若每 $k$ 个优化步才执行一次 $\bar{\theta} \leftarrow \beta_k \bar{\theta} + (1-\beta_k)\theta$，要维持与每步更新 $\beta_1$ 相同的物理时间半衰期，必须设 $\beta_k = \beta_1^k$（例如 $\beta_1 = 0.9999, k = 10 \implies \beta_{10} \approx 0.999$）。
3. **非浮点统计 Buffer 的污染**：PyTorch `state_dict()` 中不仅有可导浮点参数，还有 `BatchNorm` 的 `num_batches_tracked`（`int64`）或布尔掩码，直接做浮点加权会引发类型错误或数值失真，只应对浮点可学习参数执行插值。

## 四、训练闭环耦合谱系：SWA、Lookahead 与 DINO 防坍塌动力学

### 1. SWA（Stochastic Weight Averaging）：高维球壳几何与 BN 重校准

Izmailov et al. (UAI 2018, [arXiv:1803.05407](https://arxiv.org/abs/1803.05407)) 指出：如果在常规余弦退火到接近 $0$ 的最后几个 checkpoint 上求平均，几乎没有任何泛化提升——因为学习率趋零时，参数已经冻死在同一个窄局部极小点上。

**SWA 的核心在于“主动维持高学习率采样 + 离散周期平均”**：在完成前 75% 常规训练后，将学习率切换为**恒定较高值或短周期循环退火**，每走完一个周期采集一次快照 $\theta_{t_k}$，计算 $\theta_{\mathrm{SWA}} = \frac{1}{K}\sum_{k=1}^K \theta_{t_k}$。其几何直觉源于**高维概率测度集中现象（Concentration of Measure）**：在几千万维的参数空间 $\mathbb{R}^d$ 中，协方差为 $\sigma^2 I$ 的高斯扰动向量范数高度集中在半径为 $\sqrt{d}\sigma$ 的薄球壳上，根本不会落到球心！恒定高学习率 SGD 就像沿着低损失椭球盆地的**外壁球壳表面**高速滑行，每一个单点快照都贴在损失偏高的盆地边缘，唯有对球壳上分散的 $K$ 个点求算术平均，才能一步刺穿高维球壳、落入单步 SGD 永远踩不到的**宽平坦盆地几何中心**。

**关键工程步骤 —— BatchNorm 运行统计量重校准**：训练期采集各快照时，BN 层记录的是各自权重下的局部激活均值/方差；拼合成全新的 $\theta_{\mathrm{SWA}}$ 后，内部各层激活分布已经整体偏移，沿用旧统计量或对旧统计量直接算术平均都会导致推理准确率雪崩。必须在训练结束后冻结 $\theta_{\mathrm{SWA}}$，在训练集上**纯前向空跑一个 Epoch** 刷新所有 BN 层的 `running_mean` 与 `running_var`（注：现代 Transformer 普遍采用仅按当前样本自身特征维归一化的 **LayerNorm / RMSNorm**，无跨样本运行状态，因此天然免疫此问题，可直接零成本平均！）。

### 2. Lookahead 与 DINO 自监督动量教师

- **Lookahead 优化器（Zhang et al., NeurIPS 2019, [arXiv:1907.08610](https://arxiv.org/abs/1907.08610)）**：与 SWA/EMA 旁路围观不同，Lookahead 让任意内层优化器（如 AdamW）从当前慢权重 $\phi_{t-1}$ 出发向前探索 $k$（通常 $5\sim 10$）步到达快权重 $\theta_{t, k}$，随后更新慢权重 $\phi_t = \phi_{t-1} + \alpha(\theta_{t, k} - \phi_{t-1})$，并**立刻强制将快权重拉回慢权重位置 $\theta_{t+1, 0} \leftarrow \phi_t$**（“前进 $k$ 步，退回半步”），在线削减病态曲率方向上的高方差梯度漂移。
- **DINO 自监督防坍塌耦合（Caron et al., ICCV 2021, [arXiv:2104.14294](https://arxiv.org/abs/2104.14294)）**：在完全没有负样本对比的跨视图自蒸馏 $\min_{\theta_s} H\big(P_t(x_1),\ P_s(x_2)\big)$ 中，如果教师直接共享学生权重 $\theta_t = \theta_s$，网络在几步之内就会坍塌为对所有输入输出同一个常数向量。DINO 之所以能涌现出惊艳的语义分割注意力，靠的是**余弦退火 EMA 教师**（$\beta_t$ 从 $0.996$ 平滑升至 $1.0$）与**中心化（Centering）+ 锐化（Sharpening）**的精密三角制衡：
  $$
  P_t(x) = \mathrm{softmax}\left(\frac{g_{\theta_t}(x) - c}{\tau_t}\right), \qquad c \leftarrow m c + (1 - m)\frac{1}{B}\sum_{b=1}^{B} g_{\theta_t}(x_b)
  $$
  减去指数滑动均值中心 $c$ 阻止了某一个维度独大（防单点坍塌），而极低的教师温度 $\tau_t = 0.04 < \tau_s = 0.1$ 阻止了输出退化为均匀分布（防均匀坍塌），两者只有挂在滞后平滑的 EMA 动量教师上才能形成稳定的自举不动点。

## 五、多分支微调融合：Model Soups、线性模式连通性与置换对称性屏障

### 1. Model Soups 的切空间近似与 Greedy Soup 黄金配方

在做超参数网格搜索（不同学习率、权重衰减、数据增强、随机种子）微调预训练大模型（如 CLIP、ViT、BERT/LLM）时，传统做法是挑出验证集最高的那 **1 个**模型上线，把其余耗费巨资训练的几十个模型全部扔进回收站。Wortsman et al. (ICML 2022, [arXiv:2203.05482](https://arxiv.org/abs/2203.05482)) 提出的 **Model Soups** 证明：由于所有微调分支都从**同一个预训练检查点 $\theta_0$** 出发且微调步长较小，它们天然落在同一个满足**线性模式连通性（Linear Mode Connectivity, LMC）**的低损失盆地内！

在预训练锚点 $\theta_0$ 附近做一阶切空间线性化（Neural Tangent Approximation）：

$$
f_{\bar{\theta}}(x) \approx f_{\theta_0}(x) + \nabla_\theta f_{\theta_0}(x)^\top (\bar{\theta} - \theta_0) = \sum_{i=1}^{M} w_i \Big(f_{\theta_0}(x) + \nabla_\theta f_{\theta_0}(x)^\top (\theta_i - \theta_0)\Big) \approx \sum_{i=1}^{M} w_i f_{\theta_i}(x)
$$

这从理论上解释了为什么在微调偏移量 $\|\theta_i - \theta_0\|$ 较小时，**单次推理的参数平均 $f_{\bar{\theta}}(x)$ 能够一阶逼近昂贵的多模型 Logits 集成**！实践中，`Uniform Soup`（全部候选等权平均）很容易被网格搜索里某两个训崩的极端超参分支拖垮，而 **`Greedy Soup`（贪心汤）**则是几乎稳赚不赔的工业级标准答案：
1. 将所有 $M$ 个微调模型按**独立验证集（Validation Set，严禁触碰测试集！）**准确率从高到低排序：$\theta_{(1)}, \theta_{(2)}, \dots, \theta_{(M)}$；
2. 初始化汤池 $\mathcal{S} = \{\theta_{(1)}\}$；
3. 按序遍历 $k = 2, \dots, M$：试探性计算临时等权均值 $\theta_{\mathrm{try}} = \frac{1}{|\mathcal{S}|+1}\big(\theta_{(k)} + \sum_{\theta \in \mathcal{S}}\theta\big)$，**仅当 $\mathrm{ValMetric}(\theta_{\mathrm{try}}) \ge \mathrm{ValMetric}(\theta_{\mathcal{S}})$ 时才正式将 $\theta_{(k)}$ 纳入 $\mathcal{S}$**，否则直接跳过。

按此贪心构造，最终模型在验证集上**数学保证不劣于单点最优模型 $\theta_{(1)}$**，且在 ImageNet-A / ImageNet-R / ObjectNet 等分布外（OOD）测试集上往往取得显著超越所有单体的抗分布漂移增益。

### 2. 何时绝对失效？置换对称性群与损失屏障（Loss Barrier）

定义两个参数解 $\theta_A, \theta_B$ 之间的线性插值损失屏障高度：

$$
\mathcal{B}(\theta_A, \theta_B) = \sup_{\alpha \in [0, 1]} \mathcal{L}\big((1-\alpha)\theta_A + \alpha\theta_B\big) - \frac{1}{2}\big(\mathcal{L}(\theta_A) + \mathcal{L}(\theta_B)\big)
$$

为什么**两个从不同随机初始化从头独立训练（Trained from Scratch）的同架构网络直接求平均必定彻底失效（$\mathcal{B} \gg 0$）**？核心罪魁祸首是神经网络庞大的**神经元置换对称性（Permutation Symmetry）**：对任意两层 MLP $f(x) = W_2 \sigma(W_1 x)$ 及任意置换矩阵 $\Pi$（每行每列恰有一个 $1$，$\Pi^\top \Pi = I$），做参数变换 $W'_1 = \Pi W_1,\ W'_2 = W_2 \Pi^\top$，网络在函数空间**逐点恒等 $f'(x) \equiv f(x)$**（宽度为 $d$ 的单隐藏层就有 $d!$ 种等价排列）。独立随机初始化的两个网络各自落入不同的置换对称分支——模型 A 的第 1 号神经元检测“边缘”，模型 B 的第 1 号神经元检测“颜色”，直接算术平均 $\frac{1}{2}(W_A + W_B)$ 会把功能完全错位的特征通道强行揉成乱码（除非先通过 Git Re-Basin 等线性指派算法显式求解最优通道对齐置换 $\min_\Pi \|\theta_A - \Pi(\theta_B)\|_2^2$）。

## 六、强化学习与扩散基础模型中的参数平均实战铁律

在强化学习与生成建模工程中应用参数平均时，有四条必须严格遵守的边界红线：

1. **Off-Policy 目标网络 $\tau$-更新是自举稳定器，不自动等于最优部署策略**：在 DQN、DDPG、TD3、SAC 乃至 Dreamer V3 Critic 中，$\theta_{\mathrm{target}} \leftarrow (1-\tau)\theta_{\mathrm{target}} + \tau \theta$（实质是 $\beta = 1-\tau$ 的 EMA）的核心使命是减缓 Bellman 目标 $r + \gamma Q_{\theta_{\mathrm{target}}}(s', a')$ 的移动速度以防 TD 自举发散；由于存在明显滞后，训练未完全收敛前 $\theta_{\mathrm{target}}$ 性能通常落后于在线策略，只有在训练末期平稳振荡阶段对 Actor 做短窗口 EMA/SWA 才能带来评估方差压制。
2. **On-Policy PPO / GRPO 严禁将行为采样锚点 $\pi_{\mathrm{old}}$ 替换为 EMA 权重**：在 PPO 截断目标 $\min\big(r_t(\theta)\hat{A}_t, \mathrm{clip}(r_t(\theta), 1\pm\epsilon)\hat{A}_t\big)$ 中，重要性采样比率的分母 $r_t(\theta) = \frac{\pi_\theta(a_t \mid s_t)}{\pi_{\mathrm{old}}(a_t \mid s_t)}$ **必须是当时真实与环境交互采集该批轨迹的那组精确快照权重**！一旦把分母偷换成某个滞后的 EMA 影子权重，重要性采样无偏性立刻破产，KL 信任域约束也会彻底错位。正确做法是：训练闭环内部丝毫不改 $\pi_{\mathrm{old}}$，仅在训练图之外独立维护一份只读的旁路 `EMA / SWA Policy` 用于样本外评估打榜。
3. **带在线观测归一化器（`RunningMeanStd`）的 RL 策略严禁只平均权重不锁定统计量**：在连续控制与量化交易 RL 中，策略网络前端通常串联着随步数不断演化的状态均值/方差归一化器 $\tilde{s} = (s - \mu_t)/\sigma_t$。第 50 万步的权重适配的是 $(\mu_{50\mathrm{w}}, \sigma_{50\mathrm{w}})$，第 100 万步的权重适配的是 $(\mu_{100\mathrm{w}}, \sigma_{100\mathrm{w}})$——若两者统计量已发生显著漂移，强行平均权重会导致输入特征错位；应在统计量冻结或平稳的后半程同源轨迹快照上执行平均，或为 EMA 权重同步维护同衰减率的缓冲归一化统计量。
4. **流匹配与扩散模型务必标配高衰减 EMA（$\beta = 0.999 \sim 0.9999$）**：在扩散/流匹配目标 $\mathbb{E}_{t, \epsilon}\|v_\theta(z_t, t) - (\epsilon - x_0)\|_2^2$ 中，同一数据点在不同随机噪声 $\epsilon$ 与不同时间步 $t$ 下对应截然不同的目标速度向量，单步随机梯度方差极大；缺乏 EMA 平滑的原始在线权重（Raw Weights）往往在高频细节与横截面排序上显著劣于 EMA 权重。

附一份兼顾**类型安全、动态预热调度与验证集 Greedy Soup** 的轻量 PyTorch 生产工具模板：

```python
import copy
from typing import Callable, Sequence
import torch
import torch.nn as nn


class SafeWarmupEMA:
    """支持动态预热调度且自动跳过整型计数 Buffer 的安全参数 EMA。"""

    def __init__(self, model: nn.Module, max_decay: float = 0.9999, warmup_power: float = 0.75):
        self.ema_model = copy.deepcopy(model).eval()
        for p in self.ema_model.parameters():
            p.requires_grad_(False)
        self.max_decay = max_decay
        self.warmup_power = warmup_power
        self.num_updates = 0

    def current_decay(self) -> float:
        step = self.num_updates + 1
        dynamic = 1.0 - (step + 1.0) ** (-self.warmup_power)
        return min(self.max_decay, dynamic)

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        decay = self.current_decay()
        self.num_updates += 1
        src_dict = model.state_dict()
        for name, ema_buf in self.ema_model.state_dict().items():
            src_buf = src_dict[name].to(ema_buf.device)
            if ema_buf.is_floating_point():
                ema_buf.lerp_(src_buf, weight=1.0 - decay)
            else:
                ema_buf.copy_(src_buf)
        return decay


@torch.no_grad()
def build_greedy_soup(
    base_arch: nn.Module,
    state_dicts: Sequence[dict[str, torch.Tensor]],
    eval_val_fn: Callable[[nn.Module], float],
) -> tuple[nn.Module, list[int], float]:
    """
    在严格隔离的验证集上构建 Greedy Model Soup（eval_val_fn 数值越大越好）。
    前提: 所有候选 state_dicts 必须源自同一预训练初始化或同一收敛盆地。
    """
    candidate_model = copy.deepcopy(base_arch).eval()
    individual_scores = []
    for idx, sd in enumerate(state_dicts):
        candidate_model.load_state_dict(sd)
        individual_scores.append((idx, eval_val_fn(candidate_model)))

    # 按验证集得分降序排列
    ranked = sorted(individual_scores, key=lambda item: item[1], reverse=True)
    best_idx, best_score = ranked[0]
    selected_indices = [best_idx]
    running_sum = {k: v.clone().float() if v.is_floating_point() else v.clone() for k, v in state_dicts[best_idx].items()}

    for idx, _ in ranked[1:]:
        n_next = len(selected_indices) + 1
        trial_sd = {}
        for k, sum_v in running_sum.items():
            cand_v = state_dicts[idx][k].to(sum_v.device)
            if sum_v.is_floating_point():
                trial_sd[k] = ((sum_v + cand_v.float()) / n_next).to(state_dicts[best_idx][k].dtype)
            else:
                trial_sd[k] = sum_v

        candidate_model.load_state_dict(trial_sd)
        trial_score = eval_val_fn(candidate_model)
        if trial_score >= best_score:
            best_score = trial_score
            selected_indices.append(idx)
            for k in running_sum:
                if running_sum[k].is_floating_point():
                    running_sum[k].add_(state_dicts[idx][k].to(running_sum[k].device).float())

    final_sd = {
        k: (v / len(selected_indices)).to(state_dicts[best_idx][k].dtype) if v.is_floating_point() else v
        for k, v in running_sum.items()
    }
    candidate_model.load_state_dict(final_sd)
    return candidate_model, selected_indices, best_score
```

## 参考文献

- Boris T. Polyak, Anatoli B. Juditsky (SIAM J. Control Optim., 1992), *Acceleration of Stochastic Approximation by Averaging*
- Gao Huang et al. (ICLR 2017), *Snapshot Ensembles: Train 1, Get M for Free* ([arXiv:1704.00109](https://arxiv.org/abs/1704.00109))
- Antti Tarvainen, Harri Valpola (NeurIPS 2017), *Mean teachers are better role models* ([arXiv:1703.01780](https://arxiv.org/abs/1703.01780))
- Pavel Izmailov et al. (UAI 2018), *Averaging Weights Leads to Wider Optima and Better Generalization (SWA)* ([arXiv:1803.05407](https://arxiv.org/abs/1803.05407))
- Michael R. Zhang et al. (NeurIPS 2019), *Lookahead Optimizer: k steps forward, 1 step back* ([arXiv:1907.08610](https://arxiv.org/abs/1907.08610))
- Mathilde Caron et al. (ICCV 2021), *Emerging Properties in Self-Supervised Vision Transformers (DINO)* ([arXiv:2104.14294](https://arxiv.org/abs/2104.14294))
- Mitchell Wortsman et al. (ICML 2022), *Model Soups: averaging weights of multiple fine-tuned models improves accuracy without increasing inference time* ([arXiv:2203.05482](https://arxiv.org/abs/2203.05482))
- Samuel K. Ainsworth, Jonathan Hayase, Siddhartha Srinivasa (ICLR 2023), *Git Re-Basin: Merging Models modulo Permutation Symmetries* ([arXiv:2209.04836](https://arxiv.org/abs/2209.04836))
