---
title: 世界模型演进图谱：从 Dreamer V1–V4 到可微物理（SuperMimic）与视频动作模型（DreamZero）
date: 2026-12-08 23:22:00
categories:
  - 世界模型与强化学习
tags:
  - World Model
  - Dreamer
  - 强化学习
  - RSSM
  - SuperMimic
  - DreamZero
katex: true
description: 深度推导世界模型（World Models）技术主线：从 Dreamer V1–V3 的 RSSM 变分下界、离散直通梯度、KL Balancing 与 Symlog/Two-hot/分位数归一化，到 Dreamer V4 的因果时空 Transformer、x-空间 Shortcut Forcing 与 PMPO 纯离线想象 RL，并横向拆解 SuperMimic 可微物理 BPTT 与 DreamZero 14B 视频-动作解耦流匹配。
---

如果说无模型强化学习（Model-Free RL）是在真实环境里靠海量交互试错“用梯度硬背状态-动作映射”，那么**世界模型（World Models）**试图构建的则是智能体的内部因果模拟器：**先从历史交互乃至无标签视频中学会环境的转移规律，在低维潜空间或时空 Token 空间里反事实推演（Counterfactual Rollout）未来，再借由“脑内想象（Latent Imagination）”高效优化策略。**

站在当前时间节点回望，世界模型已经完成了两次意义深远的范式跨越：
- **第一次跨越（Dreamer V1 → V3）**：在循环状态空间模型（RSSM）框架下，彻底攻克了部分可观测视觉控制中的表征坍塌、离散潜变量梯度回传与跨数量级奖励尺度的数值稳定性，实现了“一套固定超参横扫 8 大领域 150+ 任务”。
- **第二次跨越（Dreamer V4 / SuperMimic / DreamZero）**：打破 RNN 瓶颈与在线交互依赖，分化出三条极具统治力的新路线——以 **Dreamer V4** 为代表的**可扩展时空 Transformer + Shortcut Forcing 纯离线想象 RL**，以 **SuperMimic** 为代表的**单一可微物理代理世界模型 + BPTT 解析梯度控制**（将万卡小时级人形全身追踪压缩超过 $1000\times$），以及以 **DreamZero (WAM)** 为代表的 **14B 预训练视频扩散底座 + 视频-动作联合流匹配实时闭环控制**。

本文将这六项代表性工作的核心数学方程、训练技巧演进与现实高噪声场景的迁移边界做一次系统级穿透。

## 一、Dreamer V1 至 V4 四代演进全景对照

Dreamer 四代演进并不是“网络越堆越深”的简单扩容，每一代都精准锁定并拆除了前一代最致命的数学或系统瓶颈：

| 技术维度 | Dreamer V1（2019） | Dreamer V2（2020） | Dreamer V3（2023/2025） | Dreamer V4（2025） |
| :--- | :--- | :--- | :--- | :--- |
| **核心攻克目标** | 高维图像输入下的连续控制潜空间想象学习 | 攻克离散动作视觉难题（Atari 超越人类） | **零超参微调**跨 8 大领域稳定训练（含在线 Minecraft 挖钻石） | **纯离线数据**可扩展视频世界建模与想象 RL（首次纯离线 Minecraft 挖钻石） |
| **动力学骨干** | GRU 循环状态空间（RSSM） | RSSM | 鲁棒归一化 RSSM（12M–400M） | **Block-Causal 时空解耦高效 Transformer（2B）** |
| **潜状态表征** | 连续对角高斯 $z_t \sim \mathcal{N}(\mu, \sigma^2)$ | **$32 \times 32$ 离散分类随机变量** | $32 \times 32$ 离散变量 + **1% Unimix** 平滑 | **因果 MAE 视频 Tokenizer** 连续 $\tanh$ 瓶颈 |
| **表征与动态训练** | 标准对称 ELBO / KL 散度 | 直通梯度（STE）+ **KL Balancing** | **Free Bits（1 nat）** + Symlog 重构 | **x-空间 Shortcut Forcing**（$K=4$ 步实时采样） |
| **价值与奖励头** | 标量均方误差（MSE）回归 | MSE / 离散回归 | **Symexp Two-hot 指数分箱交叉熵** | **MTP（$L=8$）** + Symexp Two-hot |
| **策略优化算子** | 穿过可微动力学反向传播解析路径梯度 | REINFORCE + 直通动态路径梯度混合 | **5%–95% 分位数回报归一化** REINFORCE + 熵正则 | 单向任务掩码 BC 预热 + **PMPO（仅用优势符号）** + 反向先验 KL |

## 二、RSSM 数学内核与 V1–V2 的表征及梯度机制

在部分可观测马尔可夫决策过程（POMDP）中，单帧图像 $x_t$ 无法观测速度、动量或被遮挡物体。Dreamer V1–V3 的核心底座 **RSSM（Recurrent State-Space Model）** 将潜状态显式拆分为**确定性历史记忆 $h_t$** 与**随机性隐状态 $z_t$** 的拼接 $s_t = \{h_t, z_t\}$——确定性路径负责长程信息无损传递，随机分支负责刻画环境固有的多模态不确定性：

$$
\begin{aligned}
\text{序列循环主干:} &\quad h_t = f_\phi(h_{t-1}, z_{t-1}, a_{t-1}) \\
\text{观测编码器（后验）:} &\quad z_t \sim q_\phi(z_t \mid h_t, x_t) \\
\text{动力学预测器（先验）:} &\quad \hat{z}_t \sim p_\phi(\hat{z}_t \mid h_t) \\
\text{奖励 / 续存 / 解码预测:} &\quad \hat{r}_t \sim p_\phi(\hat{r}_t \mid h_t, z_t), \quad \hat{c}_t \sim p_\phi(\hat{c}_t \mid h_t, z_t), \quad \hat{x}_t \sim p_\phi(\hat{x}_t \mid h_t, z_t)
\end{aligned}
$$

注意先验 $p_\phi(\hat{z}_t \mid h_t)$ **不接收真实图像 $x_t$**。正是这一结构使得模型在想象阶段只需闭合回路 $\hat{z}_t \sim p_\phi(\cdot \mid h_t)$，即可在不解码出昂贵像素图像的前提下，在紧凑潜空间中高速展开数千条 $H$ 步轨迹。

### 1. V1 解析路径梯度 vs V2 离散潜变量直通梯度（STE）

Dreamer V1 采用连续高斯潜变量 $z_t = \mu_\phi + \sigma_\phi \odot \epsilon$，借助重参数化技巧（Reparameterization Trick），从想象轨迹累计回报 $\sum_{\tau=t}^{t+H} \gamma^{\tau-t} \hat{r}_\tau$ 可以直接穿过奖励头与多步状态转移函数 $\nabla_{a_t} \hat{z}_{t+1}$ 反向传播一阶解析梯度至 Actor 网络 $\pi_\theta$，其梯度方差远低于将环境视为黑盒的策略梯度。

然而在 Atari 等离散突变场景中，下一帧可能出现多个截然不同的离散分支（例如怪物向左或向右闪现），单峰高斯先验会把多峰分布平均成模糊重影。**Dreamer V2** 将 $z_t$ 改为 **32 组独立分类变量、每组 32 个类别**（共 $32 \times 32 = 1024$ 维稀疏二值向量，表达空间高达 $32^{32}$），并通过**直通梯度估计器（Straight-Through Estimator, STE）**回传梯度：

$$
z_t = \mathrm{one\_hot}\big(\text{sample}(p_t)\big), \qquad \tilde{z}_t = z_t + p_t - \mathrm{sg}(p_t)
$$

其中 $\mathrm{sg}(\cdot)$ 为停止梯度算子（Stop-Gradient）。前向传播使用的是精确离散采样 $\tilde{z}_t = z_t$，而反向传播时梯度直接流向连续概率向量 $\nabla \tilde{z}_t = \nabla p_t$。

### 2. KL Balancing：阻止后验“向下迁就”先验

在变分自编码目标中，KL 项 $D_{\mathrm{KL}}\big[q_\phi(z_t \mid h_t, x_t) \,\|\, p_\phi(\hat{z}_t \mid h_t)\big]$ 同时承担两项方向相反的任务：**既要训练动力学先验 $p_\phi$ 去逼近知晓真实图像的后验 $q_\phi$，又要正则化后验 $q_\phi$ 使其不要编码无法被历史预测的纯随机噪声。**

如果使用标准对称梯度更新，在训练早期动力学先验 $p_\phi$ 还是一团乱麻时，编码器 $q_\phi$ 会走一条极度有害的捷径——主动丢弃图像信息退化为无意义的简单分布去迎合愚蠢的先验（即表征坍塌）。Dreamer V2 提出了 **KL Balancing**，利用 $\mathrm{sg}(\cdot)$ 将同一项 KL 散度拆成不对称权重的两项（在 V3 中明确固化为动力学权重 $\beta_{\mathrm{dyn}} = 1.0$、表征正则权重 $\beta_{\mathrm{rep}} = 0.1$）：

$$
\mathcal{L}_{\mathrm{KL}}(\phi) = \beta_{\mathrm{dyn}} D_{\mathrm{KL}}\Big[\mathrm{sg}\big(q_\phi(z_t \mid h_t, x_t)\big) \,\Big\|\, p_\phi(\hat{z}_t \mid h_t)\Big] + \beta_{\mathrm{rep}} D_{\mathrm{KL}}\Big[q_\phi(z_t \mid h_t, x_t) \,\Big\|\, \mathrm{sg}\big(p_\phi(\hat{z}_t \mid h_t)\big)\Big]
$$

10 倍的权重不对称迫使先验预测器全力追赶后验表征，而仅以温和的正则力引导编码器保持平滑可预测。

## 三、Dreamer V3：跨领域零调参背后的五大数值稳定机制

为什么传统 RL 算法换一个环境就要重新网格搜索学习率、KL 系数、价值损失权重和熵系数？因为不同任务的观测复杂度与回报尺度跨越数个数量级（例如稀疏奖励游戏每局回报为 $0$ 或 $1$，而某些连续控制或积分游戏单局回报高达 $10^5$）。Dreamer V3（[arXiv:2301.04104](https://arxiv.org/abs/2301.04104)）用一套极其严谨的数值代数改造彻底解耦了梯度尺度与信号量级。

### 1. 双对称对数变换（Symlog / Symexp）与 Two-hot 离散分箱回归

普通对数 $\ln(x)$ 无法处理负奖励或负状态，且在 $0$ 附近发散；而动态运行均值/方差归一化（Running Mean/Std）在策略不断探索新状态区域时会造成优化目标非平稳漂移。Dreamer V3 引入关于原点对称且在零点附近近似恒等映射（$\mathrm{symlog}(x) \approx x, |x| \ll 1$）的双对称对数族：

$$
\mathrm{symlog}(x) = \mathrm{sign}(x)\ln(|x| + 1), \qquad \mathrm{symexp}(x) = \mathrm{sign}(x)\big(\exp(|x|) - 1\big)
$$

对于可能存在多峰随机性的**奖励头与价值 Critic 头**，哪怕做 Symlog 均方误差回归，梯度大小仍然与残差幅值成正比。Dreamer V3 进一步采用 **Symexp Two-hot 分类损失**：在 $[-20, +20]$ 区间均匀取 $K=255$ 个网格点 $u_i$，通过 $\mathrm{symexp}$ 映射为指数间距分箱集合 $B = \{b_1, \dots, b_K\}$（覆盖范围从 $-\exp(20) \approx -4.85 \times 10^8$ 到 $+4.85 \times 10^8$！）。对任意连续标量目标 $y$（如 $\lambda$-return $R^\lambda_t$），找到紧邻它的左右两个箱子 $b_k \le y \le b_{k+1}$，按线性距离分配软标签权重：

$$
w_{k+1} = \frac{\mathrm{symlog}(y) - u_k}{u_{k+1} - u_k}, \qquad w_k = 1 - w_{k+1}
$$

其余位置全为 $0$，构成 $\mathrm{twohot}(y) \in \Delta^{K-1}$。网络输出 $K$ 维 logits $f_\psi(s_t)$，以分类交叉熵训练，并以分箱期望读取连续预测值：

$$
\mathcal{L}_{\mathrm{twohot}}(\psi) = -\mathrm{twohot}(y)^\top \ln \mathrm{softmax}\big(f_\psi(s_t)\big), \qquad \hat{v}(s_t) = \mathrm{softmax}\big(f_\psi(s_t)\big)^\top B
$$

**这一设计的本质威力**：交叉熵损失关于 logits 的梯度是 $\mathrm{softmax}(f_\psi) - \mathrm{twohot}(y) \in [-1, 1]^K$，**其梯度范数与目标值 $y$ 是 $0.001$ 还是 $10^7$ 完全无关**！此外将奖励头与价值头的输出层权重矩阵**零初始化**，使初始预测精确落于原点 $0$，消除了早期随机大价值幻觉对策略的误导。

### 2. Free Bits（1 nat）与 1% Unimix：根治跨视觉复杂度的 KL 两难

在三维高噪环境（如 DMLab 迷宫）中，背景纹理细节与控制无关，需要较强 KL 正则以免模型浪费容量重构墙纸；而在 Atari（如 Pong 或 Montezuma）中，关键小球只占几个像素，重构误差极小，稍强的 KL 正则就会把小球特征当噪声抹平。Dreamer V3 对动力学与表征 KL 项分别施加 **1 nat（$\approx 1.44$ bits）的 Free Bits 下限截断**：

$$
\mathcal{L}_{\mathrm{dyn}}(\phi) = \max\Big(1,\ D_{\mathrm{KL}}\big[\mathrm{sg}(q_\phi) \,\|\, p_\phi\big]\Big), \qquad \mathcal{L}_{\mathrm{rep}}(\phi) = \max\Big(1,\ D_{\mathrm{KL}}\big[q_\phi \,\|\, \mathrm{sg}(p_\phi)\big]\Big)
$$

一旦潜状态预测误差小于 1 nat，KL 梯度自动关断，全部优化算力转向重构细微像素与奖励特征。同时，将编码器与动力学先验的离散 Softmax 概率统一混合 **1% 均匀分布**：

$$
p_{\mathrm{unimix}}(z) = 0.99 \cdot \mathrm{softmax}(\text{logits}) + 0.01 \cdot \frac{1}{C}
$$

这保证了任意类别概率恒满足 $p \ge 0.01/32$，彻底杜绝了离散分布趋于确定性 $0/1$ 时 $\ln(q/p)$ 引发的 KL 尖峰爆炸。

### 3. 带分母下限的 5%–95% 分位数回报归一化

为了在所有环境中固定同一个策略熵正则系数 $\eta = 3 \times 10^{-4}$，必须对优势项 $(R^\lambda_t - v_\psi(s_t))$ 做尺度归一化，但**传统除以优势标准差 $\mathrm{std}(A_t)$ 在稀疏奖励环境中会灾难性失效**：当智能体尚未找到奖励时，$R^\lambda_t$ 全接近 $0$，只有函数逼近微小噪声（$\mathrm{std} \approx 10^{-5}$），除以 $\mathrm{std}$ 会把毫无意义的数值噪声放大十万倍，彻底压垮熵探索项！

Dreamer V3 改用批次内 $\lambda$-回报的 **5% 至 95% 分位数跨度 EMA** 估计回报量程 $S$，并在分母施加 $\max(1, S)$ 下限保护：

$$
S \leftarrow 0.99 S + 0.01 \Big(\mathrm{Per}_{95}(R^\lambda_t) - \mathrm{Per}_{5}(R^\lambda_t)\Big)
$$

$$
\mathcal{L}_{\mathrm{actor}}(\theta) = -\sum_{t=1}^{T} \mathrm{sg}\left(\frac{R^\lambda_t - v_\psi(s_t)}{\max(1, S)}\right)\ln \pi_\theta(a_t \mid s_t) - \eta\,\mathcal{H}\big[\pi_\theta(a_t \mid s_t)\big]
$$

当处于稀疏奖励早期（$S < 1$）时，$\max(1, S) = 1$ 保持原始小梯度不放大噪声，让熵项 $\eta \mathcal{H}$ 主导积极探索；一旦发现大尺度稠密回报（$S \gg 1$），自动将有效回报归一化至 $[0, 1]$ 量级，实现探索与利用的自适应切换。

## 四、Dreamer V4：可扩展时空 Transformer、Shortcut Forcing 与纯离线想象掘钻

尽管 Dreamer V3 极为稳健，但其紧凑的 GRU-RSSM 架构容量有限，难以拟合开放世界复杂的物体物理交互，且严重依赖与环境的在线试错（例如 V3 在 Minecraft 挖钻石需要上亿步在线交互）。**Dreamer V4**（*Training Agents Inside of Scalable World Models*, [arXiv:2509.24527](https://arxiv.org/abs/2509.24527)）将整个世界模型升级为 **2B 参数的高效块因果时空 Transformer**（400M 因果视频 Tokenizer + 1.6B 交互动力学模型），在**零在线环境交互**的前提下，仅凭 2,541 小时 VPT 离线人类承包商录像（比 OpenAI VPT 少用 **$100\times$** 数据），首次纯靠在世界模型内部做想象强化学习成功在随机生成的 Minecraft 世界中挖出钻石（需连续执行超 20,000 步底层鼠标键盘动作）。

### 1. 因果 MAE 视频 Tokenizer 与高效时空解耦 Transformer

为了既能利用长视频时间冗余做高倍率压缩，又能在想象交互时逐帧实时解码，Tokenizer 的编码器与解码器均施加了严格的时间块因果掩码（Block-Causal Mask）：
- **随机块掩码自编码（MAE）**：训练时对每帧图像随机采样丢弃率 $p \sim U(0, 0.9)$（包含 $p=0$ 以对齐推理期全图输入），将图像块与可学习潜 Token 共同送入编码器，经低维线性瓶颈 + $\tanh$ 激活读出连续潜表征 $z_t$，优化归一化后的复合损失 $\mathcal{L}_{\mathrm{tok}} = \mathcal{L}_{\mathrm{MSE}} + 0.2\mathcal{L}_{\mathrm{LPIPS}}$。
- **单卡实时推理的四项架构加速**：(1) 将昂贵的三维全时空稠密注意力拆解为**纯空间注意力层（Space-only Layer）**与**因果时间注意力层（Causal Time-only Layer）**；(2) **每 4 层才放置 1 层时间注意力**（$3:1$ 空时比）；(3) 全程引入 **GQA（Grouped-Query Attention）** 大幅削减长序列 KV Cache 显存带宽消耗；(4) 结合 RMSNorm、RoPE、SwiGLU、QKNorm 与 Attention Logit Soft Capping 保障十亿级参数混合模态训练稳定性。

### 2. x-空间 Shortcut Forcing：用 4 步采样消除长程自回归高频漂移

传统视频扩散模型每生成一帧需 64+ 次网络前向，根本无法支撑强化学习在想象空间里海量采样轨迹。Dreamer V4 融合了 **Diffusion Forcing**（序列中每个时间步 $t \in [1, T]$ 独立采样信号水平 $\tau_t \in [0, 1]$，兼具去噪目标与后续帧上下文双重身份）与 **Shortcut Models**（将期望跳跃步长 $d_t \in \{1, 1/2, 1/4, \dots, d_{\min}\}$ 也作为离散嵌入喂给网络，用两步半步长预测蒸馏一步大步长跳跃）。

这里有一个极具洞察力的发现：**标准流匹配与 Shortcut 模型预测的是速度场 $v = z_1 - z_0$（v-prediction），这在整块单次生成图像时表现优异，但在世界模型逐帧长序列自回归滚动时，v-prediction 会诱导网络输出高频残差噪声，经数百帧累积后导致画面崩坏！** Dreamer V4 改为直接让网络预测干净潜表征 $\hat{z}_1 = f_\theta(\tilde{z}, \tau, d, a)$（**x-prediction**），其中带噪输入为 $\tilde{z} = (1-\tau)z_0 + \tau z_1$（注意此处 $\tau=0$ 为纯噪声，$\tau=1$ 为干净数据）。

当步长取最细粒度 $d = d_{\min} = 1/K_{\max}$ 时，直接在 x-空间计算均方误差；当 $d > d_{\min}$ 时，先将两次半步长 $d/2$ 的网络输出换算回速度空间 $b' = (f_\theta(\tilde{z}, \tau, d/2, a) - \tilde{z})/(1-\tau)$，推进一步中点 $z' = \tilde{z} + b' \frac{d}{2}$ 再算第二步速度 $b'' = (f_\theta(z', \tau+d/2, d/2, a) - z')/(1 - (\tau + d/2))$，最后利用恒等关系 $\|\hat{z}_1 - z_1\|_2^2 = (1-\tau)^2\|\hat{v}_\tau - v_\tau\|_2^2$ 乘回缩放因子 $(1-\tau)^2$，把自举蒸馏损失对齐回 x-空间量纲，并配以线性斜坡权重 $w(\tau) = 0.9\tau + 0.1$ 聚焦高信息量信噪比区间：

$$
\mathcal{L}_{\mathrm{SF}}(\theta) = w(\tau) \cdot \begin{cases}
\left\|\hat{z}_1 - z_1\right\|_2^2, & \text{if } d = d_{\min} \\[6pt]
(1 - \tau)^2 \left\|\dfrac{\hat{z}_1 - \tilde{z}}{1 - \tau} - \mathrm{sg}\left(\dfrac{b' + b''}{2}\right)\right\|_2^2, & \text{if } d > d_{\min}
\end{cases}
$$

推理时，动力学模型仅需 **$K=4$ 步（$d=1/4$）** 即可生成高保真下一帧潜表示，同时对历史上下文帧主动注入轻度噪声（信号水平微调腐蚀 $\tau_{\mathrm{ctx}} = 0.1$ 附近鲁棒区间），使世界模型对自身长程生成中的微小瑕疵免疫，在人类实时键鼠反事实交互测试（如在 Minecraft 中按任意形状搭建 $3\times 3$ 木板墙）中完胜 Oasis 与 Lucid 等视频世界模型。

### 3. 单向任务掩码防因果混淆与 PMPO 纯离线想象强化学习

在将预训练世界模型转化为多任务控制智能体（Phase 2 & Phase 3）时，Dreamer V4 展示了两项教科书级的设计：

1. **单向注意力防因果混淆（Causal Confusion Prevention）**：将携带任务指令嵌入的 **Agent Tokens** 插入动力学 Transformer 与图像、动作 Token 交错排列，用于通过长度 $L=8$ 的多 Token 预测（Multi-Token Prediction, MTP）训练行为克隆先验策略 $\pi_{\mathrm{prior}}$ 与 Symexp Two-hot 奖励头。**注意力掩码严格规定：Agent Tokens 可以 attend 图像与动作，但图像与动力学模态绝对禁止反向 attend Agent Tokens！** 否则世界模型会产生“乐观幻觉”——仅仅因为当前任务标签是“挖钻石”，哪怕智能体站在原地不动，世界模型也在画面里凭空刷出钻石；切断反向注意力后，未来世界状态只能受物理动作 $a_t$ 驱动。此外，训练时对 50% 均匀采样序列只算动力学损失、对 50% 任务成功片段只算行为克隆损失，进一步杜绝乐观偏差。
2. **仅用优势符号的 PMPO 策略优化**：进入纯想象 RL 阶段（Phase 3），冻结世界模型 Transformer 主干，仅从离线数据集真实上下文出发在世界模型内部展开想象轨迹，用 TD($\lambda$)（$\gamma=0.997$）训练价值头 $v_\psi$，并用 **PMPO** 目标更新策略头 $\pi_\theta$——**完全丢弃优势函数 $A_t = R^\lambda_t - v_t$ 的具体数值幅值，仅按符号 $\mathrm{sign}(A_t)$ 将想象状态划分为正优势集 $\mathcal{D}^+ = \{s_i \mid A_i \ge 0\}$ 与负优势集 $\mathcal{D}^- = \{s_i \mid A_i < 0\}$**，结合相对行为先验 $\pi_{\mathrm{prior}}$ 的反向 KL 散度约束策略不脱离离线数据支撑集：

$$
\mathcal{L}_{\mathrm{PMPO}}(\theta) = \frac{1 - \alpha}{|\mathcal{D}^-|}\sum_{i \in \mathcal{D}^-} \ln \pi_\theta(a_i \mid s_i) - \frac{\alpha}{|\mathcal{D}^+|}\sum_{i \in \mathcal{D}^+} \ln \pi_\theta(a_i \mid s_i) + \frac{\beta}{N}\sum_{i=1}^{N} D_{\mathrm{KL}}\Big[\pi_\theta(\cdot \mid s_i) \,\Big\|\, \pi_{\mathrm{prior}}(\cdot \mid s_i)\Big]
$$

取 $\alpha = 0.5, \beta = 0.3$ 时，三项损失全部天然处于对数概率（nats）同一量纲，无需任何回报归一化即可在 20 个稀疏里程碑子任务间均衡分配优化力度，使石镐、铁镐合成率及最终挖钻成功率远超纯行为克隆（BC）与基于 Gemma 3 微调的 VLA 基线。

## 五、两条平行的前沿分支：可微物理 BPTT 与 14B 视频-动作模型

除了 Dreamer 主线，近期具身智能领域的两项突破从另外两个维度揭示了世界模型的算力与泛化潜力：

### 1. SuperMimic：单一可微物理代理模型将万卡集群 PPO 压缩 $1000\times$

在人形机器人全身动作追踪（Whole-Body Motion Tracking）中，此前的标杆方法 **SONIC** 采用无模型 PPO 在 128 张 L40 GPU 上暴力训练 7 天（约 **21,000 GPU 小时**）。UC Berkeley 提出的 **SuperMimic**（[arXiv:2610.28480](https://arxiv.org/abs/2610.28480)）指出了无模型 RL 的最大浪费：尽管动作库里有十多万段截然不同的舞蹈、奔跑与起身片段，**它们底层共享的是完全相同的刚体接触动力学**！

SuperMimic 从非可微刚体仿真器（MuJoCo Warp）收集的转移样本中，在线拟合一个显式条件化于仿真域随机化参数 $\xi$（摩擦系数、质心偏移等）的确定性可微世界模型 $\hat{s}_{t+1} = f_\omega(\hat{s}_t, a_t, \xi)$（在 $k=8$ 步自回归窗口上联合最小化状态、无噪观测、奖励 MSE 与终止概率 $\hat{d}_t \in [0,1]$ 的 BCE 损失），再通过软存活权重 $\hat{c}_{t+1} = \hat{c}_t(1 - \hat{d}_{t+1})$ 保持整条 $H=32$ 步想象轨迹全程可微，直接用 **BPTT + GAE Critic 末端引导** 计算确定性策略 $\pi_\theta(\hat{\bar{o}}_t + \eta_t, g_t)$ 的一阶解析梯度：

$$
\hat{J}(\theta) = \mathbb{E}_{s_0 \sim \rho_0, \pi_\theta}\left[\sum_{t=0}^{H-1} \gamma^t \hat{c}_t \hat{r}_{t+1} + \gamma^H \hat{c}_H V_\psi(\hat{s}_H, g_H, \xi)\right]
$$

实验拆解出了这 **$>1000\times$ GPU 小时缩减**（单张 H100 仅训练 **3 小时**即超越 SONIC，双卡 9.8 小时在 **129,514 段动作**基准上实现 **0 失败** vs SONIC 179 次失败，并零样本迁移至 Unitree G1 真机）背后的三重乘数效应：
1. **跨动作库动力学摊销**：数据量从 1 小时扩容 $264\times$ 至 264 小时，世界模型 8 步预测误差始终稳定在 $0.007\text{–}0.011$；
2. **吞吐率碾压物理引擎**：在大批量并行下，神经网络前向比 MuJoCo Warp 快 **$10\times \sim 62\times$**；
3. **一阶解析梯度的高样本效率**：即便同样在该学得的世界模型内部训练，BPTT 解析梯度达到相同回报所需的想象步数比在世界模型里跑黑盒 PPO（PPO-WM）少 **$64\times$**！

### 2. DreamZero (WAM)：14B 视频扩散底座与解耦噪声实时闭环控制

传统 VLA（Vision-Language-Action）模型继承自静态图文 VLM，懂语义（认识“泰勒·斯威夫特照片”）却不懂物理运动学（没见过“解鞋带”就做不出对应精细轨迹）。NVIDIA 提出的 **DreamZero**（*World Action Models are Zero-shot Policies*, [arXiv:2602.15922](https://arxiv.org/abs/2602.15922)）直接以 **14B 预训练视频扩散模型（Wan DiT）**为底座，将未来观测块与动作块的联合预测视为“视频预测先验 $\times$ 隐式逆动力学（IDM）”的端到端流匹配分解：

$$
\pi_0\big(\mathbf{o}_{\ell:\ell+H}, \mathbf{a}_{\ell:\ell+H} \mid \mathbf{o}_{0:\ell}, c, \mathbf{q}_\ell\big) = \underbrace{\pi_0(\mathbf{o}_{\ell:\ell+H} \mid \mathbf{o}_{0:\ell}, c, \mathbf{q}_\ell)}_{\text{预训练视频物理动态先验}} \cdot \underbrace{\pi_0(\mathbf{a}_{\ell:\ell+H} \mid \mathbf{o}_{0:\ell+H}, \mathbf{q}_\ell)}_{\text{隐式逆动力学对齐}}
$$

DreamZero 在工程与算法上有两处神来之笔：
- **闭环真实观测刷新 KV Cache**：采用块自回归（Chunk-wise Autoregressive）架构，每执行完一个动作块，立即用摄像头采集的**真实世界帧替换掉 KV Cache 中刚才模型自己预测的视频潜帧**，既保留了原生帧率对齐与历史记忆，又从物理闭环上彻底斩断了自回归视频生成的累积误差！
- **DreamZero-Flash 解耦噪声调度（$38\times$ 推理加速至 7Hz）**：14B DiT 朴素 16 步去噪耗时高达 **5.7 秒/块**，若强行砍到 1–2 步，尚未去噪干净的模糊视频特征会严重带偏动作头。DreamZero-Flash 在训练期将视频时间步偏置向高噪端 $t^{\mathrm{video}}_k = 1 - \eta,\ \eta \sim \mathrm{Beta}(7, 1)$（期望 $\mathbb{E}[t^{\mathrm{video}}_k] = 0.125$，大部分时间处于高噪状态），而动作时间步保持均匀采样 $U(0,1)$，**专门训练模型从粗糙高噪的视觉想象草图中直接提取干净精确的电机动作**，配合双卡 CFG 并行、速度场余弦相似缓存与 Blackwell NVFP4 混合量化，将推理延迟压至 **<200ms（7Hz 实时闭环）**，在未见过的物理动词与新环境上取得超 VLA **$2\times$** 的零样本泛化提升，甚至仅用 12–20 分钟纯人类/异构机器人无动作视频就能提升 $42\%$ 未见任务表现。

## 六、将世界模型迁移至金融与现实低信噪比领域的硬边界

面对世界模型在游戏与机器人领域的惊人进展，当我们考虑将其思想引入量化交易或开放高噪决策系统时，必须守住三条清醒的第一性原理边界：

1. **外生随机流与内生受控状态的严格正交分离**：在机器人或 Minecraft 中，智能体的动作直接改变下一帧物理世界；而在二级市场交易（尤其是中小资金规模）中，市场行情演化几乎完全是**外生随机过程**，动作仅确定性地改变**内生账户状态**（持仓权重、现金余额、冲击滑点与手续费）。若不加区分地用黑盒神经世界模型同时拟合 `p(下一刻行情, 下一刻净值 | 当前状态, 动作)`，模型极易把某次偶然行情上涨错误归因于买入动作，制造致命的**虚假动作因果（Spurious Action Causality）**。正确做法是：仅用生成式模型（如流匹配 KiT）建模无动作条件的外生市场联合分布，而将账户净值与成本转移保持为精确可微的解析方程！
2. **对抗式模型钻空子（Model Exploitation）**：即便动力学模型在验证集上的单步均方误差极低，只要在尾部极端分位数或动作边界处存在 $1\%$ 的乐观偏差，策略梯度或 BPTT 就会像对抗样本攻击一样精准找到并无限放大这处漏洞。因此想象步长 $H$ 必须严格受控，或像 Dreamer V4 那样施加相对行为先验的反向 KL 约束与单向注意力隔离。
3. **组件迁移的性价比排序**：在真实低信噪比系统中，往往无需一上来就照搬整套庞大的潜空间想象闭环——像 Dreamer V3 的 **Symexp Two-hot 价值/奖励头**、**Symlog 输入压缩**、**分位数尺度归一化**，或是 Dreamer V4 的 **PMPO 符号优势更新**，都是零动力学幻觉风险、即插即用的高性价比数值稳定利器。

## 参考文献

- Danijar Hafner et al. (2019), *Dream to Control: Learning Behaviors by Latent Imagination (Dreamer V1)* ([arXiv:1912.01603](https://arxiv.org/abs/1912.01603))
- Danijar Hafner et al. (2020), *Mastering Atari with Discrete World Models (Dreamer V2)* ([arXiv:2010.02193](https://arxiv.org/abs/2010.02193))
- Danijar Hafner et al. (2023/2025, Nature), *Mastering Diverse Domains through World Models (Dreamer V3)* ([arXiv:2301.04104](https://arxiv.org/abs/2301.04104))
- Danijar Hafner, Wilson Yan, Timothy Lillicrap (2025), *Training Agents Inside of Scalable World Models (Dreamer V4)* ([arXiv:2509.24527](https://arxiv.org/abs/2509.24527))
- Qiayuan Liao et al. (CoRL 2026), *SuperMimic: Scaling Humanoid Whole-Body Control with One Differentiable World Model* ([arXiv:2610.28480](https://arxiv.org/abs/2610.28480))
- Seonghyeon Ye et al. (NVIDIA, 2026), *World Action Models are Zero-shot Policies (DreamZero)* ([arXiv:2602.15922](https://arxiv.org/abs/2602.15922))
