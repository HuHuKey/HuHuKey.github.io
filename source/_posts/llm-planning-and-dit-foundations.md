---
title: 前沿基础架构双札记：DiT 扩散 Transformer 扩展规律与 LLM 内外部树搜索规划（MAV）
date: 2026-12-08 23:26:00
categories:
  - 深度学习前沿
tags:
  - DiT
  - Diffusion
  - MCTS
  - LLM规划
  - 测试时计算
katex: true
description: 深度精读两篇重塑现代生成建模与智能体决策的基石论文：完整推导 DiT（arXiv:2212.09748）如何用混合协方差目标、Patchify 与 adaLN-Zero 建立扩散模型的前向 Gflops 扩展定律，以及 DeepMind MAV 如何用单一语言模型统一无引擎世界模型、64 桶分类价值头、外部异步 MCTS 与内部线性化 Minimax 搜索蒸馏（MAV-IS）。
---

观察过去三年深度学习与强化学习最底层的架构收敛，可以清晰看到两条彼此正交却又高度同构的算力扩展主线：
- **训练期表征与模型算力扩展（Model Compute Scaling）**：以 **DiT**（*Scalable Diffusion Models with Transformers*, ICCV 2023, [arXiv:2212.09748](https://arxiv.org/abs/2212.09748)）为标志，彻底剥离手工设计的卷积多尺度归纳偏置（U-Net），证明只要把连续去噪网络统一为 `Patchify + adaLN-Zero` Transformer，生成质量就严格服从**单次前向计算量（Forward Gflops）**的幂律扩展。
- **推理期搜索与规划算力扩展（Test-Time Planning Scaling）**：以 Google DeepMind 的 **MAV**（*Mastering Board Games by External and Internal Planning with Language Models*）为代表，证明自回归 Transformer 不仅能做直觉式的单步反应（System 1），还能在单一文本接口内同时充当**无外部规则引擎的世界模型、策略先验与 64 桶分类动作价值函数**，并沿着**外部异步 MCTS** 与**内部线性化 Minimax 搜索蒸馏（MAV-IS）**两条路径平滑兑现测试时搜索预算。

把这两篇基石论文放在一起逐方程拆解，能让我们看清从视频生成（Sora）、金融时序流匹配基础模型（KiT）到具备深思熟虑能力的规划型 LLM Agent 的共同骨架。

## 第一部分：DiT —— 用 Transformer 建立扩散模型的 Gflops 扩展定律

在 DiT 问世之前，无论是像素空间的 ADM 还是潜空间的 Stable Diffusion（LDM），去噪骨干几乎被卷积 **U-Net**（ResNet 残差块 + 下采样/上采样金字塔 + 跨层 Skip Connections + 空间自注意力）垄断。研究者普遍默认 U-Net 的多尺度卷积归纳偏置是高质量图像扩散不可或缺的前提。Peebles 与 Xie 在 DiT 中用一个极其干净的控制变量设计证伪了这一假设。

### 1. 潜空间扩散底座与混合均值-协方差变分目标

为了避开高分辨率像素空间的平方级注意力爆炸，DiT 工作在预训练 VAE（含 84M 参数）的 $8\times$ 下采样潜空间中：输入 $256 \times 256 \times 3$ 图像被编码为 $z \in \mathbb{R}^{32 \times 32 \times 4}$（$512 \times 512$ 图像对应 $64 \times 64 \times 4$）。在前向高斯扩散过程中，$z_t \sim \mathcal{N}(\sqrt{\bar{\alpha}_t} z_0, (1 - \bar{\alpha}_t)\mathbf{I})$。

一个常被简略摘要忽略的重要训练细节是：**DiT 并非只做简单的噪声均值回归，而是同时学习反向转移分布的对角协方差 $\Sigma_\theta(z_t, t, c)$！** 设反向高斯分布为 $p_\theta(z_{t-1} \mid z_t) = \mathcal{N}\big(\mu_\theta(z_t), \Sigma_\theta(z_t)\big)$：
- 均值 $\mu_\theta$ 由噪声预测头 $\epsilon_\theta(z_t, t, c)$ 通过标准重参数化关系给出，并使用经典的等权简单均方误差 $\mathcal{L}_{\mathrm{simple}}(\theta) = \|\epsilon_\theta(z_t, t, c) - \epsilon\|_2^2$ 训练以保证主梯度稳定；
- 对角方差 $\Sigma_\theta$ 则通过完整的**变分下界损失 $\mathcal{L}_{\mathrm{vlb}}(\theta) = D_{\mathrm{KL}}\big(q(z_{t-1} \mid z_t, z_0) \,\|\, p_\theta(z_{t-1} \mid z_t)\big)$**（对 $\mu_\theta$ 分支施加停止梯度以防干扰噪声回归）联合优化。这一 ADM 风格的混合目标让 DiT 在较少采样步数下也能保持极高的对数似然与样本锐度。

### 2. Patchify：解耦“模型参数量”与“单次前向 Gflops”的手术刀

给定潜特征图 $z \in \mathbb{R}^{I \times I \times C}$（如 $I=32, C=4$），DiT 第一层采用步长与核大小均为 $p \in \{8, 4, 2\}$ 的无重叠线性切块投影（Patchify），将其展平为长度为 $T$、维度为 $d$ 的一维 Token 序列，并叠加固定的二维正余弦位置编码：

$$
T = \left(\frac{I}{p}\right)^2
$$

**注意这一设计在 Scaling 实验中的绝妙作用**：当固定 Transformer 的层数 $N$ 与隐藏维 $d$，仅把切块尺寸 $p$ 从 $8 \to 4 \to 2$ 减半时：
- 输入投影卷积核从 $8\times 8\times 4 \to d$ 缩小为 $2\times 2\times 4 \to d$，输出解码头 $\mathrm{Linear}(d \to p^2 \cdot 2C)$ 也随之缩小，因此**整网总参数量不仅没有增加，反而微幅下降**（例如 `DiT-XL/8` 为 676M，而 `DiT-XL/2` 为 675M）；
- 但序列长度 $T$ 从 $16 \to 64 \to 256$ **每次翻 4 倍**，逐 Token 的 MLP 计算量翻 4 倍、自注意力二次项计算量翻 16 倍，导致**单次前向计算量（Gflops）从 7.39G 暴增至 29.05G 再到 118.64G**！

这相当于在实验上完美分离了“参数容量（Parameters）”与“前向计算量（Gflops）”两个以往总是绑在一起的变量。

### 3. 四类条件注入机制定量对决与 `adaLN-Zero` 的恒等初始化动力学

扩散模型每一层都必须高频感知当前扩散时间步 $t$ 与类别/条件嵌入 $c$。作者在最高算力的 `DiT-XL/2` 上严格横向对比了四种 Transformer 条件块架构（均在 ImageNet $256\times 256$ 上训练 400K 步，全局 Batch 256，不使用 CFG 测量 FID-50K）：

| DiT 条件块设计方案 | 参数量（M） | 单次前向 Gflops | 400K 步无引导 FID-50K（$\downarrow$） | 架构机制与效率诊断 |
| :--- | :---: | :---: | :---: | :--- |
| **In-Context Conditioning** | 449 | 119.37 | 35.24 | 将 $t$ 和 $c$ 当作两个额外 Token 拼在序列末尾参与自注意力；零参数开销但调制力最弱 |
| **Cross-Attention Block** | 598 | 137.62 | 26.14 | 每层在自注意力后额外串联多头交叉注意力读取 $[t, c]$；**算力暴增 16%**，性价比偏低 |
| **Adaptive LayerNorm (`adaLN`)** | 600 | 118.56 | 25.21 | 借鉴 StyleGAN/FiLM，用 $t+c$ 经 MLP 回归全通道层归一化的 $(\gamma, \beta)$；几乎零额外 Gflops |
| **`adaLN-Zero`（最终标准块）** | **675** | **118.64** | **19.47** | 在 `adaLN` 基础上**额外回归残差分支前门控缩放向量 $\alpha$ 并全零初始化**，FID 比 In-Context 直接腰斩！ |

写出第 $\ell$ 层 **`adaLN-Zero`** 块的完整前向方程：设条件向量为 $y_{\mathrm{cond}} = e_t + e_c \in \mathbb{R}^d$，经 SiLU 激活与单层线性映射同时回归出 6 组逐通道调制向量 $(\gamma_1, \beta_1, \alpha_1, \gamma_2, \beta_2, \alpha_2) = W_\ell\,\mathrm{SiLU}(y_{\mathrm{cond}}) + b_\ell$，其中标准 LayerNorm 禁掉自带的可学习仿射参数：

$$
h_\ell = x_\ell + \alpha_1 \odot \mathrm{MSA}\Big((1 + \gamma_1) \odot \mathrm{LN}(x_\ell) + \beta_1\Big)
$$

$$
x_{\ell+1} = h_\ell + \alpha_2 \odot \mathrm{MLP}\Big((1 + \gamma_2) \odot \mathrm{LN}(h_\ell) + \beta_2\Big)
$$

同时，在最后一层输出线性解码头之前，同样放置一层**全零初始化**的自适应层归一化。

**为什么仅仅把 `adaLN` 改成零初始化门控 `adaLN-Zero`，FID 就能从 `25.21` 骤降到 `19.47`？**
在深达 28 层（`DiT-XL`）且**完全没有 U-Net 跨层长跳跃连接**的纯残差柱状网络中，标准随机初始化会让 56 个子残差分支的随机方差逐层累加，导致训练初期时间步条件 $t$ 的微小扰动在深层引发剧烈的特征失真。而将回归 $\alpha_1, \alpha_2$ 的权重与偏置设为 $0$ 后，训练第 $0$ 步严格有 $\alpha_1 = \alpha_2 = \mathbf{0} \implies x_{\ell+1} \equiv x_\ell$，整座 28 层大厦精确坍缩为平滑的恒等函数，再由反向传播按需逐层“打开”有效门控通道——这也是此前 ResNet 零初始化残差批归一化（Goyal et al., 2017）在扩散生成领域的决定性胜利。

### 4. 12 组模型网格揭示的三大扩散扩展定律

作者横跨 4 种模型尺寸（`S / B / L / XL`）与 3 种切块尺寸（`8 / 4 / 2`）完整训练了 12 个模型（算力跨度从 `0.36` 至 `118.64` Gflops，相差逾 **300 倍**），核心数据如下：

| 模型配置 | 层数 $N$ / 宽度 $d$ / 头数 | 参数量（M） | 前向 Gflops（$256^2$） | 400K 步无引导 FID-50K（$\downarrow$） |
| :--- | :---: | :---: | :---: | :---: |
| `DiT-S/8` / `S/4` / **`S/2`** | $12\ /\ 384\ /\ 6$ | 33 / 33 / **33** | 0.36 / 1.41 / **6.06** | 153.60 / 100.41 / **68.40** |
| `DiT-B/8` / **`B/4`** / `B/2` | $12\ /\ 768\ /\ 12$ | 131 / **130** / 130 | 1.42 / **5.56** / 23.01 | 122.74 / **68.38** / 43.47 |
| `DiT-L/8` / `L/4` / `L/2` | $24\ /\ 1024\ /\ 16$ | 459 / 458 / 458 | 5.01 / 19.70 / 80.71 | 118.87 / 45.64 / 23.33 |
| `DiT-XL/8` / `XL/4` / **`XL/2`** | $28\ /\ 1152\ /\ 16$ | 676 / 675 / **675** | 7.39 / 29.05 / **118.64** | 106.41 / 43.01 / **19.47**（7000K 步达 **9.62**；加 CFG 达 **2.27**） |

仔细对照表格中加粗的两行——**`DiT-S/2`（33M 参数，6.06 Gflops，FID 68.40）**与 **`DiT-B/4`（130M 参数，5.56 Gflops，FID 68.38）**，再对比 **`DiT-XL/8`（676M 参数，7.39 Gflops，FID 106.41）**，三条极其深刻的定律跃然纸上：

1. **前向 Gflops 才是生成质量的唯一主控变量，参数量本身不是**：`DiT-XL/8` 拥有 `DiT-S/2` **20 倍以上的参数量**，仅仅因为 Patch 太大（$p=8$）导致单次前向 Gflops 只有 7.39G，其生成质量（FID 106.41）就被 33M 参数的 `DiT-S/2`（FID 68.40）远远甩在身后；而参数相差 4 倍但前向 Gflops 几乎相等的 `DiT-S/2` 与 `DiT-B/4` 则收敛到了几乎一模一样的 FID（`68.40` vs `68.38`）！
2. **总训练算力固定时，大 Gflops 模型训练更少步数具有更高的算力转化效率**：按总训练算力 $C_{\mathrm{train}} \approx 3 \times \text{Model\_Gflops} \times \text{BatchSize} \times \text{Steps}$ 衡量，小 Gflops 模型即便拉长训练步数也很快进入收益递减平台，在约 $10^{10}$ Gflops 总训练预算之后被 `XL/2` 全面反超。
3. **测试时增加扩散采样步数无法弥补模型前向 Gflops 的先天不足**：作者将所有模型分别用 `[16, 32, 64, 128, 256, 1000]` 步采样——哪怕让 `DiT-L/4` 跑满 1000 步采样（测试时消耗的采样总算力远超 `DiT-XL/2` 跑 32 步），其 FID 依然无法追平大 Gflops 模型。这意味着**在去噪扩散中，单步空间表征交互带宽是硬天花板**。

## 第二部分：DeepMind MAV —— 单一语言模型统一世界/价值/策略与内外部树搜索

如果说 DiT 回答了“如何扩展单次神经网络前向的生成能力”，那么 DeepMind 团队（Schultz, Adamek, Jusup, Lanctot, Veličković, Singh et al.）在 **MAV**（*Mastering Board Games by External and Internal Planning with Language Models*）中回答的则是智能体领域的终极追问：**纯靠文本预训练的自回归语言模型，能否在不调用任何外部硬编码规则模拟器（Engine-Free）的情况下，通过严谨的树搜索规划达到国际象棋特级大师水平？**

### 1. 四位一体：单次调用的多动作价值语言模型（Multi-Action-Value Model）

传统 AlphaZero 之所以强大，很大程度上依赖精确无误的外部 C++ 游戏规则引擎来告知“当前有哪些合法着法”、“走完这步棋盘变成什么样”以及“游戏是否分出胜负”。而在真实开放世界规划任务中，根本不存在外部硬编码模拟器。

MAV 在包含 **31 亿国际象棋局面（543 亿动作价值对）**、**12 亿菲舍尔任意制象棋 Chess960 局面（209 亿动作价值）**、**2,180 万四子棋 Connect Four 局面**与 **1.256 亿六贯棋 Hex 局面**的纯文本符号语料上预训练了一个统一 Transformer，通过极富巧思的结构化 Prompt 协议在**单次自回归生成**中一气呵成完成四项任务：

```text
Prompt 模板:
<mav game=chess> %prev_FEN %prev_action %FEN %state %top_5 %best_action %FEN </mav>
```

1. **符号世界模型（State Tracking & Transition）**：给定上一时刻状态字符串 `%prev_FEN` 与刚执行的动作 `%prev_action`，精确输出执行动作后的新棋盘状态 `%FEN` 并检测终局（在测试局面的第 20–50 步中盘阶段，几乎 100% 局面从未在训练集中出现过，完全靠泛化零幻觉追踪棋盘状态）；
2. **合法动作生成与隐式策略先验（Legal Moves & Policy）**：直接列出当前状态下全部合法动作或按潜力排序的 `%top_k` 候选动作；
3. **批量多动作价值并发评估（Multi-Action Values in One Call）**：紧随每个候选合法动作之后输出其胜率分布 Token——**无需为 $L$ 个候选动作发起 $L$ 次独立模型前向**，一次推理即可拿到整棵局部扇出分支的全部先验与价值，将后续树搜索的推理延迟与基础设施复杂度降低了一个数量级；
4. **最优收官动作预测（Best Action）**：末尾直接给出最高价值动作及后续状态。

### 2. 64 桶离散分类价值编码与期望均值打分（Mean Scoring）

与前面 Dreamer V3 的 Two-hot 思想遥相呼应，MAV **放弃了直接用标量 MSE 回归引擎评分**，而是把连续价值预测重构为 **64 个互斥离散分桶的分类交叉熵任务**。以国际象棋为例，先用 Lichess 实证逻辑斯谛公式将 Stockfish 评估的厘兵优势（centipawns）非线性映射为有界胜率百分比 $\mathrm{Win}\% \in [0, 100]$：

$$
\mathrm{Win}\% = 50 + 50\left(\frac{2}{1 + \exp(-0.00368208 \cdot \text{centipawns})} - 1\right)
$$

再将 $[0\%, 100\%]$ 等宽划分为 $B = 64$ 个区间，分别映射为词表中的 64 个专用控制符 `<ctrl0>` 至 `<ctrl63>`。在推理期提取某个动作的标量价值 $Q(s, a)$ 时，作者在大规模循环赛中严格对比了两种读出方式：
- **Max Scoring（取概率最高桶的中心值 $\arg\max_b p_b$）**：零搜索单步调用外部 Elo 为 **2875**；
- **Mean Scoring（利用全部 64 个控制符的 Softmax 概率求期望 $\sum_{b=0}^{63} p_b v_b$）**：外部 Elo 直接跃升 **+48 分至 2923**（内部 Elo `1317 → 1367`），因为期望求值充分利用了多峰不确定性分布的完整软信息，这一优势在接入 MCTS 后更加显著。

### 3. 路线一：无外部引擎的异步蒙特卡罗树搜索（External Engine-Free Async MCTS）

在外部规划框架 `MAV-MCTS` 中，搜索控制器完全切断外部国际象棋规则引擎，仅把 MAV 当作黑盒状态-动作求值器：
- 在根节点调用 $\mathrm{MAV}(s_0)$ 获取合法动作列表 $a_{L_0}$ 与各动作胜率 $Q(s_0, a)$，通过对 Top-$k$ 价值做温度 Softmax 构造先验分布 $\mathbf{P}(s_0, a_{L_0}; k)$；
- 在并发模拟循环 $m = 1, \dots, M$ 中，沿树按 AlphaZero 风格 PUCT 准则向下选择节点（引入动态虚拟访问计数 $n_{\min}=2, n_{\max} \in \{8, 16, 32\}$ 防止异步并发线程扎堆同一分支），到达叶节点 $(s_{t-1}, a_{t-1})$ 时仅调用一次 $\mathrm{MAV}(s_{t-1}, a_{t-1})$ 即可**同时完成状态转移 $s_t = T(s_{t-1}, a_{t-1})$、子局面合法动作枚举 $a_{L_t}$ 与叶节点价值估计**，随后沿路径反向回传更新累积价值与访问计数。

在共计 **14,689 局国际象棋、4,480 局 Chess960、2,189 局四子棋与 6,334 局六贯棋**的大规模锦标赛中（Table 1）：

| 对弈智能体 / 引擎 | 模拟预算 $M$ | 国际象棋内部 Elo | 国际象棋外部（CCLR 锚定）Elo | Chess960 内部 Elo | 四子棋内部 Elo | 六贯棋内部 Elo |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| 基础随机 rollout MCTS | 100 | 0 | 805 | 0 | 0 | 0 |
| `Stockfish-L10` / `L15` / `L17` | 传统引擎 | 1225 / 1520 / 1604 | 2788 / 3069 / 3141 | 1141 / 1436 / 1569 | — | — |
| **无搜索 `MAV (mean scoring)`** | **0（单次调用）** | **1367** | **2923** | **1278** | **98（max）** | — |
| `MAV-MCTS` | 100 | 1435（$+68$） | 2988 | 1377 | 342（$+244$） | 884 |
| `MAV-MCTS` | 500 | 1592 | 3131 | 1506 | 445 | 1048 |
| `MAV-MCTS` | 1000 | 1633 | 3157（超 SF-L17） | 1561 | 499 | — |
| **`MAV-MCTS`** | **2000** | **1707（$+340$）** | **3209（特级大师级，超 SF-L19 的 3191！）** | **1602** | — | — |

最令人震撼的数字对比在于**样本搜索预算**：传统引擎动辄搜索数百万节点，AlphaZero 每步棋使用约 **10,000 次模拟**，而 `MAV-MCTS` 凭借高质量语言模型先验与无引擎状态推演，仅在接近人类棋手心算量级的 **$100 \sim 2,000$ 次模拟**下，棋力就随 $\ln M$ 呈优美的对数线性攀升，一举突破 **3209 Elo**（甚至在实战第 26 步走出违反直觉的弃半子交换 `26. Rae1!`，精准预判 5 步后的 `30. d5!` 唯一胜着导向异色格象通路兵必胜残局）。在无法背诵开局库的 **Chess960**（960 种随机初始阵列）与战术陷阱密集的**四子棋**（$+244 \sim +401$ Elo 暴涨）上同样展现出一脉相承的泛化增益（注：论文坦诚指出最终版模型对 Hex 的状态追踪训练尚不充分，故仅 Hex 实验仍借助引擎判合法着法，其余棋类均为纯神经无引擎闭环）。

### 4. 路线二：内部规划（MAV-IS）—— 将 Minimax 树搜索线性化蒸馏进单次思维链

外部 MCTS 虽然强悍，但仍需维护一套外部树数据结构与异步并发调度器。能不能让语言模型**在一次普通的自回归 Token 生成过程中，直接在上下文里“脑内执行”树搜索与回溯剪枝**？

这就是 **MAV-IS（Internal Search）** 的核心贡献：作者用引擎标注深度为 3、每层展开 Top-5 候选动作的高质量目标搜索树，然后按 **Minimax 极小化极大树的深度优先遍历（Depth-First Traversal）顺序将其展开为一维可读文本序列**，并在 Prompt 头部显式传入可调搜索预算参数 `(depth d ∈ {1..3}, breadth b ∈ {2..5})` 进行监督蒸馏！

当推理期给定较大 `(depth, breadth)` 预算时，MAV-IS 会在输出最终动作前，先自回归写出根局面候选分支 → 逐分支推演对手最强应着与后续局面 → 叶节点 64 桶胜率评估 → 沿树向上做 Minimax 价值回传，最后才落子。定量评测揭示了三个关键事实：
1. **近乎完美的算法结构执行力**：在 5,980 个真实对局抽样测试局面中，MAV-IS 生成的线性化树在 **99.6%** 的情况下严格符合指令要求的指定深度与宽度拓扑形状；
2. **平滑的 Token 预算扩展曲线**：随着 `(depth, breadth)` 增大（上下文平均 Token 数增加），MAV-IS 的外部 Elo 随测试时 Token 预算单调稳步提升；
3. **实质性逆转直觉盲区**：如论文 Figure 4 经典战例所示，零深度基础 MAV 凭第一直觉会给看似稳健的 `Qd6` 赋最高分，而 MAV-IS 在上下文内展开 `breadth=3, depth=1` 的对手反击验证后，精准识破直觉盲点并切换至全场唯一的战术杀着 `Qxg6`。

## 第三部分：双脉络汇流的底层方法论启示

把 **DiT** 与 **MAV** 摆在同一套第一性原理坐标系下，它们其实分别定义了现代 AI 系统在两个正交维度上的标准范式：

1. **架构去特化，算力可预测化**：DiT 证明了无需迷信复杂的领域专属手工连接（如多尺度 U-Net），用 `Patchify + adaLN-Zero` 的规整 Transformer 块配合充足的前向 Gflops（更细的 Token 粒度 $p$ 与更宽深的网络），就能在连续概率流上获得高度可预测的质量回报——这直接启发了前文金融 K 线基础模型 KiT 的主干设计。
2. **离散分类分箱优于连续标量硬回归**：无论是 Dreamer V3 的 255 桶 Symexp Two-hot，还是 MAV 的 64 桶 `<ctrl>` 胜率分类 + 期望均值读出（Mean Scoring），都在反复验证同一个工程真相——在高容量 Transformer 中，用多桶分类交叉熵建模多峰不确定性价值分布，远比单标量 MSE 回归更稳定、梯度校准更好。
3. **测试时规划的双轨制选型**：当下游任务延迟容忍度较高且并发基础设施完备时，像 `MAV-MCTS` 那样在统一世界/价值/策略模型外挂显式异步树搜索，能用几百次调用换取跨越式决策上限；而当部署环境要求单次流式自回归响应、或任务结构难以写死外部搜索控制器时，像 `MAV-IS` 那样将显式搜索树按深度优先线性化蒸馏进模型思维链，则是将外部算法内化为直觉推理的必由之路。

## 参考文献

- William Peebles, Saining Xie (ICCV 2023), *Scalable Diffusion Models with Transformers (DiT)* ([arXiv:2212.09748](https://arxiv.org/abs/2212.09748))
- John Schultz, Jakub Adamek, Matej Jusup, Marc Lanctot, Petar Veličković, Satinder Singh et al. (Google DeepMind, 2024/2025), *Mastering Board Games by External and Internal Planning with Language Models (MAV)*
- 关联基础文献：Jonathan Ho et al. (NeurIPS 2020), *DDPM*；Robin Rombach et al. (CVPR 2022), *High-Resolution Image Synthesis with Latent Diffusion Models*；Julian Schrittwieser et al. (Nature 2020), *Mastering Atari, Go, Chess and Shogi by Planning with a Learned Model (MuZero)*
