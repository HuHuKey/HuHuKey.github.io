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
description: 两篇极具方法论价值的底层架构笔记：拆解 DiT 如何用 Patchify 与 adaLN-Zero 建立扩散模型的 Gflops 扩展规律，以及 DeepMind MAV 如何统一语言模型的外部异步 MCTS 与内部 Minimax 搜索蒸馏。
---

在深度学习与强化学习的交叉前沿，有两条底层主线正在重塑几乎所有下游应用：一条是**生成架构的 Transformer 统一化与 Scaling Law（DiT）**，另一条是**语言模型与世界模型结合的测试时规划（External & Internal Planning）**。这篇笔记将知识库中这两篇经典基础工作放在一起对照梳理。

## 一、DiT：用 Transformer 重塑扩散模型的扩展规律

长期以来，潜空间扩散模型（LDM）的去噪主干几乎清一色采用带残差与自注意力的卷积 **U-Net**。**DiT**（*Scalable Diffusion Models with Transformers*）提出了一个直击本质的问题：卷积 U-Net 的归纳偏置真的是扩散模型所必需的吗？

### 1. 核心架构改动

DiT 彻底移除了 U-Net，将 Vision Transformer 的简洁范式引入潜空间扩散：

1. **Patchify**：把 VAE 编码后的潜空间特征图切分为 patch 序列，线性投影为 token 并叠加正余弦位置编码。
2. **条件注入对比与 `adaLN-Zero`**：作者系统对比了 In-Context 条件、Cross-Attention、标准 AdaLN 与 **`adaLN-Zero`**，发现后者表现最优且计算开销最低——不仅用时间步 $t$ 与类别条件 $c$ 回归出层归一化的缩放 $\gamma$ 与平移 $\beta$，还额外回归残差分支的门控缩放 $\alpha$，并**将输出层零初始化**，使每个 DiT Block 在训练伊始精确退化为恒等映射（Identity），极大提升了深层 Transformer 的训练稳定性。

### 2. 真正的里程碑：前向 Gflops 决定生成质量

DiT 最深远的贡献在于建立了扩散模型的**算力扩展规律（Scaling Law）**：

- 决定生成质量（FID）的关键变量不是单纯的参数量，而是**单次前向计算量（Gflops）**——增大模型深度/宽度或减小 patch 尺寸（增加 token 数）只要提升 Gflops，就能带来高度可预测的生成质量提升。
- 正是这套 `Patchify + adaLN-Zero` 积木，成为后续视频生成（Sora 类架构）乃至金融 K 线扩散基础模型（如 KiT）的通用底座。

---

## 二、MAV：语言模型的外部 MCTS 与内部搜索蒸馏

语言模型擅长直觉式的自回归生成（System 1），但在需要多步严谨前瞻的博弈与规划任务中常常顾此失彼。DeepMind 的工作 *Mastering Board Games by External and Internal Planning with Language Models* 提出了一个非常清晰的统一框架 **MAV**，同时探索了**外部显式搜索**与**内部隐式搜索**两条测试时计算（Test-Time Compute）路径。

### 1. 统一的世界 / 价值 / 策略模型（MAV）

传统 AlphaZero 依赖精确的外部游戏规则引擎来推进状态转移，而真实世界任务往往没有硬编码模拟器。MAV 将三项能力统一进同一个语言模型：

- **策略先验（Policy）**：提出高潜力的候选动作；
- **价值评估（Value）**：估计当前局面的胜率或期望回报；
- **神经世界模型（World Model）**：直接以文本/符号形式预测执行动作后的下一个状态，实现**无外部规则引擎（Engine-Free）的树展开**。

### 2. 外部规划 vs 内部规划（MAV-IS）

| 规划路径 | 核心机制 | 优势与代价 |
| :--- | :--- | :--- |
| **外部规划（External MCTS）** | 借助异步蒙特卡罗树搜索，在推理期显式调用 MAV 展开搜索树并回溯更新价值 | 规划深度可控、测试时算力扩展收益显著；但需要维护外部搜索框架与多次并发调用 |
| **内部规划（Internal Search, MAV-IS）** | 将经典 **Minimax / 树搜索轨迹线性化**为可读的思维链序列，蒸馏进语言模型内部 | 单次自回归前向即可在“脑内”完成多步回溯与剪枝，摆脱外部搜索脚手架，泛化到难以写死搜索树的开放任务 |

---

## 三、两条主线的交汇点

把 DiT 与 MAV 放在一起看，会发现它们共享着同一个底层趋势：**用高度规整的 Transformer 计算块统一表征，把架构复杂度让位于可扩展的训练算力（Training-Time Gflops）与推理算力（Test-Time Search）**。无论是金融时序的流匹配生成，还是长时程强化学习与智能体决策，这套“统一底座 + 显式/隐式规划”的范式都正在成为新的标准答案。
