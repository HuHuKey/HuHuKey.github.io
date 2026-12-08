---
title: KiT 金融时序基础模型精读：可逆五维 K 线表示、因果特征工程与扩散 Transformer
date: 2026-12-08 23:20:00
categories:
  - 强化学习与量化研究
tags:
  - KiT
  - 金融时间序列
  - 特征工程
  - Diffusion Transformer
  - Flow Matching
katex: true
description: 深度拆解 KiT（arXiv:2609.34507v1）：从可逆五维对数 K 线几何解剖、严格因果成交量 EMA 与 MAD+tanh 归一化，到整流流匹配（Rectified Flow）、角色感知双次 AdaLN 调制、双轴无分类器引导（Dual CFG）及 30 亿根 K 线多市场实验与回测边界审视。
---

在金融时间序列建模中，K 线（Candlestick / OHLCV）是最基础的原子观测单元，几乎支撑着从 Alpha 挖掘、波动率预测、组合风险控制到执行调度的整条量化研究链路。然而，将深度学习乃至基础模型（Foundation Models）真正落地到跨市场、跨周期的 K 线预测时，研究者往往同时撞上三堵硬墙：

1. **极低信噪比与重尾非平稳性**：有效可预测信号淹没在微观结构噪声中，极端行情呈现显著厚尾（Heavy-tailed）与波动率聚集（Volatility Clustering）。
2. **跨市场与跨尺度的剧烈异质性**：不同标的的绝对价格跨越三个数量级（例如 5 美元的个股与 2000 美元的指数成分股），成交量单位因市场制度而异，且同一标的在 1 分钟高频与日线级别呈现出截然不同的微观动力学。
3. **预测对象本质上是联合路径分布而非单点标量**：下游的仓位分配、止损边界与尾部风险控制依赖未来整段轨迹的**路径依赖特征（Path Dependence）**与不确定性宽度，单点均值回归（Point Forecasting）从根本上丢失了高阶矩与分布形态。

现有路线通常只能顾及其中一端：通用时序基础模型（如 Chronos、TimesFM、Sundial）大多针对单变量收盘价序列构建，丢弃了盘中最高/最低振幅与成交量结构；而金融领域先驱模型 **Kronos** 虽然在 120 亿根 K 线上做了大规模预训练，却采用了**有损离散量化（Binary Spherical Quantization）+ 自回归逐根解码（Autoregressive Decoding）**——离散码本破坏了连续价格几何，解码器可能生成最高价低于开盘价的“几何非法 K 线”，且自回归滚动在长预测视野（如 96 或 120 根 bar）下存在严重的曝光偏差与误差累积。

**KiT**（*KiT: A Foundation Model for Financial Time-Series Forecasting using Diffusion Transformers*, [arXiv:2609.34507](https://arxiv.org/abs/2609.34507)）给出的破局思路非常清晰：同时改变**生成范式**、**状态表示**与**条件注入位置**——将多步 K 线预测重构为连续空间上的**条件流匹配（Conditional Flow Matching）整段路径一次性生成**，无需任何离散 Tokenizer，从根源上消除自回归累积误差。本文对 KiT 的数学形式化、架构细节、工程防穿越边界与实证消融做一次完整拆解。

## 一、可逆五维对数 K 线表示：精准编码价格几何与尺度不变性

为什么不能直接把标准化后的原始 `(O, H, L, C, V)` 喂给扩散模型？即便在历史窗口内做零均值单位方差标准化（Z-score），两只标准化开盘价相同的股票依然可能拥有完全不同的实体-影线比例；更致命的是，扩散模型在欧氏空间加噪去噪时，没有任何归纳偏置能阻止输出违背 K 线的刚性序关系：

$$
L_t \le \min(O_t, C_t) \le \max(O_t, C_t) \le H_t, \quad O_t, H_t, L_t, C_t > 0, \quad V_t \ge 0
$$

### 1. 五维解剖映射（Candlestick Anatomy）

设第 $t$ 根 K 线的原始观测为 $(O_t, H_t, L_t, C_t, V_t)$，$C_{t-1} > 0$ 为上一根有效 K 线的收盘价，$E_t \ge 0$ 为**严格仅由 $t$ 时刻之前历史成交量计算**的因果指数移动平均（Causal EMA）。KiT 将每根 K 线无损映射为五维连续对数比率向量 $\boldsymbol{x}_t \in \mathbb{R}^5$：

$$
\boldsymbol{x}_t = \begin{pmatrix}
r_{\mathrm{gap}, t} \\
r_{\mathrm{body}, t} \\
r_{\mathrm{up}, t} \\
r_{\mathrm{dn}, t} \\
v_t
\end{pmatrix} = \begin{pmatrix}
\ln(O_t / C_{t-1}) \\
\ln(C_t / O_t) \\
\ln\big(H_t / \max(O_t, C_t)\big) \\
\ln\big(\min(O_t, C_t) / L_t\big) \\
\ln\big((V_t + 1) / (E_t + 1)\big)
\end{pmatrix}
$$

五个坐标分别对应明确的微观金融语义与定义域约束：

| 维度 | 符号 | 微观金融语义 | 取值域约束 | 信息依赖边界 |
| :--- | :--- | :--- | :--- | :--- |
| 0 | $r_{\mathrm{gap}, t}$ | 跨 bar 跳空收益（隔夜或跨周期集合竞价缺口） | $\mathbb{R}$ | 依赖 $O_t$ 与锚点 $C_{t-1}$ |
| 1 | $r_{\mathrm{body}, t}$ | bar 内实体涨跌（阳线 $>0$，阴线 $<0$，十字星 $=0$） | $\mathbb{R}$ | 仅依赖当期 $O_t, C_t$ |
| 2 | $r_{\mathrm{up}, t}$ | 上影线对数幅度（盘中冲高回落的上方抛压） | $[0, +\infty)$ | 依赖当期 $O_t, H_t, C_t$ |
| 3 | $r_{\mathrm{dn}, t}$ | 下影线对数幅度（盘中探底回升的下方承接） | $[0, +\infty)$ | 依赖当期 $O_t, L_t, C_t$ |
| 4 | $v_t$ | 相对历史基准的成交活跃度（$+1$ 平滑零成交量） | $\mathbb{R}$ | 依赖 $V_t$ 与严格因果基准 $E_t$ |

### 2. 核心代数恒等式、闭式逆变换与几何合法性保证

观察前两项之和，跨 bar 跳空与 bar 内实体构成了相邻收盘对数收益率的精确正交分解：

$$
r_{\mathrm{gap}, t} + r_{\mathrm{body}, t} = \ln\left(\frac{O_t}{C_{t-1}}\right) + \ln\left(\frac{C_t}{O_t}\right) = \ln\left(\frac{C_t}{C_{t-1}}\right)
$$

同时，高低极值对数振幅（Parkinson 波动率估计量的核心项）也可以由实体与上下影线线性表出：

$$
\ln\left(\frac{H_t}{L_t}\right) = r_{\mathrm{up}, t} + |r_{\mathrm{body}, t}| + r_{\mathrm{dn}, t}
$$

这意味着五维编码没有丢失原始 OHLCV 的任何自由度，却把绝对价格水平彻底剥离，让 5 美元与 2000 美元的标的处于完全同构的相对变化空间。在生成端，只要给定历史最后一根已知收盘价 $C_{L_c}$ 以及因果递推的成交量基准 $E_t$，就可以沿着时间步 $t = L_c + 1, \dots, L_c + L_h$ 链式闭式还原出完整的未来 OHLCV 路径：

$$
O_t = C_{t-1}\exp(r_{\mathrm{gap}, t}), \qquad C_t = O_t\exp(r_{\mathrm{body}, t}) = C_{t-1}\exp(r_{\mathrm{gap}, t} + r_{\mathrm{body}, t})
$$

$$
\tilde{r}_{\mathrm{up}, t} = \max(0, r_{\mathrm{up}, t}), \qquad \tilde{r}_{\mathrm{dn}, t} = \max(0, r_{\mathrm{dn}, t})
$$

$$
H_t = \max(O_t, C_t)\exp(\tilde{r}_{\mathrm{up}, t}), \qquad L_t = \min(O_t, C_t)\exp(-\tilde{r}_{\mathrm{dn}, t})
$$

$$
V_t = \max\Big(0,\ (E_t + 1)\exp(v_t) - 1\Big)
$$

注意其中极简而关键的一步：仅需对连续生成值做非负截断 $\tilde{r}_{\mathrm{up}, t}, \tilde{r}_{\mathrm{dn}, t} \ge 0$，由于 $\exp(\tilde{r}_{\mathrm{up}, t}) \ge 1$ 且 $\exp(-\tilde{r}_{\mathrm{dn}, t}) \le 1$，解码出的每一根合成 K 线在代数上**100% 满足 $H_t \ge \max(O_t, C_t)$ 与 $L_t \le \min(O_t, C_t)$**，彻底消除了离散量化模型生成非法 K 线的结构缺陷。

论文附录 Table 9 在完全固定网络主干、数据划分与训练超参的前提下单独消融了输入表示，结果极具说服力：

| 单根 K 线状态表示方案 | 三市场七粒度平均收益 RankIC ($\uparrow$) | 核心差异诊断 |
| :--- | :---: | :--- |
| **五维对数比率状态（KiT）** | **0.0571** | 无损可逆、尺度无关、显式分离跳空/实体/上下影线/相对量 |
| 标准化原始 OHLCV（Naive OHLCV） | 0.0209 | 丢失尺度不变的蜡烛相对几何比例，跨标的泛化受阻 |
| 仅收盘对数价格（Close-only log-price） | 0.0183 | 彻底丢弃盘中振幅极值与成交量微结构信息 |

## 二、严格因果特征工程与防未来泄露（PIT）实现细节

将上述数学定义转化为量化生产代码时，最容易引入隐蔽未来函数（Look-ahead Bias）的环节有两个：**因果成交量 EMA 基准 $E_t$ 的时间对齐**，以及**重尾归一化统计量的拟合边界**。

### 1. 因果成交量基准的递推与多步解码衔接

在构造第 $t$ 根 K 线的相对量特征 $v_t = \ln((V_t+1)/(E_t+1))$ 时，$E_t$ 必须是严格基于 $\{V_1, \dots, V_{t-1}\}$ 的预测基准，绝不能包含当期成交量 $V_t$（否则 $v_t$ 的分母已经偷看了分子，且在逆变换解码未来第 $t$ 步时无法先验获知 $E_t$）。设平滑系数为 $\alpha = \frac{2}{\text{span}+1}$，严格因果递推式为：

$$
E_t = (1 - \alpha)E_{t-1} + \alpha V_{t-1}, \qquad E_2 = V_1
$$

这一定义带来两个极佳的工程性质：
- **编码与多步生成完全自洽**：在推理期还原未来轨迹 $t = L_c+1, \dots, L_c+L_h$ 时，$E_{L_c+1}$ 完全由已知历史成交量确定；当第 $L_c+1$ 根 K 线的成交量 $\hat{V}_{L_c+1}$ 由 $\hat{v}_{L_c+1}$ 解码出来后，可立即递推更新 $\hat{E}_{L_c+2} = (1-\alpha)E_{L_c+1} + \alpha \hat{V}_{L_c+1}$，依次无偏还原整段未来成交量序列。
- **近似尺度不变性边界**：当 $V_t \gg 1$ 且 $E_t \gg 1$ 时，对成交量同乘任意常数 $c > 0$（例如拆股或币种计价单位切换），有 $\ln((cV_t+1)/(cE_t+1)) \approx \ln(V_t/E_t)$；但在极低流动性或高频零成交密集的细粒度（如冷门标的 1 分钟线 $V_t \in \{0, 1, 2\}$）下，$+1$ 平滑项会打破严格齐次性，且序列起始前若干步（Warmup 期）的 $E_t$ 尚未平稳，训练采样时应对起始 Warmup 窗口显式掩码剔除。

### 2. 分桶稳健 MAD 缩放与 $\tanh$ 软截断

金融对数收益在不同时间粒度上的标准差相差数十倍（日线波动率约为 1 分钟线的 $\sqrt{240} \approx 15.5$ 倍），且极端行情下存在超过 $10\sigma$ 的暴涨暴跌离群点。若使用传统均值/标准差做 Z-score，少数闪崩样本就会严重拉偏方差估计；若直接做硬截断（Hard Clip），又会把极端行情的梯度抹零。

KiT 按 **(市场 $m$, 时间粒度 $s$, 特征维度 $j$)** 独立分桶，**仅在训练集时间窗（截至 2023 年 12 月 31 日）**上统计中位数 $m_{m,s,j}$ 与中位数绝对偏差（Median Absolute Deviation, MAD）$d_{m,s,j}$，随后施加 $\tanh$ 软压缩，将扩散模型工作的状态空间平滑约束在 $(-1, 1)$ 开区间内：

$$
m_{m,s,j} = \mathrm{median}(x_{m,s,j}), \qquad d_{m,s,j} = \mathrm{median}\big(|x_{m,s,j} - m_{m,s,j}|\big)
$$

$$
\tilde{x}_{t,j} = \tanh\left(\frac{x_{t,j} - m_{m,s,j}}{\kappa \cdot d_{m,s,j} + \epsilon}\right) \in (-1, 1)
$$

其中 $\kappa$ 为常数缩放因子（如高斯等价系数 $1.4826$ 或经验温度），$\epsilon > 0$ 防止常数列除零。验证集（2024–2025）与测试集（2026.01–2026.04）严格冻结并复用训练期拟合的 $(m_{m,s,j}, d_{m,s,j})$。

在逆向解码时，需通过反双曲正切 $\mathrm{arctanh}(\tilde{x}) = \frac{1}{2}\ln\frac{1+\tilde{x}}{1-\tilde{x}}$ 还原回对数比率空间。**这里有一个非常关键的数值工程细节**：由于流匹配 ODE 数值积分生成的 $\hat{\tilde{x}}$ 可能轻微越界至 $|\hat{\tilde{x}}| \ge 1$，而 $\mathrm{arctanh}$ 在 $\pm 1$ 处发散至 $\pm\infty$，反演前必须先夹逼在 $[-1+\delta, 1-\delta]$（例如 $\delta = 10^{-4}$）；这也意味着超过压缩饱和区间的极端尾部幅值在反演时存在一定上限封顶。

下面给出包含严格因果编码、PIT 拟合冻结与安全逆解码的完整参考实现：

```python
import numpy as np
import pandas as pd
from dataclasses import dataclass

@dataclass
class RobustTanhScaler:
    median: np.ndarray
    mad: np.ndarray
    scale_factor: float = 1.4826
    eps: float = 1e-6
    clip_delta: float = 1e-4

    @classmethod
    def fit_train_only(cls, x_train: np.ndarray, scale_factor: float = 1.4826) -> "RobustTanhScaler":
        """仅在训练集有效切片上拟合稳健统计量 x_train: (N, 5)"""
        med = np.nanmedian(x_train, axis=0)
        mad = np.nanmedian(np.abs(x_train - med), axis=0)
        return cls(median=med, mad=mad, scale_factor=scale_factor)

    def transform(self, x: np.ndarray) -> np.ndarray:
        z = (x - self.median) / (self.scale_factor * self.mad + self.eps)
        return np.tanh(z)

    def inverse_transform(self, x_norm: np.ndarray) -> np.ndarray:
        x_safe = np.clip(x_norm, -1.0 + self.clip_delta, 1.0 - self.clip_delta)
        return self.median + (self.scale_factor * self.mad + self.eps) * np.arctanh(x_safe)


def kit_causal_encode(df: pd.DataFrame, ema_span: int = 20) -> tuple[np.ndarray, np.ndarray]:
    """
    将单标的按时间升序排列的 OHLCV 编码为严格因果的五维状态。
    返回: (x_5d, causal_ema_prev)，其中第 0 行及 warmup 段应在采样窗口中跳过。
    """
    o = df["open"].to_numpy(dtype=np.float64)
    h = df["high"].to_numpy(dtype=np.float64)
    l = df["low"].to_numpy(dtype=np.float64)
    c = df["close"].to_numpy(dtype=np.float64)
    v = df["volume"].to_numpy(dtype=np.float64)

    prev_c = np.roll(c, 1)
    prev_c[0] = np.nan

    # 严格因果 EMA：先算历史 ewm，再整体向后平移 1 步，确保 E_t 不含 V_t
    ema_full = pd.Series(v).ewm(span=ema_span, adjust=False).mean().to_numpy()
    ema_prev = np.roll(ema_full, 1)
    ema_prev[0] = np.nan

    r_gap = np.log(o / prev_c)
    r_body = np.log(c / o)
    r_up = np.log(h / np.maximum(o, c))
    r_dn = np.log(np.minimum(o, c) / l)
    v_rel = np.log((v + 1.0) / (ema_prev + 1.0))

    x_5d = np.stack([r_gap, r_body, r_up, r_dn, v_rel], axis=-1)
    return x_5d, ema_prev


def kit_rollout_decode(
    x_pred_5d: np.ndarray,
    last_close: float,
    last_ema_inclusive: float,
    ema_span: int = 20,
) -> np.ndarray:
    """
    将反归一化后的未来 L_h x 5 预测轨迹链式无损还原为合法的 OHLCV 路径。
    last_ema_inclusive: 截至历史最后一根 bar (L_c) 含 V_{L_c} 的因果 EMA，即下一步的 E_{L_c+1}。
    """
    alpha = 2.0 / (ema_span + 1.0)
    lh = x_pred_5d.shape[0]
    ohlcv = np.zeros((lh, 5), dtype=np.float64)

    prev_c = last_close
    e_t = last_ema_inclusive

    for i in range(lh):
        r_gap, r_body, r_up, r_dn, v_rel = x_pred_5d[i]
        r_up_safe = max(0.0, r_up)
        r_dn_safe = max(0.0, r_dn)

        o_t = prev_c * np.exp(r_gap)
        c_t = o_t * np.exp(r_body)
        h_t = max(o_t, c_t) * np.exp(r_up_safe)
        l_t = min(o_t, c_t) * np.exp(-r_dn_safe)
        v_t = max(0.0, (e_t + 1.0) * np.exp(v_rel) - 1.0)

        ohlcv[i] = [o_t, h_t, l_t, c_t, v_t]
        prev_c = c_t
        e_t = (1.0 - alpha) * e_t + alpha * v_t

    return ohlcv
```

## 三、整流流匹配（Rectified Flow Matching）与非自回归路径生成

传统扩散模型（如 DDPM / TimeGrad / CSDI）通常基于随机微分方程（SDE）与弯曲的方差保持（VP）噪声调度，推理往往需要 100–500 步迭代去噪。KiT 采用**整流流匹配（Rectified Flow / Flow Matching）**，在干净未来轨迹 $\boldsymbol{x}_0 \in \mathbb{R}^{L_h \times 5}$ 与标准高斯噪声 $\boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 之间构造直线线性插值传输路径：

$$
\boldsymbol{z}_t = (1 - t)\boldsymbol{x}_0 + t\boldsymbol{\epsilon}, \qquad t \in [0, 1]
$$

在任意流时间 $t$（注意此处 $t=0$ 为干净数据端，$t=1$ 为纯噪声端），沿插值轨迹的真实常微分方程（ODE）速度场为与 $t$ 无关的常向量：

$$
\boldsymbol{v}^* = \frac{\mathrm{d}\boldsymbol{z}_t}{\mathrm{d}t} = \boldsymbol{\epsilon} - \boldsymbol{x}_0
$$

神经网络 $\boldsymbol{v}_\theta(\boldsymbol{z}_t, t, \mathcal{C})$ 在给定历史与元信息条件 $\mathcal{C}$ 下直接回归该速度场，且**损失仅在 $L_h$ 个未来目标时间步上计算**（历史 Context 位仅参与注意力提供上下文，不产生重构损失）：

$$
\mathcal{L}_{\mathrm{RF}}(\theta) = \mathbb{E}_{t, \boldsymbol{x}_0, \boldsymbol{\epsilon}}\left[\frac{1}{L_h}\sum_{i=1}^{L_h}\left\|\boldsymbol{v}_\theta(\boldsymbol{z}_t, t, \mathcal{C})_i - (\boldsymbol{\epsilon}_i - \boldsymbol{x}_{0, i})\right\|_2^2\right]
$$

为了提升训练效率，流时间 $t$ 并非从 $U(0, 1)$ 均匀采样，而是借鉴 Stable Diffusion 3（Esser et al., 2024）采用 **Logit-Normal 分布**：

$$
u \sim \mathcal{N}(0, 1), \qquad t = \sigma(u) = \frac{1}{1 + e^{-u}}
$$

其背后的直觉在于：当 $t \to 0$ 时 $\boldsymbol{z}_t \approx \boldsymbol{x}_0$，网络只需做微不足道的局部修正；当 $t \to 1$ 时输入几乎是纯噪声，最优预测退化为条件分布均值；真正决定多模态路径分叉与几何结构成型的最难任务集中在中间噪声段 $t \in [0.2, 0.8]$，Logit-Normal 密度恰好在 $t=0.5$ 处取得峰值、两端自然衰减，将梯度预算精准集中在最具信息量的区间。

在推理阶段，从 $\boldsymbol{z}_1 = \boldsymbol{\epsilon} \sim \mathcal{N}(\mathbf{0}, \mathbf{I})$ 出发，用欧拉求解器（Euler Solver）沿 $t: 1 \to 0$ 逆向积分常微分方程 $\mathrm{d}\boldsymbol{z}_t = \boldsymbol{v}_\theta(\boldsymbol{z}_t, t, \mathcal{C})\,\mathrm{d}t$：

$$
\boldsymbol{z}_{t - \Delta t} = \boldsymbol{z}_t - \Delta t \cdot \boldsymbol{v}_\theta(\boldsymbol{z}_t, t, \mathcal{C})
$$

独立抽取 $M$ 组高斯初值（论文主实验默认 $M=16$，引导消融采用 $M=64$）并行做一次多步 ODE 积分，即可在无任何时间步自回归滚动的前提下得到 $M$ 条完整的联合未来 OHLCV 路径 $\{\hat{\boldsymbol{P}}^{(m)}_{1:L_h}\}_{m=1}^M$，进而直接提取任意路径级分布统计量：
- **预测终端累计收益均值**：$\hat{R} = \frac{1}{M}\sum_{m=1}^M \ln\big(\hat{C}^{(m)}_{L_c+L_h} / C_{L_c}\big)$；
- **预测区间内实现波动率**：$\hat{\sigma} = \frac{1}{M}\sum_{m=1}^M \mathrm{std}_{i \in [1, L_h]}\big(\ln(\hat{C}^{(m)}_{L_c+i}/\hat{C}^{(m)}_{L_c+i-1})\big)$；
- 以及分位数扇形区间（如 $q_{05}\text{–}q_{95}$）、最大回撤分布或条件在险价值（CVaR）。

## 四、双粒度条件注入与角色感知 KiT Block 架构

金融 K 线预测拥有极其丰富的元信息（市场制度、所属行业、具体证券代码、时间周期、盘中钟点、节假日/财报事件等），如果一股脑拼接进同一个向量，要么淹没时间步对齐关系，要么导致参数爆炸。KiT 设计了一套严格遵循**信号时间变异性（Temporal Granularity）**的架构规范。

### 1. 单流扁平序列与全序列双向注意力

KiT 将单次前向的输入组织为三段拼接的扁平 Token 序列，总长度为 $n_r + L_c + L_h$：

$$
\boldsymbol{S}^{(0)} = \Big[\underbrace{\boldsymbol{r}_1, \dots, \boldsymbol{r}_{n_r}}_{\text{Register Tokens}}\ \Big|\ \underbrace{\boldsymbol{h}^{\mathrm{ctx}}_1, \dots, \boldsymbol{h}^{\mathrm{ctx}}_{L_c}}_{\text{Clean History Context}}\ \Big|\ \underbrace{\boldsymbol{h}^{\mathrm{tgt}}_1, \dots, \boldsymbol{h}^{\mathrm{tgt}}_{L_h}}_{\text{Noisy Future Target}}\Big]
$$

- **可学习 Register Tokens（$n_r$ 个）**：借鉴 Vision Transformer 中的 Attention Sink 思想，充当全局信息汇聚槽，吸收跨时间步的宏观状态并防止注意力在无意义背景 bar 上产生高范数伪影。
- **无噪历史段与带噪目标段**：每个五维 K 线向量经线性投影 $\mathrm{Linear}(5 \to d)$ 映射至模型宽度 $d$，并逐元素叠加**角色嵌入** $\boldsymbol{e}_{\mathrm{role}} \in \{\boldsymbol{e}_{\mathrm{ctx}}, \boldsymbol{e}_{\mathrm{tgt}}\}$ 与**逐 bar 日历嵌入**。历史段始终输入干净特征 $\tilde{\boldsymbol{x}}$，不施加任何扩散噪声。
- **为什么采用非因果双向自注意力（Bidirectional Self-Attention）不会泄露未来？** 这是一个初读时极易混淆的设计点：在自回归模型（如 GPT / Kronos）中，训练时目标位输入的是错位真实标签（Teacher Forcing），因此必须加下三角因果掩码；而在 KiT 的非自回归流匹配中，训练期目标位输入的是被噪声腐蚀的 $\boldsymbol{z}_t$，推理期目标位输入的是**纯高斯白噪声 $\boldsymbol{\epsilon}$**。未来 $L_h$ 个位置之间互相双向可见，不仅不会泄露任何真实未来价格，反而允许去噪网络在未来窗口内部直接协调跨 bar 的波动率持续性、日内开收盘形态与均值回归耦合！

### 2. 双粒度条件注入：共享双次求值 AdaLN vs 逐 Bar 嵌入叠加

KiT 将外部条件严格拆分为两路注入：

1. **窗口恒定条件（Window-Constant Identity Signals）**：市场标识（A 股 / 美股 / 加密货币）、行业分类、具体证券 ID、时间粒度（1m 至 1d）。它们在同一窗口内所有时间步恒定不变，各自查表嵌入后求和得到基础身份向量 $\boldsymbol{c}_{\mathrm{base}} \in \mathbb{R}^d$。借鉴 PixArt-$\alpha$ 的参数高效共享 AdaLN 设计，全网共享一个轻量 MLP 主干将 $\boldsymbol{c}_{\mathrm{base}} + \boldsymbol{e}_t$（正余弦流时间嵌入）映射为调制向量，但**在每次前向时对该主干求值两次**：
   $$
   \boldsymbol{c}_{\mathrm{tgt}} = \mathrm{AdaLN\_Trunk}(\boldsymbol{c}_{\mathrm{base}}, t), \qquad \boldsymbol{c}_{\mathrm{ctx}} = \mathrm{AdaLN\_Trunk}(\boldsymbol{c}_{\mathrm{base}}, t = 0)
   $$
   这一“角色感知双调制（Role-Aware Dual Modulation）”非常精妙：目标位 Token 处于噪声水平 $t$，由 $\boldsymbol{c}_{\mathrm{tgt}}$ 调制；而历史 Context 与 Register Token 本身完全无噪，恰处于流匹配的 $t=0$ 干净端点，因此由 $\boldsymbol{c}_{\mathrm{ctx}}$ 调制，在不增加主干参数量的前提下保证了干净历史与带噪目标拥有各自校准的归一化尺度。
2. **逐 Bar 时变日历条件（Per-Bar Calendar Signals）**：日内分钟钟点的 Fourier 周期编码、当前 bar 在交易时段内的归一化位置（Session Position，如开盘竞价后首根 vs 收盘集合竞价前末根）、星期几、月份、年内日序以及确定性交易日历事件标志。这些信号在推理期对未来 $L_h$ 步也是完全先验已知的确定性协变量，直接嵌入并逐元素加到对应时间步的输入 Token 上，完好保留逐根时间对齐关系。

### 3. KiT Block 内部方程与零初始化恒等起点

在第 $\ell \in \{1, \dots, N\}$ 层 KiT Block 中，每个位置先按自身角色选取全局调制向量并加上每层独立的可学习偏置 $\boldsymbol{b}_\ell$（初始化为 $\mathbf{0}$），再切分为 6 组 $d$ 维调制参数：

$$
\boldsymbol{m}_\ell = \mathrm{select}(\mathrm{role}, \boldsymbol{c}_{\mathrm{ctx}}, \boldsymbol{c}_{\mathrm{tgt}}) + \boldsymbol{b}_\ell, \qquad (\boldsymbol{\beta}_1, \boldsymbol{\gamma}_1, \boldsymbol{\alpha}_1, \boldsymbol{\beta}_2, \boldsymbol{\gamma}_2, \boldsymbol{\alpha}_2) = \mathrm{split}(\boldsymbol{m}_\ell)
$$

随后依次经过带 **RoPE（旋转位置编码）+ QK-Norm** 的多头双向注意力与 **SwiGLU** 前馈层（均采用 **RMSNorm** 替代传统 LayerNorm）：

$$
\boldsymbol{h} = \boldsymbol{x} + \boldsymbol{\alpha}_1 \odot \mathrm{Attn}_{\mathrm{RoPE, QKNorm}}\Big(\mathrm{RMSNorm}(\boldsymbol{x}) \odot (\mathbf{1} + \boldsymbol{\gamma}_1) + \boldsymbol{\beta}_1\Big)
$$

$$
\boldsymbol{x}_{\mathrm{next}} = \boldsymbol{h} + \boldsymbol{\alpha}_2 \odot \mathrm{SwiGLU}\Big(\mathrm{RMSNorm}(\boldsymbol{h}) \odot (\mathbf{1} + \boldsymbol{\gamma}_2) + \boldsymbol{\beta}_2\Big)
$$

遵循 `adaLN-Zero` 准则，AdaLN Trunk 输出残差门控 $(\boldsymbol{\alpha}_1, \boldsymbol{\alpha}_2)$ 的投影矩阵以及每层偏置 $\boldsymbol{b}_\ell$ 均初始化为零。因此在训练第 0 步，每一层精确退化为恒等映射 $\boldsymbol{x}_{\mathrm{next}} = \boldsymbol{x}$，顶层线性输出头给出的初始速度场预测恒为 $\boldsymbol{v}_\theta \equiv \mathbf{0}$，彻底避免了深层扩散 Transformer 训练初期的梯度爆炸。

论文附录 Table 10 对这两路条件注入做了严格的单因素剥离消融：

| 条件注入消融配置 | 平均收益 RankIC ($\uparrow$) | 相对完整模型变化 | 关键结论 |
| :--- | :---: | :---: | :--- |
| **AdaLN 完整身份 + 逐 Bar 日历嵌入（完整 KiT）** | **0.0571** | — | 双粒度信号按各自物理性质各司其职 |
| 身份条件仅保留粗粒度（市场 + 行业，丢弃个股与周期） | 0.0386 | $-32.4\%$ | 细粒度个股特质与时间尺度先验携带不可替代信号 |
| 完全移除 AdaLN 身份条件（$\boldsymbol{c}_{\mathrm{base}} = \mathbf{0}$） | 0.0329 | $-42.4\%$ | 跨市场跨标的异质性失去锚点，性能损失最大 |
| 完全移除逐 Bar 日历嵌入（保留完整身份） | 0.0372 | $-34.9\%$ | 日内开收盘U型波动率与日历周期结构无法仅靠短历史自发推断 |

## 五、双轴无分类器引导（Dual CFG）：操控预测分布的两个正交边际

在图像生成中，Classifier-Free Guidance（CFG）用于权衡文本对齐度与多样性；而在金融路径生成中，预测分布同时受两个异质锚点牵引：**该标的长期固有的波动率/蜡烛形态特质（Identity）**，以及**刚刚发生的近期价格走势（History）**。

为此，KiT 在训练阶段引入三种随机条件丢弃策略：(1) 将具体标的与行业嵌入替换为共享 `[UNK]`（使模型能在未见过的冷启动新股上零样本推理）；(2) 将全部身份信号替换为 `[NULL]` 零向量；(3) 将整段历史 Context 置零。在推理采样时，同一网络可同时评估完整条件速度场 $\boldsymbol{v}_\theta$、丢弃身份的速度场 $\boldsymbol{v}_{\varnothing_{\mathrm{id}}}$ 与丢弃历史的速度场 $\boldsymbol{v}_{\varnothing_{\mathrm{hist}}}$，通过双权重 $(w_{\mathrm{id}}, w_{\mathrm{hist}})$ 进行独立线性外推：

$$
\hat{\boldsymbol{v}} = \boldsymbol{v}_\theta + (w_{\mathrm{id}} - 1)\big(\boldsymbol{v}_\theta - \boldsymbol{v}_{\varnothing_{\mathrm{id}}}\big) + (w_{\mathrm{hist}} - 1)\big(\boldsymbol{v}_\theta - \boldsymbol{v}_{\varnothing_{\mathrm{hist}}}\big)
$$

论文附录 D（Table 8）在 100 个产品上固定同一组初始高斯噪声抽取 $K=64$ 条路径，扫描 $w \in \{1, 2, 3, 4\}$ 测量了三个极具洞察力的分布诊断指标——**Prior Gap**（生成集合波动率偏离该标的长期历史固有波动率的相对误差 $|\sigma_{\mathrm{ens}} - \sigma_{\mathrm{id}}|/\sigma_{\mathrm{id}}$）、**History Gap**（生成集合平均终端收益偏离近期等长窗口历史收益的标准化距离）与 **Spread**（64 条路径终端收益的标准化离散度）：

| 引导权重 $w$ | 扫描 $w_{\mathrm{id}}$（固定 $w_{\mathrm{hist}}=1$）: Prior Gap $\downarrow$ | History Gap $\downarrow$ | Spread $\downarrow$ | 扫描 $w_{\mathrm{hist}}$（固定 $w_{\mathrm{id}}=1$）: Prior Gap $\downarrow$ | History Gap $\downarrow$ | Spread $\downarrow$ |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1（无额外引导）** | 0.41 | 0.52 | 1.08 | 0.41 | 0.52 | 1.08 |
| **2** | 0.28 | 0.49 | 0.91 | 0.39 | 0.37 | 0.93 |
| **3** | 0.20 | 0.47 | 0.78 | 0.37 | 0.26 | 0.81 |
| **4** | **0.15** | 0.46 | **0.69** | 0.36 | **0.19** | **0.72** |

这组实验清晰展示了两个权重对分布边际的解耦控制力：增大 $w_{\mathrm{id}}$（$1 \to 4$）会将 Prior Gap 从 $0.41$ 大幅压低至 $0.15$（把样本集合强烈拉向该标的固有的典型波动率水平），而 History Gap 几乎不动；反之增大 $w_{\mathrm{hist}}$（$1 \to 4$）会将 History Gap 从 $0.52$ 压低至 $0.19$（强化近期动量/路径延续性），而 Prior Gap 保持在 $0.36$ 附近。两轴增强都会收窄路径离散度 Spread（$1.08 \to 0.69/0.72$），但在全市场平均横截面 RankIC 上改变不大，因此主实验默认保持无偏条件采样 $w_{\mathrm{id}} = w_{\mathrm{hist}} = 1$。

## 六、30 亿根 K 线预训练规模、跨周期实证与冷静方法论审视

### 1. 数据集、模型规模族与多分辨率窗口设计

KiT 收集了 2016 年 8 月 1 日至 2026 年 4 月 10 日横跨近十年的复权 K 线语料，涵盖三大市场共 **4,830 个交易标的**（中国 A 股 3,914 只、美股 888 只、加密货币 28 个品种），从 1 分钟原始数据聚合出 **7 个时间分辨率**，总计约 **30 亿根（3 Billion）K 线**。数据严格按时间切分：训练集截至 2023-12-31，验证集为 2024-01-01 至 2025-12-31，测试集为 2026-01-01 至 2026-04-10。在 128 张 NVIDIA H200 GPU 上使用 AdamW（全局 Batch 4096、BF16、峰值学习率 $10^{-4}$、参数 EMA 衰减率 **0.9999**）训练了三个参数规模：

| 模型规模 | 参数量 | 层数 $N$ | 隐藏维 $d$ | 注意力头数 | SwiGLU FFN 维度 | 测试集平均收益 RankIC / IC | 测试集平均波动率 RankIC / IC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **KiT-S** | 31.0M | 8 | 512 | 4 | 1,408 | 0.0549 / 0.0472 | 0.6345 / 0.6534 |
| **KiT-M** | 101.0M | 13 | 768 | 6 | 2,048 | 0.0561 / 0.0482 | 0.6468 / 0.6661 |
| **KiT-L** | **283.7M** | 21 | 1,024 | 8 | 2,816 | **0.0571 / 0.0491** | **0.6600 / 0.6797** |

与此同时，不同粒度采用了与其物理记忆尺度相匹配的上下文窗口 $(L_c \to L_h)$：`1m` 为 `1200 → 120`（20 小时历史预测未来 2 小时），`5m` 为 `960 → 96`，`15m` 为 `800 → 64`，`30m` 为 `640 → 40`，`1h` 为 `400 → 20`，`2h` 为 `360 → 20`，`1d` 为 `250 → 20`（约一年交易日预测未来一个月）。

在 2026 年 Q1 测试集上，KiT-L 在**全部七个分辨率**的收益 RankIC（均值 **0.0571**，日线达 **0.1168**，显著领先微调后的金融基础模型 Kronos-base-FT 的 0.0521、流匹配基线 TSFlow 的 0.0399 以及通用时序模型 Sundial 的 0.0209 / Chronos-2 的 0.0054）与波动率 RankIC（均值 **0.6600**，1 分钟线达 **0.7599**，大幅超越经典 GARCH(1,1) 的 0.5222 与 Sundial 的 0.5281）上全面夺冠。

### 2. 阅读亮眼回测指标时的三条冷静边界

论文第 4.3 节展示了 A 股纯多头横截面排序回测（2025.05–2026.04，双边计入佣金 2.5bp + 卖出印花税 10bp + 单边滑点 10bp，即买 12.5bp / 卖 22.5bp，并跳过收盘涨停无法买入标的），在 5 分钟与 2 小时级别分别取得年化净收益 $+65.2\%$（夏普 **1.70**）与 $+64.4\%$（夏普 **2.46**）。作为严谨的研究参考，我们需要清醒把握三条边界：

1. **回测区间与验证集的时间重叠**：模型停止训练的早停监控与策略的 `Top-N` 持仓数、调仓周期均在验证集（2024.01–2025.12）上挑选，而为凑满一年期回测曲线，交易回放从 **2025 年 5 月**开始，意味着前 8 个月（2025.05–2025.12）与验证期存在区间重叠，只有 2026.01–2026.04 属于完全隔离的纯测试窗。
2. **跨市场微观有效性的显著分化**：细读论文附录 Figure 7–9 的分市场逐锚点曲线可以发现，KiT 的整体正收益 RankIC 主要由 **A 股**（3,914 只标的横截面广、各周期均值 $+0.074 \sim +0.135$）与**加密货币**中低频段贡献；而在定价效率极高的**美股大盘股（888 只）**上，1m（$-0.0153$）、1h（$-0.0123$）、2h（$-0.0200$）的收益 RankIC 接近零甚至略负。这客观印证了成熟市场高频价量自相关极难单靠 K 线形态击穿，波动率预测（RankIC 0.66）往往比方向收益预测具有更稳健的跨市场普适性。
3. **无动作条件分布预测 $\neq$ 闭环交易决策策略**：KiT 建模的是外生市场条件边缘分布 $p(\boldsymbol{x}_{L_c+1:L_c+L_h} \mid \boldsymbol{x}_{1:L_c}, \mathcal{C})$，它非常适合作为下游量化系统的**多步分布特征提取器、波动率/尾部风险校准器或横截面 Alpha 因子**，但本身并不包含账户当前持仓状态、换手摩擦惩罚与多期动态仓位控制。如何将这类高质量连续路径生成先验与带成本约束的随机控制或强化学习决策层解耦衔接，才是工程落地的真正高价值命题。

## 参考文献与代码

- Boyu Zhang, Haorui Li (2026), *KiT: A Foundation Model for Financial Time-Series Forecasting using Diffusion Transformers* ([arXiv:2609.34507](https://arxiv.org/abs/2609.34507))
- 官方开源代码仓库：[Luciferbobo/KiT](https://github.com/Luciferbobo/KiT)
- 对照先驱文献：Yu Shi et al. (AAAI 2026), *Kronos: A Foundation Model for the Language of Financial Markets*；Yaron Lipman et al. (ICLR 2023), *Flow Matching for Generative Modeling*；William Peebles & Saining Xie (ICCV 2023), *Scalable Diffusion Models with Transformers (DiT)*
