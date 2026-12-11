---
title: 四层解耦的多智能体编排体系：从 Role × Formation × Topic × ACP 到一键 tmux + Worktree 启动
date: 2026-12-11 13:25:00
categories:
  - AI Agents 与规划
tags:
  - Concord
  - Multi-Agent
  - 模板引擎
  - AI Co-Scientist
  - tmux
  - Git Worktree
description: 深度拆解我们在 HuHuKey/concord-mcp 与 HuHuKey/concord-dashboard 中构建的四层解耦多智能体模板引擎（Roles × Formations × Topics × ACP Runtimes）：涵盖 16 个零耦合角色、8 套科研与工程拓扑（Co-Scientist / AI Scientist-v2 / Virtual Lab / Dual-Review Multi-Worker）、动态 Worker 槽位扩展、编译期文件重叠校验，以及一键导出 tmux + git worktree 启动脚本的完整实现。
---

> **项目地址**：
> - **模板引擎、CLI 与一键启动器（`concord compose`）**：[https://github.com/HuHuKey/concord-mcp](https://github.com/HuHuKey/concord-mcp)
> - **Web 可视化编排台（Template Composer）**：[https://github.com/HuHuKey/concord-dashboard](https://github.com/HuHuKey/concord-dashboard)

当你用 [Concord MCP](https://github.com/HuHuKey/concord-mcp) 打通了 Claude Code、Codex、DeepSeek Harness、Qoder 和 CodeBuddy 之间的实时通信与共享状态之后，下一个立刻浮现的工程痛点是：**每次拉起一支多 Agent 协作小队，编排成本依然太高**。

在传统的“手写大段 Prompt”模式下，多智能体编排存在四个结构性顽疾：
1. **角色与底层客户端强耦合**：提示词里写死了“请发消息给 `codex:session-1`”或某个 CLI 的特定参数，一旦想把审查者从 Codex 换成 DeepSeek，整套提示词都得重写。
2. **协作拓扑不可复用**：同样是“主控拆单 + 多 Worker 并行 + 双审会签”的流程，换一个业务模块或科研课题就得重新拼装停机协议与交接规则。
3. **并发范围冲突后置**：3 个 Worker 在启动前没有静态校验 `expected_files` 是否重叠，或者给只读审查角色误配了写路径，导致跑起来才触发虚假冲突告警。
4. **人工启停环境繁琐**：给每个写角色建独立 `git worktree`、拉起 `tmux` 多窗口/分屏、注入各自 Prompt、结束时批量清理，纯手工操作极易漏步或路径转义出错。

为此，我们在 [`HuHuKey/concord-mcp`](https://github.com/HuHuKey/concord-mcp) 中设计了一套**四层正交解耦的多智能体模板体系与 `concord compose` 引擎**，并在 [`HuHuKey/concord-dashboard`](https://github.com/HuHuKey/concord-dashboard) 中提供了零构建的配套 **Web Template Composer**。

---

## 一、四层正交解耦架构：`Role × Formation × Topic × ACP Runtime`

整个编排体系将一次多智能体协作会话彻底拆解为四个彼此正交的配置维度，并支持四级覆盖优先级：

```text
内置 templates/  <  ~/.concord/templates/  <  <repo>/.concord/templates/  <  --templates-dir <dir>
```

### 1.1 `roles/*.md`：纯角色提示词层（内置 16 个角色）

角色层只描述**认知视角、职责边界、读写模式（`read_only` / `write_scoped`）与记录契约**，例如 `architect`、`implementer`、`reviewer`、`hypothesis-generator`、`reflection-reviewer`、`tournament-ranker`、`evolution-refiner`、`tree-search-manager`、`experiment-executor`、`result-viz-auditor`、`principal-investigator`、`skeptic`、`empiricist`、`proposer`、`moderator`、`meta-reviewer`。

这里有一条由 `concord compose validate` 自动强制执行的铁律：**角色提示词严禁耦合任何具体 ACP 客户端名称、CLI 参数或底层 `agent_id`**。所有跨智能体寻址统一基于 Concord 的**职责别名（`alias`）**（底层在运行时由 `start_work(alias)` / `set_alias` 与 `resolveTargetAgentId` 自动路由到真实会话的 `agent_id`）。

### 1.2 `formations/*.yaml`：协作拓扑与停机协议层（内置 8 套组织）

拓扑层定义角色之间的通信边、流转阶段、仲裁权归属与终止条件，内置 4 套权威科研/实战组织与 4 套经典基础拓扑：

| 拓扑名称 | 灵感来源 / 定位 | 核心协作机制与动态槽位 |
| :--- | :--- | :--- |
| `co-scientist` | Google *Towards an AI co-scientist* (2025) | `科研总控` 调度 `假设生成` → `反思审阅` → `锦标赛排序`（Proximity 去重 + Elo 成对辩论）→ `演化精炼` → 可选 `元审阅综述` |
| `ai-scientist-v2` | Sakana *The AI Scientist-v2* (2025) | `实验树总控` 按 Stage 1–4 调度动态并行 `exp_worker_*`，配合 `图表与实证审计` 签发 `[VERIFIED-NODE]` / `[BUGGY-NODE]` |
| `virtual-lab` | Stanford *The Virtual Lab* (2024/2025) | `首席科学家PI` 设定议程，动态招募任意数量 `specialist_*` 跨学科专家，由 `常驻科学批评家` 质询后定稿 |
| `dual-review-multi-worker` | 工程多 Worker 并发研发实战模式 | 1 名 `总控协调` 唯一拆单仲裁 + 动态 `N` 个 `worker_*` 零冲突并行 + 正交双审会签（`契约与逻辑一审` + `实测与回归二审`） |
| `panel-debate` / `hub-spoke` / `relay-pipeline` / `peer-council` | 经典基础拓扑 | 分别覆盖正反攻防、主控并行实现、串行证据交接、多视角独立盲评 |

其中 **`dynamic_slots`** 通配符机制（`worker_*`、`exp_worker_*`、`specialist_*`）让拓扑无需写死人数：同一套 `dual-review-multi-worker` 模板，既能跑 2 个 Worker 的轻量任务，也能在大型迭代中无缝扩展到 4 个甚至更多并行工位。

### 1.3 `topics/*.yaml`：话题、禁区与编译期重叠校验层

话题层声明具体业务背景、任务前缀 `task_prefix`、参考上下文 `context_refs`、只读冻结禁区 `frozen_paths` 以及各写槽位的 `expected_files`。在渲染编译阶段，引擎会自动执行两项静态防护：
- **只读槽位路径清空**：对所有 `read_only` 角色（如总控协调、一审/二审、科学批评家）自动清空 `expected_files`，避免触发虚假的文件重叠告警；
- **并发写槽位重叠校验**：静态比对所有并发 `write_scoped` 槽位的文件与目录前缀，在启动会话之前就拦截潜在的文件踩踏，同时校验 `alias` 唯一性。

### 1.4 `runtimes/acp.yaml` + `recipes/*.yaml`：延迟运行时绑定层

直到真正准备启动会话的最后一刻，才通过 `runtimes/acp.yaml` 或命令行 `--bind` 将逻辑槽位映射到具体的异构执行端——支持 `codex`、`claude-code`、`codebuddy`、`qoder`、`deepseek`、`antigravity`、`gemini`、`cursor`、`opencode` 与 `generic-acp`。

---

## 二、实战示例：一条命令编排“双审单协调 + 四工位并行”

下面的命令展示了如何在不写任何中间配方文件的情况下，纯命令行自由混搭 `dual-review-multi-worker` 拓扑、动态扩展 4 个并行 Worker 并绑定不同底层模型：

```bash
concord compose render \
  --formation dual-review-multi-worker \
  --task-prefix WAVE-15 \
  --topic-title "截面特征工程与回测评估四工位并行落地" \
  --frozen src/core/frozen/ \
  --slot worker_1=implementer:特征工位 \
  --slot worker_2=implementer:策略工位 \
  --slot worker_3=implementer:评估工位 \
  --slot worker_4=implementer:报表工位 \
  --slot-files worker_1=src/features.py \
  --slot-files worker_2=src/policy.py \
  --slot-files worker_3=src/eval.py \
  --slot-files worker_4=src/report.py \
  --bind coordinator=claude-code \
  --bind spec_reviewer=deepseek \
  --bind qa_reviewer=codex \
  --bind worker_1=qoder \
  --bind worker_2=codebuddy \
  --bind worker_3=codex \
  --bind worker_4=qoder
```

对于科研场景，只需切换配方即可一键拉起 Google AI Co-Scientist 假设演化循环或 AI Scientist-v2 实验树搜索：

```bash
# Google AI Co-Scientist 假设锦标赛与演化
concord compose render co-scientist-demo \
  --topic-title "连续情感流建模中的门控跳跃机制假设探索" \
  --bind generator=codex \
  --bind reflector=deepseek \
  --bind ranker=qoder

# 仅输出单个槽位纯提示词（方便管道直接喂给任意 CLI）
concord compose render dual-review-workers-demo --only-slot spec_reviewer
```

---

## 三、一键 `tmux + git worktree` 启动与清理引擎

生成 Prompt 只是上半场。真正把“多智能体并发”从想法变成日常高频工作流的临门一脚，是 [`src/templates/launcher.ts`](https://github.com/HuHuKey/concord-mcp) 实现的**自包含 `tmux + git worktree` 启动脚本生成器**。

给定编译后的 `ComposedSession`，启动器会生成完整的 `LaunchPlan`（同时包含 `launchScript` 与配套的 `teardownScript`），并处理了大量容易在生产环境踩坑的 Shell 边界细节：

1. **按读写权限智能分配工作区**：
   - `write_scoped` 槽位自动创建独立分支与隔离的 `git worktree`（借助 Concord 基于 Git `commondir` 的共享数据库语义，所有 worktree 天然连向同一份 `.concord/concord.db`）；
   - `read_only` 槽位与总控协调者（Coordinator）直接共享主工作区，避免无意义的磁盘拷贝与分支膨胀。
2. **多布局 `tmux` 会话编排**：原生支持 `windows`（每槽位独立窗口）、`tiled`（平铺窗格）与 `main-vertical`（主控左侧大屏 + Worker 右侧堆叠）三种布局。
3. **防注入与防碰撞的脚本生成**：
   - 使用 `sanitizeShellSlug` 与单引号安全转义 `shellQuote` 保护所有工作区路径、分支名与标题注释；
   - 通过 `uniqueHeredocDelimiter` 与 `uniqueRunnerDelimiter` 动态检测 Prompt 正文内容，确保内嵌多行 Markdown Prompt 绝不会提前截断 Heredoc 块。

---

## 四、与 Concord Dashboard 的无缝联动：Web Template Composer

为了让非命令行场景也能享受完全一致的编排体验，我们在 [`HuHuKey/concord-dashboard`](https://github.com/HuHuKey/concord-dashboard) 中实现了同构的 **Template Composer**（`GET /api/templates` + `js/template-engine.js` + `js/composer.js`）：

- **前后端同构目录**：后端只读合并内置模板、`~/.concord/templates/` 与 `<repo>/.concord/templates/` 覆盖层；
- **冷色调工程化交互**：采用自定义 Popover 选择器替代原生 `<select>`，支持动态增删 `worker_*` / `exp_worker_*` 槽位，实时提示 `alias` 冲突与 `expected_files` 重叠；
- **纯 HTTP 环境友好**：除支持现代 `navigator.clipboard` 外，内置 `textarea + document.execCommand("copy")` 降级路径，即使在内网纯 HTTP IP 地址访问看板，也能一键复制单槽位 Prompt 或导出完整的 `tmux + worktree` 启动脚本。

通过“四层解耦模板 + 编译期重叠检查 + 一键 `tmux + worktree` 启动”，我们把拉起一支 5–7 个异构 AI 智能体小队的准备时间，从原先的 15 分钟人工配置压缩到了 30 秒。下一篇将深入 [`HuHuKey/concord-dashboard`](https://github.com/HuHuKey/concord-dashboard) 内部，拆解它的零构建实时架构、冲突热力图与自动化协作复盘系统。
