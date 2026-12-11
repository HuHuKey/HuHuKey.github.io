---
title: Concord MCP 深度解析：面向异构 AI 编程智能体的本地优先共享工作状态与协作治理协议
date: 2026-12-11 13:20:00
categories:
  - AI Agents 与规划
tags:
  - Concord
  - MCP
  - Multi-Agent
  - AI Agents
  - SQLite
  - 协作治理
description: 深度剖析开源多智能体协作基础设施 Concord MCP 及其工程治理扩展（HuHuKey/concord-mcp）：从 5 个 MCP 原子工具、乐观并发控制（expected_version）、SQLite 单一事实来源与 Git Worktree 共享语义，到 PR 测试证据合入门禁（Merge Gate）、并行文件重叠自动告警与 DeepSeek Harness 会话身份绑定。
---

> **项目地址**：
> - **Concord MCP（核心协议与工程治理扩展）**：[https://github.com/HuHuKey/concord-mcp](https://github.com/HuHuKey/concord-mcp)
> - **配套可视化控制台（Concord Dashboard）**：[https://github.com/HuHuKey/concord-dashboard](https://github.com/HuHuKey/concord-dashboard)

当我们在同一个代码仓库里同时开启多个 AI 编程智能体——例如用 Claude Code 做架构拆解、用 Codex 写核心实现、用 DeepSeek Harness 跑消融实验、再用 Qoder 或 CodeBuddy 补齐前端与测试——很快就会撞上一堵比“单模型能力上限”更棘手的工程墙：**异构智能体彼此失明**。

在缺乏共享协作层的情况下，多 Agent 并行研发往往会退化为昂贵的“人工路由器”模式：
- **跨工具失联**：运行在不同客户端里的 Agent 无法直接发现彼此，也无法收发可回复的实时指令，只能靠人类复制粘贴上下文。
- **事后冲突**：两个 Agent 往往在各自改完同一份文件、甚至提完 PR 之后才发现逻辑踩踏与合并冲突。
- **上下文易失**：架构决策、隐含假设、踩坑记录和验证日志散落在各自的终端对话里，会话一关闭便彻底消亡。
- **所有权模糊**：任务分配与交接依赖自然语言推断，无人知晓谁仍在活跃推进、谁已悄然离线。
- **审查无证据链**：合入决策缺乏结构化的修改范围、测试通过凭证与风险来源依据。

[**Concord MCP**](https://github.com/HuHuKey/concord-mcp) 正是为解决这一问题而生的**开源、本地优先（Local-First）的多智能体通信与共享工作状态层**。它不是又一个把所有能力黑盒化的“大一统编排器”，而是环绕在异构 Agent 周围的一层轻量 MCP（Model Context Protocol）协议与状态内核。本文结合我们在 [`HuHuKey/concord-mcp`](https://github.com/HuHuKey/concord-mcp) 上的深度定制与工程治理扩展，系统拆解其协议模型、并发控制、存储设计与合入门禁机制。

---

## 一、核心协议模型：五个 MCP 原子工具与乐观并发控制

Concord 将多智能体协作中最高频的生命周期动作收束为五个高内聚的 MCP 工具，并辅以面向 PR 与多方会签的 `collaborate_work` 协作扩展：

| MCP 工具 | 核心职责 | 关键并发与治理语义 |
| :--- | :--- | :--- |
| `start_work` | 注册在线状态、认领/接受任务、声明职责别名（`alias`） | 开工前自动检测文件/模块范围重叠，提前暴露潜在冲突 |
| `inspect_work` | 读取工作区全局状态、单任务上下文、收发件箱与持久会话 | 汇总三信号在线状态（心跳、最近活动、自报状态）并标记过期认领 |
| `update_work` | 追加进度/决策/假设，或向可达 Agent 发送实时 `prompt` / `reply` | 通过 `idempotency_key` 保证跨回合投递幂等；带回执适配器可唤醒空闲回合或引导忙碌回合 |
| `transfer_work` | 分配、接受、拒绝、释放、重分配、交接或重开任务 | 强制校验任务单调递增版本号 `expected_version`，防止并发覆写 |
| `finish_work` | 提交交付证据并流转至 `review_ready` / `completed` / `closed` | 自动生成人类可读的交接文档与审查包，沉淀审计轨迹 |

### 1.1 基于 `expected_version` 的乐观并发控制（CAS）

在多 Agent 并发抢单、交接或状态流转时，最危险的故障是**静默竞态（Silent Race）**：两个 Agent 同时读到某任务处于 `open` 状态，并几乎同时发起认领或重分配。

Concord 为每条任务维护单调递增的 `version` 字段，所有改变任务生命周期与所有权的操作都必须显式携带 `expected_version`。在 SQLite 事务内，只有版本号与当前持久化状态严格匹配的第一个状态转换会成功提交，其余并发写请求会被立即拒绝并返回最新状态。配合显式确认机（分配后的任务保持 `assigned` 直到目标 Agent 执行 `accept`；发起交接后所有权仍归发送方直到接收方接受），每一次所有权变更都会以只追加（append-only）的方式写入审计表。

### 1.2 三信号在线检测与过期认领（Stale Claim）识别

单纯依赖“最后一次写入时间”来判断 Agent 是否存活极易误判：一个正在跑长耗时测试的 Agent 可能 5 分钟没有写任务表，但心跳正常；反之一个异常退出的进程可能留下一条永远停在 `in_progress` 的僵尸认领。

Concord 在 `inspect_work` 中将在线状态解耦为三个正交信号：
1. **心跳（Heartbeat）**：客户端会话保活探针；
2. **最近活动（Recent Activity）**：最近一次真实工具调用或消息交互；
3. **自报状态（Reported Status）**：由 Agent 主动声明的工作状态，普通写操作绝不静默篡改。

基于这三路信号，系统能够精准识别三类**过期认领**：所属 Agent 未交接即离线的活跃任务、长时间无人 `accept` 的分配任务、以及失去归属者的进行中任务，并在 CLI 与 [Concord Dashboard](https://github.com/HuHuKey/concord-dashboard) 中高亮告警。

---

## 二、本地优先存储、Git Worktree 共享语义与双入口架构

### 2.1 SQLite 单一事实来源与 `.concord/` 产物体系

Concord 坚持本地优先原则：所有在线状态、任务生命周期、跨 Agent 消息、评审记录与事件流都持久化在仓库根目录下的 `.concord/concord.db`（SQLite WAL 模式）中。同时，关键状态会自动投影为人类与审查者可直接阅读的文本产物：

```text
.concord/
├── .gitignore          # 默认写入 `*`，无需污染仓库主 .gitignore
├── concord.db          # 本地单一事实来源（SQLite）
├── HANDOFF.md          # 人类可读的任务交接文档
├── REVIEW_PACKET.md    # 附带范围、测试与风险来源的审查包
├── events.jsonl        # 按时间排序的只追加工具事件流
└── WORK_STATE.json     # 结构化工作状态导出快照
```

### 2.2 仓库根目录解析与 Git Worktree 共享机制

在真实的多 Agent 并行开发中，我们通常会为每个并行 Worker 分配独立的 `git worktree` 来隔离文件修改。如果每个 worktree 各自初始化一份 `.concord/concord.db`，多 Agent 就会再次沦为信息孤岛。

Concord 通过两层机制彻底打通主仓与所有 worktree：
1. **确定性根目录解析优先级**：`CONCORD_REPO_ROOT` → `CLAUDE_PROJECT_DIR` → 当前工作目录（CWD）；
2. **Git `commondir` 规范化**：检测到当前目录属于关联的 `git worktree` 时，自动沿 Git `commondir` 元数据回溯到主检出目录，使主仓与所有关联 worktree 共享同一份 `concord.db` 与同一个 `workspace_id`。

此外，针对无法承载原生 MCP 客户端的环境（如纯 Shell 脚本、CI 流水线、SSH 远程任务或 Aider），Concord 提供了同构的 `concord work` CLI 入口（`start` / `inspect` / `update` / `transfer` / `finish`），在同一进程内直接复用 MCP 工具的校验、重叠检测与 `expected_version` 逻辑，支持通过 `--json` 从文件或 `stdin` 读入结构化参数，彻底消除 Shell 引号转义隐患。

---

## 三、面向多 Agent 实战的工程治理扩展

在将 Concord 投入我们自己的多仓库并发研发（包括量化强化学习框架与工具链协同迭代）后，我们在 [`HuHuKey/concord-mcp`](https://github.com/HuHuKey/concord-mcp) 中重点补齐了三项决定“能不能真正放心让多 Agent 无人值守并行写代码”的关键治理能力：

### 3.1 PR 测试证据合入门禁（`evaluatePrTestGate`）

在多 Agent 协作中，Worker 提交 PR 时最常见的一类软故障是：**口头宣称“已修复”，却未附带实际测试命令与结果，或测试输出中夹杂了被忽略的失败项**。

我们在 `src/tools/collaborate-work.ts` 中引入了结构化的 `evaluatePrTestGate(testsRun)` 门禁评估器，并在 `collaborate_work` 提交与合入路径中强制校验测试凭证（`require_tests`）。为了避免简单正则把包含 `fail` 字样的测试文件名（例如 `test_fail_case.py`）或零失败汇总（例如 `12 passed, 0 failed`）误判为测试失败，门禁引擎采用**先脱敏再匹配**的清洗流水线：

```ts
export function evaluatePrTestGate(testsRun: readonly string[]): PrTestGateSummary {
  const cleaned = testsRun.map((entry) => entry.trim()).filter((entry) => entry.length > 0);
  if (cleaned.length === 0) {
    return {
      status: 'missing',
      testCount: 0,
      passingCount: 0,
      failingEntries: [],
      reason: 'PR 尚未附带 tests_run 测试通过凭证。',
    };
  }
  const failingEntries: string[] = [];
  for (const entry of cleaned) {
    const scrubbed = entry
      .replace(FILE_PATH_RE, ' ')
      .replace(HYPHEN_NOISE_RE, ' ')
      .replace(ZERO_FAIL_RE, ' ');
    if (TEST_FAIL_RE.test(scrubbed)) {
      failingEntries.push(entry);
    }
  }
  const passingCount = cleaned.length - failingEntries.length;
  return failingEntries.length > 0
    ? { status: 'failed', testCount: cleaned.length, passingCount, failingEntries, reason: `...` }
    : { status: 'passed', testCount: cleaned.length, passingCount, failingEntries: [], reason: null };
}
```

结合未解决评审意见（`request_changes`）校验，任何处于 `missing` 或 `failed` 状态的 PR 都无法绕过门禁直接合入，并将门禁状态同步暴露给前端看板。

### 3.2 并行文件重叠自动协调告警（Parallel File-Overlap Alerts）

仅有开工前的 `start_work` 静态范围认领还不够——在实际迭代中，Worker 往往会在实现过程中临时触碰原本未申报的共享文件。

我们在 `collaborate-work.ts` 中实现了跨任务与未关闭 PR 变更集的联合重叠扫描（`detectFileOverlapsForTask`）：每当有 PR 提交或更新 `changedFiles` 时，系统不仅比对其他活跃任务的认领文件，还一并聚合其尚未合入的 PR 变更集。一旦发现重叠，立即以确定性幂等键：

```text
overlap:<taskId>:pr<prNumber>:rev<revision>:<stage>
```

自动触发 `overlap_coordinator_alert`，将冲突文件与涉及的 Agent 列表推送给总控协调者（Coordinator）及冲突持有者，同时严格隔离告警发送异常，避免因单个通知失败阻塞主工作流。

### 3.3 DeepSeek Harness（`dsh`）原生会话身份绑定

在异构智能体混编场景下，不同 CLI 的进程模型差异很大。针对 DeepSeek Harness（`dsh`），我们在适配器与会话绑定层完成了原生身份绑定（`fix: bind Concord identity to DSH sessions`），使 `dsh` 在跨回合、多工具调用下能够稳定维持一致的 `agent_id` 与职责别名，避免在看板和消息流中分裂成多个孤立会话实体。

---

## 四、快速上手与 Hook 防线

在任意代码仓库中启用 Concord 只需三步：

```bash
# 1. 全局安装（或从 HuHuKey/concord-mcp 本地构建）
npm install -g @concord-ai/concord-mcp

# 2. 在目标仓库初始化 .concord/ 状态库并自动注册已安装的 Agent 客户端
cd /path/to/your/repo
concord setup

# 3. 检查各客户端适配器可达性与投递能力矩阵
concord adapters status
```

同时，可以将 `concord check` 嵌入 Git `pre-commit` 或 Claude Code 的 `PreToolUse` Hook，把“文件冲突拦截”前移到写盘之前：

```bash
# 当目标文件已被其他活跃任务认领时，concord check 返回退出码 1；
# 在 Claude Code PreToolUse Hook 中转换为退出码 2 即可直接拒绝写入
concord check src/core/engine.py || exit 2
```

---

## 五、系列导览

`concord-mcp` 解决了多智能体协同的“共享状态与治理内核”，但要让一支异构多智能体团队真正高效运转，还需要解决**上层编排复用**与**人类可观测/可控介入**两大难题。接下来的两篇文章将完整展开这两块拼图：

1. **多智能体解耦模板与一键启动器**：深度解析 `Role × Formation × Topic × ACP Runtime` 四层编排体系，以及如何一键生成 `tmux + git worktree` 启动与清理脚本（见本系列第二篇）。
2. **零构建实时可观测控制台**：深度解析 [`HuHuKey/concord-dashboard`](https://github.com/HuHuKey/concord-dashboard) 如何用零依赖 `ctypes inotify` + SSE、类微信跨 Agent 对话流、文件冲突热力图与结构化复盘引擎，把多智能体协作变成清晰透明的工程面板（见本系列第三篇）。
