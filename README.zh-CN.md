# infergate-doctor：InferGate 故障诊断 Agent

一个从零手写的 LLM Agent：通过只读工具查询 Prometheus、Loki、Jaeger，判断推理网关 [InferGate](https://github.com/Zemaokk/infergate) 是否健康、故障出在哪里，并提交结构化的诊断结论。

项目的重点不只是 Agent 本身，而是**一套可复现的评测**：自动注入故障、确认故障真的发生、按标准答案逐字段评分，再用配对比较判断一次改进是否真实有效。

**主要结果**：在从未用来调整的测试集上（10 个故障模板 × 3 次），加入两条从开发集失败中总结的诊断原则后，严格正确率从 **57% 提高到 90%**（17/30 → 27/30），3 次全对的模板从 3/10 提高到 8/10；配对比较 11 : 1，McNemar 精确检验 p ≈ 0.006；平均 token 增加约 14%。

## 架构

```mermaid
flowchart LR
    subgraph app["InferGate 应用（docker compose）"]
        gw["gateway"]
        ba["backend-a"]
        bb["backend-b"]
        gw --> ba
        gw --> bb
    end

    subgraph obs["观测栈（docker compose）"]
        prom[("Prometheus")]
        loki[("Loki")]
        jaeger[("Jaeger")]
        alloy["Alloy<br/>采集容器日志"]
        exp["container-exporter<br/>容器状态指标"]
    end

    gw -- "/metrics" --> prom
    exp -- "container_*" --> prom
    alloy -- "日志" --> loki
    gw -- "OTLP trace" --> jaeger
    app -. "Docker 日志 / 状态" .-> alloy
    app -. "Docker API" .-> exp

    subgraph agent["Agent（本仓库）"]
        loop["Agent 循环<br/>run_agent"]
        qp["query_prometheus"]
        ql["query_logs"]
        qt["query_trace"]
        sv["submit_verdict<br/>结构化答题卡"]
        loop --> qp & ql & qt & sv
    end

    qp -- "PromQL" --> prom
    ql -- "LogQL" --> loki
    qt -- "trace_id" --> jaeger
```

- **Agent 循环**（`main.py`）：基于 OpenAI Chat Completions 手写，支持并行工具调用、最大步数、异常结束；每次运行生成一棵 `agent.run → step → llm.chat / tool.*` 的 trace，记录参数、工具结果和 token。
- **只读工具**（`tools/`）：参数用 pydantic 定义，严格模式的 schema 和参数校验由同一个类生成；工具错误作为 tool 消息交给模型，不会让 Agent 崩溃。工具输出经过整理（省略重复标签、截断长结果），但**数值原样输出**，不做四舍五入。
- **答题卡**（`submit_verdict`）：终止工具，调用成功即结束循环。字段为 `verdict`（用户侧：healthy / degraded / unhealthy / unknown）、`status`（none / ongoing / recovered）、`fault_type`（枚举）、按可能性排序的 `components`，以及自由文本的 `cause`。
- **部署约定**（`prompts.py`）：写进 system prompt 的"正常"标准（错误率、拒绝比例、延迟、冗余、流量），让 `verdict` 有客观依据。

## 评测流程

```mermaid
flowchart TB
    reset["重置环境<br/>删除容器和数据卷<br/>应用 → 观测组件 → Prometheus"] --> clean{"5 分钟历史<br/>是否干净？"}
    clean -- 否 --> void["作废<br/>不计分"]
    clean -- 是 --> warm["预热流量 60 秒<br/>流式 / 非流式交替"]
    warm --> inject["注入故障<br/>stop / pause / 突发流量 / flapping"]
    inject --> check{"生效检查<br/>故障是否真的发生？"}
    check -- "否（附指标快照）" --> void
    check -- 是 --> configs["同一次故障下<br/>按随机顺序运行每个配置"]
    configs --> grade["逐字段评分<br/>verdict / status / fault_type / top-1 / top-3"]
    grade --> paired["配对比较<br/>McNemar + 按模板 bootstrap"]
```

几个关键设计：

| 设计 | 作用 |
| --- | --- |
| 每次运行前完全重置 | 没有上一个场景的残留；Prometheus 最后启动，窗口里不留启动痕迹 |
| 生效检查 | 用 Agent 能看到的信号确认故障真的发生（例如容器停了**并且** Prometheus 已经发现）；不满足就作废，附带指标快照 |
| 开发集 / 测试集 | 8 个开发模板用于失败分析和调整；10 个测试模板只用 `--check-only` 验证注入，只在里程碑时运行 Agent |
| 一次注入、多个配置 | 不同配置面对同一次故障，配对比较消除题目难度的影响 |
| 固定部分与变量分开 | 交卷规则、部署约定、最大步数、问题对所有配置相同；配置只能改模型、追加指令、选择工具 |
| 标注修正可追溯 | 标准答案只依据事先写好的约定修改，用 `--regrade` 重新评分，不重跑 |

## 结果

### 场景

| 层 | 开发集（8） | 测试集（10） |
| --- | --- | --- |
| 网关 | gateway_down | overloaded、invalid_key_flood、gateway_restarted |
| 推理后端 | backend_b_down、backends_down、backend_b_paused | backend_flapping |
| 观测 | alloy_down | prometheus_down、loki_down、jaeger_down、exporter_down |
| 跨层 / 对照 | healthy、no_traffic、recovered_incident | backend_and_alloy_down、paused_after_recovery |

难度分 L1（一个直接信号即可判断）、L2（需要交叉核对或发现信号矛盾）、L3（误导信号、区分"现在"和"刚才"、多故障）；测试集不含 L1。

### 改进实验（测试集，gpt-6.1-sol，2026-11-15）

| 配置 | 严格正确 | 按模板平均（95% 区间） | pass^3 | verdict | status | fault_type | top-3 | 平均 token |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| baseline | 17/30 | 57%（33%～77%） | 3/10 | 27/30 | 23/30 | 21/30 | 22/30 | 3.6 万 |
| principles_v2 | 27/30 | 90%（73%～100%） | 8/10 | 30/30 | 28/30 | 27/30 | 29/30 | 4.1 万 |

两个配置只差追加在 system prompt 末尾的两条诊断原则，均从开发集的失败中总结：

1. **回看最近 5 分钟，而不只看当前值**：用 `min_over_time`、`changes` 等检查健康信号在窗口内是否变化过；历史只决定 `status`，`verdict` 只看当前。来自开发集 `recovered_incident`（baseline 只查瞬时值，0/3）；在测试集的 `gateway_restarted`（另一个组件的重启）上从 0/3 提高到 2/3。
2. **覆盖所有组件**：下结论前检查全部抓取目标的 `up`，观测组件的异常也要写进答题卡。来自开发集 `alloy_down`；测试集的观测类场景几乎全部变为 3/3。

**局限**：只测了一个模型；测试集 10 个模板，区间较宽；后端是 mock；`backend_flapping` 两个配置都只有 1/3。

## 目录

```
src/infergate_doctor/
  main.py              Agent 循环、AgentResult、交卷提醒、命令行入口
  prompts.py           system prompt：交卷规则 + 部署约定（固定部分）
  tracing.py           Span / Tracer
  tools/               工具框架与 5 个工具（calculator、current_time、query_prometheus、query_logs、query_trace）+ submit_verdict
  evals/
    scenarios.py       18 个场景：注入、生效检查、标准答案、难度、所属集合
    infra.py           重置、就绪与历史检查、指标快照、后台流量、flapping
    configs.py         要对比的配置（baseline、principles、principles_v2）
    runner.py          运行、评分、汇总、进度条、--check-only、--regrade
tests/                 145 个测试（假 client 跑通 Agent 循环、工具格式化、评分与检查逻辑）
scripts/wait_eval.sh   等待评估结束并发送 macOS 通知
```

## 运行

需要 Python 3.13、[uv](https://docs.astral.sh/uv/)、Docker，以及在本机跑起来的 InferGate 应用栈和观测栈。

```bash
uv sync
cp .env.example .env   # 填写下面的变量
```

| 变量 | 说明 |
| --- | --- |
| `APIKEY` / `BASEURL` / `MODEL` | OpenAI 兼容接口 |
| `PROM_QL_URL` / `LOKI_URL` / `JAEGER_URL` | 如 `http://127.0.0.1:9090`、`:3100`、`:16686` |
| `INFERGATE_DIR` | InferGate 仓库路径（评估时用于重置和注入） |

```bash
# 问一次 Agent
uv run infergate-doctor

# 只验证注入是否生效，不运行 Agent
INFERGATE_DIR=~/projects/infergate uv run agent-eval --split test --check-only

# 开发集上配对比较两个配置，每个实例 3 次
INFERGATE_DIR=~/projects/infergate uv run agent-eval --split dev --configs baseline principles_v2 --repeats 3

# 标准答案修正后，对已有结果重新评分
uv run agent-eval --regrade eval-results/<运行目录>

uv run pytest
```

评估会**删除 InferGate 两个 compose 项目的容器和数据卷**，请只在开发环境运行。结果写到 `eval-results/<时间>/`：`results.jsonl`（每次运行一行）、`summary.txt`、`traces/`。
