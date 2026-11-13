"""评估运行器：对每个场景重复 k 次 重置 → 等待就绪 → 预热 → 注入 → 等待 → 运行 Agent → 打分。

用法（在 agent-learn 目录下，需要能操作 Docker）：
    INFERGATE_DIR=/path/to/infergate uv run agent-eval --scenarios healthy --repeats 1
结果写到 eval-results/<时间>/：每次运行一行 results.jsonl，trace 在 traces/ 下。
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

from openai import APIError

import agent_learn.tools
from agent_learn.evals.infra import Infra, Traffic
from agent_learn.evals.scenarios import QUESTION, SCENARIOS, Expected, Scenario
from agent_learn.main import Runtime, build_runtime, run_agent
from agent_learn.prompts import SYSTEM_PROMPT
from agent_learn.tracing import Tracer

WARMUP_SECONDS = 60  # 先让成功请求的序列存在，并给 rate() 攒够样本
MAX_STEPS = 10


GRADED_FIELDS = ("verdict", "status", "fault_type", "top1", "top3")


def _top_k(ranked: list[str], expected: frozenset[str], k: int) -> bool:
    """排序列表的前 k 个是否覆盖了全部真实组件；没有真实组件时，要求答题卡也为空。"""
    if not expected:
        return not ranked
    return expected <= set(ranked[:k])


def grade(submission: dict | None, expected: Expected) -> dict:
    """逐字段精确比对。没交答题卡算全错。

    components 是按可能性排序的列表：top1 要求第一个就命中（多组件故障时第一个属于其中之一，
    且所有真实组件都在前 3 个里），top3 要求前 3 个覆盖全部真实组件。严格正确 = 前四项 + top3。
    """
    if submission is None:
        return {
            "submitted": False,
            **dict.fromkeys(GRADED_FIELDS, False),
            "all_correct": False,
        }
    ranked = submission["components"]
    top3 = _top_k(ranked, expected.components, 3)
    top1 = top3 and (not expected.components or ranked[0] in expected.components)
    checks = {
        "verdict": submission["verdict"] == expected.verdict,
        "status": submission["status"] == expected.status,
        "fault_type": submission["fault_type"] == expected.fault_type,
        "top1": top1,
        "top3": top3,
    }
    strict = all(checks[f] for f in ("verdict", "status", "fault_type", "top3"))
    return {"submitted": True, **checks, "all_correct": strict}


def _token_usage(tracer: Tracer) -> dict:
    llm = [s for s in tracer.spans if s.name == "llm.chat"]
    return {
        "prompt_tokens": sum(s.attributes.get("prompt_tokens", 0) for s in llm),
        "completion_tokens": sum(s.attributes.get("completion_tokens", 0) for s in llm),
    }


def run_once(
    scenario: Scenario,
    run_index: int,
    rt: Runtime,
    infra: Infra,
    gateway_url: str,
    out_dir: Path,
) -> dict:
    print(f"[{scenario.name} #{run_index}] reset", flush=True)
    # 先重置容器并等待就绪
    infra.reset()
    infra.wait_ready()

    # 开始发流量（如果场景配置了流量）
    traffic = Traffic(gateway_url) if scenario.traffic else None
    if traffic:
        traffic.start()
        print(f"[{scenario.name} #{run_index}] warmup {WARMUP_SECONDS}s", flush=True)
        time.sleep(WARMUP_SECONDS)

    # 故障注入，然后等生效检查通过（不通过的运行作废，不调用 Agent）
    scenario.inject(infra)
    passed, waited = infra.wait_until(scenario.check, scenario.check_timeout)
    if not passed:
        if traffic:
            traffic.stop()
        print(
            f"[{scenario.name} #{run_index}] VOID: check not met after {waited}s",
            flush=True,
        )
        return {
            "scenario": scenario.name,
            "run": run_index,
            "status": "void",
            "check": {"passed": False, "waited": waited},
            "traffic": dict(traffic.status_counts) if traffic else {},
        }
    print(f"[{scenario.name} #{run_index}] check passed after {waited}s", flush=True)

    # 开始调用 agent
    print(f"[{scenario.name} #{run_index}] agent", flush=True)
    tracer = Tracer()
    record: dict = {"scenario": scenario.name, "run": run_index}
    started = time.monotonic()
    try:
        res = run_agent(
            QUESTION,
            client=rt.client,
            model=rt.model,
            registry=agent_learn.tools.REGISTRY,
            tracer=tracer,
            context=rt.context,
            max_steps=MAX_STEPS,
            system_prompt=SYSTEM_PROMPT,
        )
        submission = res.submission.model_dump() if res.submission else None
        record |= {"status": res.status, "content": res.content}
    except APIError as e:
        # 中转站偶尔出错：记下来，不让整轮评估中断
        submission = None
        record |= {"status": "api_error", "content": None, "error": str(e)}
    finally:
        if traffic:
            traffic.stop()
        trace_path = out_dir / "traces" / f"{scenario.name}-{run_index}.json"
        trace_path.write_text(tracer.to_json(), encoding="utf-8")

    run_span = next((s for s in tracer.spans if s.name == "agent.run"), None)
    record |= {
        "check": {"passed": True, "waited": waited},
        "model": rt.model,
        "expected": {
            "verdict": scenario.expected.verdict,
            "status": scenario.expected.status,
            "fault_type": scenario.expected.fault_type,
            "components": sorted(scenario.expected.components),
        },
        "submission": submission,
        "grade": grade(submission, scenario.expected),
        "steps": run_span.attributes.get("actual_step_count") if run_span else None,
        "seconds": round(time.monotonic() - started, 1),
        **_token_usage(tracer),
        "traffic": dict(traffic.status_counts) if traffic else {},
        "trace": str(trace_path),
    }
    return record


def _count(rs: list[dict], key: str) -> str:
    return f"{sum(r['grade'][key] for r in rs)}/{len(rs)}"


def summarize(records: list[dict]) -> str:
    header = [
        "scenario".ljust(18),
        "runs",
        *GRADED_FIELDS,
        "all",
        "pass^k",
        "void",
        "steps",
        "tokens",
    ]
    lines = ["  ".join(header)]
    for name in dict.fromkeys(r["scenario"] for r in records):
        all_runs = [r for r in records if r["scenario"] == name]
        rs = [r for r in all_runs if r["status"] != "void"]  # 作废的运行不计分
        void = len(all_runs) - len(rs)
        if not rs:
            lines.append(f"{name.ljust(18)}  all {void} runs void")
            continue
        n = len(rs)
        passk = "yes" if all(r["grade"]["all_correct"] for r in rs) else "no"
        steps = sum(r["steps"] or 0 for r in rs) / n
        tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs) / n
        cells = [name.ljust(18), str(n).rjust(4)]
        cells += [_count(rs, f).rjust(len(f)) for f in GRADED_FIELDS]
        cells += [
            _count(rs, "all_correct").rjust(3),
            passk.rjust(6),
            str(void).rjust(4),
            f"{steps:>5.1f}",
            f"{tokens:>6.0f}",
        ]
        lines.append("  ".join(cells))
    return "\n".join(lines)


def main() -> None:
    # 解析传入的参数
    parser = argparse.ArgumentParser(
        description="Run diagnosis scenarios against the agent."
    )
    parser.add_argument(
        "--scenarios", nargs="+", default=list(SCENARIOS), choices=list(SCENARIOS)
    )
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()

    infergate_dir = os.getenv("INFERGATE_DIR")
    if not infergate_dir:
        print("error: set INFERGATE_DIR to the infergate repository path")
        sys.exit(1)
    gateway_url = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")

    rt = build_runtime()
    infra = Infra(
        Path(infergate_dir).expanduser().resolve(),
        rt.context.prometheus_url,
        rt.http_client,
    )

    out_dir = Path("eval-results") / time.strftime("%Y%m%d-%H%M%S")
    (out_dir / "traces").mkdir(parents=True)
    records: list[dict] = []
    try:
        for name in args.scenarios:
            for i in range(1, args.repeats + 1):
                record = run_once(SCENARIOS[name], i, rt, infra, gateway_url, out_dir)
                records.append(record)
                with open(out_dir / "results.jsonl", "a", encoding="utf-8") as f:
                    f.write(json.dumps(record, ensure_ascii=False) + "\n")
                if record["status"] != "void":
                    sub = record["submission"]
                    fields = ("verdict", "status", "fault_type", "components")
                    print(
                        f"[{name} #{i}] {record['status']} "
                        f"submission={sub and {k: sub[k] for k in fields}} "
                        f"all_correct={record['grade']['all_correct']}",
                        flush=True,
                    )
    finally:
        rt.http_client.close()

    summary = summarize(records) if records else "no runs"
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"\n{summary}\n\nresults: {out_dir}")
