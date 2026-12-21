"""评估运行器：每个场景实例只注入一次故障，然后按随机顺序依次运行所有要对比的配置。

一个实例的流程：重置 → 等待就绪 → 预热 → 注入 → 等生效检查通过 → 依次运行各配置 → 打分。
同一次故障下比较不同配置（配对比较），也省掉了重复的重置、预热和等待。

用法（在 infergate-doctor 目录下，需要能操作 Docker）：
    INFERGATE_DIR=/path/to/infergate uv run agent-eval --split dev --configs baseline --repeats 1
结果写到 eval-results/<时间>/：每次 Agent 运行一行 results.jsonl，trace 在 traces/ 下。
"""

import argparse
import json
import os
import random
import subprocess
import sys
import time
from pathlib import Path

from openai import APIError

from infergate_doctor.evals.configs import CONFIGS, AgentConfig
from infergate_doctor.evals.infra import Infra, Traffic
from infergate_doctor.evals.scenarios import QUESTION, SCENARIOS, Expected, Scenario
from infergate_doctor.main import Runtime, build_runtime, run_agent
from infergate_doctor.tracing import Tracer

WARMUP_SECONDS = 60  # 先让成功请求的序列存在，并给 rate() 攒够样本
MAX_STEPS = 10  # 所有配置相同：预算一样，比较才公平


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


def _response_models(tracer: Tracer) -> list[str]:
    llm = [s for s in tracer.spans if s.name == "llm.chat"]
    return sorted(
        {
            s.attributes["response_model"]
            for s in llm
            if "response_model" in s.attributes
        }
    )


def _expected_dict(expected: Expected) -> dict:
    return {
        "verdict": expected.verdict,
        "status": expected.status,
        "fault_type": expected.fault_type,
        "components": sorted(expected.components),
    }


def run_agent_once(
    scenario: Scenario,
    run_index: int,
    config: AgentConfig,
    order: int,
    rt: Runtime,
    out_dir: Path,
) -> dict:
    """在已经注入好故障的环境里，用一个配置运行一次 Agent 并打分。"""
    tag = f"[{scenario.name} #{run_index} {config.name}]"
    print(f"{tag} agent", flush=True)
    tracer = Tracer()
    record: dict = {
        "scenario": scenario.name,
        "split": scenario.split,
        "difficulty": scenario.difficulty,
        "run": run_index,
        "config": config.name,
        "order": order,  # 同一实例里第几个运行：用来检查顺序是否影响结果
    }
    started = time.monotonic()
    try:
        res = run_agent(
            QUESTION,
            client=rt.client,
            model=config.model or rt.model,
            registry=config.registry(),
            tracer=tracer,
            context=rt.context,
            max_steps=MAX_STEPS,
            system_prompt=config.system_prompt(),
            require_submission=True,  # 接口约定的执行：所有配置都打开
        )
        submission = res.submission.model_dump() if res.submission else None
        record |= {"status": res.status, "content": res.content}
    except APIError as e:
        # 中转站偶尔出错：记下来，不让整轮评估中断
        submission = None
        record |= {"status": "api_error", "content": None, "error": str(e)}
    finally:
        trace_path = (
            out_dir / "traces" / f"{scenario.name}-{run_index}-{config.name}.json"
        )
        trace_path.write_text(tracer.to_json(), encoding="utf-8")

    run_span = next((s for s in tracer.spans if s.name == "agent.run"), None)
    record |= {
        "model": config.model or rt.model,
        "response_models": _response_models(tracer),
        "expected": _expected_dict(scenario.expected),
        "submission": submission,
        "grade": grade(submission, scenario.expected),
        "steps": run_span.attributes.get("actual_step_count") if run_span else None,
        "reminded": run_span.attributes.get("submission_reminded")
        if run_span
        else None,
        "seconds": round(time.monotonic() - started, 1),
        **_token_usage(tracer),
        "trace": str(trace_path),
    }
    g = record["grade"]
    fields = ("verdict", "status", "fault_type", "components")
    print(
        f"{tag} {record['status']} "
        f"submission={submission and {k: submission[k] for k in fields}} "
        f"all_correct={g['all_correct']}",
        flush=True,
    )
    return record


def run_instance(
    scenario: Scenario,
    run_index: int,
    configs: list[AgentConfig],
    rt: Runtime,
    infra: Infra,
    gateway_url: str,
    out_dir: Path,
    rng: random.Random,
) -> list[dict]:
    """一个场景实例：注入一次故障，按随机顺序运行所有配置。返回每个配置一条记录。"""
    tag = f"[{scenario.name} #{run_index}]"
    print(f"{tag} reset", flush=True)
    infra.reset()
    infra.wait_ready()
    if not infra.history_is_clean():
        # 启动痕迹留在了 5 分钟窗口里：Agent 回看历史会看到假的故障，整个实例作废
        print(f"{tag} VOID: startup gap in the 5m history", flush=True)
        return [
            {
                "scenario": scenario.name,
                "split": scenario.split,
                "run": run_index,
                "config": c.name if c else None,
                "status": "void",
                "check": {"passed": False, "waited": 0, "error": "startup gap"},
                "traffic": {},
            }
            for c in (configs or [None])
        ]

    records: list[dict] = []
    traffic = Traffic(gateway_url) if scenario.traffic else None
    infra.traffic = traffic  # 注入函数需要时可以暂停正常流量
    cleanup = None  # 注入启动的后台线程（突发流量、flapping）的清理函数
    try:
        # 故障注入（预热前或预热后），然后等生效检查通过（不通过的实例作废，所有配置都不运行）
        try:
            if scenario.inject_at == "before_traffic":
                cleanup = scenario.inject(infra)
            if traffic:
                traffic.start()
                print(f"{tag} warmup {WARMUP_SECONDS}s", flush=True)
                time.sleep(WARMUP_SECONDS)
            if scenario.inject_at == "after_warmup":
                cleanup = scenario.inject(infra)
            passed, waited = infra.wait_until(scenario.check, scenario.check_timeout)
            check = {"passed": passed, "waited": waited}
        except (RuntimeError, subprocess.CalledProcessError) as e:
            # 注入本身失败（如网关迟迟没发现故障）：作废这个实例，不中断整轮评估
            passed, check = False, {"passed": False, "waited": 0, "error": str(e)}
        if not passed:
            check["snapshot"] = (
                infra.snapshot()
            )  # 作废时记下关键指标，看清是哪个条件没满足
            print(f"{tag} VOID: {check}", flush=True)
            records = [
                {
                    "scenario": scenario.name,
                    "split": scenario.split,
                    "run": run_index,
                    "config": c.name if c else None,
                    "status": "void",
                    "check": check,
                }
                # --check-only 时 configs 为空，也要留下一条作废记录
                for c in (configs or [None])
            ]
        elif not configs:
            # --check-only：只验证注入是否生效，不运行 Agent（可用于测试集，不会看到 Agent 的表现）
            print(f"{tag} check passed after {check['waited']}s", flush=True)
            records = [
                {
                    "scenario": scenario.name,
                    "split": scenario.split,
                    "run": run_index,
                    "config": None,
                    "status": "checked",
                    "check": check,
                }
            ]
        else:
            print(f"{tag} check passed after {check['waited']}s", flush=True)
            # 随机顺序：后运行的配置面对的故障已经持续得更久，固定顺序会带来系统性偏差
            ordered = rng.sample(configs, k=len(configs))
            for order, config in enumerate(ordered):
                record = run_agent_once(scenario, run_index, config, order, rt, out_dir)
                records.append(record | {"check": check})
    finally:
        if cleanup:
            cleanup()
        if traffic:
            traffic.stop()
    traffic_counts = dict(traffic.status_counts) if traffic else {}
    return [r | {"traffic": traffic_counts} for r in records]


def _count(rs: list[dict], key: str) -> str:
    return f"{sum(r['grade'][key] for r in rs)}/{len(rs)}"


def summarize(records: list[dict]) -> str:
    header = [
        "config".ljust(12),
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
    groups = dict.fromkeys((r.get("config", "-"), r["scenario"]) for r in records)
    for config, name in groups:
        all_runs = [
            r
            for r in records
            if (r.get("config", "-"), r["scenario"]) == (config, name)
        ]
        rs = [r for r in all_runs if r["status"] != "void"]  # 作废的运行不计分
        void = len(all_runs) - len(rs)
        prefix = f"{config.ljust(12)}  {name.ljust(18)}"
        if not rs:
            lines.append(f"{prefix}  all {void} runs void")
            continue
        n = len(rs)
        passk = "yes" if all(r["grade"]["all_correct"] for r in rs) else "no"
        steps = sum(r["steps"] or 0 for r in rs) / n
        tokens = sum(r["prompt_tokens"] + r["completion_tokens"] for r in rs) / n
        cells = [prefix, str(n).rjust(4)]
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


def regrade(out_dir: Path) -> str:
    """用当前的标准答案重新给一次已完成运行的结果打分（标注修正后用），不重新运行 Agent。

    原结果不改动，新的分数写到 results.regraded.jsonl 和 summary.regraded.txt。
    """
    with open(out_dir / "results.jsonl", encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    changed = 0
    for r in records:
        if r["status"] in ("void", "checked"):
            continue
        expected = SCENARIOS[r["scenario"]].expected
        new_grade = grade(r["submission"], expected)
        if new_grade != r["grade"]:
            changed += 1
        r["expected"] = _expected_dict(expected)
        r["grade"] = new_grade
    with open(out_dir / "results.regraded.jsonl", "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in records)
    summary = summarize(records)
    (out_dir / "summary.regraded.txt").write_text(summary + "\n", encoding="utf-8")
    return f"{changed} runs changed grade\n\n{summary}"


def progress_line(done: int, total: int, elapsed: float, width: int = 30) -> str:
    """进度条和预计完成时间：按已完成实例的平均耗时估算剩余时间。"""
    filled = round(width * done / total) if total else width
    bar = "█" * filled + "░" * (width - filled)
    if done == 0:
        eta = "--:--"
        finish = "--:--"
    else:
        remaining = elapsed / done * (total - done)
        eta = time.strftime("%H:%M:%S", time.gmtime(remaining))
        finish = time.strftime("%H:%M", time.localtime(time.time() + remaining))
    used = time.strftime("%H:%M:%S", time.gmtime(elapsed))
    return f"[{bar}] {done}/{total}  已用 {used}  剩余约 {eta}  预计 {finish} 完成"


def select_scenarios(names: list[str] | None, split: str) -> list[Scenario]:
    if names:
        return [SCENARIOS[n] for n in names]
    return [s for s in SCENARIOS.values() if split == "all" or s.split == split]


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run diagnosis scenarios against the agent."
    )
    parser.add_argument(
        "--scenarios",
        nargs="+",
        choices=list(SCENARIOS),
        help="run these scenarios (overrides --split)",
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test", "all"],
        default="dev",
        help="which scenario set to run; the test set is for milestones only",
    )
    parser.add_argument(
        "--configs", nargs="+", default=["baseline"], choices=list(CONFIGS)
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="inject faults and run effectiveness checks without running the agent",
    )
    parser.add_argument("--seed", type=int, default=0, help="seed for the config order")
    parser.add_argument(
        "--regrade",
        metavar="RESULT_DIR",
        help="re-grade an existing run with the current expected answers, without running",
    )
    args = parser.parse_args()

    if args.regrade:
        print(regrade(Path(args.regrade)))
        return

    infergate_dir = os.getenv("INFERGATE_DIR")
    if not infergate_dir:
        print("error: set INFERGATE_DIR to the infergate repository path")
        sys.exit(1)
    gateway_url = os.getenv("GATEWAY_URL", "http://127.0.0.1:8000").rstrip("/")
    scenarios = select_scenarios(args.scenarios, args.split)
    if not scenarios:
        print(f"error: no scenarios in split {args.split!r}")
        sys.exit(1)
    configs = [] if args.check_only else [CONFIGS[c] for c in args.configs]
    for c in configs:
        c.registry()  # 工具名写错时在开始前就报错，而不是跑到一半

    rt = build_runtime()
    infra = Infra(
        Path(infergate_dir).expanduser().resolve(),
        rt.context.prometheus_url,
        rt.http_client,
    )
    rng = random.Random(args.seed)

    out_dir = Path("eval-results") / time.strftime("%Y%m%d-%H%M%S")
    (out_dir / "traces").mkdir(parents=True)
    (out_dir / "args.json").write_text(json.dumps(vars(args)), encoding="utf-8")
    records: list[dict] = []
    total = len(scenarios) * args.repeats
    done = 0
    started = time.monotonic()
    print(progress_line(done, total, 0), flush=True)
    try:
        for scenario in scenarios:
            for i in range(1, args.repeats + 1):
                new = run_instance(
                    scenario, i, configs, rt, infra, gateway_url, out_dir, rng
                )
                records.extend(new)
                with open(out_dir / "results.jsonl", "a", encoding="utf-8") as f:
                    f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in new)
                done += 1
                line = progress_line(done, total, time.monotonic() - started)
                print(line, flush=True)
                # 给 wait_eval.sh 看的进度
                (out_dir / "progress.txt").write_text(line + "\n", encoding="utf-8")
    finally:
        rt.http_client.close()

    if args.check_only:
        summary = "\n".join(
            f"{r['scenario']:<20} #{r['run']}  {r['status']:<8} {r['check']}"
            for r in records
        )
    else:
        summary = summarize(records) if records else "no runs"
    (out_dir / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print(f"\n{summary}\n\nresults: {out_dir}")
