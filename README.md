# infergate-doctor

A hand-written LLM agent that diagnoses faults in [InferGate](https://github.com/Zemaokk/infergate), an LLM inference gateway. It uses read-only tools to query Prometheus, Loki and Jaeger, then submits a structured verdict: is the system healthy, and where is the fault?

The main point of the project is not the agent itself but a **reproducible evaluation**: faults are injected automatically, confirmed to actually occur, graded field by field against a ground truth, and compared with paired tests to decide whether an improvement is real.

**Headline result:** on a held-out test set (10 fault templates x 3 runs), adding two diagnostic principles derived from dev-set failures raised strict accuracy from 57% to 90% (17/30 -> 27/30), paired comparison 11:1, McNemar exact p ~ 0.006, at about +14% tokens.

## Quick start

Requires Python 3.13+ and [uv](https://docs.astral.sh/uv/).

```bash
cp .env.example .env   # set APIKEY, BASEURL, MODEL (any OpenAI-compatible API)
uv sync
uv run infergate-doctor     # run the diagnosis agent
uv run pytest          # run the tests
```

Run the evaluation (needs the InferGate stack and its observability compose project running):

```bash
INFERGATE_DIR=~/projects/infergate uv run agent-eval --split dev --configs baseline principles_v2 --repeats 3
```

## Layout

- `src/infergate_doctor/` - agent loop, prompts, tools, tracing
- `src/infergate_doctor/tools/` - Prometheus / Loki / Jaeger queries, calculator, `submit_verdict`
- `src/infergate_doctor/evals/` - fault scenarios, runner, grading
- `tests/` - unit tests with recorded fixtures
- `README.zh-CN.md` - full write-up in Chinese (architecture, evaluation design, results)
