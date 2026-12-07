"""Run the baseline and the dedup configuration on the five plugins and record one JSON row per run.

    python3 run_dedup_eval.py sweep --trials 1-5             # all cases, both configurations
    python3 run_dedup_eval.py sweep --trials 1 --cases extractor      # a smoke test
    python3 run_dedup_eval.py table                           # results/table.md and the LaTeX rows

Adapted from the SportsBrief team's kickoff.py: it launches `nanoagent plugin agent` once per
run in the harness checkout, reads the events file, the verdict and the messages the run wrote,
and appends a row to results/main.jsonl. A run that is already recorded is skipped, so an
interrupted sweep can be started again. Needs OPENROUTER_API_KEY in the environment.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import statistics as st
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
HARNESS = Path(os.environ.get("HARNESS", HERE / "harness" / "nanoagent")).resolve()
PLUGINS = Path(os.environ.get("PLUGINS", HERE / "plugins")).resolve()
SPEC = json.loads((HERE / "cases.json").read_text())
VARIANTS = {"base": [], "exact": ["harness.dedup=1.0"], "near": ["harness.dedup=0.8"]}
MODEL = "deepseek/deepseek-v4-flash-0731"
SEED = 1115


def one(case: dict, variant: str, trial: int) -> dict:
    task = SPEC["tasks"][case["task"]]
    home = HERE / "runs" / f"{case['task']}-{case['case']}" / variant / f"t{trial}"
    shutil.rmtree(home, ignore_errors=True)
    home.parent.mkdir(parents=True, exist_ok=True)
    events = home.parent / f"{home.name}.events.ndjson"
    events.unlink(missing_ok=True)
    arguments = home.parent / f"{home.name}.args.json"
    arguments.write_text(json.dumps({"_": task["input"], **case["arguments"]}) + "\n")
    command = [
        str(HARNESS / ".venv" / "bin" / "python"), "-I", "-B", "-m", "nanoagent", "plugin", "agent",
        f"config={HERE / 'app.yaml'}", f"home={home}", "--",
        f"plugin={PLUGINS / task['plugin']}", f"task={task['task']}", f"arguments={arguments}",
        f"llm.model={MODEL}", f"harness.events={events}", *VARIANTS[variant],
    ]
    clock = time.monotonic()
    done = subprocess.run(command, cwd=HARNESS, env=dict(os.environ), capture_output=True, text=True)
    wall = time.monotonic() - clock
    (home.parent / f"{home.name}.log").write_text(done.stdout + done.stderr)
    row = {
        "task": case["task"], "case": case["case"], "variant": variant, "trial": trial,
        "started": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "exit": done.returncode, "wall_s": round(wall, 3), **harvest(home, events),
    }
    return row


def harvest(home: Path, events: Path) -> dict:
    lines = [json.loads(line) for line in events.read_text().splitlines()] if events.exists() else []
    done = next((line for line in lines if line["type"] == "done"), None)
    metrics = (done or {}).get("metrics") or {}
    calls = [call for step in metrics.get("steps", []) for call in step["model_calls"]]
    tools = [line for line in lines if line["type"] == "tool"]
    row = {
        "stop_reason": done["stop_reason"] if done else None,
        "requests": len(calls),
        "input_tokens": sum(c["usage"].get("prompt_tokens", 0) for c in calls),
        "cached_tokens": sum(c["usage"].get("cached_tokens", 0) for c in calls),
        "output_tokens": sum(c["usage"].get("completion_tokens", 0) for c in calls),
        "reasoning_tokens": sum(c["usage"].get("reasoning_tokens", 0) for c in calls),
        "latency_s": round(metrics["duration_s"], 3) if metrics else None,
        "model_s": round(sum(s["model_s"] for s in metrics.get("steps", [])), 3),
        "cost": metrics.get("cost"),
        "tool_calls": len(tools),
        # What the tools returned, and what the model was sent of it (the transcript), in characters.
        "tool_chars": sum(len(t["output"]) for t in tools if t["name"] != "submit"),
        "tool_chars_seen": None, "valid": None, "score": None, "message": None,
    }
    if (home / "messages.json").exists():
        row["tool_chars_seen"] = 0
        for step in json.loads((home / "messages.json").read_text())["steps"]:
            names = {c["tool_call_id"]: c["function_name"] for c in step.get("tool_calls") or []}
            for result in (step.get("observation") or {}).get("results") or []:
                if names.get(result["source_call_id"]) != "submit":
                    row["tool_chars_seen"] += len(result["content"])
    if (home / "verdict.json").exists():
        verdict = json.loads((home / "verdict.json").read_text())
        row.update(valid=verdict["valid"], score=verdict["score"], message=verdict["message"])
    return row


def read_rows() -> list[dict]:
    path = HERE / "results" / "main.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines()] if path.exists() else []


def sweep(args: argparse.Namespace) -> None:
    out = HERE / "results" / "main.jsonl"
    out.parent.mkdir(exist_ok=True)
    first, _, last = args.trials.partition("-")
    trials = range(int(first), int(last or first) + 1)
    have = {(r["task"], r["case"], r["variant"], r["trial"]) for r in read_rows() if r["valid"] is not None}
    plan = []
    for trial in trials:
        for case in SPEC["cases"]:
            if args.cases and case["task"] not in args.cases and f"{case['task']}/{case['case']}" not in args.cases:
                continue
            order = list(VARIANTS)
            random.Random(f"{SEED}/{case['task']}/{case['case']}/{trial}").shuffle(order)  # interleave: provider drift hits both
            plan += [(case, v, trial) for v in order if (case["task"], case["case"], v, trial) not in have]
    for index, (case, variant, trial) in enumerate(plan, 1):
        row = one(case, variant, trial)
        with out.open("a") as file:
            file.write(json.dumps(row) + "\n")
        print(f"[{index}/{len(plan)}] {case['task']}/{case['case']} {variant} t{trial}: valid={row['valid']} "
              f"req={row['requests']} in={row['input_tokens']} cached={row['cached_tokens']} out={row['output_tokens']} "
              f"lat={row['latency_s']}s seen/chars={row['tool_chars_seen']}/{row['tool_chars']}", flush=True)


def table() -> None:
    rows = [r for r in read_rows() if r["valid"] is not None]
    lines = ["| Task | Config | Runs | Succ. | Input | Cached | Output | Requests | Latency (s) | Tool chars sent / returned | Cost (USD) |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    tex = []
    for task in SPEC["tasks"]:
        for variant in VARIANTS:
            rs = [r for r in rows if r["task"] == task and r["variant"] == variant]
            if not rs:
                continue

            def ms(key: str) -> str:
                xs = [r[key] for r in rs if r[key] is not None]
                return f"{st.mean(xs):,.0f} ± {st.pstdev(xs):,.0f}" if xs else "–"

            ok = sum(bool(r["valid"]) for r in rs)
            lat = [r["latency_s"] for r in rs if r["latency_s"]]
            seen = sum(r["tool_chars_seen"] or 0 for r in rs)
            ret = sum(r["tool_chars"] or 0 for r in rs)
            cost = st.mean([r["cost"] or 0 for r in rs])
            lines.append(f"| {task} | {variant} | {len(rs)} | {ok}/{len(rs)} | {ms('input_tokens')} | {ms('cached_tokens')} | {ms('output_tokens')} | {st.mean(r['requests'] for r in rs):.1f} | {st.mean(lat):.1f} | {seen:,}/{ret:,} | {cost:.5f} |")
            tex.append(f"{task} & {variant} & {len(rs)} & {ok}/{len(rs)} & {st.mean(r['input_tokens'] for r in rs):,.0f} & {st.mean(r['cached_tokens'] for r in rs):,.0f} & {st.mean(r['output_tokens'] for r in rs):,.0f} & {st.mean(lat):.1f} \\\\".replace(",", "{,}"))
    (HERE / "results" / "table.md").write_text("\n".join(lines) + "\n")
    (HERE / "results" / "table_rows.tex").write_text("\n".join(tex) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("sweep")
    run.add_argument("--trials", default="1-5")
    run.add_argument("--cases", nargs="*", default=[])
    commands.add_parser("table")
    parsed = parser.parse_args()
    sweep(parsed) if parsed.command == "sweep" else table()
