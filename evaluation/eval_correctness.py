#!/usr/bin/env python3
"""Step/Tool-call correctness evaluation (0/1 per step).

Evaluates each tool call in a model's trajectory for correctness by comparing
against reference trace steps. Outputs binary scores via LLM-as-a-judge.

Usage:
    python -m evaluation.eval_correctness \
        --model qwen3.5-397b-a17b --protocol tool \
        --predictions-dir eval_results/tool \
        --reference-trace reference_trace.jsonl \
        --judge-model qwen3.5-397b-a17b \
        --judge-api openai-chat \
        --base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
        --judge-ak-file dashscope_ak_file.txt
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
from pathlib import Path
from typing import Any


SCRIPT_DIR = Path(__file__).resolve().parent


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


EXCLUDED_TOOLS = {"get_image_size", "tool_search"}


def load_tool_steps(model_answer: dict[str, Any]) -> list[dict[str, Any]]:
    """Load per-step tool calls from the run directory's tool_use_list.json."""
    run_dir = model_answer.get("run_dir")
    steps: list[dict[str, Any]] = []
    if run_dir:
        p = Path(run_dir) / "tool_use_list.json"
        if p.is_file():
            for entry in json.loads(p.read_text(encoding="utf-8")):
                name = entry.get("tool_name", "")
                if name in EXCLUDED_TOOLS:
                    continue
                steps.append({
                    "step_num": len(steps) + 1,
                    "tool": name,
                    "args": entry.get("arguments") or {},
                    "output": entry.get("output") or {},
                })
    return steps


def build_judge_inputs(model_answer: dict[str, Any], ref_trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Build judge input for each tool call step."""
    question = str(model_answer.get("question") or "")
    gold_answer = str(model_answer.get("gold_answer") or "")
    task_id = str(model_answer.get("task_id", "unknown"))

    model_steps = load_tool_steps(model_answer)
    
    # Reference trace steps
    ref_steps = []
    if isinstance(ref_trace, dict):
        ref_traces = ref_trace.get("traces", [ref_trace])
        for t in ref_traces:
            if t.get("task_id") == task_id:
                for idx, step in enumerate(t.get("steps", [])):
                    if isinstance(step, dict):
                        ref_steps.append({
                            "step_num": idx + 1,
                            "tool": step.get("tool", step.get("tool_call", "")),
                            "reason": step.get("reason", step.get("rationale", "")),
                        })
                break
    
    ref_summary = "\n".join(
        f"  {s['step_num']}. Tool: {s['tool']}, Reason: {s['reason']}" for s in ref_steps
    ) or "  (no reference trace available)"

    judge_inputs = []
    for model_step in model_steps:
        step_output = json.dumps(model_step.get("output", {}), ensure_ascii=False)[:500]
        prompt_text = f"""Task ID: {task_id}
Question: {question}
Gold Answer: {gold_answer}

Reference Trace:
{ref_summary}

Model Step {model_step['step_num']}: Tool={model_step['tool']}, Args={model_step['args']}
Step Output: {step_output}

Is this tool call correct? Judge whether:
1. The tool call executed successfully and achieved its intended effect
2. The arguments are reasonable
3. This step would help achieve the gold answer

Respond <correct>yes</correct> or <correct>no</correct>, then <reason>Your reasoning</reason>.
"""
        judge_inputs.append({
            "sample_id": f"{task_id}__step{model_step['step_num']}",
            "prompt_text": prompt_text,
            "record": {"task_id": task_id, "step_num": model_step['step_num'], "tool": model_step['tool']},
        })
    
    return judge_inputs


def run_judge(input_path: Path, output_path: Path, args: argparse.Namespace) -> None:
    cmd = [
        args.python_bin,
        str(args.tool),
        "--input-jsonl", str(input_path),
        "--output-jsonl", str(output_path),
        "--prompt", "{{prompt_text}}",
        "--id-field", "sample_id",
        "--api", args.judge_api,
        "--model", args.judge_model,
        "--ak-file", str(args.judge_ak_file),
        "--max-tokens", str(args.max_tokens),
        "--concurrency", str(args.concurrency),
    ]
    if args.base_url:
        suffix = "/responses" if args.judge_api == "openai-responses" else "/chat/completions"
        cmd += ["--endpoint", args.base_url.rstrip("/") + suffix]
    
    print(f"[judge] Running correctness judge on {output_path}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Judge failed with exit code {result.returncode}")


def parse_correct(response_text: str) -> tuple[bool | None, str]:
    match = re.search(r"<correct>\s*(yes|no)\s*</correct>", response_text, re.I)
    if match:
        value = match.group(1).lower()
        correct = value in {"yes"}
        reason_match = re.search(r"<reason>\s*(.*?)\s*</reason>", response_text, re.I | re.S)
        reason = reason_match.group(1).strip() if reason_match else "No reason"
        return correct, reason
    return None, f"Unparseable: {response_text[:100]}"


def summarize(verdicts_path: Path, out_summary: Path) -> dict[str, Any]:
    rows = read_jsonl(verdicts_path) if verdicts_path.is_file() else []
    
    # Group by task_id
    tasks: dict[str, list[tuple[int, bool | None, str]]] = {}
    for out in rows:
        record = out.get("record", {}) if isinstance(out.get("record"), dict) else {}
        task_id = str(record.get("task_id", "unknown"))
        step_num = int(record.get("step_num", 0))
        response = out.get("response_text", "")
        correct, reason = parse_correct(response)
        
        if task_id not in tasks:
            tasks[task_id] = []
        tasks[task_id].append((step_num, correct, reason))
    
    # Compute task-level metrics
    task_stats = []
    total_steps = 0
    correct_steps = 0
    
    for task_id, steps in sorted(tasks.items()):
        valid_steps = [(s, c) for s, c, _ in steps if c is not None]
        if not valid_steps:
            continue
        
        step_correct = sum(1 for _, c in valid_steps if c)
        step_total = len(valid_steps)
        task_accuracy = step_correct / step_total
        total_steps += step_total
        correct_steps += step_correct
        
        task_stats.append({
            "task_id": task_id,
            "num_steps": step_total,
            "correct_steps": step_correct,
            "step_correctness": task_accuracy,
        })
    
    overall_acc = (correct_steps / total_steps) if total_steps else None
    
    summary = {
        "total_tasks": len(tasks),
        "total_steps": total_steps,
        "correct_steps": correct_steps,
        "overall_step_correctness": overall_acc,
        "verdicts_path": str(verdicts_path),
    }
    
    detail_path = verdicts_path.with_name("correctness_verdicts_detail.jsonl")
    with detail_path.open("w", encoding="utf-8") as f:
        for stat in task_stats:
            f.write(json.dumps(stat, ensure_ascii=False) + "\n")
    
    write_json(out_summary, summary)
    print(f"[summary] step_correctness={overall_acc:.4f} correct={correct_steps}/{total_steps}")
    return summary


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--protocol", required=True, choices=["tool", "tool_search"])
    ap.add_argument("--predictions-dir", type=Path, required=True)
    ap.add_argument("--predict", type=str, help="Prediction filename pattern")
    ap.add_argument("--reference-trace", type=Path, required=True)
    ap.add_argument("--judge-model", required=True)
    ap.add_argument("--judge-api", required=True, choices=["openai-chat", "anthropic-messages"])
    ap.add_argument("--base-url", default="", help="Judge base URL")
    ap.add_argument("--judge-ak-file", type=Path, required=True)
    ap.add_argument("--python-bin", default=os.environ.get("PYTHON_BIN", "python"))
    ap.add_argument("--tool", type=Path, default=SCRIPT_DIR.parent / "tools" / "request_llm_tool.py")
    ap.add_argument("--max-tokens", type=int, default=4096)
    ap.add_argument("--concurrency", type=int, default=5)
    args = ap.parse_args()
    
    pred_name = args.predict or f"{args.model}_{args.protocol}_predictions.jsonl"
    pred_path = args.predictions_dir / pred_name
    
    if not pred_path.is_file():
        raise SystemExit(f"Predictions not found: {pred_path}")
    
    ref_traces = read_jsonl(args.reference_trace)
    
    predictions = read_jsonl(pred_path)
    all_judge_inputs = []
    
    for pred in predictions:
        ref = next((r for r in ref_traces if r.get("task_id") == pred.get("task_id")), {})
        judge_inputs = build_judge_inputs(pred, ref)
        all_judge_inputs.extend(judge_inputs)
    
    judge_label = f"{args.judge_model}".replace("/", "_")
    out_base = SCRIPT_DIR.parent / "eval_results" / "judge_reference" / args.protocol / args.model / "correctness"
    out_base.mkdir(parents=True, exist_ok=True)
    
    judge_input = out_base / "judge_input.jsonl"
    with judge_input.open("w", encoding="utf-8") as f:
        for rec in all_judge_inputs:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    
    judge_output = out_base / "judge_raw.jsonl"
    run_judge(judge_input, judge_output, args)
    
    out_summary = out_base / "summary.json"
    summarize(judge_output, out_summary)


if __name__ == "__main__":
    main()
