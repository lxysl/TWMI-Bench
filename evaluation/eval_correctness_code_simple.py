#!/usr/bin/env python3
"""Code protocol step/correctness evaluation (0-1 per turn) using judge API.

Evaluates each code generation turn for correctness by comparing against reference trace steps.
适用于 Code 协议的逐轮正确性评估。

Usage:
    python -m evaluation.eval_correctness_code_simple \
        --model qwen3.5-397b-a17b --protocol code \
        --predictions-dir eval_results/code \
        --reference-trace reference_trace.jsonl \
        --judge-model qwen3.5-397b-a17b \
        --judge-api openai-chat \
        --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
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


def extract_code_blocks(text: str) -> list[str]:
    """Extract Python code blocks from text."""
    patterns = [
        re.compile(r"```python(.*?)```", re.DOTALL | re.IGNORECASE),
        re.compile(r"```(.*?)```", re.DOTALL),
    ]
    blocks = []
    for pattern in patterns:
        for match in pattern.finditer(text):
            block = match.group(1).strip()
            if block and not block.startswith("#"):
                blocks.append(block)
    return blocks


def build_judge_inputs(model_answer: dict[str, Any], ref_trace: dict[str, Any]) -> list[dict[str, Any]]:
    """Build judge input for each code turn."""
    question = str(model_answer.get("question") or "")
    gold_answer = str(model_answer.get("gold_answer") or "")
    task_id = str(model_answer.get("task_id", "unknown"))
    
    # Extract conversation turns with code
    conversation = model_answer.get("record", {}).get("conversation", [])
    turns = []
    for idx, turn in enumerate(conversation):
        if isinstance(turn, dict):
            raw_output = turn.get("raw_model_output", "") or ""
            code_blocks = extract_code_blocks(raw_output)
            tool_use = turn.get("tool_use", {})
            
            if code_blocks or tool_use:
                turns.append({
                    "turn_num": idx + 1,
                    "code": "\n".join(code_blocks[:2]),  # First 2 code blocks
                    "tool_call": tool_use.get("name", "") if tool_use else None,
                    "args": tool_use.get("arguments", {}),
                })
    
    judge_inputs = []
    for turn in turns:
        prompt_text = f"""Task ID: {task_id}
Question: {question}
Gold Answer: {gold_answer}

Model Turn {turn['turn_num']}:
"""
        if turn['code']:
            lines = turn['code'].split('\n')[:15]
            prompt_text += f"```python\n" + "\n".join(lines)
            if len(turn['code'].split('\n')) > 15:
                prompt_text += "\n... (truncated)"
            prompt_text += "\n```\n"
        
        if turn['tool_call']:
            prompt_text += f"\nTool Call: {turn['tool_call']}\nArguments: {turn['args']}"
        
        prompt_text += """
Is this turn correct? Judge whether:
1. The code/logic is appropriate for answering the question
2. The approach aligns with expected strategy
3. This step would help achieve the gold answer

Respond <correct>yes</correct> or <correct>no</correct>, then <reason>Your reasoning</reason>.
"""
        judge_inputs.append({
            "sample_id": f"{task_id}__turn{turn['turn_num']}",
            "prompt_text": prompt_text,
            "record": {"task_id": task_id, "turn_num": turn['turn_num']},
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
        cmd += ["--base-url", args.base_url]
    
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
        turn_num = int(record.get("turn_num", 0))
        response = out.get("response_text", "")
        correct, reason = parse_correct(response)
        
        if task_id not in tasks:
            tasks[task_id] = []
        tasks[task_id].append((turn_num, correct, reason))
    
    # Compute task-level metrics
    task_stats = []
    total_turns = 0
    correct_turns = 0
    
    for task_id, turns in sorted(tasks.items()):
        valid_turns = [(t, c) for t, c, _ in turns if c is not None]
        if not valid_turns:
            continue
        
        turn_correct = sum(1 for _, c in valid_turns if c)
        turn_total = len(valid_turns)
        turn_accuracy = turn_correct / turn_total
        total_turns += turn_total
        correct_turns += turn_correct
        
        task_stats.append({
            "task_id": task_id,
            "num_turns": turn_total,
            "correct_turns": turn_correct,
            "turn_correctness": turn_accuracy,
        })
    
    overall_acc = (correct_turns / total_turns) if total_turns else None
    
    summary = {
        "total_tasks": len(tasks),
        "total_turns": total_turns,
        "correct_turns": correct_turns,
        "overall_turn_correctness": overall_acc,
        "verdicts_path": str(verdicts_path),
    }
    
    detail_path = verdicts_path.with_name("correctness_verdicts_detail.jsonl")
    with detail_path.open("w", encoding="utf-8") as f:
        for stat in task_stats:
            f.write(json.dumps(stat, ensure_ascii=False) + "\n")
    
    write_json(out_summary, summary)
    print(f"[summary] turn_correctness={overall_acc:.4f} correct={correct_turns}/{total_turns}")
    return summary


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--protocol", default="code", choices=["code"])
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
