#!/usr/bin/env python3
"""Code protocol intent score evaluation (0-3 scale) using an OpenAI-compatible judge API.

Reads predictions and reference traces, judges each model trajectory's intent
against the reference, outputs scores via LLM-as-a-judge.
适用于 Code 协议（模型自由编写 Python 代码）。

Usage:
    python -m evaluation.eval_intent_code_simple \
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
PROMPTS_DIR = SCRIPT_DIR / "prompts"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def build_judge_input(model_answer: dict[str, Any], ref_trace: dict[str, Any]) -> dict[str, Any]:
    """Build judge input from model answer and reference trace."""
    question = str(model_answer.get("question") or "")
    gold_answer = str(model_answer.get("gold_answer") or "")
    task_id = str(model_answer.get("task_id", "unknown"))
    
    # Extract generated code blocks from conversation
    conversation = model_answer.get("record", {}).get("conversation", [])
    code_blocks = []
    for turn in conversation:
        if isinstance(turn, dict):
            raw_output = turn.get("raw_model_output", "") or ""
            # Try to extract code blocks
            for pattern in [_CODE_BLOCK_PATS]:
                match = pattern.search(raw_output)
                if match:
                    code_blocks.append(match.group(1).strip())
                    break
    
    prompt_text = f"""Task ID: {task_id}
Question: {question}
Gold Answer: {gold_answer}

Model Generated Code ({len(code_blocks)} turns):
"""
    for i, code in enumerate(code_blocks, 1):
        lines = code.split('\n')[:10]  # First 10 lines
        prompt_text += f"\n### Turn {i}\n"
        prompt_text += "\n".join(lines)
        if len(code.split('\n')) > 10:
            prompt_text += "\n... (truncated)\n"
    
    prompt_text += """
Evaluate the model's overall strategy/intent (0-3):
- 3: Perfect - matches reference intent exactly or uses an equally good strategy
- 2: Good - reasonable approach with minor issues (e.g., missed non-critical ops, slightly suboptimal choices)
- 1: Weak - attempts relevant code but misses key insights
- 0: Incorrect - wrong approach, no effort, or completely off-track

Respond with <score>X</score> where X is 0-3, and <reason>Your reasoning</reason>.
"""
    
    return {
        "sample_id": task_id,
        "prompt_text": prompt_text,
        "record": {"task_id": task_id, "question": question, "gold_answer": gold_answer},
    }


_CODE_BLOCK_PATS = (
    re.compile(r"<code>(.*?)</code>", re.DOTALL | re.IGNORECASE),
    re.compile(r"```python(.*?)```", re.DOTALL | re.IGNORECASE),
    re.compile(r"```(.*?)```", re.DOTALL),
)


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
    
    print(f"[judge] Running intent judge on {output_path}")
    result = subprocess.run(cmd)
    if result.returncode != 0:
        raise RuntimeError(f"Judge failed with exit code {result.returncode}")


def parse_score(response_text: str) -> tuple[int | None, str]:
    match = re.search(r"<score>\s*([0-3])\s*</score>", response_text, re.I)
    if match:
        score = int(match.group(1))
        reason_match = re.search(r"<reason>\s*(.*?)\s*</reason>", response_text, re.I | re.S)
        reason = reason_match.group(1).strip() if reason_match else "No reason"
        return score, reason
    return None, f"Unparseable: {response_text[:100]}"


def summarize(verdicts_path: Path, out_summary: Path) -> dict[str, Any]:
    rows = read_jsonl(verdicts_path) if verdicts_path.is_file() else []
    scores = []
    
    for out in rows:
        record = out.get("record", {}) if isinstance(out.get("record"), dict) else {}
        response = out.get("response_text", "")
        score, reason = parse_score(response)
        
        verdict = {
            "task_id": str(record.get("task_id") or "unknown"),
            "intent_score": score,
            "reason": reason,
        }
        scores.append(verdict)
    
    valid_scores = [s["intent_score"] for s in scores if s["intent_score"] is not None]
    mean_score = sum(valid_scores) / len(valid_scores) if valid_scores else None
    
    summary = {
        "total_tasks": len(scores),
        "judged": len(valid_scores),
        "mean_intent_score": mean_score,
        "max_possible": 3.0,
        "normalized_mean": (mean_score / 3.0) if mean_score else None,
        "verdicts_path": str(verdicts_path),
    }
    
    detail_path = verdicts_path.with_name("intent_verdicts_detail.jsonl")
    with detail_path.open("w", encoding="utf-8") as f:
        for v in scores:
            f.write(json.dumps(v, ensure_ascii=False) + "\n")
    
    write_json(out_summary, summary)
    print(f"[summary] mean_intent={mean_score:.3f}/3.0 judged={len(valid_scores)}/{len(scores)}")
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
    ap.add_argument("--reference-trace", type=Path, required=True, help="Reference trace JSONL")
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
    input_records = []
    
    for pred in predictions:
        ref = next((r for r in ref_traces if r.get("task_id") == pred.get("task_id")), {})
        input_rec = build_judge_input(pred, ref)
        input_records.append(input_rec)
    
    judge_label = f"{args.judge_model}".replace("/", "_")
    out_base = SCRIPT_DIR.parent / "eval_results" / "judge_reference" / args.protocol / args.model / "intent"
    out_base.mkdir(parents=True, exist_ok=True)
    
    judge_input = out_base / "judge_input.jsonl"
    with judge_input.open("w", encoding="utf-8") as f:
        for rec in input_records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    
    judge_output = out_base / "judge_raw.jsonl"
    run_judge(judge_input, judge_output, args)
    
    out_summary = out_base / "summary.json"
    summarize(judge_output, out_summary)


if __name__ == "__main__":
    main()
